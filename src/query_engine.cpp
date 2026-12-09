// query_engine.cpp — see query_engine.hpp. All intersection work is the
// engine's OptiX built-in-triangle path; this file only moves data.
#include "rtccquery/query_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>
#include "rtcorecompute/batch.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/scene.hpp"

namespace rtccq
{

struct SpatialQueryEngine::Impl
{
    rtcc::RTContext  ctx;
    rtcc::RTPipeline pipe;
    rtcc::RayEngine  engine;
    rtcc::RTScene    scene;

    explicit Impl( const std::string& ptxPath ) : engine( ctx, pipe )
    {
        pipe.loadModule( ctx, ptxPath.empty() ? rtcc::resolvePtxPath() : ptxPath );
        pipe.build( ctx );
    }
};

SpatialQueryEngine::SpatialQueryEngine( const std::string& ptxPath )
    : impl_( std::make_unique<Impl>( ptxPath ) )
{
}

SpatialQueryEngine::~SpatialQueryEngine()
{
    if ( l2Applied_ && impl_ )
    {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        cudaStreamSetAttribute( impl_->ctx.stream(), cudaStreamAttributeAccessPolicyWindow, &attr );
        cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize, prevL2Limit_ );
        cudaCtxResetPersistingL2Cache();
    }
}

void SpatialQueryEngine::buildScene( const std::vector<std::array<float, 3>>& verts,
                                     const std::vector<std::array<std::uint32_t, 3>>& tris )
{
    if ( verts.empty() || tris.empty() )
        throw std::runtime_error( "SpatialQueryEngine::buildScene: empty geometry" );
    std::vector<float>        flatVerts;
    std::vector<std::uint32_t> flatTris;
    flatVerts.reserve( verts.size() * 3 );
    flatTris.reserve( tris.size() * 3 );
    for ( const auto& v : verts )
        flatVerts.insert( flatVerts.end(), v.begin(), v.end() );
    for ( const auto& t : tris )
        flatTris.insert( flatTris.end(), t.begin(), t.end() );
    impl_->scene.buildTriangles( impl_->ctx, flatVerts.data(), verts.size(), flatTris.data(), flatTris.size(), true );
    triCount_     = tris.size();
    sceneBuildMs_ = impl_->scene.buildMs();
    ready_        = true;

    // Best-effort L2 persistence window over the GAS (measured -5-7% on
    // traversal-heavy configs; see bench l2persist). Restored in destructor.
    {
        std::size_t cur = 0;
        int         mp  = 0;
        if ( cudaDeviceGetLimit( &cur, cudaLimitPersistingL2CacheSize ) == cudaSuccess &&
             cudaDeviceGetAttribute( &mp, cudaDevAttrMaxPersistingL2CacheSize, 0 ) == cudaSuccess && mp > 0 &&
             cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize,
                                 std::min( static_cast<std::size_t>( mp ), impl_->scene.gasBytes() ) ) == cudaSuccess )
        {
            cudaStreamAttrValue attr{};
            const std::size_t gasBytes = impl_->scene.gasBytes();
            const std::size_t carveout = std::min( static_cast<std::size_t>( mp ), gasBytes );
            attr.accessPolicyWindow.base_ptr  = const_cast<void*>( impl_->scene.gasDevicePtr() );
            attr.accessPolicyWindow.num_bytes = gasBytes;
            attr.accessPolicyWindow.hitRatio  = gasBytes ? std::min( 1.0f, static_cast<float>( carveout ) / static_cast<float>( gasBytes ) ) : 0.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            if ( cudaStreamSetAttribute( impl_->ctx.stream(), cudaStreamAttributeAccessPolicyWindow, &attr ) == cudaSuccess )
            {
                l2Applied_   = true;
                prevL2Limit_ = cur;
            }
        }
    }
}

std::vector<QueryHit> SpatialQueryEngine::query( const std::vector<rtcc::RayInput>& rays, ResultMode mode )
{
    if ( !ready_ )
        throw std::runtime_error( "SpatialQueryEngine::query: no scene built" );
    std::vector<QueryHit> out( rays.size() );
    if ( mode == ResultMode::Full )
    {
        std::vector<rtcc::HitResult> full;
        rtcc::BatchStats             st = impl_->engine.executeSync( impl_->scene.handle(), rays, full );
        timings_ = QueryTimings{ st.submitMs, st.gpuMs, st.downloadMs, st.totalMs };
        for ( std::size_t i = 0; i < full.size(); ++i )
        {
            out[i].hit        = full[i].hit != 0;
            out[i].primId     = full[i].primId;
            out[i].instanceId = full[i].instanceId;
            out[i].t          = full[i].t;
            out[i].baryU      = full[i].baryU;
            out[i].baryV      = full[i].baryV;
        }
    }
    else
    {
        std::vector<rtcc::MinimalResult> mini;
        rtcc::BatchStats               st = impl_->engine.executeSyncMinimal( impl_->scene.handle(), rays, mini );
        timings_ = QueryTimings{ st.submitMs, st.gpuMs, st.downloadMs, st.totalMs };
        for ( std::size_t i = 0; i < mini.size(); ++i )
        {
            out[i].hit        = mini[i].hit != 0;
            out[i].primId     = mini[i].primId;
            out[i].instanceId = mini[i].instanceId;
            out[i].t          = mini[i].t;
            out[i].baryU      = 0.0f;
            out[i].baryV      = 0.0f;
        }
    }
    return out;
}

std::vector<QueryHit> SpatialQueryEngine::queryAuto( const std::vector<rtcc::RayInput>& rays, ResultMode mode )
{
    if ( !ready_ )
        throw std::runtime_error( "SpatialQueryEngine::queryAuto: no scene built" );
    const std::size_t sample = rays.size() < 4096 ? rays.size() : 4096;
    double            mx = 0.0, my = 0.0, mz = 0.0;
    if ( sample > 0 )
    {
        const std::size_t stride = rays.size() / sample;
        for ( std::size_t i = 0; i < sample; ++i )
        {
            const rtcc::RayInput& r   = rays[i * stride];
            const double          len = std::sqrt( static_cast<double>( r.direction[0] ) * r.direction[0] +
                                                   static_cast<double>( r.direction[1] ) * r.direction[1] +
                                                   static_cast<double>( r.direction[2] ) * r.direction[2] ) +
                                        1e-12;
            mx += r.direction[0] / len;
            my += r.direction[1] / len;
            mz += r.direction[2] / len;
        }
    }
    lastCoherence_ = sample ? std::sqrt( mx * mx + my * my + mz * mz ) / static_cast<double>( sample ) : 1.0;
    // Measured verdict (autopath bench): sorted execution through this API
    // re-sorts per call and loses end-to-end; sorting only wins for
    // device-resident repeated launches (bench gpusort). Stay direct and
    // report coherence for callers to act on.
    lastPath_ = "direct";
    return query( rays, mode );
}

} // namespace rtccq