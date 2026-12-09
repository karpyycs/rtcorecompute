// query_engine.cpp — see query_engine.hpp. All intersection work is the
// engine's OptiX built-in-triangle path; this file only moves data.
#include "rtccquery/query_engine.hpp"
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

SpatialQueryEngine::~SpatialQueryEngine() = default;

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

} // namespace rtccq