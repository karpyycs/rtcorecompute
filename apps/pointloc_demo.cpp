// pointloc_demo.cpp — Round A research app: batch point location + field
// interpolation over a triangle mesh.
//
// Query: 2D point (x,y). RT path: one downward ray per point; the RT-core
// traversal finds the containing triangle and returns primId + barycentrics;
// the SM/host then interpolates the per-vertex field (packaging only).
// Baselines: brute-force CUDA raycast over all triangles (same geometry),
// CPU brute force on a subset. Primary data-dependent work = RT traversal.
#define _CRT_SECURE_NO_WARNINGS 1
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "rtcorecompute/batch.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/scene.hpp"
#include "rtcorecompute/types.hpp"

void cudaRaycastLaunch( const float* dVerts, const rtcc::RayInput* dRays, rtcc::HitResult* dOut, int rayCount,
                        int triCount, cudaStream_t stream );

namespace
{
double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}
struct Rng
{
    std::uint64_t s = 0x243F6A8885A308D3ull;
    std::uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<std::uint32_t>( s >> 32 ); }
    float uniform( float lo, float hi ) { return lo + ( hi - lo ) * ( next() / 4294967295.0f ); }
};
void chk( cudaError_t e, const char* w )
{
    if ( e != cudaSuccess ) throw std::runtime_error( std::string( w ) + ": " + cudaGetErrorString( e ) );
}
float fieldFn( float x, float y ) { return std::sin( 0.08f * x ) * std::cos( 0.06f * y ) + 0.5f * std::sin( 0.03f * ( x + y ) ); }
} // namespace

int main()
{
    try
    {
        using namespace rtcc;
        // --- jittered grid mesh over [0,100]^2, 256x256 cells = 131072 tris (soup) ---
        const int cells = 256, side = cells + 1;
        std::vector<std::array<float, 2>> gridVerts( static_cast<std::size_t>( side ) * side );
        Rng rng;
        const float step = 100.0f / cells;
        for ( int j = 0; j < side; ++j )
            for ( int i = 0; i < side; ++i )
            {
                float x = i * step, y = j * step;
                if ( i > 0 && i < cells && j > 0 && j < cells )
                {
                    x += rng.uniform( -0.25f, 0.25f ) * step;
                    y += rng.uniform( -0.25f, 0.25f ) * step;
                }
                gridVerts[static_cast<std::size_t>( j ) * side + i] = { x, y };
            }
        std::vector<float> soupVerts; // xyz soup, z=0
        std::vector<float> field;     // per-soup-vertex payload
        soupVerts.reserve( static_cast<std::size_t>( cells ) * cells * 18 );
        field.reserve( static_cast<std::size_t>( cells ) * cells * 6 );
        auto pushV = [&]( int gx, int gy ) {
            const auto& p = gridVerts[static_cast<std::size_t>( gy ) * side + gx];
            soupVerts.insert( soupVerts.end(), { p[0], p[1], 0.0f } );
            field.push_back( fieldFn( p[0], p[1] ) );
        };
        auto vid = [&]( int x, int y ) { return y * side + x; };
        (void)vid;
        for ( int j = 0; j < cells; ++j )
            for ( int i = 0; i < cells; ++i )
            {
                pushV( i, j ); pushV( i + 1, j ); pushV( i + 1, j + 1 );
                pushV( i, j ); pushV( i + 1, j + 1 ); pushV( i, j + 1 );
            }
        const std::size_t triCount = field.size() / 3;
        std::printf( "mesh: %zu triangles\n", triCount );

        const std::size_t pointCount = 1048576;
        std::vector<RayInput> rays;
        rays.reserve( pointCount );
        for ( std::size_t i = 0; i < pointCount; ++i )
            rays.push_back( RayInput::make( rng.uniform( 0.f, 100.f ), rng.uniform( 0.f, 100.f ), 3.f, 0, 0, -1, 0.f, 100.f ) );

        auto interpAll = [&]( const std::vector<HitResult>& hits, std::vector<float>& outF, std::size_t& misses ) {
            outF.assign( hits.size(), 0.0f );
            misses = 0;
            for ( std::size_t i = 0; i < hits.size(); ++i )
            {
                if ( !hits[i].hit ) { ++misses; continue; }
                const std::size_t b = static_cast<std::size_t>( hits[i].primId ) * 3;
                const float u = hits[i].baryU, v = hits[i].baryV;
                outF[i] = ( 1.0f - u - v ) * field[b] + u * field[b + 1] + v * field[b + 2];
            }
        };

        // --- RT-Core path ---
        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        scene.buildTriangles( ctx, soupVerts.data(), soupVerts.size() / 3, nullptr, 0, true );
        RayEngine eng( ctx, pipe );
        (void)eng.executeSync( scene.handle(), std::vector<RayInput>( rays.begin(), rays.begin() + 1024 ), *(new std::vector<HitResult>) );
        std::vector<HitResult> rtHits;
        const auto rtT0 = std::chrono::steady_clock::now();
        BatchStats rtStats = eng.executeSync( scene.handle(), rays, rtHits );
        const double rtWall = wallMs( rtT0 );
        std::vector<float> rtField;
        std::size_t rtMiss = 0;
        interpAll( rtHits, rtField, rtMiss );

        // --- CUDA brute-force baseline (same geometry, all triangles per ray) ---
        chk( cudaSetDevice( 0 ), "cudaSetDevice" );
        float*           dVerts = nullptr;
        RayInput*        dRays  = nullptr;
        HitResult*       dOut   = nullptr;
        chk( cudaMalloc( &dVerts, soupVerts.size() * sizeof( float ) ), "cudaMalloc verts" );
        chk( cudaMalloc( &dRays, pointCount * sizeof( RayInput ) ), "cudaMalloc rays" );
        chk( cudaMalloc( &dOut, pointCount * sizeof( HitResult ) ), "cudaMalloc out" );
        const auto cuT0 = std::chrono::steady_clock::now();
        chk( cudaMemcpy( dVerts, soupVerts.data(), soupVerts.size() * sizeof( float ), cudaMemcpyHostToDevice ), "upload verts" );
        chk( cudaMemcpy( dRays, rays.data(), pointCount * sizeof( RayInput ), cudaMemcpyHostToDevice ), "upload rays" );
        const double cuUpload = wallMs( cuT0 );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk( cudaEventCreate( &e0 ), "cudaEventCreate" );
        chk( cudaEventCreate( &e1 ), "cudaEventCreate" );
        chk( cudaEventRecord( e0, 0 ), "record" );
        cudaRaycastLaunch( dVerts, dRays, dOut, static_cast<int>( pointCount ), static_cast<int>( triCount ), 0 );
        chk( cudaEventRecord( e1, 0 ), "record" );
        chk( cudaEventSynchronize( e1 ), "sync" );
        float cuKernelMs = 0.f;
        chk( cudaEventElapsedTime( &cuKernelMs, e0, e1 ), "elapsed" );
        const auto cdT0 = std::chrono::steady_clock::now();
        std::vector<HitResult> cuHits( pointCount );
        chk( cudaMemcpy( cuHits.data(), dOut, pointCount * sizeof( HitResult ), cudaMemcpyDeviceToHost ), "download" );
        const double cuDownload = wallMs( cdT0 );
        cudaFree( dVerts ); cudaFree( dRays ); cudaFree( dOut );
        std::vector<float> cuField;
        std::size_t cuMiss = 0;
        interpAll( cuHits, cuField, cuMiss );

        // --- CPU brute-force verification on subset ---
        std::size_t cpuChecked = 0, cpuMismatch = 0;
        {
            const std::size_t subset = 1024;
            for ( std::size_t i = 0; i < subset; ++i )
            {
                const float px = rays[i].origin[0], py = rays[i].origin[1];
                float bestF = 0.f;
                bool found = false;
                for ( std::size_t t = 0; t < triCount && !found; ++t )
                {
                    const float* v = &soupVerts[t * 9];
                    const float x0 = v[0], y0 = v[1], x1 = v[3], y1 = v[4], x2 = v[6], y2 = v[7];
                    const float den = ( y1 - y2 ) * ( x0 - x2 ) + ( x2 - x1 ) * ( y0 - y2 );
                    if ( std::fabs( den ) < 1e-12f ) continue;
                    const float a = ( ( y1 - y2 ) * ( px - x2 ) + ( x2 - x1 ) * ( py - y2 ) ) / den;
                    const float b = ( ( y2 - y0 ) * ( px - x2 ) + ( x0 - x2 ) * ( py - y2 ) ) / den;
                    const float c = 1.0f - a - b;
                    if ( a >= -1e-6f && b >= -1e-6f && c >= -1e-6f )
                    {
                        bestF = a * field[t * 3] + b * field[t * 3 + 1] + c * field[t * 3 + 2];
                        found = true;
                    }
                }
                ++cpuChecked;
                if ( !found || std::fabs( bestF - rtField[i] ) > 1e-4f )
                    ++cpuMismatch;
            }
        }

        std::size_t mism = 0;
        float maxDiff = 0.f;
        for ( std::size_t i = 0; i < pointCount; ++i )
        {
            const float d = std::fabs( rtField[i] - cuField[i] );
            if ( d > maxDiff ) maxDiff = d;
            if ( rtHits[i].hit != cuHits[i].hit || d > 1e-4f ) ++mism;
        }
        std::printf( "points=%zu tris=%zu | RT hits=%zu miss=%zu | CUDA hits=%zu miss=%zu | RT-vs-CUDA mismatches=%zu maxdiff=%.3g | CPU subset %zu mismatches=%zu\n",
                     pointCount, triCount, pointCount - rtMiss, rtMiss, pointCount - cuMiss, cuMiss, mism, maxDiff, cpuChecked, cpuMismatch );
        std::printf( "RT:   submit=%.3fms gpu=%.3fms download=%.3fms wall=%.3fms\n", rtStats.submitMs, rtStats.gpuMs, rtStats.downloadMs, rtWall );
        std::printf( "CUDA: upload=%.3fms kernel=%.3fms download=%.3fms total=%.3fms\n", cuUpload, cuKernelMs, cuDownload, cuUpload + cuKernelMs + cuDownload );

        std::ofstream csv( "results/pointloc.csv" );
        csv << "engine,points,tris,upload_or_submit_ms,gpu_ms,download_ms,total_ms,hit_frac,notes\n";
        csv << "rt_core," << pointCount << "," << triCount << "," << rtStats.submitMs << "," << rtStats.gpuMs << "," << rtStats.downloadMs << "," << rtWall << ","
            << static_cast<double>( pointCount - rtMiss ) / pointCount << ",persistent BVH; downward ray per point; field interp host-side\n";
        csv << "cuda_brute," << pointCount << "," << triCount << "," << cuUpload << "," << cuKernelMs << "," << cuDownload << "," << ( cuUpload + cuKernelMs + cuDownload ) << ","
            << static_cast<double>( pointCount - cuMiss ) / pointCount << ",Moller-Trumbore over all triangles per ray (SMs)\n";

        const bool ok = mism == 0 && cpuMismatch == 0;
        std::printf( "POINTLOC CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}