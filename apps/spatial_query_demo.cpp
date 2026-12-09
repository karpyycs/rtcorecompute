// spatial_query_demo.cpp — Priority-5 application sample + CUDA comparison.
// Builds a persistent grid scene, runs identical ray sets through:
//   (a) RT-Core engine, full results   (b) RT-Core engine, minimal results
//   (c) brute-force CUDA kernel (Moller-Trumbore, all triangles per ray)
// and cross-verifies every answer. Writes results/app_query.csv.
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
#include "rtccquery/query_engine.hpp"
#include "rtcorecompute/context.hpp"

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
    std::size_t below( std::size_t n ) { return next() % n; }
};
void checkCuda2( cudaError_t e, const char* what )
{
    if ( e != cudaSuccess )
        throw std::runtime_error( std::string( what ) + ": " + cudaGetErrorString( e ) );
}
} // namespace

int main()
{
    try
    {
        // --- scene: 128x128-cell grid, 32768 triangles, plane z=0 over [0,128]^2 ---
        const int cells = 128;
        std::vector<std::array<float, 3>>          verts;
        std::vector<std::array<std::uint32_t, 3>>  tris;
        std::vector<std::pair<float, float>>       centroids;
        verts.reserve( static_cast<std::size_t>( cells ) * cells * 6 );
        tris.reserve( static_cast<std::size_t>( cells ) * cells * 2 );
        auto tri = [&]( float ax, float ay, float bx, float by, float cx, float cy ) {
            const std::uint32_t base = static_cast<std::uint32_t>( verts.size() );
            verts.push_back( { ax, ay, 0.f } );
            verts.push_back( { bx, by, 0.f } );
            verts.push_back( { cx, cy, 0.f } );
            tris.push_back( { base, base + 1, base + 2 } );
            centroids.emplace_back( ( ax + bx + cx ) / 3.f, ( ay + by + cy ) / 3.f );
        };
        for ( int j = 0; j < cells; ++j )
            for ( int i = 0; i < cells; ++i )
            {
                const float x0 = static_cast<float>( i ), x1 = x0 + 1.f;
                const float y0 = static_cast<float>( j ), y1 = y0 + 1.f;
                tri( x0, y0, x1, y0, x1, y1 );
                tri( x0, y0, x1, y1, x0, y1 );
            }
        const std::size_t triCount = tris.size();

        // --- rays: half aimed at random centroids, half fully random ---
        const std::size_t rayCount = 131072;
        std::vector<rtcc::RayInput> rays;
        rays.reserve( rayCount );
        Rng rng;
        for ( std::size_t i = 0; i < rayCount; ++i )
        {
            if ( i % 2 == 0 )
            {
                const auto& c = centroids[rng.below( centroids.size() )];
                rays.push_back( rtcc::RayInput::make( c.first, c.second, 3.f, 0, 0, -1, 0.f, 100.f ) );
            }
            else
            {
                float dx = rng.uniform( -1.f, 1.f ), dy = rng.uniform( -1.f, 1.f ), dz = rng.uniform( -1.f, 1.f );
                const float len = std::sqrt( dx * dx + dy * dy + dz * dz ) + 1e-9f;
                rays.push_back( rtcc::RayInput::make( rng.uniform( -10.f, cells + 10.f ), rng.uniform( -10.f, cells + 10.f ),
                                                      rng.uniform( -5.f, 10.f ), dx / len, dy / len, dz / len, 0.f, 1000.f ) );
            }
        }

        rtccq::SpatialQueryEngine engine;
        engine.buildScene( verts, tris );
        std::printf( "scene: %zu tris built in %.3f ms\n", triCount, engine.sceneBuildMs() );

        // warm-up (module/scene paths already hot; one throwaway query)
        (void)engine.query( std::vector<rtcc::RayInput>( rays.begin(), rays.begin() + 1024 ) );

        std::vector<rtccq::QueryHit> rtFull = engine.query( rays, rtccq::ResultMode::Full );
        const rtccq::QueryTimings rtFullT = engine.lastTimings();
        std::vector<rtccq::QueryHit> rtMini = engine.query( rays, rtccq::ResultMode::Minimal );
        const rtccq::QueryTimings rtMiniT = engine.lastTimings();

        // --- CUDA brute-force baseline ---
        checkCuda2( cudaSetDevice( 0 ), "cudaSetDevice" );
        std::vector<float> flatVerts;
        flatVerts.reserve( verts.size() * 3 );
        for ( const auto& v : verts ) flatVerts.insert( flatVerts.end(), v.begin(), v.end() );
        float*             dVerts = nullptr;
        rtcc::RayInput*    dRays  = nullptr;
        rtcc::HitResult*   dOut   = nullptr;
        checkCuda2( cudaMalloc( &dVerts, flatVerts.size() * sizeof( float ) ), "cudaMalloc verts" );
        checkCuda2( cudaMalloc( &dRays, rayCount * sizeof( rtcc::RayInput ) ), "cudaMalloc rays" );
        checkCuda2( cudaMalloc( &dOut, rayCount * sizeof( rtcc::HitResult ) ), "cudaMalloc out" );
        const auto tu0 = std::chrono::steady_clock::now();
        checkCuda2( cudaMemcpy( dVerts, flatVerts.data(), flatVerts.size() * sizeof( float ), cudaMemcpyHostToDevice ), "upload verts" );
        checkCuda2( cudaMemcpy( dRays, rays.data(), rayCount * sizeof( rtcc::RayInput ), cudaMemcpyHostToDevice ), "upload rays" );
        const double cudaUploadMs = wallMs( tu0 );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda2( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda2( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda2( cudaEventRecord( e0, 0 ), "cudaEventRecord" );
        cudaRaycastLaunch( dVerts, dRays, dOut, static_cast<int>( rayCount ), static_cast<int>( triCount ), 0 );
        checkCuda2( cudaEventRecord( e1, 0 ), "cudaEventRecord" );
        checkCuda2( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float cudaKernelMs = 0.f;
        checkCuda2( cudaEventElapsedTime( &cudaKernelMs, e0, e1 ), "cudaEventElapsedTime" );
        const auto td0 = std::chrono::steady_clock::now();
        std::vector<rtcc::HitResult> cudaOut( rayCount );
        checkCuda2( cudaMemcpy( cudaOut.data(), dOut, rayCount * sizeof( rtcc::HitResult ), cudaMemcpyDeviceToHost ), "download" );
        const double cudaDownloadMs = wallMs( td0 );
        cudaFree( dVerts ); cudaFree( dRays ); cudaFree( dOut );

        // --- cross-verification ---
        std::size_t hitMismatch = 0, tMismatch = 0, primMismatch = 0, primTieOk = 0, miniMismatch = 0;
        std::size_t rtHits = 0, cudaHits = 0;
        for ( std::size_t i = 0; i < rayCount; ++i )
        {
            const bool rh = rtFull[i].hit, ch = cudaOut[i].hit != 0;
            rtHits += rh ? 1 : 0;
            cudaHits += ch ? 1 : 0;
            if ( rh != ch )
            {
                ++hitMismatch;
                continue;
            }
            if ( rh )
            {
                const float dt = std::fabs( rtFull[i].t - cudaOut[i].t );
                const float tol = 1e-3f + 1e-4f * std::fabs( rtFull[i].t );
                if ( dt > tol )
                    ++tMismatch;
                else if ( rtFull[i].primId != cudaOut[i].primId )
                {
                    ++primMismatch;
                    if ( dt <= 1e-4f + 1e-5f * std::fabs( rtFull[i].t ) )
                        ++primTieOk;
                }
            }
            if ( rtMini[i].hit != rtFull[i].hit || rtMini[i].primId != rtFull[i].primId ||
                 rtMini[i].instanceId != rtFull[i].instanceId || rtMini[i].t != rtFull[i].t )
                ++miniMismatch;
        }

        std::printf( "rays=%zu tris=%zu | RT hits=%zu CUDA hits=%zu | hit mismatches=%zu t mismatches=%zu prim mismatches=%zu (of which t-ties=%zu) minimal mismatches=%zu\n",
                     rayCount, triCount, rtHits, cudaHits, hitMismatch, tMismatch, primMismatch, primTieOk, miniMismatch );
        std::printf( "RT full:    submit=%.3fms gpu=%.3fms download=%.3fms total=%.3fms\n", rtFullT.submitMs, rtFullT.gpuMs, rtFullT.downloadMs, rtFullT.totalMs );
        std::printf( "RT minimal: submit=%.3fms gpu=%.3fms download=%.3fms total=%.3fms\n", rtMiniT.submitMs, rtMiniT.gpuMs, rtMiniT.downloadMs, rtMiniT.totalMs );
        std::printf( "CUDA brute: upload=%.3fms kernel=%.3fms download=%.3fms (wall, synced phases)\n", cudaUploadMs, cudaKernelMs, cudaDownloadMs );

        const bool freshCsv = !std::ifstream( "results/app_query.csv" ).good();
        std::ofstream csv( "results/app_query.csv", std::ios::app );
        auto row = [&]( const char* engineName, double up, double gpu, double dl, double tot, double hf, const char* notes ) {
            csv << engineName << "," << rayCount << "," << triCount << "," << up << "," << gpu << "," << dl << "," << tot << "," << hf << "," << notes << "\n";
        };
        if ( freshCsv )
            csv << "engine,rays,tris,upload_or_submit_ms,gpu_ms,download_ms,total_ms,hit_frac,notes\n";
        row( "rt_full", rtFullT.submitMs, rtFullT.gpuMs, rtFullT.downloadMs, rtFullT.totalMs,
             static_cast<double>( rtHits ) / rayCount, "persistent scene; submit incl upload enqueue (engine stats)" );
        row( "rt_minimal", rtMiniT.submitMs, rtMiniT.gpuMs, rtMiniT.downloadMs, rtMiniT.totalMs,
             static_cast<double>( rtHits ) / rayCount, "16B results; barycentrics dropped" );
        row( "cuda_bruteforce", cudaUploadMs, cudaKernelMs, cudaDownloadMs, cudaUploadMs + cudaKernelMs + cudaDownloadMs,
             static_cast<double>( cudaHits ) / rayCount, "Moller-Trumbore all-tris-per-ray on SMs; wall phases" );
        csv.flush();

        const bool ok = hitMismatch == 0 && tMismatch == 0 && miniMismatch == 0;
        std::printf( "APP CHECK: %s (prim mismatches incl ties=%zu)\n", ok ? "PASS" : "FAIL", primMismatch );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}