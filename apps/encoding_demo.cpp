// encoding_demo.cpp — Round E: multi-bit values stored IN GEOMETRY, recovered
// through hardware intersection attributes.
//
// Per cell i (unit quad at x in [i,i+1], y in [0,1]):
//  - stored bits A (10 bits): y-position of the cell's apex vertex (in
//    [0.3,1.0]). Probe ray at (i+0.5, 0.25) hits the lower triangle;
//    barycentric v = 0.25/apexY, so apexY = 0.25/v from hardware attributes.
//    (An earlier x-position encoding failed at x>=16384: float32 world-space
//    quantization destroys apex recovery; y-coordinates stay small/exact.)
//  - stored bits B (12 bits): quad z-height = B/4096 * 0.5. Probe origin z=3,
//    so t = 3 - z and B recovered from the hardware intersection distance.
//  - cell index: primId / 2.
// Nothing is read from a side table during decode: the 22-bit payload exists
// only as vertex positions in the BVH. Ground truth kept host-side solely for
// verification. Baselines: direct array read (the table this geometry encodes)
// for rate reference.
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

namespace
{
double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}
std::uint64_t splitmix64( std::uint64_t x )
{
    x += 0x9E3779B97F4A7C15ull;
    x = ( x ^ ( x >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
    x = ( x ^ ( x >> 27 ) ) * 0x94D049BB133111EBull;
    return x ^ ( x >> 31 );
}
} // namespace

int main()
{
    try
    {
        using namespace rtcc;
        const std::size_t cells = 1000000;
        std::vector<std::uint32_t> truth( cells );
        std::vector<float> soup;
        soup.reserve( cells * 36 );
        for ( std::size_t i = 0; i < cells; ++i )
        {
            const std::uint64_t h = splitmix64( i + 0x1234567ull );
            const std::uint32_t bitsA = static_cast<std::uint32_t>( h & 0x3FFu );          // 10 bits
            const std::uint32_t bitsB = static_cast<std::uint32_t>( ( h >> 16 ) & 0xFFFu ); // 12 bits
            truth[i] = ( bitsA << 12 ) | bitsB;
            const float apexY = 0.3f + static_cast<float>( bitsA ) * ( 0.7f / 1023.0f );
            const float z = static_cast<float>( bitsB ) / 4096.0f * 0.5f;
            const float x0 = static_cast<float>( i ), x1 = x0 + 1.0f, xm = x0 + 0.5f;
            // 4 tris fanning from apex (xm,apexY): bottom, left, right, top
            soup.insert( soup.end(), { x0, 0.f, z, x1, 0.f, z, xm, apexY, z } );
            soup.insert( soup.end(), { x0, 0.f, z, xm, apexY, z, x0, 1.f, z } );
            soup.insert( soup.end(), { x1, 0.f, z, x1, 1.f, z, xm, apexY, z } );
            soup.insert( soup.end(), { x0, 1.f, z, xm, apexY, z, x1, 1.f, z } );
        }
        std::vector<RayInput> rays;
        rays.reserve( cells );
        for ( std::size_t i = 0; i < cells; ++i )
            rays.push_back( RayInput::make( static_cast<float>( i ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f ) );

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
        const double gasMs = wallMs( gb0 );
        RayEngine eng( ctx, pipe );
        std::printf( "geometry: %zu cells, %zu tris, GAS %zuB build %.1f ms\n", cells, soup.size() / 9, scene.gasBytes(), gasMs );

        // launch-rate measurement (resident rays)
        eng.ensureRayCapacity( cells );
        eng.uploadRaysAsync( rays.data(), cells, ctx.stream() );
        checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
        double perLaunch = 0.0;
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), cells, ctx.stream() );
            checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, ctx.stream() ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), cells, ctx.stream() );
            checkCuda( cudaEventRecord( e1, ctx.stream() ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            perLaunch = ms / reps;
        }

        std::vector<HitResult> hits;
        BatchStats st = eng.executeSync( scene.handle(), rays, hits );
        std::size_t mism = 0, miss = 0;
        float maxApexErr = 0.f;
        for ( std::size_t i = 0; i < cells; ++i )
        {
            const HitResult& h = hits[i];
            if ( !h.hit ) { ++miss; continue; }
            const std::size_t cell = h.primId / 4;
            const float apexY = 0.25f / h.baryV;
            const long bitsA = std::lround( ( apexY - 0.3f ) / 0.7f * 1023.0f );
            const long bitsB = std::lround( ( 3.0f - h.t ) / 0.5f * 4096.0f );
            const std::uint32_t decoded =
                ( static_cast<std::uint32_t>( bitsA ) << 12 ) | static_cast<std::uint32_t>( bitsB );
            const float apexErr = std::fabs( apexY - ( 0.3f + static_cast<float>( truth[i] >> 12 ) * ( 0.7f / 1023.0f ) ) );
            if ( apexErr > maxApexErr ) maxApexErr = apexErr;
            if ( cell != i || decoded != truth[i] )
            {
                ++mism;
                if ( mism <= 5 )
                    std::printf( "  mismatch cell=%zu prim=%u apex=%.6f bitsA=%ld(truth %u) bitsB=%ld(truth %u) t=%.6f baryU=%.6f baryV=%.6f\n",
                                 i, h.primId, apexY, bitsA, truth[i] >> 12, bitsB, truth[i] & 0xFFFu, h.t, h.baryU, h.baryV );
            }
        }
        std::printf( "cells=%zu miss=%zu mismatches=%zu maxApexErr=%.3g | launch=%.3fms (%.0f probes/s) executeSync total=%.3fms\n",
                     cells, miss, mism, maxApexErr, perLaunch, cells / ( perLaunch / 1000.0 ), st.totalMs );

        // table-read reference rate: sequential scan of the 22-bit values array
        double tableMs = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint64_t acc = 0;
            for ( int r = 0; r < 5; ++r )
                for ( std::uint32_t v : truth ) acc += v;
            tableMs = wallMs( t0 ) / 5;
            std::printf( "array-read reference: %.3f ms per 1M values (checksum %llu)\n", tableMs,
                         static_cast<unsigned long long>( acc ) );
        }

        std::ofstream csv( "results/encoding.csv" );
        csv << "engine,cells,bits_per_cell,launch_ms_per_1m_probes,probes_per_sec,mismatches,notes\n";
        csv << "rt_stored_geometry," << cells << ",22," << perLaunch << "," << cells / ( perLaunch / 1000.0 ) << "," << mism
            << ",10 bits in apex x (baryU) + 12 bits in z (t); primId=cell\n";
        csv << "cpu_array_read," << cells << ",22," << tableMs << "," << cells / ( tableMs / 1000.0 ) << ",0,sequential scan reference\n";

        const bool ok = mism == 0 && miss == 0;
        std::printf( "ENCODING CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}