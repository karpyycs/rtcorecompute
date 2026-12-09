// encoding_demo.cpp — stored-geometry encoding (Round E) + precision scaling (Round H).
//
// Payload per cell stored purely in vertex positions:
//  - bitsA (axis=0, "y"): apex-Y of the 4-tri fan in [0.3,1.0], recovered via
//    barycentric v at probe (x+0.5, 0.25): apexY = 0.25/v
//  - bitsA (axis=1, "x"): apex-X of a 2-tri quad in [0,1], recovered via
//    barycentric u at same probe: apex = 2 - 4u (float32 world-x quantization
//    limits this channel at large cell indices - measured in Round H)
//  - bitsB: cell z-height in [0,0.5), recovered from hit t (probe origin z=3)
// Usage: encoding_demo [cells] [bitsA] [bitsB] [axis 0=y|1=x]
#define _CRT_SECURE_NO_WARNINGS 1
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

int main( int argc, char** argv )
{
    try
    {
        using namespace rtcc;
        const std::size_t cells = argc > 1 ? static_cast<std::size_t>( std::atoi( argv[1] ) ) : 1000000;
        const int nBitsA = argc > 2 ? std::atoi( argv[2] ) : 10;
        const int nBitsB = argc > 3 ? std::atoi( argv[3] ) : 12;
        const int axis = argc > 4 ? std::atoi( argv[4] ) : 0;
        const std::uint32_t maskA = ( 1u << nBitsA ) - 1u;
        const std::uint32_t maskB = ( 1u << nBitsB ) - 1u;
        const float maxA = static_cast<float>( maskA );
        const float denomB = static_cast<float>( 1u << nBitsB );

        std::vector<std::uint32_t> truth( cells );
        std::vector<float> soup;
        soup.reserve( cells * ( axis ? 18 : 36 ) );
        for ( std::size_t i = 0; i < cells; ++i )
        {
            const std::uint64_t h = splitmix64( i + 0x1234567ull );
            const std::uint32_t valA = static_cast<std::uint32_t>( h & maskA );
            const std::uint32_t valB = static_cast<std::uint32_t>( ( h >> 32 ) & maskB );
            truth[i] = ( valA << nBitsB ) | valB;
            const float z = static_cast<float>( valB ) / denomB * 0.5f;
            const float x0 = static_cast<float>( i ), x1 = x0 + 1.0f;
            if ( axis == 1 )
            {
                const float apex = static_cast<float>( valA ) / maxA;
                soup.insert( soup.end(), { x0, 0.f, z, x1, 0.f, z, x0 + apex, 1.f, z } );
                soup.insert( soup.end(), { x0, 0.f, z, x0 + apex, 1.f, z, x1, 1.f, z } );
            }
            else
            {
                const float apexY = 0.3f + static_cast<float>( valA ) * ( 0.7f / maxA );
                const float xm = x0 + 0.5f;
                soup.insert( soup.end(), { x0, 0.f, z, x1, 0.f, z, xm, apexY, z } );
                soup.insert( soup.end(), { x0, 0.f, z, xm, apexY, z, x0, 1.f, z } );
                soup.insert( soup.end(), { x1, 0.f, z, x1, 1.f, z, xm, apexY, z } );
                soup.insert( soup.end(), { x0, 1.f, z, xm, apexY, z, x1, 1.f, z } );
            }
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
        eng.ensureRayCapacity( cells );
        eng.uploadRaysAsync( rays.data(), cells, ctx.stream() );
        checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
        double perLaunch = 0.0;
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), static_cast<unsigned int>( cells ), ctx.stream() );
            checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, ctx.stream() ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), static_cast<unsigned int>( cells ), ctx.stream() );
            checkCuda( cudaEventRecord( e1, ctx.stream() ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            perLaunch = ms / reps;
        }
        std::vector<HitResult> hits;
        eng.executeSync( scene.handle(), rays, hits );

        std::size_t mism = 0, miss = 0, mismA = 0, mismB = 0, mismCell = 0;
        float maxApexErr = 0.f;
        for ( std::size_t i = 0; i < cells; ++i )
        {
            const HitResult& h = hits[i];
            if ( !h.hit ) { ++miss; continue; }
            const std::size_t cell = axis ? h.primId / 2 : h.primId / 4;
            float apexDecoded;
            long bitsA;
            if ( axis == 1 )
            {
                apexDecoded = 2.0f - 4.0f * h.baryU;
                bitsA = std::lround( apexDecoded * maxA );
            }
            else
            {
                apexDecoded = 0.25f / h.baryV;
                bitsA = std::lround( ( apexDecoded - 0.3f ) / 0.7f * maxA );
            }
            const long bitsB = std::lround( ( 3.0f - h.t ) / 0.5f * denomB );
            const std::uint32_t decoded =
                ( static_cast<std::uint32_t>( bitsA ) << nBitsB ) | static_cast<std::uint32_t>( bitsB );
            const float apexTruth = axis == 1 ? static_cast<float>( truth[i] >> nBitsB ) / maxA
                                              : 0.3f + static_cast<float>( truth[i] >> nBitsB ) * ( 0.7f / maxA );
            const float apexErr = std::fabs( apexDecoded - apexTruth );
            if ( apexErr > maxApexErr ) maxApexErr = apexErr;
            if ( cell != i ) ++mismCell;
            else if ( bitsA != static_cast<long>( truth[i] >> nBitsB ) ) ++mismA;
            else if ( bitsB != static_cast<long>( truth[i] & maskB ) ) ++mismB;
            if ( cell != i || decoded != truth[i] ) ++mism;
        }
        std::printf( "cells=%zu bitsA=%d bitsB=%d axis=%d miss=%zu mismatches=%zu (cell=%zu A=%zu B=%zu) maxApexErr=%.3g GAS=%.1fms launch=%.3fms (%.0f probes/s)\n",
                     cells, nBitsA, nBitsB, axis, miss, mism, mismCell, mismA, mismB, maxApexErr, gasMs, perLaunch,
                     cells / ( perLaunch / 1000.0 ) );
        fflush( stdout );
        std::ofstream csv( "results/encoding.csv", std::ios::app );
        csv << "rt_stored_geometry," << cells << "," << ( nBitsA + nBitsB ) << "," << perLaunch << "," << cells / ( perLaunch / 1000.0 ) << "," << mism
            << ",axis=" << axis << " bitsA=" << nBitsA << " bitsB=" << nBitsB << " mismA=" << mismA << " mismB=" << mismB << "\n";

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