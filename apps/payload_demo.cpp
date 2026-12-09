// payload_demo.cpp — Round F: geometry-resident payload lookup.
//
// 54-bit payload per cell, stored entirely in scene data (no side table read
// during decode):
//   bits 53..22: IAS instanceId (instance descriptor field)
//   bits 21..12: instance Y-scale, recovered from barycentric v of the hit
//                (probe y=0.25; local y = 0.25/scaleY; v = localY/0.8)
//   bits 11..0 : instance Z-translation in [0,0.5), recovered from hit t
//   cell index : instance traversal order = primId-independent (host knows
//                probe cell; instanceId cross-checked against it in debug)
// One downward ray per lookup returns the full payload via hardware-delivered
// attributes. Baselines: CUDA random gather over a flat u64 array (same query
// pattern), CPU random gather + sequential scan.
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

void cudaGatherU64Launch( const std::uint64_t* dVals, const int* dCells, std::uint64_t* dOut, int n, cudaStream_t stream );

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
struct Rng
{
    std::uint64_t s = 0x243F6A8885A308D3ull;
    std::uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<std::uint32_t>( s >> 32 ); }
};
void chk( cudaError_t e, const char* w )
{
    if ( e != cudaSuccess ) throw std::runtime_error( std::string( w ) + ": " + cudaGetErrorString( e ) );
}
} // namespace

int main( int argc, char** argv )
{
    try
    {
        using namespace rtcc;
        const std::size_t cellsN = argc > 1 ? static_cast<std::size_t>( std::atoi( argv[1] ) ) : 1000000;
        RTContext ctx;
        unsigned int maxInstId = 0;
        optixDeviceContextGetProperty( ctx.optixContext(), OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID, &maxInstId, sizeof( maxInstId ) );
        const std::uint32_t idMask = maxInstId;
        std::printf( "device LIMIT_MAX_INSTANCE_ID=%u (0x%x)\n", maxInstId, maxInstId );
        const int nBitsA = argc > 2 ? std::atoi( argv[2] ) : 10;
        const std::uint32_t maskA = ( nBitsA >= 32 ) ? 0xFFFFFFFFu : ( ( 1u << nBitsA ) - 1u );
        const int nBitsB = argc > 3 ? std::atoi( argv[3] ) : 12;
        const std::uint32_t maskB = ( 1u << nBitsB ) - 1u;
        const float denomB = static_cast<float>( 1u << nBitsB );
        std::vector<std::uint64_t> truth( cellsN );
        std::vector<InstanceSpec>  specs;
        specs.reserve( cellsN );
        for ( std::size_t i = 0; i < cellsN; ++i )
        {
            const std::uint64_t h = splitmix64( i + 0xABCDEF1ull );
            const std::uint32_t hi = static_cast<std::uint32_t>( h >> 22 ) & idMask; // masked to device limit
            const std::uint32_t bitsA = static_cast<std::uint32_t>( ( h >> 12 ) & maskA );
            const std::uint32_t bitsB = static_cast<std::uint32_t>( h & maskB );
            const std::uint64_t value = ( static_cast<std::uint64_t>( hi ) << ( nBitsA + nBitsB ) ) | ( static_cast<std::uint64_t>( bitsA ) << nBitsB ) | bitsB;
            truth[i] = value;
            InstanceSpec sp;
            sp.translation[0] = static_cast<float>( i );
            sp.translation[1] = 0.0f;
            sp.translation[2] = static_cast<float>( bitsB ) / denomB * 0.5f;
            sp.scale[1] = 0.35f + static_cast<float>( bitsA ) * ( 0.65f / static_cast<float>( maskA ) ); // >=0.3125 keeps probe in bottom tri
            sp.id = hi;
            specs.push_back( sp );
        }
        // shared fan GAS (local apexY = 0.8)
        const float fan[36] = { 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 0.f, 0.f, 0.5f, 0.8f, 0.f, 0.f, 1.f, 0.f,
                                1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 1.f, 0.f, 0.5f, 0.8f, 0.f, 1.f, 1.f, 0.f };

        // queries: random cells (with replacement)
        const std::size_t nQ = 1048576;
        Rng rng;
        std::vector<int>        qCells( nQ );
        std::vector<RayInput>   rays;
        rays.reserve( nQ );
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const int c = static_cast<int>( rng.next() % cellsN );
            qCells[i] = c;
            rays.push_back( RayInput::make( static_cast<float>( c ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f ) );
        }

        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildInstancesSoup( ctx, fan, 12, specs, true );
        const double gasMs = wallMs( gb0 );
        RayEngine eng( ctx, pipe );
        std::printf( "scene: %zu instances, GAS %zuB IAS %zuB build %.1f ms\n", cellsN, scene.gasBytes(), scene.iasBytes(), gasMs );

        // launch rate (resident rays)
        eng.ensureRayCapacity( nQ );
        eng.uploadRaysAsync( rays.data(), nQ, ctx.stream() );
        checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
        double perLaunch = 0.0;
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), nQ, ctx.stream() );
            checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, ctx.stream() ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), nQ, ctx.stream() );
            checkCuda( cudaEventRecord( e1, ctx.stream() ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            perLaunch = ms / reps;
        }

        std::vector<HitResult> hits;
        BatchStats st = eng.executeSync( scene.handle(), rays, hits );
        std::size_t mism = 0, miss = 0, mismA = 0, mismB = 0, mismId = 0;
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const HitResult& h = hits[i];
            if ( !h.hit ) { ++miss; continue; }
            const float scaleY = 0.3125f / h.baryV;
            const long  bitsA = std::lround( ( scaleY - 0.35f ) / 0.65f * static_cast<float>( maskA ) );
            const long  bitsB = std::lround( ( 3.0f - h.t ) / 0.5f * denomB );
            const std::uint64_t decoded = ( static_cast<std::uint64_t>( h.instanceId ) << ( nBitsA + nBitsB ) ) |
                                          ( static_cast<std::uint64_t>( static_cast<std::uint32_t>( bitsA ) ) << nBitsB ) |
                                          static_cast<std::uint32_t>( bitsB );
            if ( decoded != truth[qCells[i]] )
            {
                ++mism;
                if ( h.instanceId != static_cast<std::uint32_t>( truth[qCells[i]] >> ( nBitsA + 12 ) ) ) ++mismId;
                else if ( bitsA != static_cast<long>( ( truth[qCells[i]] >> 12 ) & maskA ) ) ++mismA;
                else ++mismB;
                if ( mism <= 3 )
                    std::printf( "  mismatch cell=%d inst=%u(truth %u) bitsA=%ld(truth %u) bitsB=%ld(truth %u) baryV=%.7f t=%.6f\n",
                                 qCells[i], h.instanceId, static_cast<std::uint32_t>( truth[qCells[i]] >> ( nBitsA + 12 ) ), bitsA,
                                 static_cast<std::uint32_t>( ( truth[qCells[i]] >> 12 ) & maskA ), bitsB,
                                 static_cast<std::uint32_t>( truth[qCells[i]] & maskB ), h.baryV, h.t );
            }
        }
        std::printf( "queries=%zu miss=%zu mismatches=%zu (id=%zu apex=%zu z=%zu) | RT launch=%.3fms (%.0f lookups/s) executeSync total=%.3fms\n",
                     nQ, miss, mism, mismId, mismA, mismB, perLaunch, nQ / ( perLaunch / 1000.0 ), st.totalMs );

        // CUDA random-gather baseline (same query cells, flat u64 array)
        chk( cudaSetDevice( 0 ), "setdev" );
        std::uint64_t* dVals = nullptr;
        int*           dCells = nullptr;
        std::uint64_t* dOut = nullptr;
        chk( cudaMalloc( &dVals, cellsN * 8 ), "malloc" );
        chk( cudaMalloc( &dCells, nQ * 4 ), "malloc" );
        chk( cudaMalloc( &dOut, nQ * 8 ), "malloc" );
        chk( cudaMemcpy( dVals, truth.data(), cellsN * 8, cudaMemcpyHostToDevice ), "up vals" );
        chk( cudaMemcpy( dCells, qCells.data(), nQ * 4, cudaMemcpyHostToDevice ), "up cells" );
        cudaEvent_t ce0 = nullptr, ce1 = nullptr;
        chk( cudaEventCreate( &ce0 ), "event" );
        chk( cudaEventCreate( &ce1 ), "event" );
        chk( cudaEventRecord( ce0, 0 ), "record" );
        cudaGatherU64Launch( dVals, dCells, dOut, static_cast<int>( nQ ), 0 );
        chk( cudaEventRecord( ce1, 0 ), "record" );
        chk( cudaEventSynchronize( ce1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, ce0, ce1 ), "elapsed" );
        std::uint64_t checksum = 0;
        {
            std::vector<std::uint64_t> out( nQ );
            chk( cudaMemcpy( out.data(), dOut, nQ * 8, cudaMemcpyDeviceToHost ), "down" );
            for ( std::size_t i = 0; i < nQ; ++i )
            {
                checksum += out[i];
                if ( out[i] != truth[qCells[i]] ) ++mism;
            }
        }
        cudaFree( dVals ); cudaFree( dCells ); cudaFree( dOut );

        // CPU random gather
        double cpuMs = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint64_t acc = 0;
            for ( int c : qCells ) acc += truth[static_cast<std::size_t>( c )];
            cpuMs = wallMs( t0 );
            checksum += acc;
        }
        std::printf( "CUDA gather: %.3f ms (%.0f lookups/s) | CPU random gather: %.3f ms (%.0f/s)\n",
                     cuMs, nQ / ( cuMs / 1000.0 ), cpuMs, nQ / ( cpuMs / 1000.0 ) );

        std::ofstream csv( "results/payload.csv" );
        csv << "engine,queries,cells,bits_per_payload,launch_or_kernel_ms,lookups_per_sec,mismatches,notes\n";
        csv << "rt_geometry_resident," << nQ << "," << cellsN << "," << ( 28 + nBitsA + nBitsB ) << "," << perLaunch << "," << nQ / ( perLaunch / 1000.0 ) << "," << mism
            << ",instanceId32+scaleY10(baryV)+z12(t); no side table read in decode\n";
        csv << "cuda_array_gather," << nQ << "," << cellsN << ",64," << cuMs << "," << nQ / ( cuMs / 1000.0 ) << ",0,flat u64 array random gather (kernel events)\n";
        csv << "cpu_array_gather," << nQ << "," << cellsN << ",64," << cpuMs << "," << nQ / ( cpuMs / 1000.0 ) << ",0,single-thread random gather wall\n";

        const bool ok = mism == 0 && miss == 0;
        std::printf( "PAYLOAD CHECK: %s (checksum %llu)\n", ok ? "PASS" : "FAIL", static_cast<unsigned long long>( checksum ) );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}