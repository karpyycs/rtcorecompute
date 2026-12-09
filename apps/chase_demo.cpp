// chase_demo.cpp — Round K: dependent pointer chasing through RT lookups.
//
// A 1M-cell ring (random permutation) is stored as geometry: cell i is an
// instanced fan whose instanceId (28-bit field) holds the NEXT cell index.
// Each chase step depends on the previous hit, so steps cannot be batched
// within a chain. Measured: RT sequential (1 ray/step), RT batched across
// 20 independent chains (20 rays/launch), CUDA dependent-gather kernel
// (device-resident chain, latency-bound loads), CPU dependent gather.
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

void cudaChaseLaunch( const int* dNext, const int* dStarts, int* dFinals, int nChains, int steps, cudaStream_t stream );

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
};
void chk( cudaError_t e, const char* w )
{
    if ( e != cudaSuccess ) throw std::runtime_error( std::string( w ) + ": " + cudaGetErrorString( e ) );
}
} // namespace

int main()
{
    try
    {
        using namespace rtcc;
        const std::size_t N = 1000000;
        const int chains = 20, steps = 2000;

        std::vector<int> perm( N );
        for ( std::size_t i = 0; i < N; ++i ) perm[i] = static_cast<int>( i );
        Rng rng;
        for ( std::size_t i = N - 1; i > 0; --i )
        {
            const std::size_t j = rng.next() % ( i + 1 );
            std::swap( perm[i], perm[j] );
        }
        std::vector<int> nxt( N );
        for ( std::size_t i = 0; i < N; ++i ) nxt[perm[i]] = perm[( i + 1 ) % N];
        std::vector<int> starts( chains );
        for ( int c = 0; c < chains; ++c ) starts[c] = perm[( c * 9973 ) % N];

        std::vector<int> expected( chains );
        for ( int c = 0; c < chains; ++c )
        {
            int cur = starts[c];
            for ( int s = 0; s < steps; ++s ) cur = nxt[cur];
            expected[c] = cur;
        }

        const float fan[36] = { 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 0.f, 0.f, 0.5f, 0.8f, 0.f, 0.f, 1.f, 0.f,
                                1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 1.f, 0.f, 0.5f, 0.8f, 0.f, 1.f, 1.f, 0.f };
        std::vector<InstanceSpec> specs;
        specs.reserve( N );
        for ( std::size_t i = 0; i < N; ++i )
        {
            InstanceSpec sp;
            sp.translation[0] = static_cast<float>( i );
            sp.id = static_cast<std::uint32_t>( nxt[i] );
            specs.push_back( sp );
        }

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        scene.buildInstancesSoup( ctx, fan, 12, specs, true );
        RayEngine eng( ctx, pipe );
        std::printf( "scene: %zu instanced cells (ring chase, %d chains x %d steps)\n", N, chains, steps );
        std::fflush( stdout );

        auto probeRay = []( int cell ) {
            return RayInput::make( static_cast<float>( cell ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f );
        };

        std::vector<int> rtFinals( chains, -1 );
        double rtSeqMs = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            HitResult one{};
            for ( int c = 0; c < chains; ++c )
            {
                int cur = starts[c];
                for ( int s = 0; s < steps; ++s )
                {
                    RayInput r = probeRay( cur );
                    RayEngine::Submission sub = eng.submit( scene.handle(), &r, 1 );
                    eng.retrieve( sub, &one );
                    cur = static_cast<int>( one.instanceId );
                }
                rtFinals[c] = cur;
            }
            rtSeqMs = wallMs( t0 );
        }
        std::vector<int> rtBatchFinals( chains, -1 );
        double rtBatchMs = 0.0;
        {
            std::vector<int>       cur = starts;
            std::vector<RayInput>  batchRays( chains );
            std::vector<HitResult> batchOut( chains );
            const auto t0 = std::chrono::steady_clock::now();
            for ( int s = 0; s < steps; ++s )
            {
                for ( int c = 0; c < chains; ++c ) batchRays[c] = probeRay( cur[c] );
                RayEngine::Submission sub = eng.submit( scene.handle(), batchRays.data(), chains );
                eng.retrieve( sub, batchOut.data() );
                for ( int c = 0; c < chains; ++c ) cur[c] = static_cast<int>( batchOut[c].instanceId );
            }
            rtBatchMs = wallMs( t0 );
            rtBatchFinals = cur;
        }
        double cpuMs = 0.0;
        std::vector<int> cpuFinals( chains, -1 );
        {
            const auto t0 = std::chrono::steady_clock::now();
            for ( int c = 0; c < chains; ++c )
            {
                int cur = starts[c];
                for ( int s = 0; s < steps; ++s ) cur = nxt[cur];
                cpuFinals[c] = cur;
            }
            cpuMs = wallMs( t0 );
        }
        chk( cudaSetDevice( 0 ), "setdev" );
        int* dNext = nullptr; int* dStarts = nullptr; int* dFinals = nullptr;
        chk( cudaMalloc( &dNext, N * 4 ), "malloc" );
        chk( cudaMalloc( &dStarts, chains * 4 ), "malloc" );
        chk( cudaMalloc( &dFinals, chains * 4 ), "malloc" );
        chk( cudaMemcpy( dNext, nxt.data(), N * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dStarts, starts.data(), chains * 4, cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk( cudaEventCreate( &e0 ), "event" );
        chk( cudaEventCreate( &e1 ), "event" );
        chk( cudaEventRecord( e0, 0 ), "record" );
        cudaChaseLaunch( dNext, dStarts, dFinals, chains, steps, 0 );
        chk( cudaEventRecord( e1, 0 ), "record" );
        chk( cudaEventSynchronize( e1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, e0, e1 ), "elapsed" );
        std::vector<int> cuFinals( chains );
        chk( cudaMemcpy( cuFinals.data(), dFinals, chains * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dNext ); cudaFree( dStarts ); cudaFree( dFinals );

        auto countMatch = [&]( const std::vector<int>& f ) {
            std::size_t m = 0;
            for ( int c = 0; c < chains; ++c ) m += f[c] == expected[c] ? 0 : 1;
            return m;
        };
        const std::size_t totalSteps = static_cast<std::size_t>( chains ) * steps;
        std::printf( "total steps=%zu | finals match: RTseq=%d/20 RTbatch=%d/20 CUDA=%d/20 CPU=%d/20\n",
                     totalSteps, chains - static_cast<int>( countMatch( rtFinals ) ), chains - static_cast<int>( countMatch( rtBatchFinals ) ),
                     chains - static_cast<int>( countMatch( cuFinals ) ), chains - static_cast<int>( countMatch( cpuFinals ) ) );
        std::printf( "RT seq: %.2f ms (%.0f ns/step) | RT batch20: %.2f ms (%.0f ns/step) | CUDA: %.3f ms (%.0f ns/step) | CPU: %.2f ms (%.0f ns/step)\n",
                     rtSeqMs, rtSeqMs * 1e6 / totalSteps, rtBatchMs, rtBatchMs * 1e6 / totalSteps, cuMs, cuMs * 1e6 / totalSteps, cpuMs,
                     cpuMs * 1e6 / totalSteps );

        std::ofstream csv( "results/chase.csv" );
        csv << "engine,chains,steps_per_chain,total_ms,ns_per_step,final_mismatches,notes\n";
        csv << "rt_sequential," << chains << "," << steps << "," << rtSeqMs << "," << rtSeqMs * 1e6 / totalSteps << "," << countMatch( rtFinals ) << ",1 ray/step submit+sync+retrieve\n";
        csv << "rt_batched20," << chains << "," << steps << "," << rtBatchMs << "," << rtBatchMs * 1e6 / totalSteps << "," << countMatch( rtBatchFinals ) << ",20 rays/launch across chains\n";
        csv << "cuda_dependent_gather," << chains << "," << steps << "," << cuMs << "," << cuMs * 1e6 / totalSteps << "," << countMatch( cuFinals ) << ",kernel events; dependent loads on device\n";
        csv << "cpu_dependent_gather," << chains << "," << steps << "," << cpuMs << "," << cpuMs * 1e6 / totalSteps << "," << countMatch( cpuFinals ) << ",host array chase wall\n";

        const bool ok = countMatch( rtFinals ) == 0 && countMatch( rtBatchFinals ) == 0 && countMatch( cuFinals ) == 0;
        std::printf( "CHASE CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}