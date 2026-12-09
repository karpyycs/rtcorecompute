// chase2_demo.cpp — Round M: device-side dependent chase loop in raygen.
//
// 65536 independent chains x 100 hops over a 1M-cell ring (instanceId=next).
// Modes: RT device-chase (100 dependent traces inside one launch per ray),
// RT host-loop batched (100 launches of 65536 rays, host round-trip per hop),
// CUDA dependent-gather kernel (same chains/steps on device).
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
        const int chains = 65536, steps = 100;
        Rng rng;
        std::vector<int> perm( N );
        for ( std::size_t i = 0; i < N; ++i ) perm[i] = static_cast<int>( i );
        for ( std::size_t i = N - 1; i > 0; --i ) std::swap( perm[i], perm[rng.next() % ( i + 1 )] );
        std::vector<int> nxt( N );
        for ( std::size_t i = 0; i < N; ++i ) nxt[perm[i]] = perm[( i + 1 ) % N];
        std::vector<int> starts( chains );
        for ( int c = 0; c < chains; ++c ) starts[c] = static_cast<int>( rng.next() % N );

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
        std::vector<RayInput> rays;
        rays.reserve( chains );
        for ( int c = 0; c < chains; ++c )
            rays.push_back( RayInput::make( static_cast<float>( starts[c] ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f ) );

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        scene.buildInstancesSoup( ctx, fan, 12, specs, true );
        RayEngine eng( ctx, pipe );
        const CUstream stream = ctx.stream();
        std::printf( "scene: %zu cells; chains=%d steps=%d\n", N, chains, steps );
        std::fflush( stdout );

        eng.ensureRayCapacity( chains );
        eng.uploadRaysAsync( rays.data(), chains, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );

        auto launchParams = [&]( std::uint32_t flags, std::uint32_t reserved ) {
            LaunchParams p{};
            p.handle   = static_cast<std::uint64_t>( scene.handle() );
            p.rays     = eng.rayDevicePtr();
            p.results  = eng.resultDevicePtr();
            p.flags    = flags;
            p.reserved = reserved;
            return p;
        };

        // RT device chase
        double devMs = 0.0;
        std::vector<MinimalResult> devOut( chains );
        {
            auto p = launchParams( 1u | 1024u, static_cast<std::uint32_t>( steps ) );
            for ( int w = 0; w < 2; ++w ) pipe.launch( stream, p, chains );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, stream ), "record" );
            for ( int i = 0; i < reps; ++i ) pipe.launch( stream, p, chains );
            checkCuda( cudaEventRecord( e1, stream ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            devMs = ms / reps;
            eng.downloadMinimalSync( devOut.data(), chains );
        }
        // RT host-loop batched (100 launches)
        double hostMs = 0.0;
        std::vector<int> hostFinals = starts;
        {
            std::vector<RayInput> batchRays( chains );
            std::vector<MinimalResult> batchOut( chains );
            const auto t0 = std::chrono::steady_clock::now();
            for ( int s = 0; s < steps; ++s )
            {
                for ( int c = 0; c < chains; ++c )
                    batchRays[c] = RayInput::make( static_cast<float>( hostFinals[c] ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f );
                RayEngine::Submission sub = eng.submit( scene.handle(), batchRays.data(), chains, 1u );
                eng.wait( sub );
                eng.downloadMinimalSync( batchOut.data(), chains );
                for ( int c = 0; c < chains; ++c ) hostFinals[c] = static_cast<int>( batchOut[c].instanceId );
            }
            hostMs = wallMs( t0 );
        }
        // CUDA chase
        chk( cudaSetDevice( 0 ), "setdev" );
        int* dNext = nullptr; int* dStarts = nullptr; int* dFinals = nullptr;
        chk( cudaMalloc( &dNext, N * 4 ), "malloc" );
        chk( cudaMalloc( &dStarts, chains * 4 ), "malloc" );
        chk( cudaMalloc( &dFinals, chains * 4 ), "malloc" );
        chk( cudaMemcpy( dNext, nxt.data(), N * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dStarts, starts.data(), chains * 4, cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t ce0 = nullptr, ce1 = nullptr;
        chk( cudaEventCreate( &ce0 ), "event" );
        chk( cudaEventCreate( &ce1 ), "event" );
        chk( cudaEventRecord( ce0, 0 ), "record" );
        cudaChaseLaunch( dNext, dStarts, dFinals, chains, steps, 0 );
        chk( cudaEventRecord( ce1, 0 ), "record" );
        chk( cudaEventSynchronize( ce1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, ce0, ce1 ), "elapsed" );
        std::vector<int> cuFinals( chains );
        chk( cudaMemcpy( cuFinals.data(), dFinals, chains * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dNext ); cudaFree( dStarts ); cudaFree( dFinals );

        std::size_t devMism = 0, hostMism = 0, cuMism = 0;
        for ( int c = 0; c < chains; ++c )
        {
            if ( static_cast<int>( devOut[c].instanceId ) != expected[c] ) ++devMism;
            if ( hostFinals[c] != expected[c] ) ++hostMism;
            if ( cuFinals[c] != expected[c] ) ++cuMism;
        }
        const double totalHops = static_cast<double>( chains ) * steps;
        std::printf( "mismatches: device-chase=%zu host-loop=%zu cuda=%zu\n", devMism, hostMism, cuMism );
        std::printf( "RT device-chase: %.3f ms (%.0f ns/hop) | RT host-loop: %.2f ms (%.0f ns/hop) | CUDA: %.3f ms (%.0f ns/hop)\n",
                     devMs, devMs * 1e6 / totalHops, hostMs, hostMs * 1e6 / totalHops, cuMs, cuMs * 1e6 / totalHops );

        std::ofstream csv( "results/chase2.csv" );
        csv << "engine,chains,steps,total_ms,ns_per_hop,mismatches,notes\n";
        csv << "rt_device_chase," << chains << "," << steps << "," << devMs << "," << devMs * 1e6 / totalHops << "," << devMism << ",100 traces/ray in one launch (events)\n";
        csv << "rt_host_loop," << chains << "," << steps << "," << hostMs << "," << hostMs * 1e6 / totalHops << "," << hostMism << ",100 launches, host round-trip per hop (wall)\n";
        csv << "cuda_chase," << chains << "," << steps << "," << cuMs << "," << cuMs * 1e6 / totalHops << "," << cuMism << ",kernel events; dependent loads\n";

        const bool ok = devMism == 0 && hostMism == 0 && cuMism == 0;
        std::printf( "CHASE2 CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}