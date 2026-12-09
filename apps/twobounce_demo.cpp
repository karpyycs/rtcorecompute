// twobounce_demo.cpp — Round L: two dependent RT traces in ONE launch.
//
// Scene: payload fan instances, instanceId = next-cell pointer (ring).
// Raygen (flag kFlagTwoBounce): trace probe cell -> instanceId1, then trace
// probe at cell instanceId1 -> instanceId2, all inside one optixLaunch.
// Compare: two sequential launches with host round-trip between hops, and a
// CUDA kernel doing two dependent gathers. Correctness: (id1,id2) vs host ring.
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

void cudaTwoHopLaunch( const int* dNext, const int* dStarts, int* dA, int* dB, int n, cudaStream_t stream );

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
        const std::size_t nQ = 1048576;
        Rng rng;
        std::vector<int> perm( N );
        for ( std::size_t i = 0; i < N; ++i ) perm[i] = static_cast<int>( i );
        for ( std::size_t i = N - 1; i > 0; --i ) std::swap( perm[i], perm[rng.next() % ( i + 1 )] );
        std::vector<int> nxt( N );
        for ( std::size_t i = 0; i < N; ++i ) nxt[perm[i]] = perm[( i + 1 ) % N];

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
        std::vector<int> starts( nQ );
        std::vector<RayInput> rays;
        rays.reserve( nQ );
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const int c = static_cast<int>( rng.next() % N );
            starts[i] = c;
            rays.push_back( RayInput::make( static_cast<float>( c ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f ) );
        }

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        scene.buildInstancesSoup( ctx, fan, 12, specs, true );
        RayEngine eng( ctx, pipe );
        const CUstream stream = ctx.stream();
        std::printf( "scene: %zu instanced cells (ring)\n", N );
        std::fflush( stdout );

        eng.ensureRayCapacity( nQ );
        eng.uploadRaysAsync( rays.data(), nQ, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );

        // (a) two-bounce single launch, minimal results (prim=id2, inst=id1)
        double tbPerLaunch = 0.0;
        std::vector<MinimalResult> tbOut( nQ );
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, stream ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u );
            checkCuda( cudaEventRecord( e1, stream ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            tbPerLaunch = ms / reps;
            eng.downloadMinimalSync( tbOut.data(), nQ );
        }
        // SER variant: reorder between hops (flags minimal|twobounce|reorderPost)
        double serPerLaunch = 0.0;
        std::vector<MinimalResult> serOut( nQ );
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u | 128u );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, stream ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u | 128u );
            checkCuda( cudaEventRecord( e1, stream ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            serPerLaunch = ms / reps;
            eng.downloadMinimalSync( serOut.data(), nQ );
        }
        std::size_t serMism = 0;
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const int id1 = nxt[starts[i]];
            const int id2 = nxt[id1];
            if ( !serOut[i].hit || static_cast<int>( serOut[i].instanceId ) != id1 || static_cast<int>( serOut[i].primId ) != id2 )
                ++serMism;
        }
        std::printf( "SER twobounce: %.3fms (%.0f q/s) mismatches=%zu\n", serPerLaunch, nQ / ( serPerLaunch / 1000.0 ), serMism );
        std::fflush( stdout );

        // SER-pre variant: hint reorder before first trace (flags minimal|twobounce|reorderPre)
        double serPrePerLaunch = 0.0;
        std::vector<MinimalResult> serPreOut( nQ );
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u | 64u );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 5;
            checkCuda( cudaEventRecord( e0, stream ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), nQ, stream, 1u | 512u | 64u );
            checkCuda( cudaEventRecord( e1, stream ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            serPrePerLaunch = ms / reps;
            eng.downloadMinimalSync( serPreOut.data(), nQ );
        }
        std::size_t serPreMism = 0;
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const int id1 = nxt[starts[i]];
            const int id2 = nxt[id1];
            if ( !serPreOut[i].hit || static_cast<int>( serPreOut[i].instanceId ) != id1 || static_cast<int>( serPreOut[i].primId ) != id2 )
                ++serPreMism;
        }
        std::printf( "SER-pre twobounce: %.3fms (%.0f q/s) mismatches=%zu\n", serPrePerLaunch, nQ / ( serPrePerLaunch / 1000.0 ), serPreMism );
        std::fflush( stdout );

        std::size_t tbMism = 0;
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            const int id1 = nxt[starts[i]];
            const int id2 = nxt[id1];
            if ( !tbOut[i].hit || static_cast<int>( tbOut[i].instanceId ) != id1 || static_cast<int>( tbOut[i].primId ) != id2 )
                ++tbMism;
        }

        // (b) two sequential launches with host round-trip between hops (wall)
        double seqWall = 0.0;
        std::size_t seqMism = 0;
        {
            std::vector<MinimalResult> hop1( nQ ), hop2( nQ );
            std::vector<RayInput> rays2( nQ );
            const auto t0 = std::chrono::steady_clock::now();
            { RayEngine::Submission s1 = eng.submit( scene.handle(), rays.data(), nQ, 1u ); eng.wait( s1 ); }
            eng.downloadMinimalSync( hop1.data(), nQ );
            for ( std::size_t i = 0; i < nQ; ++i )
            {
                const int c2 = static_cast<int>( hop1[i].instanceId );
                rays2[i] = RayInput::make( static_cast<float>( c2 ) + 0.5f, 0.25f, 3.0f, 0, 0, -1, 0.f, 10.f );
            }
            { RayEngine::Submission s2 = eng.submit( scene.handle(), rays2.data(), nQ, 1u ); eng.wait( s2 ); }
            eng.downloadMinimalSync( hop2.data(), nQ );
            seqWall = wallMs( t0 );
            for ( std::size_t i = 0; i < nQ; ++i )
            {
                const int id1 = nxt[starts[i]];
                const int id2 = nxt[id1];
                if ( !hop1[i].hit || !hop2[i].hit || static_cast<int>( hop1[i].instanceId ) != id1 ||
                     static_cast<int>( hop2[i].instanceId ) != id2 )
                    ++seqMism;
            }
        }

        // (c) CUDA two dependent gathers (resident arrays, kernel events)
        chk( cudaSetDevice( 0 ), "setdev" );
        int* dNext = nullptr; int* dStarts = nullptr; int* dA = nullptr; int* dB = nullptr;
        chk( cudaMalloc( &dNext, N * 4 ), "malloc" );
        chk( cudaMalloc( &dStarts, nQ * 4 ), "malloc" );
        chk( cudaMalloc( &dA, nQ * 4 ), "malloc" );
        chk( cudaMalloc( &dB, nQ * 4 ), "malloc" );
        chk( cudaMemcpy( dNext, nxt.data(), N * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dStarts, starts.data(), nQ * 4, cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t ce0 = nullptr, ce1 = nullptr;
        chk( cudaEventCreate( &ce0 ), "event" );
        chk( cudaEventCreate( &ce1 ), "event" );
        chk( cudaEventRecord( ce0, 0 ), "record" );
        cudaTwoHopLaunch( dNext, dStarts, dA, dB, static_cast<int>( nQ ), 0 );
        chk( cudaEventRecord( ce1, 0 ), "record" );
        chk( cudaEventSynchronize( ce1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, ce0, ce1 ), "elapsed" );
        std::vector<int> cuA( nQ ), cuB( nQ );
        chk( cudaMemcpy( cuA.data(), dA, nQ * 4, cudaMemcpyDeviceToHost ), "down" );
        chk( cudaMemcpy( cuB.data(), dB, nQ * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dNext ); cudaFree( dStarts ); cudaFree( dA ); cudaFree( dB );
        std::size_t cuMism = 0;
        for ( std::size_t i = 0; i < nQ; ++i )
            if ( cuA[i] != nxt[starts[i]] || cuB[i] != nxt[nxt[starts[i]]] ) ++cuMism;

        std::printf( "queries=%zu | mismatches: twobounce=%zu sequential=%zu cuda=%zu\n", nQ, tbMism, seqMism, cuMism );
        std::printf( "RT twobounce launch=%.3fms (%.0f q/s, 2 traces/ray) | RT sequential wall=%.3fms | CUDA 2-gather kernel=%.3fms (%.0f q/s)\n",
                     tbPerLaunch, nQ / ( tbPerLaunch / 1000.0 ), seqWall, cuMs, nQ / ( cuMs / 1000.0 ) );

        std::ofstream csv( "results/twobounce.csv" );
        csv << "engine,queries,traces_per_query,ms_per_query_batch,queries_per_sec,mismatches,notes\n";
        csv << "rt_twobounce_onelaunch," << nQ << ",2," << tbPerLaunch << "," << nQ / ( tbPerLaunch / 1000.0 ) << "," << tbMism << ",device-side dependent second trace\n";
        csv << "rt_two_sequential_launches," << nQ << ",2," << seqWall << "," << nQ / ( seqWall / 1000.0 ) << "," << seqMism << ",host round-trip between hops (wall)\n";
        csv << "cuda_two_gathers," << nQ << ",2," << cuMs << "," << nQ / ( cuMs / 1000.0 ) << "," << cuMism << ",kernel events; dependent loads\n";

        const bool ok = tbMism == 0 && seqMism == 0 && cuMism == 0;
        std::printf( "TWOBOUNCE CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}