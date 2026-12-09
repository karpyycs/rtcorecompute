// nn_demo.cpp — Round D: exact nearest neighbor via paraboloid lifting.
//
// Math: for point p_i (2D), tangent plane of paraboloid z=|x|^2 at p_i is
// z = 2 p_i·x - |p_i|^2. Upper envelope at query q:
//   max_i (2 p_i·q - |p_i|^2) = |q|^2 - min_i |q-p_i|^2.
// A downward ray at (q, z=+600) hits the highest plane first: closest-hit
// selection in RT hardware IS the argmin; primId gives the NN index, t gives
// the envelope height, hence exact squared distance. All comparisons happen
// in fixed-function traversal; SM/host only decode primId/t.
// Baselines: CUDA brute-force distance scan (subset), CPU brute force (subset).
// Scope note: 2D points (lifting to 3D would need 4D geometry RT cores do not
// traverse).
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

void cudaNNBruteLaunch( const float* dPoints, const float* dQueries, float* dDist2, int* dIdx, int nq, int np,
                        cudaStream_t stream );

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
} // namespace

int main( int argc, char** argv )
{
    try
    {
        using namespace rtcc;
        // Sizes are parameters: domain-covering envelope planes make BVH
        // traversal cost grow ~linearly with point count (every node overlaps
        // every query), so large-N runs are slow by construction - see report.
        const std::size_t nPts = argc > 1 ? static_cast<std::size_t>( std::atoi( argv[1] ) ) : 4096;
        const float       EXT = 16.0f, ZTOP = 600.0f;
        Rng rng;
        std::vector<std::array<float, 2>> pts( nPts );
        for ( auto& p : pts ) p = { rng.uniform( 0.f, EXT ), rng.uniform( 0.f, EXT ) };

        // geometry: per point, quad over [0,EXT]^2 at tangent-plane heights (2 tris)
        std::vector<float> soup;
        soup.reserve( nPts * 18 );
        auto planeZ = []( const std::array<float, 2>& p, float x, float y ) {
            return 2.0f * ( p[0] * x + p[1] * y ) - ( p[0] * p[0] + p[1] * p[1] );
        };
        for ( const auto& p : pts )
        {
            const float z00 = planeZ( p, 0.f, 0.f ), z10 = planeZ( p, EXT, 0.f );
            const float z11 = planeZ( p, EXT, EXT ), z01 = planeZ( p, 0.f, EXT );
            soup.insert( soup.end(), { 0.f, 0.f, z00, EXT, 0.f, z10, EXT, EXT, z11 } );
            soup.insert( soup.end(), { 0.f, 0.f, z00, EXT, EXT, z11, 0.f, EXT, z01 } );
        }
        const std::size_t triCount = soup.size() / 9;

        const std::size_t nQ = argc > 2 ? static_cast<std::size_t>( std::atoi( argv[2] ) ) : 65536;
        std::vector<std::array<float, 2>> queries( nQ );
        std::vector<RayInput> rays;
        rays.reserve( nQ );
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            queries[i] = { rng.uniform( 0.f, EXT ), rng.uniform( 0.f, EXT ) };
            rays.push_back( RayInput::make( queries[i][0], queries[i][1], ZTOP, 0, 0, -1, 0.f, 4000.f ) );
        }

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
        const double gasMs = wallMs( gb0 );
        RayEngine eng( ctx, pipe );
        std::printf( "scene: %zu pts -> %zu tris (GAS %zuB, build %.1f ms)\n", nPts, triCount, scene.gasBytes(), gasMs );
        std::fflush( stdout );

        // RT measured: resident-ray launch loop (rate) + one executeSync (stats)
        eng.ensureRayCapacity( nQ );
        eng.uploadRaysAsync( rays.data(), nQ, ctx.stream() );
        checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
        double rtPerLaunch = 0.0;
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), nQ, ctx.stream() );
            checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "event" );
            checkCuda( cudaEventCreate( &e1 ), "event" );
            const int reps = 3;
            checkCuda( cudaEventRecord( e0, ctx.stream() ), "record" );
            for ( int i = 0; i < reps; ++i ) eng.launchBatch( scene.handle(), nQ, ctx.stream() );
            checkCuda( cudaEventRecord( e1, ctx.stream() ), "record" );
            checkCuda( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            rtPerLaunch = ms / reps;
        }
        std::vector<HitResult> rtHits;
        BatchStats rtStats = eng.executeSync( scene.handle(), rays, rtHits );
        auto decode = [&]( const HitResult& h, std::size_t qi, float& dist2, int& idx ) {
            idx   = static_cast<int>( h.primId / 2 );
            const float E = ZTOP - h.t;
            const float qx = queries[qi][0], qy = queries[qi][1];
            dist2 = qx * qx + qy * qy - E;
        };

        // CUDA brute-force NN on subset
        const std::size_t subQ = nQ < 65536 ? nQ : 65536;
        std::vector<float> flatPts( nPts * 2 ), flatQ( subQ * 2 );
        for ( std::size_t i = 0; i < nPts; ++i ) { flatPts[2*i] = pts[i][0]; flatPts[2*i+1] = pts[i][1]; }
        for ( std::size_t i = 0; i < subQ; ++i ) { flatQ[2*i] = queries[i][0]; flatQ[2*i+1] = queries[i][1]; }
        chk( cudaSetDevice( 0 ), "cudaSetDevice" );
        float* dPts = nullptr; float* dQ = nullptr; float* dD = nullptr; int* dI = nullptr;
        chk( cudaMalloc( &dPts, flatPts.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dQ, flatQ.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dD, subQ * 4 ), "malloc" );
        chk( cudaMalloc( &dI, subQ * 4 ), "malloc" );
        const auto cuT0 = std::chrono::steady_clock::now();
        chk( cudaMemcpy( dPts, flatPts.data(), flatPts.size() * 4, cudaMemcpyHostToDevice ), "up pts" );
        chk( cudaMemcpy( dQ, flatQ.data(), flatQ.size() * 4, cudaMemcpyHostToDevice ), "up q" );
        const double cuUpload = wallMs( cuT0 );
        cudaEvent_t ce0 = nullptr, ce1 = nullptr;
        chk( cudaEventCreate( &ce0 ), "event" );
        chk( cudaEventCreate( &ce1 ), "event" );
        chk( cudaEventRecord( ce0, 0 ), "record" );
        cudaNNBruteLaunch( dPts, dQ, dD, dI, static_cast<int>( subQ ), static_cast<int>( nPts ), 0 );
        chk( cudaEventRecord( ce1, 0 ), "record" );
        chk( cudaEventSynchronize( ce1 ), "sync" );
        float cuKernelMs = 0.f;
        chk( cudaEventElapsedTime( &cuKernelMs, ce0, ce1 ), "elapsed" );
        std::vector<float> cuDist2( subQ );
        std::vector<int>   cuIdx( subQ );
        chk( cudaMemcpy( cuDist2.data(), dD, subQ * 4, cudaMemcpyDeviceToHost ), "down" );
        chk( cudaMemcpy( cuIdx.data(), dI, subQ * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dPts ); cudaFree( dQ ); cudaFree( dD ); cudaFree( dI );

        // CPU brute on 4096 subset
        std::size_t cpuMismatch = 0;
        double cpuMs = 0.0;
        {
            const auto t0 = std::chrono::steady_clock::now();
            const std::size_t cpuSub = nQ < 1024 ? nQ : 1024;
            for ( std::size_t qi = 0; qi < cpuSub; ++qi )
            {
                float best = 1e30f;
                int   bi   = -1;
                for ( std::size_t i = 0; i < nPts; ++i )
                {
                    const float dx = queries[qi][0] - pts[i][0], dy = queries[qi][1] - pts[i][1];
                    const float d  = dx * dx + dy * dy;
                    if ( d < best ) { best = d; bi = static_cast<int>( i ); }
                }
                float rd; int ri;
                decode( rtHits[qi], qi, rd, ri );
                if ( ri != bi && std::fabs( rd - best ) > 1e-3f ) ++cpuMismatch;
            }
            cpuMs = wallMs( t0 );
        }

        std::size_t subMismatch = 0, subTie = 0, rtMiss = 0;
        float maxDistErr = 0.f;
        for ( std::size_t i = 0; i < nQ; ++i )
            if ( !rtHits[i].hit ) ++rtMiss;
        for ( std::size_t i = 0; i < subQ; ++i )
        {
            float rd; int ri;
            decode( rtHits[i], i, rd, ri );
            const float err = std::fabs( rd - cuDist2[i] );
            if ( err > maxDistErr ) maxDistErr = err;
            if ( ri != cuIdx[i] )
            {
                if ( err <= 1e-3f ) ++subTie;
                else ++subMismatch;
            }
        }
        std::printf( "queries=%zu points=%zu | RT miss=%zu | vs CUDA subset: idx mismatches=%zu (ties<=1e-3: %zu) maxDistErr=%.3g | CPU subset mismatches=%zu\n",
                     nQ, nPts, rtMiss, subMismatch, subTie, maxDistErr, cpuMismatch );
        std::printf( "RT: launch=%.3fms (%.3f ns/query) executeSync total=%.3fms | CUDA brute(subset): upload=%.3fms kernel=%.3fms (%.0f q/s) | CPU brute 4096: %.1fms (%.0f q/s)\n",
                     rtPerLaunch, rtPerLaunch * 1e6 / nQ, rtStats.totalMs, cuUpload, cuKernelMs,
                     subQ / ( cuKernelMs / 1000.0 ), cpuMs, 4096 / ( cpuMs / 1000.0 ) );

        std::ofstream csv( "results/nn.csv" );
        csv << "engine,queries,points,upload_ms,kernel_or_launch_ms,total_ms,queries_per_sec,mismatches,notes\n";
        csv << "rt_paraboloid," << nQ << "," << nPts << "," << rtStats.submitMs << "," << rtPerLaunch << "," << rtStats.totalMs << ","
            << nQ / ( rtPerLaunch / 1000.0 ) << "," << ( subMismatch + cpuMismatch ) << ",launch-only rate; 1 ray/query; exact vs brute subset\n";
        csv << "cuda_brute_subset," << subQ << "," << nPts << "," << cuUpload << "," << cuKernelMs << "," << ( cuUpload + cuKernelMs ) << ","
            << subQ / ( cuKernelMs / 1000.0 ) << ",0,distance scan per query (SMs)\n";
        csv << "cpu_brute_subset," << ( nQ < 1024 ? nQ : 1024 ) << "," << nPts << ",0," << cpuMs << "," << cpuMs << "," << ( ( nQ < 1024 ? nQ : 1024 ) / ( cpuMs / 1000.0 ) ) << "," << cpuMismatch << ",single-thread scan\n";

        const bool ok = subMismatch == 0 && cpuMismatch == 0 && rtMiss == 0;
        std::printf( "NN CHECK: %s (ties within 1e-3: %zu)\n", ok ? "PASS" : "FAIL", subTie );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}