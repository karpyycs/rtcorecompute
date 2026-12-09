// nn2_demo.cpp — Round D2: approximate NN via directional rays + point octahedra.
//
// Each point is a small octahedron (8 triangles) in the query plane. From a
// query point, K rays are cast at evenly spaced planar directions; the nearest
// octahedron hit along any ray gives a candidate point (exact distance computed
// host-side from the candidate index). This is approximate: a point is found
// only if some sampled direction intersects its octahedron. Recall@1 vs exact
// brute force is measured honestly for K in {8,16,32,64}.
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
        const std::size_t nPts = argc > 1 ? static_cast<std::size_t>( std::atoi( argv[1] ) ) : 16384;
        const std::size_t nQ = argc > 2 ? static_cast<std::size_t>( std::atoi( argv[2] ) ) : 65536;
        const float EXT = 16.0f, RAD = 0.08f;
        Rng rng;
        std::vector<std::array<float, 2>> pts( nPts );
        for ( auto& p : pts ) p = { rng.uniform( 0.f, EXT ), rng.uniform( 0.f, EXT ) };
        std::vector<std::array<float, 2>> queries( nQ );
        for ( auto& q : queries ) q = { rng.uniform( 0.f, EXT ), rng.uniform( 0.f, EXT ) };

        // octahedra soup: per point 8 triangles
        std::vector<float> soup;
        soup.reserve( nPts * 8 * 9 );
        for ( const auto& p : pts )
        {
            const float cx = p[0], cy = p[1];
            const float T[3] = { cx, cy, RAD }, B[3] = { cx, cy, -RAD };
            const float E[4][3] = { { cx + RAD, cy, 0 }, { cx, cy + RAD, 0 }, { cx - RAD, cy, 0 }, { cx, cy - RAD, 0 } };
            for ( int k = 0; k < 4; ++k )
            {
                const float* a = E[k];
                const float* b = E[( k + 1 ) % 4];
                soup.insert( soup.end(), { T[0], T[1], T[2], a[0], a[1], a[2], b[0], b[1], b[2] } );
                soup.insert( soup.end(), { B[0], B[1], B[2], b[0], b[1], b[2], a[0], a[1], a[2] } );
            }
        }

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
        std::printf( "scene: %zu octahedra (%zu tris) GAS %zuB build %.1f ms\n", nPts, soup.size() / 9, scene.gasBytes(), wallMs( gb0 ) );
        RayEngine eng( ctx, pipe );

        // exact reference via CUDA brute force (all queries here: 65536 x 16384)
        chk( cudaSetDevice( 0 ), "cudaSetDevice" );
        std::vector<float> flatP( nPts * 2 ), flatQ( nQ * 2 );
        for ( std::size_t i = 0; i < nPts; ++i ) { flatP[2*i] = pts[i][0]; flatP[2*i+1] = pts[i][1]; }
        for ( std::size_t i = 0; i < nQ; ++i ) { flatQ[2*i] = queries[i][0]; flatQ[2*i+1] = queries[i][1]; }
        float* dP = nullptr; float* dQ = nullptr; float* dD = nullptr; int* dI = nullptr;
        chk( cudaMalloc( &dP, flatP.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dQ, flatQ.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dD, nQ * 4 ), "malloc" );
        chk( cudaMalloc( &dI, nQ * 4 ), "malloc" );
        chk( cudaMemcpy( dP, flatP.data(), flatP.size() * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dQ, flatQ.data(), flatQ.size() * 4, cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk( cudaEventCreate( &e0 ), "event" );
        chk( cudaEventCreate( &e1 ), "event" );
        chk( cudaEventRecord( e0, 0 ), "record" );
        cudaNNBruteLaunch( dP, dQ, dD, dI, static_cast<int>( nQ ), static_cast<int>( nPts ), 0 );
        chk( cudaEventRecord( e1, 0 ), "record" );
        chk( cudaEventSynchronize( e1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, e0, e1 ), "elapsed" );
        std::vector<float> exactD2( nQ );
        std::vector<int>   exactIdx( nQ );
        chk( cudaMemcpy( exactD2.data(), dD, nQ * 4, cudaMemcpyDeviceToHost ), "down" );
        chk( cudaMemcpy( exactIdx.data(), dI, nQ * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dP ); cudaFree( dQ ); cudaFree( dD ); cudaFree( dI );
        std::printf( "CUDA brute exact: %.3f ms for %zu queries (%.0f q/s)\n", cuMs, nQ, nQ / ( cuMs / 1000.0 ) );

        std::ofstream csv( "results/nn2.csv" );
        csv << "engine,queries,points,K_directions,launch_ms,queries_per_sec,recall_at_1,mean_dist_ratio,notes\n";
        csv << "cuda_brute_exact," << nQ << "," << nPts << ",0," << cuMs << "," << nQ / ( cuMs / 1000.0 ) << ",1.0,1.0,kernel events; distance scan\n";

        const int Ks[4] = { 8, 16, 32, 64 };
        const float pi = 3.14159265f;
        std::vector<RayInput> rays;
        std::vector<HitResult> hits;
        for ( int K : Ks )
        {
            rays.clear();
            rays.reserve( nQ * K );
            for ( std::size_t qi = 0; qi < nQ; ++qi )
                for ( int k = 0; k < K; ++k )
                {
                    const float a = 2.0f * pi * k / K;
                    rays.push_back( RayInput::make( queries[qi][0], queries[qi][1], 0.0f, std::cos( a ), std::sin( a ), 0.0f, 0.0f, 100.0f ) );
                }
            const auto t0 = std::chrono::steady_clock::now();
            eng.executeSync( scene.handle(), rays, hits );
            const double wall = wallMs( t0 );

            std::size_t correct = 0;
            double ratioSum = 0.0;
            std::size_t found = 0;
            for ( std::size_t qi = 0; qi < nQ; ++qi )
            {
                float bestD2 = 1e30f;
                int   bestIdx = -1;
                for ( int k = 0; k < K; ++k )
                {
                    const HitResult& h = hits[qi * K + k];
                    if ( !h.hit ) continue;
                    const int pi2 = static_cast<int>( h.primId / 8 );
                    const float dx = queries[qi][0] - pts[pi2][0], dy = queries[qi][1] - pts[pi2][1];
                    const float d2 = dx * dx + dy * dy;
                    if ( d2 < bestD2 ) { bestD2 = d2; bestIdx = pi2; }
                }
                if ( bestIdx >= 0 )
                {
                    ++found;
                    ratioSum += std::sqrt( static_cast<double>( bestD2 ) ) / std::sqrt( static_cast<double>( exactD2[qi] ) + 1e-12 );
                    if ( bestIdx == exactIdx[qi] ) ++correct;
                }
            }
            const double recall = static_cast<double>( correct ) / nQ;
            const double meanRatio = found ? ratioSum / found : 0.0;
            std::printf( "K=%2d: wall=%.3fms ray-launches-rate=%.0f q/s recall@1=%.4f mean-dist-ratio=%.4f found=%.4f\n",
                         K, wall, nQ / ( wall / 1000.0 ), recall, meanRatio, static_cast<double>( found ) / nQ );
            csv << "rt_directional," << nQ << "," << nPts << "," << K << "," << wall << "," << nQ / ( wall / 1000.0 ) << "," << recall << "," << meanRatio
                << ",executeSync wall (uploads included); recall vs CUDA exact\n";
        }
        std::printf( "NN2 DONE (approximate; recall reported per K)\n" );
        return 0;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}