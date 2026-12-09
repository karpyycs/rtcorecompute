// peelk_demo.cpp — Round P: top-k per column by scene-rebuild peeling.
//
// Extremum geometry (values as quad heights). Level l scene contains only
// quads not yet selected for their column; one downward ray per column per
// level returns the next-largest remaining value (row from primId map).
// 8 levels x (rebuild + launch). Baseline: CUDA top-k kernel over flat table
// (one pass, register-resident insertion). CPU reference: per-column sort.
#define _CRT_SECURE_NO_WARNINGS 1
#include <algorithm>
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

void cudaTopKLaunch( const float* dVals, int* dOut, int cols, int rows, int K, cudaStream_t stream );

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
        const int cols = 8192, rows = 64, K = 8;
        const float originZ = 2.0f;
        std::vector<float> vals( static_cast<std::size_t>( cols ) * rows );
        for ( int c = 0; c < cols; ++c )
            for ( int r = 0; r < rows; ++r )
                vals[static_cast<std::size_t>( c ) * rows + r] =
                    static_cast<float>( splitmix64( static_cast<std::uint64_t>( c ) * 1315423911ull + r * 2654435761ull ) >> 40 ) *
                    ( 1.0f / 16777216.0f );

        // CPU reference top-K (descending)
        std::vector<std::array<int, 8>> refTop( cols );
        for ( int c = 0; c < cols; ++c )
        {
            std::array<int, 64> idx;
            for ( int r = 0; r < rows; ++r ) idx[r] = r;
            std::sort( idx.begin(), idx.end(), [&]( int a, int b ) { return vals[static_cast<std::size_t>( c ) * rows + a] > vals[static_cast<std::size_t>( c ) * rows + b]; } );
            for ( int k = 0; k < K; ++k ) refTop[c][k] = idx[k];
        }

        std::vector<RayInput> rays;
        rays.reserve( cols );
        for ( int c = 0; c < cols; ++c )
            rays.push_back( RayInput::make( c + 0.5f, 0.5f, originZ, 0, 0, -1, 0.f, 10.f ) );

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RayEngine eng( ctx, pipe );
        RTScene scene;

        std::vector<std::vector<char>> alive( cols, std::vector<char>( rows, 1 ) );
        std::vector<std::array<int, 8>> rtTop( cols );
        double rtBuildMs = 0.0, rtLaunchMs = 0.0;
        std::vector<HitResult> hits;
        for ( int lvl = 0; lvl < K; ++lvl )
        {
            std::vector<float> soup;
            std::vector<std::pair<int,int>> quadCR;
            soup.reserve( 1024 * 1024 );
            for ( int c = 0; c < cols; ++c )
                for ( int r = 0; r < rows; ++r )
                {
                    if ( !alive[c][r] ) continue;
                    const float v = vals[static_cast<std::size_t>( c ) * rows + r];
                    const float x0 = static_cast<float>( c ), x1 = x0 + 1.0f;
                    soup.insert( soup.end(), { x0, 0.f, v, x1, 0.f, v, x1, 1.f, v } );
                    soup.insert( soup.end(), { x0, 0.f, v, x1, 1.f, v, x0, 1.f, v } );
                    quadCR.emplace_back( c, r );
                }
            const auto tb = std::chrono::steady_clock::now();
            scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
            rtBuildMs += wallMs( tb );
            const auto tl = std::chrono::steady_clock::now();
            eng.executeSync( scene.handle(), rays, hits );
            rtLaunchMs += wallMs( tl );
            for ( int c = 0; c < cols; ++c )
            {
                const HitResult& h = hits[c];
                const int row = quadCR[h.primId / 2].second;
                rtTop[c][lvl] = row;
                alive[c][row] = 0;
            }
        }
        std::size_t mism = 0;
        for ( int c = 0; c < cols; ++c )
            for ( int k = 0; k < K; ++k )
                if ( std::fabs( vals[static_cast<std::size_t>( c ) * rows + rtTop[c][k] ] -
                               vals[static_cast<std::size_t>( c ) * rows + refTop[c][k] ] ) > 1e-6f )
                    ++mism;
        const double rtTotal = rtBuildMs + rtLaunchMs;
        std::printf( "RT peel: levels=%d build=%.2fms launch+exec=%.2fms total=%.2fms mismatches=%zu\n",
                     K, rtBuildMs, rtLaunchMs, rtTotal, mism );
        std::fflush( stdout );

        // CUDA top-k kernel
        chk( cudaSetDevice( 0 ), "setdev" );
        float* dVals = nullptr; int* dOut = nullptr;
        chk( cudaMalloc( &dVals, vals.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dOut, static_cast<std::size_t>( cols ) * K * 4 ), "malloc" );
        chk( cudaMemcpy( dVals, vals.data(), vals.size() * 4, cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk( cudaEventCreate( &e0 ), "event" );
        chk( cudaEventCreate( &e1 ), "event" );
        const int reps = 20;
        chk( cudaEventRecord( e0, 0 ), "record" );
        for ( int i = 0; i < reps; ++i ) cudaTopKLaunch( dVals, dOut, cols, rows, K, 0 );
        chk( cudaEventRecord( e1, 0 ), "record" );
        chk( cudaEventSynchronize( e1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, e0, e1 ), "elapsed" );
        cuMs /= reps;
        std::vector<int> cuTop( static_cast<std::size_t>( cols ) * K );
        chk( cudaMemcpy( cuTop.data(), dOut, cuTop.size() * 4, cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dVals ); cudaFree( dOut );
        std::size_t cuMism = 0;
        for ( int c = 0; c < cols; ++c )
            for ( int k = 0; k < K; ++k )
                if ( std::fabs( vals[static_cast<std::size_t>( c ) * rows + cuTop[static_cast<std::size_t>( c ) * K + k] ] -
                               vals[static_cast<std::size_t>( c ) * rows + refTop[c][k] ] ) > 1e-6f )
                    ++cuMism;
        std::printf( "CUDA topk: %.4f ms mismatches=%zu\n", cuMs, cuMism );

        std::ofstream csv( "results/peel.csv" );
        csv << "engine,columns,rows,K,total_ms,build_ms,launch_ms,mismatches,notes\n";
        csv << "rt_peel_rebuild," << cols << "," << rows << "," << K << "," << rtTotal << "," << rtBuildMs << "," << rtLaunchMs << "," << mism << ",8 level rebuilds+launches (wall)\n";
        csv << "cuda_topk_kernel," << cols << "," << rows << "," << K << "," << cuMs << ",0," << cuMs << "," << cuMism << ",kernel events; one pass register topk\n";

        const bool ok = mism == 0 && cuMism == 0;
        std::printf( "PEEL CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}