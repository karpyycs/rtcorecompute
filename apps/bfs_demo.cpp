// bfs_demo.cpp — Round R: BFS neighbor expansion through RT sub-probes.
//
// Graph: 512x512 grid graph (262144 nodes, 4-neighbor edges). RT encoding:
// each node is subdivided into 4 sub-cells (one instance each); sub-probe k
// of a node returns neighbor k's index in instanceId (sentinel 0x0FFFFFFF
// when absent). BFS levels are batched launches (frontier x 4 probes);
// visited-set membership is host-side packaging. Baselines: CUDA CSR BFS
// (frontier kernels, device bitmap), CPU CSR BFS. All engines must visit
// identical level sets.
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

void cudaBfsLevelLaunch( const int* dOffsets, const int* dNeighbors, const int* dFrontierIn, int frontierSize,
                         int* dVisited, int* dFrontierOut, int* dOutCount, cudaStream_t stream );

namespace
{
double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}
void chk( cudaError_t e, const char* w )
{
    if ( e != cudaSuccess ) throw std::runtime_error( std::string( w ) + ": " + cudaGetErrorString( e ) );
}
constexpr std::uint32_t SENTINEL = 0x0FFFFFFFu;
} // namespace

int main()
{
    try
    {
        using namespace rtcc;
        const int W = 512, H = 512, N = W * H, D = 4, maxLevels = 200;
        auto nodeId = [&]( int x, int y ) { return y * W + x; };
        // CSR graph (4-neighborhood)
        std::vector<int> offsets( N + 1, 0 );
        for ( int y = 0; y < H; ++y )
            for ( int x = 0; x < W; ++x )
            {
                int deg = 0;
                if ( y + 1 < H ) ++deg;
                if ( x + 1 < W ) ++deg;
                if ( y > 0 ) ++deg;
                if ( x > 0 ) ++deg;
                offsets[nodeId( x, y ) + 1] = offsets[nodeId( x, y )] + deg;
            }
        std::vector<int> neighbors( offsets[N] );
        {
            std::vector<int> cursor( offsets.begin(), offsets.end() - 1 );
            for ( int y = 0; y < H; ++y )
                for ( int x = 0; x < W; ++x )
                {
                    const int id = nodeId( x, y );
                    if ( y + 1 < H ) neighbors[cursor[id]++] = nodeId( x, y + 1 );
                    if ( x + 1 < W ) neighbors[cursor[id]++] = nodeId( x + 1, y );
                    if ( y > 0 ) neighbors[cursor[id]++] = nodeId( x, y - 1 );
                    if ( x > 0 ) neighbors[cursor[id]++] = nodeId( x - 1, y );
                }
        }
        const int src = nodeId( 256, 256 );

        // RT scene: 4 sub-instances per node (vertical strips of width 0.25)
        const float fan[36] = { 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 0.f, 0.f, 0.5f, 0.8f, 0.f, 0.f, 1.f, 0.f,
                                1.f, 0.f, 0.f, 1.f, 1.f, 0.f, 0.5f, 0.8f, 0.f,
                                0.f, 1.f, 0.f, 0.5f, 0.8f, 0.f, 1.f, 1.f, 0.f };
        std::vector<InstanceSpec> specs;
        specs.reserve( static_cast<std::size_t>( N ) * D );
        for ( int y = 0; y < H; ++y )
            for ( int x = 0; x < W; ++x )
                for ( int k = 0; k < D; ++k )
                {
                    InstanceSpec sp;
                    sp.translation[0] = x + 0.25f * k;
                    sp.translation[1] = static_cast<float>( y );
                    sp.scale[0] = 0.25f;
                    int nb = -1;
                    const int e0 = offsets[nodeId( x, y )], e1 = offsets[nodeId( x, y ) + 1];
                    if ( k < e1 - e0 ) nb = neighbors[e0 + k];
                    sp.id = nb >= 0 ? static_cast<std::uint32_t>( nb ) : SENTINEL;
                    specs.push_back( sp );
                }
        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildInstancesSoup( ctx, fan, 12, specs, true );
        const double gasMs = wallMs( gb0 );
        RayEngine eng( ctx, pipe );
        std::printf( "scene: %zu sub-instances IAS %zuB build %.1f ms\n", specs.size(), scene.iasBytes(), gasMs );
        std::fflush( stdout );

        // RT BFS (level-synchronous batched launches)
        std::vector<int> rtLevelSizes;
        double rtMs = 0.0;
        std::size_t rtVisited = 0;
        {
            std::vector<char> visited( N, 0 );
            std::vector<int>  frontier { src };
            visited[src] = 1;
            std::vector<RayInput> rays;
            std::vector<MinimalResult> out;
            const auto t0 = std::chrono::steady_clock::now();
            for ( int lvl = 0; lvl < maxLevels && !frontier.empty(); ++lvl )
            {
                rtLevelSizes.push_back( static_cast<int>( frontier.size() ) );
                rays.clear();
                rays.reserve( frontier.size() * D );
                for ( int node : frontier )
                {
                    const int x = node % W, y = node / W;
                    for ( int k = 0; k < D; ++k )
                        rays.push_back( RayInput::make( x + 0.25f * k + 0.125f, y + 0.5f, 3.0f, 0, 0, -1, 0.f, 10.f ) );
                }
                // submit+wait+download (minimal results carry instanceId)
                RayEngine::Submission sub = eng.submit( scene.handle(), rays.data(), rays.size(), 1u );
                out.resize( rays.size() );
                eng.wait( sub );
                eng.downloadMinimalSync( out.data(), rays.size() );
                std::vector<int> next;
                for ( std::size_t i = 0; i < out.size(); ++i )
                {
                    if ( !out[i].hit ) continue;
                    const std::uint32_t nb = out[i].instanceId;
                    if ( nb == SENTINEL || visited[nb] ) continue;
                    visited[nb] = 1;
                    next.push_back( static_cast<int>( nb ) );
                }
                frontier.swap( next );
                rtVisited += frontier.size();
            }
            rtMs = wallMs( t0 );
            rtVisited += 1; // source
        }

        // CPU CSR BFS
        std::vector<int> cpuLevelSizes;
        double cpuMs = 0.0;
        std::size_t cpuVisited = 0;
        {
            std::vector<char> visited( N, 0 );
            std::vector<int>  frontier { src };
            visited[src] = 1;
            const auto t0 = std::chrono::steady_clock::now();
            for ( int lvl = 0; lvl < maxLevels && !frontier.empty(); ++lvl )
            {
                cpuLevelSizes.push_back( static_cast<int>( frontier.size() ) );
                std::vector<int> next;
                for ( int node : frontier )
                    for ( int e = offsets[node]; e < offsets[node + 1]; ++e )
                    {
                        const int nb = neighbors[e];
                        if ( !visited[nb] ) { visited[nb] = 1; next.push_back( nb ); }
                    }
                frontier.swap( next );
                cpuVisited += frontier.size();
            }
            cpuMs = wallMs( t0 );
            cpuVisited += 1;
        }

        // CUDA CSR BFS
        chk( cudaSetDevice( 0 ), "setdev" );
        int*           dOff = nullptr; int* dNb = nullptr; int* dFrontA = nullptr; int* dFrontB = nullptr;
        int* dVis = nullptr; int* dCount = nullptr;
        chk( cudaMalloc( &dOff, offsets.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dNb, neighbors.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dFrontA, N * 4 ), "malloc" );
        chk( cudaMalloc( &dFrontB, N * 4 ), "malloc" );
        chk( cudaMalloc( &dVis, N * 4 ), "malloc" );
        chk( cudaMalloc( &dCount, 4 ), "malloc" );
        chk( cudaMemcpy( dOff, offsets.data(), offsets.size() * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dNb, neighbors.data(), neighbors.size() * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemset( dVis, 0, N * 4 ), "memset" );
        int srcHost = src;
        chk( cudaMemcpy( dFrontA, &srcHost, 4, cudaMemcpyHostToDevice ), "up src" );
        { int one = 1; chk( cudaMemcpy( dVis + src, &one, 4, cudaMemcpyHostToDevice ), "mark src" ); }
        std::vector<int> cuLevelSizes;
        double cuMs = 0.0;
        std::size_t cuVisited = 1;
        {
            int* cur = dFrontA;
            int* nxtBuf = dFrontB;
            int  curSize = 1;
            const auto t0 = std::chrono::steady_clock::now();
            for ( int lvl = 0; lvl < maxLevels && curSize > 0; ++lvl )
            {
                cuLevelSizes.push_back( curSize );
                cudaBfsLevelLaunch( dOff, dNb, cur, curSize, dVis, nxtBuf, dCount, 0 );
                int nextSize = 0;
                chk( cudaMemcpy( &nextSize, dCount, 4, cudaMemcpyDeviceToHost ), "count" );
                cuVisited += static_cast<std::size_t>( nextSize );
                std::swap( cur, nxtBuf );
                curSize = nextSize;
            }
            cuMs = wallMs( t0 );
        }
        cudaFree( dOff ); cudaFree( dNb ); cudaFree( dFrontA ); cudaFree( dFrontB ); cudaFree( dVis ); cudaFree( dCount );

        const bool levelsMatch = rtLevelSizes == cpuLevelSizes && cuLevelSizes == cpuLevelSizes;
        std::printf( "levels: RT=%zu CPU=%zu CUDA=%zu | visited RT=%zu CPU=%zu CUDA=%zu | level sizes match=%d\n",
                     rtLevelSizes.size(), cpuLevelSizes.size(), cuLevelSizes.size(), rtVisited, cpuVisited, cuVisited,
                     levelsMatch ? 1 : 0 );
        std::printf( "RT BFS wall=%.3fms | CUDA BFS wall=%.3fms | CPU BFS wall=%.3fms (incl per-level syncs/launches)\n",
                     rtMs, cuMs, cpuMs );

        std::ofstream csv( "results/bfs.csv" );
        csv << "engine,nodes,levels,visited,total_ms,mismatches,notes\n";
        csv << "rt_subprobe," << N << "," << rtLevelSizes.size() << "," << rtVisited << "," << rtMs << "," << ( levelsMatch ? 0 : 1 ) << ",4 probes/node/level, batched minimal launches\n";
        csv << "cuda_csr," << N << "," << cuLevelSizes.size() << "," << cuVisited << "," << cuMs << "," << ( levelsMatch ? 0 : 1 ) << ",frontier kernels + count sync/level\n";
        csv << "cpu_csr," << N << "," << cpuLevelSizes.size() << "," << cpuVisited << "," << cpuMs << "," << ( levelsMatch ? 0 : 1 ) << ",host CSR queue BFS wall\n";

        const bool ok = levelsMatch && rtVisited == cpuVisited && cuVisited == cpuVisited;
        std::printf( "BFS CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}