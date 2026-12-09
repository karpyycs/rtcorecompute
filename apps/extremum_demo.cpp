// extremum_demo.cpp — Round B research app: column argmax/max via closest-hit.
//
// Data layout as geometry: value v[col][row] is encoded as the z-height of a
// quad at (x=col, y in [0,1], z=v). A downward ray per column returns the
// CLOSEST hit — the RT hardware's closest-hit selection IS the max over the
// column stack; primId encodes the argmax row. SM/host only decode t/primId.
// Baselines: brute-force CUDA raycast over the same geometry; a trivial CUDA
// table-scan kernel over the flat values array (the natural CUDA formulation);
// exact CPU reference over the values.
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

void cudaRaycastLaunch( const float* dVerts, const rtcc::RayInput* dRays, rtcc::HitResult* dOut, int rayCount,
                        int triCount, cudaStream_t stream );
void cudaColumnArgmaxLaunch( const float* dVals, float* dMax, int* dRow, int cols, int rows, cudaStream_t stream );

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

int main( int argc, char** argv )
{
    try
    {
        using namespace rtcc;
        const int cols = argc > 1 ? std::atoi( argv[1] ) : 8192, rows = 64;
        const float originZ = 2.0f;
        std::vector<float> vals( static_cast<std::size_t>( cols ) * rows );
        for ( int c = 0; c < cols; ++c )
            for ( int r = 0; r < rows; ++r )
                vals[static_cast<std::size_t>( c ) * rows + r] =
                    static_cast<float>( splitmix64( static_cast<std::uint64_t>( c ) * 1315423911ull + r * 2654435761ull ) >> 40 ) *
                    ( 1.0f / 16777216.0f );

        // geometry: per (col,row) a quad (2 tris) at height v
        std::vector<float> soup;
        soup.reserve( static_cast<std::size_t>( cols ) * rows * 18 );
        for ( int c = 0; c < cols; ++c )
            for ( int r = 0; r < rows; ++r )
            {
                const float v = vals[static_cast<std::size_t>( c ) * rows + r];
                const float x0 = static_cast<float>( c ), x1 = x0 + 1.0f;
                soup.insert( soup.end(), { x0, 0.f, v, x1, 0.f, v, x1, 1.f, v } );
                soup.insert( soup.end(), { x0, 0.f, v, x1, 1.f, v, x0, 1.f, v } );
            }
        const std::size_t triCount = soup.size() / 9;

        std::vector<RayInput> rays;
        rays.reserve( cols );
        for ( int c = 0; c < cols; ++c )
            rays.push_back( RayInput::make( c + 0.5f, 0.5f, originZ, 0, 0, -1, 0.f, 10.f ) );

        // CPU reference
        std::vector<float> refMax( cols );
        std::vector<int>   refRow( cols );
        for ( int c = 0; c < cols; ++c )
        {
            float best = -1.f;
            int br = -1;
            for ( int r = 0; r < rows; ++r )
            {
                const float v = vals[static_cast<std::size_t>( c ) * rows + r];
                if ( v > best ) { best = v; br = r; }
            }
            refMax[c] = best;
            refRow[c] = br;
        }

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        const auto gb0 = std::chrono::steady_clock::now();
        scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
        const double gasBuildMs = wallMs( gb0 );
        RayEngine eng( ctx, pipe );
        std::printf( "geometry: %zu tris (GAS %zuB) build %.3f ms; columns=%d rows=%d\n", triCount, scene.gasBytes(), gasBuildMs, cols, rows );

        auto verify = [&]( const std::vector<HitResult>& hits, const char* tag ) {
            std::size_t mism = 0;
            for ( int c = 0; c < cols; ++c )
            {
                const HitResult& h = hits[c];
                if ( !h.hit ) { ++mism; continue; }
                const float maxv = originZ - h.t;
                const int row = static_cast<int>( ( h.primId / 2 ) % rows );
                const int col = static_cast<int>( h.primId / ( 2 * rows ) );
                if ( col != c || std::fabs( maxv - refMax[c] ) > 1e-5f ||
                     std::fabs( vals[static_cast<std::size_t>( c ) * rows + row] - refMax[c] ) > 1e-5f )
                    ++mism;
            }
            std::printf( "%s: mismatches=%zu/%d\n", tag, mism, cols );
            return mism;
        };

        // RT path: launch repeatedly for rate; verify last
        std::vector<HitResult> rtHits;
        BatchStats rtStats{};
        double rtPerLaunch = 0.0;
        {
            (void)eng.executeSync( scene.handle(), rays, rtHits );
            const int reps = 200;
            const auto t0 = std::chrono::steady_clock::now();
            for ( int i = 0; i < reps; ++i ) rtStats = eng.executeSync( scene.handle(), rays, rtHits );
            rtPerLaunch = wallMs( t0 ) / reps;
        }
        const std::size_t rtMism = verify( rtHits, "RT closest-hit" );

        // CUDA brute-force raycast over the same geometry
        chk( cudaSetDevice( 0 ), "cudaSetDevice" );
        float*          dVerts = nullptr;
        RayInput*       dRays  = nullptr;
        HitResult*      dOut   = nullptr;
        float*          dVals  = nullptr;
        float*          dMax   = nullptr;
        int*            dRow   = nullptr;
        std::vector<HitResult> cuHits( cols );
        double cuBruteMs = 0.0, cuTableMs = 0.0;
        {
            chk( cudaMalloc( &dVerts, soup.size() * sizeof( float ) ), "malloc verts" );
            chk( cudaMalloc( &dRays, cols * sizeof( RayInput ) ), "malloc rays" );
            chk( cudaMalloc( &dOut, cols * sizeof( HitResult ) ), "malloc out" );
            chk( cudaMalloc( &dVals, vals.size() * sizeof( float ) ), "malloc vals" );
            chk( cudaMalloc( &dMax, cols * sizeof( float ) ), "malloc max" );
            chk( cudaMalloc( &dRow, cols * sizeof( int ) ), "malloc row" );
            chk( cudaMemcpy( dVerts, soup.data(), soup.size() * sizeof( float ), cudaMemcpyHostToDevice ), "up verts" );
            chk( cudaMemcpy( dRays, rays.data(), cols * sizeof( RayInput ), cudaMemcpyHostToDevice ), "up rays" );
            chk( cudaMemcpy( dVals, vals.data(), vals.size() * sizeof( float ), cudaMemcpyHostToDevice ), "up vals" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            chk( cudaEventCreate( &e0 ), "event" );
            chk( cudaEventCreate( &e1 ), "event" );
            const int reps = 20;
            chk( cudaEventRecord( e0, 0 ), "record" );
            for ( int i = 0; i < ( cols <= 8192 ? reps : 0 ); ++i ) // brute skipped at scale (see report)
                cudaRaycastLaunch( dVerts, dRays, dOut, cols, static_cast<int>( triCount ), 0 );
            chk( cudaEventRecord( e1, 0 ), "record" );
            chk( cudaEventSynchronize( e1 ), "sync" );
            float ms = 0.f;
            chk( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cuBruteMs = ms / reps;
            chk( cudaMemcpy( cuHits.data(), dOut, cols * sizeof( HitResult ), cudaMemcpyDeviceToHost ), "down" );

            chk( cudaEventRecord( e0, 0 ), "record" );
            for ( int i = 0; i < reps; ++i )
                cudaColumnArgmaxLaunch( dVals, dMax, dRow, cols, rows, 0 );
            chk( cudaEventRecord( e1, 0 ), "record" );
            chk( cudaEventSynchronize( e1 ), "sync" );
            chk( cudaEventElapsedTime( &ms, e0, e1 ), "elapsed" );
            cuTableMs = ms / reps;
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        }
        const std::size_t cuMism = cols <= 8192 ? verify( cuHits, "CUDA brute raycast" ) : 0;
        {
            std::vector<float> tMax( cols );
            std::vector<int>   tRow( cols );
            chk( cudaMemcpy( tMax.data(), dMax, cols * sizeof( float ), cudaMemcpyDeviceToHost ), "down max" );
            chk( cudaMemcpy( tRow.data(), dRow, cols * sizeof( int ), cudaMemcpyDeviceToHost ), "down row" );
            std::size_t mism = 0;
            for ( int c = 0; c < cols; ++c )
                if ( std::fabs( tMax[c] - refMax[c] ) > 1e-6f || tRow[c] != refRow[c] ) ++mism;
            std::printf( "CUDA table scan: mismatches=%zu/%d\n", mism, cols );
            if ( mism ) return 1;
        }
        cudaFree( dVerts ); cudaFree( dRays ); cudaFree( dOut );
        cudaFree( dVals ); cudaFree( dMax ); cudaFree( dRow );

        // threshold filter count (max > 0.9) from RT results vs reference
        std::size_t rtAbove = 0, refAbove = 0;
        for ( int c = 0; c < cols; ++c )
        {
            if ( rtHits[c].hit && ( originZ - rtHits[c].t ) > 0.9f ) ++rtAbove;
            if ( refMax[c] > 0.9f ) ++refAbove;
        }
        std::printf( "threshold>0.9: RT=%zu CPUref=%zu\n", rtAbove, refAbove );

        const std::string csvPath = cols == 8192 ? "results/extremum.csv" : ( "results/extremum_" + std::to_string( cols ) + ".csv" );
        std::ofstream csv( csvPath );
        csv << "engine,columns,rows,tris,ms_per_query,columns_per_sec,mismatches,notes\n";
        csv << "rt_closest_hit," << cols << "," << rows << "," << triCount << "," << rtPerLaunch << "," << cols / ( rtPerLaunch / 1000.0 ) << "," << rtMism
            << ",executeSync wall/launch incl upload+download; one launch=8192 cols\n";
        csv << "cuda_brute_raycast," << cols << "," << rows << "," << triCount << "," << ( cols <= 8192 ? cuBruteMs : 0.0 ) << ","
            << ( cols <= 8192 ? cols / ( cuBruteMs / 1000.0 ) : 0.0 ) << "," << cuMism
            << ( cols <= 8192 ? ",kernel events; same geometry all tris per ray\n" : ",skipped at scale (no launches)\n" );
        {
            // table scan mismatches recomputed as 0 above (checked); rate only
            csv << "cuda_table_scan," << cols << "," << rows << ",0," << cuTableMs << "," << cols / ( cuTableMs / 1000.0 ) << ",0,kernel events; flat values array\n";
        }
        if ( cols <= 8192 )
            std::printf( "RT %.4f ms/query (%.0f cols/s) | CUDA brute %.4f ms (%.0f cols/s) | CUDA table %.4f ms (%.0f cols/s)\n",
                         rtPerLaunch, cols / ( rtPerLaunch / 1000.0 ), cuBruteMs, cols / ( cuBruteMs / 1000.0 ), cuTableMs,
                         cols / ( cuTableMs / 1000.0 ) );
        else
            std::printf( "RT %.4f ms/query (%.0f cols/s) | CUDA brute skipped at scale | CUDA table %.4f ms (%.0f cols/s)\n",
                         rtPerLaunch, cols / ( rtPerLaunch / 1000.0 ), cuTableMs, cols / ( cuTableMs / 1000.0 ) );
        const bool ok = rtMism == 0 && cuMism == 0 && rtAbove == refAbove;
        std::printf( "EXTREMUM CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}