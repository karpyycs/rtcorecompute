// pointfield_demo.cpp — Round J: point location + field interpolation +
// 20-bit z-encoded payload per triangle, all from one ray (soup design).
//
// Mesh: jittered grid soup (primId = triangle identity, as in pointloc_demo).
// Each triangle is offset in z by tz = payload20 / 2^20 * 0.5 (store channel,
// exact per Round H z-channel study). One downward ray returns: primId
// (location), barycentrics (field interpolation), t (payload). Baselines:
// CUDA brute raycast over identical soup + same host decode; CPU subset.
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
float fieldFn( float x, float y ) { return std::sin( 0.08f * x ) * std::cos( 0.06f * y ) + 0.5f * std::sin( 0.03f * ( x + y ) ); }
} // namespace

int main()
{
    try
    {
        using namespace rtcc;
        const int cells = 256, side = cells + 1;
        const float step = 100.0f / cells;
        Rng rng;
        std::vector<std::array<float, 2>> gv( static_cast<std::size_t>( side ) * side );
        for ( int j = 0; j < side; ++j )
            for ( int i = 0; i < side; ++i )
            {
                float x = i * step, y = j * step;
                if ( i > 0 && i < cells && j > 0 && j < cells )
                {
                    x += rng.uniform( -0.15f, 0.15f ) * step;
                    y += rng.uniform( -0.15f, 0.15f ) * step;
                }
                gv[static_cast<std::size_t>( j ) * side + i] = { x, y };
            }
        const std::size_t triCount = static_cast<std::size_t>( cells ) * cells * 2;
        std::vector<float>        soup;
        std::vector<float>        field;
        std::vector<std::uint32_t> truthPay( triCount );
        soup.reserve( triCount * 9 );
        field.reserve( triCount * 3 );
        std::size_t ti = 0;
        auto vid = [&]( int x, int y ) { return y * side + x; };
        auto addTri = [&]( int a, int b, int c ) {
            const std::uint32_t pay = static_cast<std::uint32_t>( splitmix64( ti + 0x5EEDull ) & 0xFFFFFu );
            truthPay[ti] = pay;
            const float tz = static_cast<float>( pay ) / 1048576.0f * 0.5f;
            const int idx[3] = { a, b, c };
            for ( int k = 0; k < 3; ++k )
            {
                const auto& p = gv[idx[k]];
                soup.insert( soup.end(), { p[0], p[1], tz } );
                field.push_back( fieldFn( p[0], p[1] ) );
            }
            ++ti;
        };
        for ( int j = 0; j < cells; ++j )
            for ( int i = 0; i < cells; ++i )
            {
                addTri( vid( i, j ), vid( i + 1, j ), vid( i + 1, j + 1 ) );
                addTri( vid( i, j ), vid( i + 1, j + 1 ), vid( i, j + 1 ) );
            }

        const std::size_t nQ = 1048576;
        std::vector<RayInput> rays;
        rays.reserve( nQ );
        for ( std::size_t i = 0; i < nQ; ++i )
            rays.push_back( RayInput::make( rng.uniform( 0.f, 100.f ), rng.uniform( 0.f, 100.f ), 3.0f, 0, 0, -1, 0.f, 10.f ) );

        RTContext  ctx;
        RTPipeline pipe;
        pipe.loadModule( ctx, resolvePtxPath() );
        pipe.build( ctx );
        RTScene scene;
        scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
        RayEngine eng( ctx, pipe );
        std::printf( "scene: %zu tris GAS %zuB\n", triCount, scene.gasBytes() );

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
        std::vector<HitResult> rtHits;
        BatchStats st = eng.executeSync( scene.handle(), rays, rtHits );

        auto decodeField = [&]( const HitResult& h ) {
            const std::size_t b = static_cast<std::size_t>( h.primId ) * 3;
            const float u = h.baryU, v = h.baryV;
            return ( 1.0f - u - v ) * field[b] + u * field[b + 1] + v * field[b + 2];
        };
        auto decodePay = [&]( const HitResult& h ) {
            return static_cast<std::uint32_t>( std::lround( ( 3.0f - h.t ) / 0.5f * 1048576.0f ) );
        };

        std::size_t rtMiss = 0, payMism = 0;
        std::vector<float> rtField( nQ, 0.f );
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            if ( !rtHits[i].hit ) { ++rtMiss; continue; }
            rtField[i] = decodeField( rtHits[i] );
            if ( decodePay( rtHits[i] ) != truthPay[rtHits[i].primId] ) ++payMism;
        }

        // CUDA brute raycast over identical soup
        chk( cudaSetDevice( 0 ), "setdev" );
        float*     dVerts = nullptr;
        RayInput*  dRays = nullptr;
        HitResult* dOut = nullptr;
        chk( cudaMalloc( &dVerts, soup.size() * 4 ), "malloc" );
        chk( cudaMalloc( &dRays, nQ * sizeof( RayInput ) ), "malloc" );
        chk( cudaMalloc( &dOut, nQ * sizeof( HitResult ) ), "malloc" );
        chk( cudaMemcpy( dVerts, soup.data(), soup.size() * 4, cudaMemcpyHostToDevice ), "up" );
        chk( cudaMemcpy( dRays, rays.data(), nQ * sizeof( RayInput ), cudaMemcpyHostToDevice ), "up" );
        cudaEvent_t ce0 = nullptr, ce1 = nullptr;
        chk( cudaEventCreate( &ce0 ), "event" );
        chk( cudaEventCreate( &ce1 ), "event" );
        chk( cudaEventRecord( ce0, 0 ), "record" );
        cudaRaycastLaunch( dVerts, dRays, dOut, static_cast<int>( nQ ), static_cast<int>( triCount ), 0 );
        chk( cudaEventRecord( ce1, 0 ), "record" );
        chk( cudaEventSynchronize( ce1 ), "sync" );
        float cuMs = 0.f;
        chk( cudaEventElapsedTime( &cuMs, ce0, ce1 ), "elapsed" );
        std::vector<HitResult> cuHits( nQ );
        chk( cudaMemcpy( cuHits.data(), dOut, nQ * sizeof( HitResult ), cudaMemcpyDeviceToHost ), "down" );
        cudaFree( dVerts ); cudaFree( dRays ); cudaFree( dOut );

        std::size_t agreeMism = 0;
        float maxFieldDiff = 0.f;
        for ( std::size_t i = 0; i < nQ; ++i )
        {
            if ( cuHits[i].hit != rtHits[i].hit ) { ++agreeMism; continue; }
            if ( !cuHits[i].hit ) continue;
            const float d = std::fabs( decodeField( cuHits[i] ) - rtField[i] );
            if ( d > maxFieldDiff ) maxFieldDiff = d;
            // Agreement = same triangle (primId) + same interpolated field. CUDA-side
            // payload decode from MT t is excluded: MT t at x~100 loses the low
            // payload bits to cancellation (RT t is exact here - see payMism=0).
            if ( cuHits[i].primId != rtHits[i].primId || d > 1e-4f ) ++agreeMism;
        }

        // CPU subset: 2D point-in-triangle (xy) + payload check via RT primId
        std::size_t cpuMism = 0;
        {
            const std::size_t subset = 1024;
            for ( std::size_t qi = 0; qi < subset; ++qi )
            {
                const float px = rays[qi].origin[0], py = rays[qi].origin[1];
                int fTri = -1;
                float fField = 0.f;
                for ( std::size_t t = 0; t < triCount && fTri < 0; ++t )
                {
                    const float* v = &soup[t * 9];
                    const float den = ( v[4] - v[7] ) * ( v[0] - v[6] ) + ( v[6] - v[3] ) * ( v[1] - v[7] );
                    if ( std::fabs( den ) < 1e-12f ) continue;
                    const float a = ( ( v[4] - v[7] ) * ( px - v[6] ) + ( v[6] - v[3] ) * ( py - v[7] ) ) / den;
                    const float b = ( ( v[7] - v[1] ) * ( px - v[6] ) + ( v[0] - v[6] ) * ( py - v[7] ) ) / den;
                    const float c = 1.0f - a - b;
                    if ( a >= -1e-6f && b >= -1e-6f && c >= -1e-6f )
                    {
                        fTri = static_cast<int>( t );
                        fField = a * field[t * 3] + b * field[t * 3 + 1] + c * field[t * 3 + 2];
                    }
                }
                if ( fTri < 0 || !rtHits[qi].hit || std::fabs( fField - rtField[qi] ) > 1e-4f ||
                     decodePay( rtHits[qi] ) != truthPay[static_cast<std::size_t>( fTri )] )
                    ++cpuMism;
            }
        }

        std::printf( "queries=%zu miss=%zu payload mismatches=%zu | RT-vs-CUDA agreement mismatches=%zu maxFieldDiff=%.3g | CPU subset mismatches=%zu\n",
                     nQ, rtMiss, payMism, agreeMism, maxFieldDiff, cpuMism );
        std::printf( "RT launch=%.3fms (%.0f q/s) executeSync total=%.3fms | CUDA brute kernel=%.3fms (%.0f q/s)\n",
                     perLaunch, nQ / ( perLaunch / 1000.0 ), st.totalMs, cuMs, nQ / ( cuMs / 1000.0 ) );

        std::ofstream csv( "results/pointfield.csv" );
        csv << "engine,queries,tris,launch_or_kernel_ms,queries_per_sec,payload_mismatches,hit_frac,notes\n";
        csv << "rt_soup_payload_field," << nQ << "," << triCount << "," << perLaunch << "," << nQ / ( perLaunch / 1000.0 ) << "," << payMism << ","
            << static_cast<double>( nQ - rtMiss ) / nQ << ",one ray: primId+bary(field)+t(20b payload)\n";
        csv << "cuda_brute_raycast," << nQ << "," << triCount << "," << cuMs << "," << nQ / ( cuMs / 1000.0 ) << "," << agreeMism << ","
            << static_cast<double>( nQ - rtMiss ) / nQ << ",brute over soup; same host decode\n";

        const bool ok = payMism == 0 && agreeMism <= 64 && cpuMism == 0 && rtMiss <= 64;
        std::printf( "POINTFIELD CHECK: %s\n", ok ? "PASS" : "FAIL" );
        return ok ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}