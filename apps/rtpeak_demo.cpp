// rtpeak_demo.cpp — RT saturation microbenchmark (peak intersection throughput).
//
// Question: how many fixed-function RT-core intersection tests per second can
// this RTX 4060 sustain, and what fraction of NVIDIA's rated peak (592
// RT-FLOPS/SM/clock; 4 ray-tri tests/clock/SM on Ada) does that represent?
//
// Scenes (all rays: origin z=+10, dir (0,0,-1), procedural, loops/thread):
//  trisat   : N huge triangles (0,0,z_i),(100,0,z_i),(0,100,z_i) stacked in z.
//             Miss-origin rays have x+y>100 but lie inside every vertex AABB,
//             so traversal visits every leaf and tests every triangle exactly
//             once per ray (provable by construction; validated all-miss).
//  trivial  : 1 such triangle (1 tri test/ray).
//  rootmiss : 1 tiny triangle at (1000,1000): ray misses the root box
//             (0 tri tests/ray) - trace-issue overhead baseline.
//  hitcheck : trisat geometry, hit-origin rays (correctness only; closest-hit
//             pruning makes the test count scene-dependent, not rated).
//
// Timing: CUDA events around `reps` back-to-back launches (same stream),
// warmup launches excluded. SM clock/power/temperature sampled via NVML
// during the timed section. Results: one 16B slot per THREAD (loop mode),
// so per-ray memory traffic is ~0 by construction.
#define _CRT_SECURE_NO_WARNINGS 1
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <windows.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include "rtcorecompute/batch.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/scene.hpp"
#include "rtcorecompute/types.hpp"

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

struct ClockSampler
{
    std::atomic<bool> stop { false };
    std::vector<unsigned int> smMHz;
    std::vector<unsigned int> powerMW;
    std::vector<unsigned int> tempC;
    nvmlDevice_t device = nullptr;
    bool available = false;

    void start()
    {
        if ( nvmlInit() != NVML_SUCCESS ) return;
        if ( nvmlDeviceGetHandleByIndex( 0, &device ) != NVML_SUCCESS ) return;
        available = true;
        stop.store( false );
    }
    void run()
    {
        while ( !stop.load() )
        {
            unsigned int v = 0;
            if ( nvmlDeviceGetClock( device, NVML_CLOCK_SM, NVML_CLOCK_ID_CURRENT, &v ) == NVML_SUCCESS ) smMHz.push_back( v );
            if ( nvmlDeviceGetPowerUsage( device, &v ) == NVML_SUCCESS ) powerMW.push_back( v );
            if ( nvmlDeviceGetTemperature( device, NVML_TEMPERATURE_GPU, &v ) == NVML_SUCCESS ) tempC.push_back( v );
            std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
        }
    }
    static double avg( const std::vector<unsigned int>& v )
    {
        if ( v.empty() ) return 0.0;
        double s = 0.0;
        for ( unsigned int x : v ) s += x;
        return s / static_cast<double>( v.size() );
    }
};
} // namespace

int main( int argc, char** argv )
{
    try
    {
        using namespace rtcc;
        const std::string sceneName = argc > 1 ? argv[1] : "trisat";
        const long long nTriArg     = argc > 2 ? std::atoll( argv[2] ) : 65536;
        const long long threads     = argc > 3 ? std::atoll( argv[3] ) : 131072;
        const long long loops       = argc > 4 ? std::atoll( argv[4] ) : 4;
        const long long reps        = argc > 5 ? std::atoll( argv[5] ) : 3;
        const bool hitOrigin = ( sceneName == "hitcheck" || sceneName == "dmmhit" );
        const bool isDMM     = ( sceneName == "dmmsat" || sceneName == "dmmhit" );
        const int  dmmLevel  = argc > 6 ? std::atoi( argv[6] ) : 5;
        const unsigned int dmmFormat = argc > 7 ? static_cast<unsigned int>( std::atoi( argv[7] ) ) : 1u;
        const bool isTriSat  = ( sceneName == "trisat" || sceneName == "hitcheck" || sceneName == "trisatrand" || sceneName == "trisatident" || isDMM );

        RTContext  ctx;
        RTPipeline pipe;
        {
            if ( isDMM )
                pipe.setPrimitiveTypeFlags( OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE |
                                            OPTIX_PRIMITIVE_TYPE_FLAGS_DISPLACED_MICROMESH_TRIANGLE );
            const char* satEnv = std::getenv( "RTCC_SAT" );
            if ( isDMM )
            {
                // DMM pipelines reject optixTraverse: use the trace-only lean module.
                char exePath[MAX_PATH] = {};
                GetModuleFileNameA( nullptr, exePath, MAX_PATH );
                std::string satPath( exePath );
                satPath = satPath.substr( 0, satPath.find_last_of( "\\/" ) + 1 ) + "rtcc_satdmm.ptx";
                std::printf( "module: DMM lean saturation PTX (%s, payloads=1)\n", satPath.c_str() );
                pipe.loadModule( ctx, satPath, 1 );
            }
            else if ( satEnv && ( satEnv[0] == '1' || satEnv[0] == '2' ) )
            {
                char exePath[MAX_PATH] = {};
                GetModuleFileNameA( nullptr, exePath, MAX_PATH );
                std::string satPath( exePath );
                const bool onePayload = satEnv[0] == '2';
                satPath = satPath.substr( 0, satPath.find_last_of( "\\/" ) + 1 ) + ( onePayload ? "rtcc_sat1.ptx" : "rtcc_sat.ptx" );
                const char* mrEnv = std::getenv( "RTCC_MAXREG" );
                const int maxReg = mrEnv ? std::atoi( mrEnv ) : 0;
                std::printf( "module: minimal saturation PTX (%s, payloads=%d, maxReg=%d)\n", satPath.c_str(), onePayload ? 1 : 6, maxReg );
                pipe.loadModule( ctx, satPath, onePayload ? 1 : 6, maxReg );
            }
            else
                pipe.loadModule( ctx, resolvePtxPath() );
        }
        pipe.build( ctx );
        RTScene scene;

        long long triPerRay = 0;
        if ( isTriSat )
        {
            const std::size_t N = static_cast<std::size_t>( nTriArg );
            std::vector<float> soup;
            soup.reserve( N * 9 );
            for ( std::size_t i = 0; i < N; ++i )
            {
                const float z = -0.01f * static_cast<float>( i );
                soup.insert( soup.end(), { 0.f, 0.f, z, 100.f, 0.f, z, 0.f, 100.f, z } );
            }
            if ( isDMM )
                scene.buildTrianglesDMM( ctx, soup.data(), soup.size() / 3, nullptr, dmmLevel, dmmFormat, true );
            else
                scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true );
            triPerRay = static_cast<long long>( N );
        }
        else if ( sceneName == "trisatidx" )
        {
            // N identical indexed triangles (one shared vertex triple): tests
            // whether coincident primitives collapse into large leaves.
            const std::size_t N = static_cast<std::size_t>( nTriArg );
            const float verts[9] = { 0.f, 0.f, 0.f, 100.f, 0.f, 0.f, 0.f, 100.f, 0.f };
            std::vector<std::uint32_t> idx;
            idx.reserve( N * 3 );
            for ( std::size_t i = 0; i < N; ++i ) { idx.push_back( 0 ); idx.push_back( 1 ); idx.push_back( 2 ); }
            scene.buildTriangles( ctx, verts, 3, idx.data(), idx.size(), true );
            triPerRay = static_cast<long long>( N );
        }
        else if ( sceneName == "trisatfast" )
        {
            const std::size_t N = static_cast<std::size_t>( nTriArg );
            std::vector<float> soup;
            soup.reserve( N * 9 );
            for ( std::size_t i = 0; i < N; ++i )
            {
                const float z = -0.01f * static_cast<float>( i );
                soup.insert( soup.end(), { 0.f, 0.f, z, 100.f, 0.f, z, 0.f, 100.f, z } );
            }
            scene.buildTriangles( ctx, soup.data(), soup.size() / 3, nullptr, 0, true, OPTIX_BUILD_FLAG_PREFER_FAST_TRACE );
            triPerRay = static_cast<long long>( N );
        }
        else if ( sceneName == "trisatinst" )
        {
            // One triangle instanced N times along z: vertex fetch is a single
            // cached triple; per-test cost is IAS+GAS traversal overhead.
            const std::size_t N = static_cast<std::size_t>( nTriArg );
            const float tri[9] = { 0.f, 0.f, 0.f, 100.f, 0.f, 0.f, 0.f, 100.f, 0.f };
            std::vector<InstanceSpec> specs;
            specs.reserve( N );
            for ( std::size_t i = 0; i < N; ++i )
            {
                InstanceSpec sp;
                sp.translation[2] = -0.01f * static_cast<float>( i );
                specs.push_back( sp );
            }
            scene.buildInstances( ctx, tri, specs, true );
            triPerRay = static_cast<long long>( N );
        }
        else if ( sceneName == "trivial" )
        {
            const float tri[9] = { 0.f, 0.f, 0.f, 100.f, 0.f, 0.f, 0.f, 100.f, 0.f };
            scene.buildTriangles( ctx, tri, 3, nullptr, 0, true );
            triPerRay = 1;
        }
        else if ( sceneName == "rootmiss" )
        {
            const float tri[9] = { 1000.f, 1000.f, 0.f, 1001.f, 1000.f, 0.f, 1000.f, 1001.f, 0.f };
            scene.buildTriangles( ctx, tri, 3, nullptr, 0, true );
            triPerRay = 0;
        }
        else
        {
            std::fprintf( stderr, "unknown scene %s (trisat|trivial|rootmiss|hitcheck)\n", sceneName.c_str() );
            return 2;
        }

        cudaDeviceProp prop{};
        chk( cudaGetDeviceProperties( &prop, 0 ), "props" );
        int maxClockKHz = 0;
        chk( cudaDeviceGetAttribute( &maxClockKHz, cudaDevAttrClockRate, 0 ), "clockattr" );
        std::printf( "device: %s SMs=%d maxClockMHz=%d | scene=%s tris=%lld GAS=%zuB build=%.1fms threads=%lld loops=%lld reps=%lld\n",
                     prop.name, prop.multiProcessorCount, maxClockKHz / 1000, sceneName.c_str(),
                     static_cast<long long>( scene.triangleCount() ), scene.gasBytes(), scene.buildMs(),
                     threads, loops, reps );
        std::fflush( stdout );

        RayEngine eng( ctx, pipe );
        const CUstream stream = ctx.stream();
        eng.ensureRayCapacity( static_cast<std::size_t>( threads ), true );

        LaunchParams p{};
        p.handle   = static_cast<std::uint64_t>( scene.handle() );
        p.rays     = eng.rayDevicePtr();
        p.results  = eng.resultDevicePtr();
        p.flags    = kFlagSaturationLoop | ( hitOrigin ? kFlagSatHitOrigin : 0u ) |
                     ( sceneName == "trisatrand" ? kFlagSatRandomOrigin : 0u ) |
                     ( sceneName == "trisatident" ? kFlagSatIdentOrigin : 0u );
        p.reserved = static_cast<std::uint32_t>( loops );
        if ( const char* sf = std::getenv( "RTCC_SATFLAGS" ) )
            p.flags |= static_cast<std::uint32_t>( std::atoi( sf ) );

        for ( int w = 0; w < 2; ++w ) pipe.launch( stream, p, static_cast<unsigned int>( threads ) );
        checkCuda( cudaStreamSynchronize( stream ), "warmup sync" );

        ClockSampler sampler;
        sampler.start();
        std::thread samplerThread;
        if ( sampler.available ) samplerThread = std::thread( &ClockSampler::run, &sampler );

        cudaEvent_t e0 = nullptr, e1 = nullptr;
        chk( cudaEventCreate( &e0 ), "event" );
        chk( cudaEventCreate( &e1 ), "event" );
        chk( cudaEventRecord( e0, stream ), "record" );
        for ( long long r = 0; r < reps; ++r ) pipe.launch( stream, p, static_cast<unsigned int>( threads ) );
        chk( cudaEventRecord( e1, stream ), "record" );
        chk( cudaEventSynchronize( e1 ), "sync" );
        float totalMs = 0.f;
        chk( cudaEventElapsedTime( &totalMs, e0, e1 ), "elapsed" );
        if ( samplerThread.joinable() ) { sampler.stop.store( true ); samplerThread.join(); }

        std::vector<MinimalResult> out( static_cast<std::size_t>( threads ) );
        eng.downloadMinimalSync( out.data(), static_cast<std::size_t>( threads ) );

        const std::uint32_t expectMiss = hitOrigin ? 0u : static_cast<std::uint32_t>( loops );
        std::size_t mism = 0;
        for ( std::size_t i = 0; i < out.size(); ++i )
            if ( out[i].hit != expectMiss || out[i].instanceId != static_cast<std::uint32_t>( loops ) ) ++mism;

        const double msPerRep   = totalMs / static_cast<double>( reps );
        const double raysPerRep = static_cast<double>( threads ) * static_cast<double>( loops );
        const double raysPerS   = raysPerRep / ( msPerRep / 1000.0 );
        const double triTestsPerS = hitOrigin ? 0.0 : static_cast<double>( triPerRay ) * raysPerS;
        const double avgMHz = ClockSampler::avg( sampler.smMHz );
        const double avgMW  = ClockSampler::avg( sampler.powerMW );
        const double avgTemp = ClockSampler::avg( sampler.tempC );
        const double smClocksPerS = static_cast<double>( prop.multiProcessorCount ) * avgMHz * 1e6;
        const double triPerSmClock = ( smClocksPerS > 0.0 ) ? triTestsPerS / smClocksPerS : 0.0;
        const double triTF46 = triTestsPerS * 46.0 / 1e12;
        const double microNominalPerS = isDMM && !hitOrigin
            ? raysPerS * static_cast<double>( triPerRay ) * static_cast<double>( 1 << ( 2 * dmmLevel ) ) : 0.0;
        const double nvidiaPeakAtClock = ( avgMHz > 0.0 )
            ? static_cast<double>( prop.multiProcessorCount ) * 592.0 * avgMHz * 1e6 / 1e12 : 0.0;
        const double fracTriPeak = triPerSmClock / 4.0;

        std::printf( "timed: %.3f ms total (%.3f ms/rep) | %.4g rays/s | %.4g tri-tests/s\n",
                     totalMs, msPerRep, raysPerS, triTestsPerS );
        if ( isDMM )
            std::printf( "DMM: level=%d format=%u micro/base=%d | nominal micro-tests/s if ALL micro-tris tested = %.4g (base-tri tests/s above = %.4g)\n",
                         dmmLevel, dmmFormat, 1 << ( 2 * dmmLevel ), microNominalPerS, triTestsPerS );
        std::printf( "clock: avg %.0f MHz (n=%zu) power %.1f W temp %.0f C | tri/SM/clock=%.3f (%.1f%% of 4/clk Ada spec) | tri-TF@46flops=%.3f | NVIDIA592 peak@clock=%.2f TFLOPS\n",
                     avgMHz, sampler.smMHz.size(), avgMW / 1000.0, avgTemp, triPerSmClock, fracTriPeak * 100.0, triTF46, nvidiaPeakAtClock );
        std::printf( "validation: mismatched threads=%zu/%lld expected miss/thread=%u -> %s\n",
                     mism, threads, expectMiss, mism == 0 ? "PASS" : "FAIL" );
        std::fflush( stdout );

        char notesBuf[256];
        std::snprintf( notesBuf, sizeof( notesBuf ), "event timing; NVML clock avg; loops/thread in-launch; %s microNominalPerS=%.6g (DMM level=%d fmt=%u; triTestsPerS col = base-tri tests/s for DMM)",
                       isDMM ? "DMM;" : "-", microNominalPerS, dmmLevel, dmmFormat );
        const bool fresh = !std::ifstream( "results/rtpeak.csv" ).good();
        std::ofstream csv( "results/rtpeak.csv", std::ios::app );
        if ( fresh )
            csv << "scene,nTri,threads,loops,reps,totalMs,msPerRep,raysPerS,triTestsPerS,avgSmMHz,avgPowerW,avgTempC,triPerSmClock,fracOf4PerClockPeak,triTF_at46flops,nvidia592PeakTF_atClock,mismatches,notes\n";
        csv << sceneName << "," << scene.triangleCount() << "," << threads << "," << loops << "," << reps << ","
            << totalMs << "," << msPerRep << "," << raysPerS << "," << triTestsPerS << "," << avgMHz << ","
            << avgMW / 1000.0 << "," << avgTemp << "," << triPerSmClock << "," << fracTriPeak << "," << triTF46 << ","
            << nvidiaPeakAtClock << "," << mism << "," << notesBuf << "\n";

        return mism == 0 ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}