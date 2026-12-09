// bench.cpp — RTCoreCompute benchmark suite. Modes: init, scene, scene-inst,
// rays, launch, transfer, all. Each mode appends flushed CSV rows under the
// output directory (default: results/). CPU submission time, GPU event time
// and download time are always reported separately.
#define _CRT_SECURE_NO_WARNINGS 1
#include <array>
#include <functional>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
#include "rtcorecompute/batch.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/scene.hpp"
#include "rtcorecompute/types.hpp"
#include "rtccquery/ray_sort.hpp"
#include "rtccquery/query_engine.hpp"

using namespace rtcc;

static double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}
static std::string nowIso()
{
    char buf[64];
    std::time_t t = std::time( nullptr );
    std::strftime( buf, sizeof( buf ), "%Y-%m-%dT%H:%M:%S", std::localtime( &t ) );
    return buf;
}

struct Csv
{
    std::ofstream f;
    explicit Csv( const std::string& path, const char* header )
    {
        const bool fresh = !std::ifstream( path ).good();
        f.open( path, std::ios::app );
        if ( fresh && header )
            f << header << "\n";
        f.flush();
    }
    void row( const std::string& s )
    {
        f << s << "\n";
        f.flush();
    }
};

struct XorShift
{
    std::uint64_t s = 0x9E3779B97F4A7C15ull;
    std::uint32_t next()
    {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<std::uint32_t>( s >> 32 );
    }
    float uniform( float lo, float hi ) { return lo + ( hi - lo ) * ( next() / 4294967295.0f ); }
};

// Grid of cells x cells cells (2 triangles each) in plane z=0 over [0,cells]^2.
static void makeGridVerts( int cells, std::vector<float>& verts, std::vector<std::pair<float,float>>& centroids )
{
    verts.clear(); centroids.clear();
    verts.reserve( static_cast<std::size_t>( cells ) * cells * 2 * 9 );
    auto tri = [&]( float ax, float ay, float bx, float by, float cx, float cy ) {
        verts.insert( verts.end(), { ax, ay, 0.f, bx, by, 0.f, cx, cy, 0.f } );
        centroids.emplace_back( ( ax + bx + cx ) / 3.f, ( ay + by + cy ) / 3.f );
    };
    for ( int j = 0; j < cells; ++j )
        for ( int i = 0; i < cells; ++i )
        {
            const float x0 = static_cast<float>( i ), x1 = x0 + 1.f;
            const float y0 = static_cast<float>( j ), y1 = y0 + 1.f;
            tri( x0, y0, x1, y0, x1, y1 );
            tri( x0, y0, x1, y1, x0, y1 );
        }
}
// Strip of n triangles in plane z=0 (for scene-size scaling).
static void makeStripVerts( std::size_t tris, std::vector<float>& verts )
{
    verts.clear();
    verts.reserve( tris * 9 );
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float x = static_cast<float>( i ) * 2.f;
        verts.insert( verts.end(), { x, 0.f, 0.f, x + 1.f, 0.f, 0.f, x + 0.5f, 1.f, 0.f } );
    }
}

static void benchInit( const std::string& outdir )
{
    Csv csv( outdir + "/init.csv", "kind,cycle,cuda_init_ms,optix_init_ms,device_ctx_ms,module_load_ms,pipeline_build_ms,detail_ms,notes" );
    for ( int cycle = 0; cycle < 5; ++cycle )
    {
        double modMs = 0, buildMs = 0;
        InitTimings it{};
        {
            RTContext ctx;
            it = ctx.initTimings();
            {
                RTPipeline pipe;
                pipe.loadModule( ctx, resolvePtxPath() );
                pipe.build( ctx );
                modMs   = pipe.moduleLoadMs();
                buildMs = pipe.buildMs();
            }
        }
        char line[512];
        std::snprintf( line, sizeof( line ), "context_cycle,%d,%.3f,%.3f,%.3f,%.3f,%.3f,0,cycle0 may include cold JIT disk cache", cycle,
                       it.cudaInitMs, it.optixInitMs, it.deviceContextMs, modMs, buildMs );
        csv.row( line );
        std::printf( "[init] cycle %d done\n", cycle );
    }
    {
        RTContext ctx;
        const auto t0 = std::chrono::steady_clock::now();
        RTBuffer buf( 64ull * 1024 * 1024 );
        const double allocMs = wallMs( t0 );
        const auto t1 = std::chrono::steady_clock::now();
        PinnedBuffer pin( 64ull * 1024 * 1024 );
        const double pinMs = wallMs( t1 );
        buf.fillZeroAsync( buf.capacity(), ctx.stream() );
        checkCuda( cudaStreamSynchronize( ctx.stream() ), "sync" );
        char line[256];
        std::snprintf( line, sizeof( line ), "alloc_first,0,0,0,0,0,0,%.3f,cudaMalloc 64MiB", allocMs );
        csv.row( line );
        std::snprintf( line, sizeof( line ), "alloc_pinned_first,0,0,0,0,0,0,%.3f,cudaMallocHost 64MiB", pinMs );
        csv.row( line );
    }
}

static void benchScene( RTContext& ctx, const std::string& outdir )
{
    Csv csv( outdir + "/scene.csv", "mode,triangles,instances,build_wall_ms,accel_gpu_ms,gas_bytes,ias_bytes,geometry_bytes,compact,notes" );
    const std::size_t sizes[] = { 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576 };
    std::vector<float> verts;
    for ( std::size_t n : sizes )
    {
        makeStripVerts( n, verts );
        for ( int c = 0; c < 2; ++c )
        {
            const bool compact = ( c == 1 );
            RTScene scene;
            scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, compact );
            char line[512];
            std::snprintf( line, sizeof( line ), "gas,%zu,1,%.3f,%.3f,%zu,%zu,%zu,%d,non-indexed strip", n,
                           scene.buildMs(), scene.accelBuildMs(), scene.gasBytes(), scene.iasBytes(),
                           scene.geometryBytes(), compact ? 1 : 0 );
            csv.row( line );
            std::printf( "[scene] tris=%zu compact=%d gas=%zuB build=%.1fms\n", n, compact ? 1 : 0, scene.gasBytes(), scene.buildMs() );
        }
    }
}

static void benchSceneInst( RTContext& ctx, const std::string& outdir )
{
    Csv csv( outdir + "/scene_inst.csv", "mode,triangles,instances,build_wall_ms,accel_gpu_ms,gas_bytes,ias_bytes,geometry_bytes,compact,notes" );
    const std::size_t sizes[] = { 1, 4, 16, 64, 256, 1024, 4096, 16384, 65536 };
    const float tri[9] = { 0,0,0, 1,0,0, 0,1,0 };
    for ( std::size_t n : sizes )
    {
        std::vector<InstanceSpec> specs( n );
        for ( std::size_t i = 0; i < n; ++i )
        {
            specs[i].translation[0] = static_cast<float>( i ) * 2.f;
            specs[i].id             = static_cast<std::uint32_t>( i );
        }
        RTScene scene;
        scene.buildInstances( ctx, tri, specs, true );
        char line[512];
        std::snprintf( line, sizeof( line ), "ias,1,%zu,%.3f,%.3f,%zu,%zu,%zu,1,single-tri instances", n,
                       scene.buildMs(), scene.accelBuildMs(), scene.gasBytes(), scene.iasBytes(),
                       scene.geometryBytes() );
        csv.row( line );
        std::printf( "[scene-inst] n=%zu ias=%zuB build=%.1fms\n", n, scene.iasBytes(), scene.buildMs() );
    }
}

static std::vector<RayInput> genRays( const char* workload, std::size_t batch,
                                      const std::vector<std::pair<float,float>>& centroids, float extent )
{
    std::vector<RayInput> rays;
    rays.reserve( batch );
    XorShift rng;
    rng.s = 0x1234567ull + batch * 2654435761ull;
    for ( std::size_t i = 0; i < batch; ++i )
    {
        if ( std::strcmp( workload, "coherent_hit" ) == 0 )
        {
            const auto& c = centroids[i % centroids.size()];
            rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, -1, 0.f, 100.f ) );
        }
        else if ( std::strcmp( workload, "coherent_miss" ) == 0 )
        {
            const auto& c = centroids[i % centroids.size()];
            rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, 1, 0.f, 100.f ) );
        }
        else if ( std::strcmp( workload, "mixed" ) == 0 )
        {
            const auto& c = centroids[i % centroids.size()];
            const float dz = ( i % 2 == 0 ) ? -1.f : 1.f;
            rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, dz, 0.f, 100.f ) );
        }
        else if ( std::strcmp( workload, "incoherent_hit" ) == 0 )
        {
            rays.push_back( RayInput::make( rng.uniform( 0.f, extent ), rng.uniform( 0.f, extent ), 3.f,
                                            0, 0, -1, 0.f, 100.f ) );
        }
        else // incoherent_random
        {
            const float ox = rng.uniform( -10.f, extent + 10.f );
            const float oy = rng.uniform( -10.f, extent + 10.f );
            const float oz = rng.uniform( -5.f, 10.f );
            float dx = rng.uniform( -1.f, 1.f ), dy = rng.uniform( -1.f, 1.f ), dz = rng.uniform( -1.f, 1.f );
            const float len = std::sqrt( dx*dx + dy*dy + dz*dz ) + 1e-9f;
            rays.push_back( RayInput::make( ox, oy, oz, dx/len, dy/len, dz/len, 0.f, 1000.f ) );
        }
    }
    return rays;
}

static void benchRays( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/rays.csv", "workload,batch,scene_tris,reps,host_submit_us_per_launch,gpu_ms_per_launch,ns_per_ray,rays_per_sec,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    const std::size_t sceneTris = scene.triangleCount();
    std::printf( "[rays] scene built: %zu tris (gas=%zuB)\n", sceneTris, scene.gasBytes() );

    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batches[] = { 1, 32, 128, 512, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304 };
    const char* workloads[] = { "coherent_hit", "coherent_miss", "mixed", "incoherent_hit", "incoherent_random" };
    std::vector<HitResult> results;

    for ( const char* wl : workloads )
    {
        for ( std::size_t batch : batches )
        {
            std::vector<RayInput> rays = genRays( wl, batch, centroids, static_cast<float>( cells ) );
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );

            std::uint64_t reps = static_cast<std::uint64_t>( std::ceil( 4000000.0 / static_cast<double>( batch ) ) );
            if ( reps < 3 ) reps = 3;
            if ( reps > 2000 ) reps = 2000;

            for ( int w = 0; w < 3; ++w )
                eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );

            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            const auto t0 = std::chrono::steady_clock::now();
            for ( std::uint64_t r = 0; r < reps; ++r )
                eng.launchBatch( scene.handle(), batch, stream );
            const double hostMs = wallMs( t0 );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );

            results.assign( batch, HitResult{} );
            eng.downloadResultsSync( results.data(), batch );
            std::size_t hits = 0;
            for ( const HitResult& h : results )
                hits += h.hit ? 1 : 0;
            const double gpuPerLaunch = loopMs / static_cast<double>( reps );
            const double nsPerRay     = gpuPerLaunch * 1e6 / static_cast<double>( batch );
            const double raysPerSec   = static_cast<double>( batch ) * reps / ( loopMs / 1000.0 );
            const double hitFrac      = static_cast<double>( hits ) / static_cast<double>( batch );

            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,%zu,%llu,%.3f,%.6f,%.3f,%.6g,%.4f,%s", wl, batch, sceneTris,
                           static_cast<unsigned long long>( reps ), hostMs * 1000.0 / reps, gpuPerLaunch, nsPerRay,
                           raysPerSec, hitFrac, "rays resident on GPU; upload excluded; loop events" );
            csv.row( line );
            std::printf( "[rays] %-18s batch=%8zu reps=%4llu gpu=%.4fms/launch %.3fns/ray hits=%.3f\n",
                         wl, batch, static_cast<unsigned long long>( reps ), gpuPerLaunch, nsPerRay, hitFrac );
        }
    }
}

static void benchLaunch( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/launch.csv", "mode,batch,reps,us_per_launch,notes" );
    const float tri[9] = { -1,-1,0, 1,-1,0, 0,1,0 };
    RTScene scene;
    scene.buildTriangles( ctx, tri, 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batches[] = { 1, 32, 128, 512, 1024, 4096 };
    std::vector<HitResult> out;

    for ( std::size_t batch : batches )
    {
        std::vector<RayInput> rays( batch, RayInput::make( 0, 0, 5, 0, 0, -1, 0.f, 100.f ) );
        eng.ensureRayCapacity( batch );
        eng.uploadRaysAsync( rays.data(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        out.assign( batch, HitResult{} );

        // submit-only (host wall until queue returns; no sync inside loop)
        {
            const std::uint64_t reps = 2000;
            const auto t0 = std::chrono::steady_clock::now();
            for ( std::uint64_t r = 0; r < reps; ++r )
                eng.launchBatch( scene.handle(), batch, stream );
            const double us = wallMs( t0 ) * 1000.0 / reps;
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            char line[384];
            std::snprintf( line, sizeof( line ), "submit_only,%zu,%llu,%.3f,host wall per optixLaunch (+params upload), enqueued", batch,
                           static_cast<unsigned long long>( reps ), us );
            csv.row( line );
        }
        // launch + stream sync per rep
        {
            const std::uint64_t reps = ( batch <= 32 ) ? 300 : 200;
            const auto t0 = std::chrono::steady_clock::now();
            for ( std::uint64_t r = 0; r < reps; ++r )
            {
                eng.launchBatch( scene.handle(), batch, stream );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
            }
            const double us = wallMs( t0 ) * 1000.0 / reps;
            char line[384];
            std::snprintf( line, sizeof( line ), "launch_sync,%zu,%llu,%.3f,single-triangle scene; sync after every launch",
                           batch, static_cast<unsigned long long>( reps ), us );
            csv.row( line );
        }
        // launch + sync + download per rep
        {
            const std::uint64_t reps = 100;
            const auto t0 = std::chrono::steady_clock::now();
            for ( std::uint64_t r = 0; r < reps; ++r )
            {
                eng.launchBatch( scene.handle(), batch, stream );
                eng.downloadResultsSync( out.data(), batch );
            }
            const double us = wallMs( t0 ) * 1000.0 / reps;
            char line[384];
            std::snprintf( line, sizeof( line ), "launch_sync_download,%zu,%llu,%.3f,downloadSync includes implicit sync",
                           batch, static_cast<unsigned long long>( reps ), us );
            csv.row( line );
        }
        std::printf( "[launch] batch=%zu done\n", batch );
    }
}

static double timedMemcpy( bool toDevice, bool pinned, std::size_t bytes, RTBuffer& dev, PinnedBuffer& pin,
                           std::vector<unsigned char>& page, CUstream stream )
{
    const void* hostPtr = pinned ? pin.data() : static_cast<const void*>( page.data() );
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
    checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
    checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
    if ( toDevice )
    {
        if ( pinned )
            dev.uploadAsync( hostPtr, bytes, stream );
        else
            checkCuda( cudaMemcpy( dev.data(), hostPtr, bytes, cudaMemcpyHostToDevice ), "cudaMemcpy H2D pageable" );
    }
    else
    {
        void* dst = pinned ? pin.data() : static_cast<void*>( page.data() );
        if ( pinned )
            dev.downloadAsync( dst, bytes, stream );
        else
            checkCuda( cudaMemcpy( dst, dev.data(), bytes, cudaMemcpyDeviceToHost ), "cudaMemcpy D2H pageable" );
    }
    checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
    checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
    float ms = 0.f;
    checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "cudaEventElapsedTime" );
    cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
    return ms;
}

static void benchTransfer( RTContext& ctx, const std::string& outdir )
{
    Csv csv( outdir + "/transfer.csv", "bytes,direction,memory,ms,MB_per_s,notes" );
    const CUstream stream = ctx.stream();
    const std::size_t sizes[] = { 4096, 65536, 1ull << 20, 4ull << 20, 16ull << 20, 64ull << 20 };
    RTBuffer dev( 64ull << 20 );
    PinnedBuffer pin( 64ull << 20 );
    std::vector<unsigned char> page( 64ull << 20, 0xAB );
    for ( std::size_t bytes : sizes )
    {
        struct Case { bool toDevice; bool pinned; const char* dir; const char* mem; };
        const Case cases[4] = { { true, false, "H2D", "pageable_sync" }, { true, true, "H2D", "pinned_async" },
                                { false, false, "D2H", "pageable_sync" }, { false, true, "D2H", "pinned_async" } };
        for ( const Case& c : cases )
        {
            double best = 1e30;
            for ( int rep = 0; rep < 5; ++rep )
            {
                const double ms = timedMemcpy( c.toDevice, c.pinned, bytes, dev, pin, page, stream );
                if ( ms < best ) best = ms;
            }
            const double mbps = bytes / ( best / 1000.0 ) / 1e6;
            char line[384];
            std::snprintf( line, sizeof( line ), "%zu,%s,%s,%.4f,%.1f,best of 5; reused buffers", bytes, c.dir, c.mem, best, mbps );
            csv.row( line );
        }
        std::printf( "[transfer] %zuB done\n", bytes );
    }
}

// ---- Phase-2 additions: profile target, streaming vs resident, minimal results ----

// Single-config launch loop for Nsight Compute targeting:
//   ncu --launch-skip 2 --launch-count 1 ... rtcc_bench profile1 <workload> <batch> [minimal]
// Skip 2 = the two warmup launches below; the profiled launch is a real timed rep.
static void benchProfile1( RTContext& ctx, RTPipeline& pipe, const char* workload, std::size_t batch, bool minimal )
{
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    std::vector<RayInput> rays = genRays( workload, batch, centroids, static_cast<float>( cells ) );
    eng.ensureRayCapacity( batch, minimal );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );
    const std::uint32_t flags = minimal ? kFlagMinimalResults : 0u;
    for ( int i = 0; i < 2; ++i )
        eng.launchBatch( scene.handle(), batch, stream, flags );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );
    for ( int i = 0; i < 10; ++i )
        eng.launchBatch( scene.handle(), batch, stream, flags );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );
    std::printf( "[profile1] workload=%s batch=%zu minimal=%d done (profile launch index 2)\n", workload, batch, minimal ? 1 : 0 );
}

// Resident (one buffer pair reused every rep) vs streaming (8 buffer pairs cycled,
// working set >> L2). This separates L2-resident bandwidth from DRAM bandwidth and
// explains implied-traffic numbers above the ~272 GB/s DRAM peak.
static void benchStream( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/stream.csv", "workload,batch,mode,reps,gpu_ms_per_launch,ns_per_ray,rays_per_sec,hit_frac,implied_GBps,result_bytes_per_ray,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_miss", 262144 }, { "coherent_miss", 4194304 },
                         { "coherent_hit", 1048576 }, { "coherent_hit", 4194304 },
                         { "incoherent_random", 1048576 } };
    const int K = 8;

    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        std::uint64_t reps = static_cast<std::uint64_t>( std::ceil( 4000000.0 / static_cast<double>( cfg.batch ) ) );
        if ( reps < 3 ) reps = 3;
        if ( reps > 2000 ) reps = 2000;
        std::vector<HitResult> results( cfg.batch );

        // resident
        {
            eng.ensureRayCapacity( cfg.batch );
            eng.uploadRaysAsync( rays.data(), cfg.batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            for ( int w = 0; w < 3; ++w ) eng.launchBatch( scene.handle(), cfg.batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( std::uint64_t r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), cfg.batch, stream );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            eng.downloadResultsSync( results.data(), cfg.batch );
            std::size_t hits = 0;
            for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
            const double rps = static_cast<double>( cfg.batch ) * reps / ( loopMs / 1000.0 );
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,resident,%llu,%.6f,%.3f,%.6g,%.4f,%.1f,32,single buffer pair reused; L2-warm across reps",
                           cfg.workload, cfg.batch, static_cast<unsigned long long>( reps ), loopMs / reps,
                           loopMs * 1e6 / cfg.batch / reps, rps, static_cast<double>( hits ) / cfg.batch, rps * 64 / 1e9 );
            csv.row( line );
        }
        // streaming across K buffer pairs
        {
            std::vector<RTBuffer> rayBufs( K ), resBufs( K );
            for ( int k = 0; k < K; ++k )
            {
                rayBufs[k].ensureCapacity( cfg.batch * sizeof( RayInput ) );
                rayBufs[k].uploadAsync( rays.data(), cfg.batch * sizeof( RayInput ), stream );
                resBufs[k].ensureCapacity( cfg.batch * sizeof( HitResult ) );
            }
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            auto launchK = [&]( int k ) {
                LaunchParams p{};
                p.handle  = static_cast<std::uint64_t>( scene.handle() );
                p.rays    = rayBufs[k].dataAs<RayInput>();
                p.results = resBufs[k].dataAs<HitResult>();
                pipe.launch( stream, p, static_cast<unsigned int>( cfg.batch ) );
            };
            for ( int k = 0; k < K; ++k ) launchK( k );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( std::uint64_t r = 0; r < reps; ++r ) launchK( static_cast<int>( r % K ) );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            resBufs[0].downloadSync( results.data(), cfg.batch * sizeof( HitResult ) );
            std::size_t hits = 0;
            for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
            const double rps = static_cast<double>( cfg.batch ) * reps / ( loopMs / 1000.0 );
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,streaming8,%llu,%.6f,%.3f,%.6g,%.4f,%.1f,32,8 buffer pairs cycled; working set >> L2",
                           cfg.workload, cfg.batch, static_cast<unsigned long long>( reps ), loopMs / reps,
                           loopMs * 1e6 / cfg.batch / reps, rps, static_cast<double>( hits ) / cfg.batch, rps * 64 / 1e9 );
            csv.row( line );
            std::printf( "[stream] %s batch=%zu done\n", cfg.workload, cfg.batch );
        }
    }
}

// Full (32 B) vs minimal (16 B) result modes on identical resident rays.
static void benchRaysMin( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/rays_min.csv", "workload,batch,mode,reps,gpu_ms_per_launch,ns_per_ray,rays_per_sec,hit_frac,mismatches_vs_full,implied_GBps,result_bytes_per_ray,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_miss", 262144 }, { "coherent_miss", 4194304 },
                         { "coherent_hit", 1048576 }, { "coherent_hit", 4194304 },
                         { "incoherent_random", 4194304 }, { "mixed", 1048576 } };

    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        std::uint64_t reps = static_cast<std::uint64_t>( std::ceil( 4000000.0 / static_cast<double>( cfg.batch ) ) );
        if ( reps < 3 ) reps = 3;
        if ( reps > 2000 ) reps = 2000;
        eng.ensureRayCapacity( cfg.batch );
        eng.uploadRaysAsync( rays.data(), cfg.batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );

        std::vector<HitResult> full( cfg.batch );
        std::vector<MinimalResult> mini( cfg.batch );
        double fullRps = 0, miniRps = 0;
        for ( int mode = 0; mode < 2; ++mode )
        {
            const std::uint32_t flags = mode == 1 ? kFlagMinimalResults : 0u;
            for ( int w = 0; w < 3; ++w ) eng.launchBatch( scene.handle(), cfg.batch, stream, flags );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( std::uint64_t r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), cfg.batch, stream, flags );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            const double rps = static_cast<double>( cfg.batch ) * reps / ( loopMs / 1000.0 );
            const std::size_t rbpr = mode == 1 ? 16 : 32;
            if ( mode == 0 )
            {
                fullRps = rps;
                eng.downloadResultsSync( full.data(), cfg.batch );
                std::size_t hits = 0;
                for ( const HitResult& h : full ) hits += h.hit ? 1 : 0;
                char line[640];
                std::snprintf( line, sizeof( line ), "%s,%zu,full,%llu,%.6f,%.3f,%.6g,%.4f,0,%.1f,%zu,32B results (hit,prim,inst,t,bary)",
                               cfg.workload, cfg.batch, static_cast<unsigned long long>( reps ), loopMs / reps,
                               loopMs * 1e6 / cfg.batch / reps, rps, static_cast<double>( hits ) / cfg.batch,
                               rps * ( 32 + rbpr ) / 1e9, rbpr );
                csv.row( line );
            }
            else
            {
                miniRps = rps;
                eng.downloadMinimalSync( mini.data(), cfg.batch );
                std::size_t mism = 0, hits = 0;
                for ( std::size_t i = 0; i < cfg.batch; ++i )
                {
                    hits += mini[i].hit ? 1 : 0;
                    if ( mini[i].hit != full[i].hit || mini[i].primId != full[i].primId ||
                         mini[i].instanceId != full[i].instanceId || mini[i].t != full[i].t )
                        ++mism;
                }
                char line[640];
                std::snprintf( line, sizeof( line ), "%s,%zu,minimal,%llu,%.6f,%.3f,%.6g,%.4f,%zu,%.1f,%zu,16B results (hit,prim,inst,t); speedup_vs_full=%.3fx",
                               cfg.workload, cfg.batch, static_cast<unsigned long long>( reps ), loopMs / reps,
                               loopMs * 1e6 / cfg.batch / reps, rps, static_cast<double>( hits ) / cfg.batch, mism,
                               rps * ( 32 + rbpr ) / 1e9, rbpr, fullRps > 0 ? rps / fullRps : 0.0 );
                csv.row( line );
            }
        }
        std::printf( "[raysmin] %s batch=%zu full=%.3g minimal=%.3g rays/s\n", cfg.workload, cfg.batch, fullRps, miniRps );
    }
}

// ---- Phase-2 additions: streams, overlap/double-buffer, CUDA graphs, scene scaling ----

static void benchStreams( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/streams.csv", "streams,total_rays,chunk_rays,workload,rounds,wall_ms_per_round,ns_per_ray_wall,hit_frac_stream0,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    struct Cfg { const char* workload; std::size_t total; int streams; };
    const Cfg cfgs[] = { { "coherent_hit", 1048576, 1 }, { "coherent_hit", 1048576, 2 }, { "coherent_hit", 1048576, 4 },
                         { "coherent_hit", 4194304, 1 }, { "coherent_hit", 4194304, 4 },
                         { "coherent_hit", 16384, 1 }, { "coherent_hit", 16384, 4 },
                         { "incoherent_random", 1048576, 1 }, { "incoherent_random", 1048576, 4 } };

    for ( const Cfg& cfg : cfgs )
    {
        const std::size_t chunk = cfg.total / cfg.streams;
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.total, centroids, static_cast<float>( cells ) );
        std::vector<cudaStream_t> streams( cfg.streams );
        std::vector<RTBuffer> rayBufs( cfg.streams ), resBufs( cfg.streams );
        for ( int s = 0; s < cfg.streams; ++s )
        {
            checkCuda( cudaStreamCreateWithFlags( &streams[s], cudaStreamNonBlocking ), "cudaStreamCreate" );
            rayBufs[s].ensureCapacity( chunk * sizeof( RayInput ) );
            rayBufs[s].uploadAsync( rays.data() + s * chunk, chunk * sizeof( RayInput ), streams[s] );
            resBufs[s].ensureCapacity( chunk * sizeof( HitResult ) );
        }
        for ( int s = 0; s < cfg.streams; ++s )
            checkCuda( cudaStreamSynchronize( streams[s] ), "cudaStreamSynchronize" );

        std::uint64_t rounds;
        if ( cfg.total <= 65536 )
            rounds = 100;
        else
            rounds = static_cast<std::uint64_t>( std::ceil( 4000000.0 / static_cast<double>( cfg.total ) ) );
        if ( rounds < 3 ) rounds = 3;

        auto launchS = [&]( int s ) {
            LaunchParams p{};
            p.handle  = static_cast<std::uint64_t>( scene.handle() );
            p.rays    = rayBufs[s].dataAs<RayInput>();
            p.results = resBufs[s].dataAs<HitResult>();
            pipe.launch( streams[s], p, static_cast<unsigned int>( chunk ) );
        };
        for ( int s = 0; s < cfg.streams; ++s ) launchS( s );
        for ( int s = 0; s < cfg.streams; ++s ) checkCuda( cudaStreamSynchronize( streams[s] ), "sync" );

        const auto t0 = std::chrono::steady_clock::now();
        for ( std::uint64_t r = 0; r < rounds; ++r )
            for ( int s = 0; s < cfg.streams; ++s )
                launchS( s );
        for ( int s = 0; s < cfg.streams; ++s )
            checkCuda( cudaStreamSynchronize( streams[s] ), "sync" );
        const double totalWallMs = wallMs( t0 );

        std::vector<HitResult> out( chunk );
        resBufs[0].downloadSync( out.data(), chunk * sizeof( HitResult ) );
        std::size_t hits = 0;
        for ( const HitResult& h : out ) hits += h.hit ? 1 : 0;

        char line[640];
        std::snprintf( line, sizeof( line ), "%d,%zu,%zu,%s,%llu,%.6f,%.3f,%.4f,wall incl final sync; per-stream buffers+params", cfg.streams,
                       cfg.total, chunk, cfg.workload, static_cast<unsigned long long>( rounds ), totalWallMs / rounds,
                       totalWallMs * 1e6 / static_cast<double>( cfg.total ) / rounds,
                       static_cast<double>( hits ) / static_cast<double>( chunk ) );
        csv.row( line );
        for ( int s = 0; s < cfg.streams; ++s ) cudaStreamDestroy( streams[s] );
        std::printf( "[streams] %s total=%zu S=%d wall/round=%.4fms\n", cfg.workload, cfg.total, cfg.streams, totalWallMs / rounds );
    }
}

static void benchOverlap( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/overlap.csv", "mode,batches,batch_rays,wall_ms_total,ms_per_batch,ns_per_ray_wall,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    const std::size_t batch = 65536;
    const int batches = 100;
    std::vector<RayInput> rays = genRays( "coherent_hit", batch, centroids, static_cast<float>( cells ) );
    RTBuffer rayBufs[2], resBufs[2];
    for ( int b = 0; b < 2; ++b )
    {
        rayBufs[b].ensureCapacity( batch * sizeof( RayInput ) );
        resBufs[b].ensureCapacity( batch * sizeof( HitResult ) );
    }
    auto paramsFor = [&]( int b ) {
        LaunchParams p{};
        p.handle  = static_cast<std::uint64_t>( scene.handle() );
        p.rays    = rayBufs[b].dataAs<RayInput>();
        p.results = resBufs[b].dataAs<HitResult>();
        return p;
    };

    // sequential: one stream, upload+launch back to back
    {
        const CUstream s0 = ctx.stream();
        const auto t0 = std::chrono::steady_clock::now();
        for ( int i = 0; i < batches; ++i )
        {
            rayBufs[0].uploadAsync( rays.data(), batch * sizeof( RayInput ), s0 );
            pipe.launch( s0, paramsFor( 0 ), static_cast<unsigned int>( batch ) );
        }
        checkCuda( cudaStreamSynchronize( s0 ), "sync" );
        const double wall = wallMs( t0 );
        std::vector<HitResult> out( batch );
        resBufs[0].downloadSync( out.data(), batch * sizeof( HitResult ) );
        std::size_t hits = 0;
        for ( const HitResult& h : out ) hits += h.hit ? 1 : 0;
        char line[640];
        std::snprintf( line, sizeof( line ), "sequential_1stream,%d,%zu,%.3f,%.4f,%.3f,%.4f,upload+launch same stream, no sync until end",
                       batches, batch, wall, wall / batches, wall * 1e6 / batches / batch,
                       static_cast<double>( hits ) / batch );
        csv.row( line );
    }
    // double-buffered: upload stream U + compute stream C, event-chained
    {
        cudaStream_t U = nullptr, C = nullptr;
        checkCuda( cudaStreamCreateWithFlags( &U, cudaStreamNonBlocking ), "cudaStreamCreate U" );
        checkCuda( cudaStreamCreateWithFlags( &C, cudaStreamNonBlocking ), "cudaStreamCreate C" );
        cudaEvent_t upEv[2] = { nullptr, nullptr }, compEv[2] = { nullptr, nullptr };
        for ( int b = 0; b < 2; ++b )
        {
            checkCuda( cudaEventCreateWithFlags( &upEv[b], cudaEventDisableTiming ), "cudaEventCreate" );
            checkCuda( cudaEventCreateWithFlags( &compEv[b], cudaEventDisableTiming ), "cudaEventCreate" );
        }
        const auto t0 = std::chrono::steady_clock::now();
        for ( int i = 0; i < batches; ++i )
        {
            const int b = i % 2;
            if ( i >= 2 )
                checkCuda( cudaStreamWaitEvent( U, compEv[b], 0 ), "cudaStreamWaitEvent(U<-compute)" );
            rayBufs[b].uploadAsync( rays.data(), batch * sizeof( RayInput ), U );
            checkCuda( cudaEventRecord( upEv[b], U ), "cudaEventRecord(up)" );
            checkCuda( cudaStreamWaitEvent( C, upEv[b], 0 ), "cudaStreamWaitEvent(C<-up)" );
            pipe.launch( C, paramsFor( b ), static_cast<unsigned int>( batch ) );
            checkCuda( cudaEventRecord( compEv[b], C ), "cudaEventRecord(comp)" );
        }
        checkCuda( cudaStreamSynchronize( U ), "sync U" );
        checkCuda( cudaStreamSynchronize( C ), "sync C" );
        const double wall = wallMs( t0 );
        std::vector<HitResult> out( batch );
        double hitFracSum = 0;
        for ( int b = 0; b < 2; ++b )
        {
            resBufs[b].downloadSync( out.data(), batch * sizeof( HitResult ) );
            std::size_t hits = 0;
            for ( const HitResult& h : out ) hits += h.hit ? 1 : 0;
            hitFracSum += static_cast<double>( hits ) / batch;
        }
        char line[640];
        std::snprintf( line, sizeof( line ), "doublebuf_2stream,%d,%zu,%.3f,%.4f,%.3f,%.4f,upload stream overlaps compute; buffers reused every 2 batches",
                       batches, batch, wall, wall / batches, wall * 1e6 / batches / batch, hitFracSum / 2.0 );
        csv.row( line );
        for ( int b = 0; b < 2; ++b ) { cudaEventDestroy( upEv[b] ); cudaEventDestroy( compEv[b] ); }
        cudaStreamDestroy( U );
        cudaStreamDestroy( C );
    }
}

static void benchGraph( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/graph.csv", "mode,batch,reps,ms_per_launch,rays_per_sec,hit_frac,status,detail" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 65536;
    const std::uint64_t reps = 200;
    std::vector<RayInput> rays = genRays( "coherent_hit", batch, centroids, static_cast<float>( cells ) );
    eng.ensureRayCapacity( batch );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    std::vector<HitResult> out( batch );
    auto countHits = [&]() {
        eng.downloadResultsSync( out.data(), batch );
        std::size_t hits = 0;
        for ( const HitResult& h : out ) hits += h.hit ? 1 : 0;
        return static_cast<double>( hits ) / batch;
    };
    auto timedLoop = [&]( bool useGraph, cudaGraphExec_t exec, cudaStream_t s ) {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, s ), "cudaEventRecord" );
        for ( std::uint64_t r = 0; r < reps; ++r )
        {
            if ( useGraph )
                checkCuda( cudaGraphLaunch( exec, s ), "cudaGraphLaunch" );
            else
                eng.launchBatch( scene.handle(), batch, s );
        }
        checkCuda( cudaEventRecord( e1, s ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float ms = 0.f;
        checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        return static_cast<double>( ms ) / reps;
    };

    for ( int w = 0; w < 3; ++w ) eng.launchBatch( scene.handle(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );
    const double directMs = timedLoop( false, nullptr, stream );
    {
        char line[640];
        std::snprintf( line, sizeof( line ), "direct,%zu,%llu,%.6f,%.6g,%.4f,ok,direct optixLaunch loop (params upload each)", batch,
                       static_cast<unsigned long long>( reps ), directMs, batch / ( directMs / 1000.0 ), countHits() );
        csv.row( line );
    }

    // CUDA Graph capture test on a dedicated stream.
    cudaStream_t cap = nullptr;
    checkCuda( cudaStreamCreateWithFlags( &cap, cudaStreamNonBlocking ), "cudaStreamCreate(cap)" );
    // Pre-touch this stream's params slot so no cudaMalloc happens during capture
    // (allocation is forbidden while capturing; that is an engine artifact, tested
    // separately from optixLaunch capture compatibility).
    eng.launchBatch( scene.handle(), batch, cap );
    checkCuda( cudaStreamSynchronize( cap ), "sync(cap pre-touch)" );
    std::string status = "ok", detail = "capture+instantiate+replay succeeded";
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const cudaError_t be = cudaStreamBeginCapture( cap, cudaStreamCaptureModeGlobal );
    if ( be != cudaSuccess )
    {
        status = "capture_begin_failed";
        detail = cudaGetErrorString( be );
    }
    else
    {
        try
        {
            eng.launchBatch( scene.handle(), batch, cap );
        }
        catch ( const std::exception& e )
        {
            status = "launch_during_capture_failed";
            detail = e.what();
        }
        const cudaError_t ee = cudaStreamEndCapture( cap, &graph );
        if ( status == "ok" && ee != cudaSuccess )
        {
            status = "end_capture_failed";
            detail = cudaGetErrorString( ee );
        }
        else if ( status == "ok" && graph )
        {
            if ( cudaGraphInstantiate( &exec, graph, nullptr, nullptr, 0 ) != cudaSuccess )
            {
                status = "instantiate_failed";
                detail = cudaGetErrorString( cudaGetLastError() );
            }
        }
    }
    if ( status == "ok" && exec )
    {
        for ( int w = 0; w < 3; ++w ) checkCuda( cudaGraphLaunch( exec, cap ), "cudaGraphLaunch warmup" );
        checkCuda( cudaStreamSynchronize( cap ), "sync" );
        const double graphMs = timedLoop( true, exec, cap );
        // results were written by graph replays into eng buffers; download via ctx stream after sync
        checkCuda( cudaStreamSynchronize( cap ), "sync" );
        const double hf = countHits();
        char line[640];
        std::snprintf( line, sizeof( line ), "graph_replay,%zu,%llu,%.6f,%.6g,%.4f,ok,replay of captured upload+optixLaunch; speedup_vs_direct=%.3fx",
                       batch, static_cast<unsigned long long>( reps ), graphMs, batch / ( graphMs / 1000.0 ), hf,
                       directMs > 0 ? directMs / graphMs : 0.0 );
        csv.row( line );
    }
    else
    {
        char line[1024];
        std::snprintf( line, sizeof( line ), "graph_replay,%zu,%llu,0,0,0,%s,%s", batch,
                       static_cast<unsigned long long>( reps ), status.c_str(), detail.c_str() );
        csv.row( line );
    }
    if ( exec ) cudaGraphExecDestroy( exec );
    if ( graph ) cudaGraphDestroy( graph );
    cudaStreamDestroy( cap );
    std::printf( "[graph] direct=%.4fms/launch status=%s\n", directMs, status.c_str() );
}

static void genRandomRaysLocal( std::size_t batch, float lo, float hi, float zlo, float zhi, std::vector<RayInput>& rays )
{
    rays.clear();
    rays.reserve( batch );
    XorShift rng;
    rng.s = 0xABCDEF1234567ull + batch;
    for ( std::size_t i = 0; i < batch; ++i )
    {
        float dx = rng.uniform( -1.f, 1.f ), dy = rng.uniform( -1.f, 1.f ), dz = rng.uniform( -1.f, 1.f );
        const float len = std::sqrt( dx*dx + dy*dy + dz*dz ) + 1e-9f;
        rays.push_back( RayInput::make( rng.uniform( lo, hi ), rng.uniform( lo, hi ), rng.uniform( zlo, zhi ),
                                        dx / len, dy / len, dz / len, 0.f, 1000.f ) );
    }
}

struct NamedScene
{
    const char*        kind;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids; // plane scenes: z=0 origins above
    std::vector<std::array<float,3>> normals;      // random soup only
    std::vector<InstanceSpec> specs;               // instanced only
    float              triVerts[9] = {};
    float              extent = 0;
    bool               instanced = false;
};

static void benchSceneScale( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/scene_scale.csv", "scene_kind,tris,instances,build_wall_ms,accel_gpu_ms,gas_bytes,ias_bytes,geometry_bytes,workload,batch,gpu_ms,ns_per_ray,rays_per_sec,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;

    std::vector<NamedScene> scenes;
    for ( int cells : { 8, 64, 256, 512 } )
    {
        NamedScene s;
        s.kind = "grid";
        makeGridVerts( cells, s.verts, s.centroids );
        s.extent = static_cast<float>( cells );
        scenes.push_back( std::move( s ) );
    }
    {   // clustered: 16 clusters x 4096 tris in z=0 plane
        NamedScene s;
        s.kind = "clustered16";
        s.extent = 220.f;
        const int per = 4096, clusters = 16;
        const int side = 64; // 64x64 tris per cluster
        for ( int c = 0; c < clusters; ++c )
        {
            const float ang = 6.2831853f * c / clusters;
            const float cx = 100.f * std::cos( ang ), cy = 100.f * std::sin( ang );
            for ( int j = 0; j < side; ++j )
                for ( int i = 0; i < side; ++i )
                {
                    const float x0 = cx + i * 0.1f, y0 = cy + j * 0.1f;
                    auto tri = [&]( float ax, float ay, float bx, float by, float cx2, float cy2 ) {
                        s.verts.insert( s.verts.end(), { ax, ay, 0.f, bx, by, 0.f, cx2, cy2, 0.f } );
                        s.centroids.emplace_back( ( ax + bx + cx2 ) / 3.f, ( ay + by + cy2 ) / 3.f );
                    };
                    tri( x0, y0, x0 + 0.1f, y0, x0 + 0.1f, y0 + 0.1f );
                    tri( x0, y0, x0 + 0.1f, y0 + 0.1f, x0, y0 + 0.1f );
                }
        }
        (void)per;
        scenes.push_back( std::move( s ) );
    }
    {   // random soup in [0,100]^3
        NamedScene s;
        s.kind    = "random_soup";
        s.extent  = 100.f;
        const std::size_t tris = 65536;
        XorShift rng;
        rng.s = 0x4242424242ull;
        s.verts.reserve( tris * 9 );
        s.normals.reserve( tris );
        for ( std::size_t i = 0; i < tris; ++i )
        {
            const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
            float v[3][3];
            for ( int k = 0; k < 3; ++k )
                for ( int a = 0; a < 3; ++a )
                    v[k][a] = ( a == 0 ? cx : a == 1 ? cy : cz ) + rng.uniform( -1.f, 1.f );
            const float e1[3] = { v[1][0]-v[0][0], v[1][1]-v[0][1], v[1][2]-v[0][2] };
            const float e2[3] = { v[2][0]-v[0][0], v[2][1]-v[0][1], v[2][2]-v[0][2] };
            float n[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            float len = std::sqrt( n[0]*n[0] + n[1]*n[1] + n[2]*n[2] );
            if ( len < 1e-9f ) { n[0] = 0; n[1] = 0; n[2] = 1; len = 1.f; }
            s.normals.push_back( { n[0] / len, n[1] / len, n[2] / len } );
            for ( int k = 0; k < 3; ++k )
                s.verts.insert( s.verts.end(), { v[k][0], v[k][1], v[k][2] } );
            s.centroids.emplace_back( ( v[0][0] + v[1][0] + v[2][0] ) / 3.f, ( v[0][1] + v[1][1] + v[2][1] ) / 3.f );
        }
        scenes.push_back( std::move( s ) );
    }
    {   // instanced: 65536 instances of one triangle on a 256x256 grid (spacing 2)
        NamedScene s;
        s.kind      = "instanced65k";
        s.instanced = true;
        s.extent    = 512.f;
        const float tri[9] = { 0,0,0, 1,0,0, 0,1,0 };
        std::memcpy( s.triVerts, tri, sizeof( tri ) );
        s.specs.reserve( 65536 );
        for ( int j = 0; j < 256; ++j )
            for ( int i = 0; i < 256; ++i )
            {
                InstanceSpec sp;
                sp.translation[0] = i * 2.f;
                sp.translation[1] = j * 2.f;
                sp.id             = static_cast<std::uint32_t>( j * 256 + i );
                s.specs.push_back( sp );
                s.centroids.emplace_back( i * 2.f + 1.f / 3.f, j * 2.f + 1.f / 3.f );
            }
        scenes.push_back( std::move( s ) );
    }

    std::vector<RayInput> rays;
    std::vector<HitResult> results( batch );
    for ( NamedScene& s : scenes )
    {
        RTScene scene;
        if ( s.instanced )
            scene.buildInstances( ctx, s.triVerts, s.specs, true );
        else
            scene.buildTriangles( ctx, s.verts.data(), s.verts.size() / 3, nullptr, 0, true );

        struct WL { const char* name; int kind; }; // 0=aimed(centroid), 1=incoherent_random
        const WL wls[2] = { { "aimed", 0 }, { "incoherent_random", 1 } };
        for ( const WL& wl : wls )
        {
            if ( wl.kind == 0 && std::strcmp( s.kind, "random_soup" ) == 0 )
            {
                rays.clear(); rays.reserve( batch );
                for ( std::size_t i = 0; i < batch; ++i )
                {
                    const std::size_t t = i % s.normals.size();
                    const float cx = s.centroids[t].first;
                    const float cy = s.centroids[t].second;
                    const float cz = ( s.verts[t * 9 + 2] + s.verts[t * 9 + 5] + s.verts[t * 9 + 8] ) / 3.f;
                    const auto& n = s.normals[t];
                    rays.push_back( RayInput::make( cx - n[0] * 5.f, cy - n[1] * 5.f, cz - n[2] * 5.f,
                                                    n[0], n[1], n[2], 0.f, 100.f ) );
                }
            }
            else if ( wl.kind == 0 )
            {
                rays.clear(); rays.reserve( batch );
                for ( std::size_t i = 0; i < batch; ++i )
                {
                    const auto& c = s.centroids[i % s.centroids.size()];
                    rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, -1, 0.f, 100.f ) );
                }
            }
            else
            {
                genRandomRaysLocal( batch, -10.f, s.extent + 10.f, -5.f, ( s.extent > 200.f ? 10.f : 110.f ), rays );
            }
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            const int reps = 3;
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            eng.downloadResultsSync( results.data(), batch );
            std::size_t hits = 0;
            for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
            const double perLaunch = loopMs / reps;
            const double rps = batch / ( perLaunch / 1000.0 );
            char line[768];
            std::snprintf( line, sizeof( line ), "%s,%zu,%zu,%.3f,%.3f,%zu,%zu,%zu,%s,%zu,%.6f,%.3f,%.6g,%.4f,batch resident; 3 reps events",
                           s.kind, scene.triangleCount(), scene.instanceCount(), scene.buildMs(), scene.accelBuildMs(),
                           scene.gasBytes(), scene.iasBytes(), scene.geometryBytes(), wl.name, batch, perLaunch,
                           perLaunch * 1e6 / batch, rps, static_cast<double>( hits ) / batch );
            csv.row( line );
            std::printf( "[scenescale] %-14s tris=%zu inst=%zu %s ns/ray=%.3f hit=%.3f\n", s.kind,
                         scene.triangleCount(), scene.instanceCount(), wl.name, perLaunch * 1e6 / batch,
                         static_cast<double>( hits ) / batch );
        }
    }
}

// ---- Extreme-opt iter1: GAS build-flag variants ----
static void benchBuildFlags( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/buildflags.csv", "scene_kind,tris,variant,build_wall_ms,accel_gpu_ms,gas_bytes,workload,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;

    struct SceneData
    {
        const char* kind;
        std::vector<float> verts;
        std::vector<std::pair<float,float>> centroids;
        std::vector<std::array<float,3>> normals;
        float extent = 0;
        bool randomSoup = false;
    };
    std::vector<SceneData> scenes;
    {
        SceneData s; s.kind = "grid512"; s.extent = 512.f;
        makeGridVerts( 512, s.verts, s.centroids );
        scenes.push_back( std::move( s ) );
    }
    {
        SceneData s; s.kind = "grid256_131k"; s.extent = 256.f;
        makeGridVerts( 256, s.verts, s.centroids );
        scenes.push_back( std::move( s ) );
    }
    {
        SceneData s; s.kind = "random_soup65k"; s.extent = 100.f; s.randomSoup = true;
        const std::size_t tris = 65536;
        XorShift rng; rng.s = 0x4242424242ull;
        s.verts.reserve( tris * 9 ); s.normals.reserve( tris );
        for ( std::size_t i = 0; i < tris; ++i )
        {
            const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
            float v[3][3];
            for ( int k = 0; k < 3; ++k )
                for ( int a = 0; a < 3; ++a )
                    v[k][a] = ( a == 0 ? cx : a == 1 ? cy : cz ) + rng.uniform( -1.f, 1.f );
            const float e1[3] = { v[1][0]-v[0][0], v[1][1]-v[0][1], v[1][2]-v[0][2] };
            const float e2[3] = { v[2][0]-v[0][0], v[2][1]-v[0][1], v[2][2]-v[0][2] };
            float n[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            float len = std::sqrt( n[0]*n[0] + n[1]*n[1] + n[2]*n[2] );
            if ( len < 1e-9f ) { n[0] = 0; n[1] = 0; n[2] = 1; len = 1.f; }
            s.normals.push_back( { n[0] / len, n[1] / len, n[2] / len } );
            for ( int k = 0; k < 3; ++k ) s.verts.insert( s.verts.end(), { v[k][0], v[k][1], v[k][2] } );
            s.centroids.emplace_back( ( v[0][0] + v[1][0] + v[2][0] ) / 3.f, ( v[0][1] + v[1][1] + v[2][1] ) / 3.f );
        }
        scenes.push_back( std::move( s ) );
    }

    struct Variant { const char* name; unsigned int flags; };
    const Variant variants[] = {
        { "default", 0u },
        { "fast_trace", OPTIX_BUILD_FLAG_PREFER_FAST_TRACE },
        { "fast_trace_randvert", OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_RANDOM_VERTEX_ACCESS },
        { "fast_build", OPTIX_BUILD_FLAG_PREFER_FAST_BUILD },
    };

    std::vector<RayInput> rays;
    std::vector<HitResult> results( batch );
    for ( SceneData& s : scenes )
    {
        for ( const Variant& var : variants )
        {
            RTScene scene;
            scene.buildTriangles( ctx, s.verts.data(), s.verts.size() / 3, nullptr, 0, true, var.flags );
            for ( int wl = 0; wl < 2; ++wl )
            {
                const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
                rays.clear(); rays.reserve( batch );
                if ( wl == 0 && s.randomSoup )
                {
                    for ( std::size_t i = 0; i < batch; ++i )
                    {
                        const std::size_t t = i % s.normals.size();
                        const float cz = ( s.verts[t * 9 + 2] + s.verts[t * 9 + 5] + s.verts[t * 9 + 8] ) / 3.f;
                        const auto& n = s.normals[t];
                        rays.push_back( RayInput::make( s.centroids[t].first - n[0] * 5.f, s.centroids[t].second - n[1] * 5.f,
                                                        cz - n[2] * 5.f, n[0], n[1], n[2], 0.f, 100.f ) );
                    }
                }
                else if ( wl == 0 )
                {
                    for ( std::size_t i = 0; i < batch; ++i )
                    {
                        const auto& c = s.centroids[i % s.centroids.size()];
                        rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, -1, 0.f, 100.f ) );
                    }
                }
                else
                {
                    genRandomRaysLocal( batch, -10.f, s.extent + 10.f, -5.f, s.randomSoup ? 110.f : 10.f, rays );
                }
                eng.ensureRayCapacity( batch );
                eng.uploadRaysAsync( rays.data(), batch, stream );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
                checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
                const int reps = 3;
                checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
                for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
                checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
                checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
                float loopMs = 0.f;
                checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
                cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
                eng.downloadResultsSync( results.data(), batch );
                std::size_t hits = 0;
                for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
                const double perLaunch = loopMs / reps;
                char line[768];
                std::snprintf( line, sizeof( line ), "%s,%zu,%s,%.3f,%.3f,%zu,%s,%zu,%.6f,%.3f,%.4f,compacted GAS",
                               s.kind, scene.triangleCount(), var.name, scene.buildMs(), scene.accelBuildMs(),
                               scene.gasBytes(), wlName, batch, perLaunch, perLaunch * 1e6 / batch,
                               static_cast<double>( hits ) / batch );
                csv.row( line );
                std::printf( "[buildflags] %-14s %-20s %-18s ns/ray=%.3f gas=%zuB build=%.2fms\n", s.kind, var.name, wlName,
                             perLaunch * 1e6 / batch, scene.gasBytes(), scene.buildMs() );
            }
        }
    }
}

// ---- Extreme-opt iter2: GAS-direct vs IAS traversal ----
static void benchGasDirect( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/gasdirect.csv", "scene_kind,tris,handle_type,workload,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    struct Cfg { const char* kind; int cells; };
    const Cfg cfgs[] = { { "grid256_131k", 256 }, { "grid512_524k", 512 } };
    std::vector<HitResult> results( batch );
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<float> verts;
        std::vector<std::pair<float,float>> centroids;
        makeGridVerts( cfg.cells, verts, centroids );
        RTScene scene;
        scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
            std::vector<RayInput> rays;
            if ( wl == 0 )
                rays = genRays( "coherent_hit", batch, centroids, static_cast<float>( cfg.cells ) );
            else
                genRandomRaysLocal( batch, -10.f, cfg.cells + 10.f, -5.f, 10.f, rays );
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );

            for ( int h = 0; h < 2; ++h )
            {
                const OptixTraversableHandle handle = h == 0 ? scene.handle() : scene.gasHandle();
                const char* hName = h == 0 ? "ias" : "gas_direct";
                for ( int w = 0; w < 2; ++w ) eng.launchBatch( handle, batch, stream );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
                checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
                checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
                for ( int r = 0; r < reps; ++r ) eng.launchBatch( handle, batch, stream );
                checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
                checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
                float loopMs = 0.f;
                checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
                cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
                eng.downloadResultsSync( results.data(), batch );
                std::size_t hits = 0;
                for ( const HitResult& hr : results ) hits += hr.hit ? 1 : 0;
                const double perLaunch = loopMs / reps;
                char line[640];
                std::snprintf( line, sizeof( line ), "%s,%zu,%s,%s,%zu,%.6f,%.3f,%.4f,10 reps events; same rays both handles",
                               cfg.kind, scene.triangleCount(), hName, wlName, batch, perLaunch,
                               perLaunch * 1e6 / batch, static_cast<double>( hits ) / batch );
                csv.row( line );
                std::printf( "[gasdirect] %s %s %-18s ns/ray=%.3f\n", cfg.kind, hName, wlName, perLaunch * 1e6 / batch );
            }
        }
    }
}

// ---- Extreme-opt iter3: hit-object raygen vs payload raygen ----
static void benchHitObj( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/hitobj.csv", "scene_kind,workload,mode,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,mismatches_vs_payload,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    struct SceneData { const char* kind; std::vector<float> verts; std::vector<std::pair<float,float>> centroids; std::vector<std::array<float,3>> normals; float extent = 0; bool randomSoup = false; };
    std::vector<SceneData> scenes;
    {
        SceneData s; s.kind = "grid256_131k"; s.extent = 256.f;
        makeGridVerts( 256, s.verts, s.centroids );
        scenes.push_back( std::move( s ) );
    }
    {
        SceneData s; s.kind = "random_soup65k"; s.extent = 100.f; s.randomSoup = true;
        const std::size_t tris = 65536;
        XorShift rng; rng.s = 0x4242424242ull;
        s.verts.reserve( tris * 9 ); s.normals.reserve( tris );
        for ( std::size_t i = 0; i < tris; ++i )
        {
            const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
            float v[3][3];
            for ( int k = 0; k < 3; ++k )
                for ( int a = 0; a < 3; ++a )
                    v[k][a] = ( a == 0 ? cx : a == 1 ? cy : cz ) + rng.uniform( -1.f, 1.f );
            const float e1[3] = { v[1][0]-v[0][0], v[1][1]-v[0][1], v[1][2]-v[0][2] };
            const float e2[3] = { v[2][0]-v[0][0], v[2][1]-v[0][1], v[2][2]-v[0][2] };
            float n[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            float len = std::sqrt( n[0]*n[0] + n[1]*n[1] + n[2]*n[2] );
            if ( len < 1e-9f ) { n[0] = 0; n[1] = 0; n[2] = 1; len = 1.f; }
            s.normals.push_back( { n[0] / len, n[1] / len, n[2] / len } );
            for ( int k = 0; k < 3; ++k ) s.verts.insert( s.verts.end(), { v[k][0], v[k][1], v[k][2] } );
            s.centroids.emplace_back( ( v[0][0] + v[1][0] + v[2][0] ) / 3.f, ( v[0][1] + v[1][1] + v[2][1] ) / 3.f );
        }
        scenes.push_back( std::move( s ) );
    }

    std::vector<RayInput> rays;
    std::vector<HitResult> fullRef( batch ), fullHO( batch );
    std::vector<MinimalResult> miniHO( batch );
    for ( SceneData& s : scenes )
    {
        RTScene scene;
        scene.buildTriangles( ctx, s.verts.data(), s.verts.size() / 3, nullptr, 0, true );
        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
            rays.clear(); rays.reserve( batch );
            if ( wl == 0 && s.randomSoup )
            {
                for ( std::size_t i = 0; i < batch; ++i )
                {
                    const std::size_t t = i % s.normals.size();
                    const float cz = ( s.verts[t * 9 + 2] + s.verts[t * 9 + 5] + s.verts[t * 9 + 8] ) / 3.f;
                    const auto& n = s.normals[t];
                    rays.push_back( RayInput::make( s.centroids[t].first - n[0] * 5.f, s.centroids[t].second - n[1] * 5.f,
                                                    cz - n[2] * 5.f, n[0], n[1], n[2], 0.f, 100.f ) );
                }
            }
            else if ( wl == 0 )
            {
                rays = genRays( "coherent_hit", batch, s.centroids, s.extent );
            }
            else
            {
                genRandomRaysLocal( batch, -10.f, s.extent + 10.f, -5.f, s.randomSoup ? 110.f : 10.f, rays );
            }
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );

            struct Mode { const char* name; std::uint32_t flags; };
            const Mode modes[3] = { { "payload_full", 0u }, { "hitobj_full", 4u }, { "hitobj_minimal", 5u } };
            for ( const Mode& m : modes )
            {
                for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream, m.flags );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
                checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
                checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
                for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream, m.flags );
                checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
                checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
                float loopMs = 0.f;
                checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
                cudaEventDestroy( e0 ); cudaEventDestroy( e1 );

                std::size_t mism = 0, hits = 0;
                if ( m.flags == 0u )
                {
                    eng.downloadResultsSync( fullRef.data(), batch );
                    for ( const HitResult& h : fullRef ) hits += h.hit ? 1 : 0;
                }
                else if ( m.flags == 4u )
                {
                    eng.downloadResultsSync( fullHO.data(), batch );
                    for ( std::size_t i = 0; i < batch; ++i )
                    {
                        hits += fullHO[i].hit ? 1 : 0;
                        if ( fullHO[i].hit != fullRef[i].hit || fullHO[i].primId != fullRef[i].primId ||
                             fullHO[i].instanceId != fullRef[i].instanceId || fullHO[i].t != fullRef[i].t ||
                             fullHO[i].baryU != fullRef[i].baryU || fullHO[i].baryV != fullRef[i].baryV )
                            ++mism;
                    }
                }
                else
                {
                    eng.downloadMinimalSync( miniHO.data(), batch );
                    for ( std::size_t i = 0; i < batch; ++i )
                    {
                        hits += miniHO[i].hit ? 1 : 0;
                        if ( miniHO[i].hit != fullRef[i].hit || miniHO[i].primId != fullRef[i].primId ||
                             miniHO[i].instanceId != fullRef[i].instanceId || miniHO[i].t != fullRef[i].t )
                            ++mism;
                    }
                }
                const double perLaunch = loopMs / reps;
                char line[640];
                std::snprintf( line, sizeof( line ), "%s,%s,%s,%zu,%.6f,%.3f,%.4f,%zu,10 reps events; no-payload hit-object trace",
                               s.kind, wlName, m.name, batch, perLaunch, perLaunch * 1e6 / batch,
                               static_cast<double>( hits ) / batch, mism );
                csv.row( line );
                std::printf( "[hitobj] %-14s %-18s %-14s ns/ray=%.3f mism=%zu\n", s.kind, wlName, m.name, perLaunch * 1e6 / batch, mism );
            }
        }
    }
}

// ---- Extreme-opt iter4: packed-8B results ----
static void benchPacked( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/packed.csv", "workload,batch,mode,gpu_ms_per_launch,ns_per_ray,rays_per_sec,hit_frac,mismatches_vs_full,implied_GBps,result_bytes_per_ray,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_miss", 4194304 }, { "coherent_hit", 4194304 },
                         { "incoherent_random", 4194304 }, { "coherent_hit", 1048576 } };
    std::vector<HitResult> fullRef;
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        eng.ensureRayCapacity( cfg.batch );
        eng.uploadRaysAsync( rays.data(), cfg.batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        const int reps = 5;
        struct Mode { const char* name; std::uint32_t flags; std::size_t rbpr; };
        const Mode modes[4] = { { "payload_full32", 0u, 32 }, { "payload_minimal16", 1u, 16 },
                                { "payload_packed8", 2u, 8 }, { "hitobj_packed8", 6u, 8 } };
        fullRef.assign( cfg.batch, HitResult{} );
        for ( const Mode& m : modes )
        {
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), cfg.batch, stream, m.flags );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), cfg.batch, stream, m.flags );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );

            std::size_t mism = 0, hits = 0;
            if ( m.flags == 0u )
            {
                eng.downloadResultsSync( fullRef.data(), cfg.batch );
                for ( const HitResult& h : fullRef ) hits += h.hit ? 1 : 0;
            }
            else if ( ( m.flags & 2u ) != 0u )
            {
                std::vector<Packed8Result> pk( cfg.batch );
                eng.downloadPackedSync( pk.data(), cfg.batch );
                for ( std::size_t i = 0; i < cfg.batch; ++i )
                {
                    const bool hit = pk[i].packed >> 31 != 0;
                    const std::uint32_t prim = pk[i].packed & 0x7FFFFFFFu;
                    hits += hit ? 1 : 0;
                    if ( hit != ( fullRef[i].hit != 0 ) || hit && ( prim != fullRef[i].primId || pk[i].t != fullRef[i].t ) )
                        ++mism;
                }
            }
            else
            {
                std::vector<MinimalResult> mini( cfg.batch );
                eng.downloadMinimalSync( mini.data(), cfg.batch );
                for ( std::size_t i = 0; i < cfg.batch; ++i )
                {
                    hits += mini[i].hit ? 1 : 0;
                    if ( mini[i].hit != fullRef[i].hit || mini[i].primId != fullRef[i].primId || mini[i].t != fullRef[i].t )
                        ++mism;
                }
            }
            const double perLaunch = loopMs / reps;
            const double rps = cfg.batch / ( perLaunch / 1000.0 );
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,%s,%.6f,%.3f,%.6g,%.4f,%zu,%.1f,%zu,packed8 drops instanceId+bary (flat-scene prim-only)",
                           cfg.workload, cfg.batch, m.name, perLaunch, perLaunch * 1e6 / cfg.batch, rps,
                           static_cast<double>( hits ) / cfg.batch, mism, rps * ( 32 + m.rbpr ) / 1e9, m.rbpr );
            csv.row( line );
            std::printf( "[packed] %-18s %-18s ns/ray=%.3f mism=%zu\n", cfg.workload, m.name, perLaunch * 1e6 / cfg.batch, mism );
        }
    }
}

// ---- Extreme-opt iter5: compact 24B rays; iter5b: end-to-end totals ----
static void benchCompactRays( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/compactrays.csv", "workload,batch,mode,gpu_ms_per_launch,ns_per_ray,hit_frac,mismatches_vs_full,implied_GBps,ray_bytes,result_bytes,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_miss", 4194304 }, { "coherent_hit", 4194304 }, { "coherent_hit", 1048576 } };
    std::vector<HitResult> fullRef;
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays32 = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        std::vector<PackedRay24> rays24( cfg.batch );
        for ( std::size_t i = 0; i < cfg.batch; ++i )
        {
            for ( int a = 0; a < 3; ++a ) { rays24[i].origin[a] = rays32[i].origin[a]; rays24[i].direction[a] = rays32[i].direction[a]; }
        }
        eng.ensureRayCapacity( cfg.batch );
        eng.uploadRaysAsync( rays32.data(), cfg.batch, stream );
        RTBuffer packedBuf;
        packedBuf.ensureCapacity( cfg.batch * sizeof( PackedRay24 ) );
        packedBuf.uploadAsync( rays24.data(), cfg.batch * sizeof( PackedRay24 ), stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        fullRef.assign( cfg.batch, HitResult{} );

        struct Mode { const char* name; std::uint32_t flags; std::size_t rayB; std::size_t resB; };
        const Mode modes[3] = { { "std32_minimal16", 1u, 32, 16 }, { "compact24_minimal16", 9u, 24, 16 }, { "compact24_packed8", 10u, 24, 8 } };
        for ( const Mode& m : modes )
        {
            auto launchMode = [&]() {
                LaunchParams p{};
                p.handle  = static_cast<std::uint64_t>( scene.handle() );
                p.rays    = ( m.flags & 8u ) ? reinterpret_cast<const RayInput*>( packedBuf.dataAs<PackedRay24>() )
                                                 : eng.rayDevicePtr();
                p.results = eng.resultDevicePtr();
                p.flags   = m.flags;
                pipe.launch( stream, p, static_cast<unsigned int>( cfg.batch ) );
            };
            const int reps = 5;
            for ( int w = 0; w < 2; ++w ) launchMode();
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( int r = 0; r < reps; ++r ) launchMode();
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );

            std::size_t mism = 0, hits = 0;
            if ( m.flags == 1u )
            {
                launchMode();
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                eng.downloadResultsSync( fullRef.data(), cfg.batch );
                // fullRef now holds the std32 launch in FULL 32B? No: flags=1 wrote minimal16!
                // Re-launch full mode below for the reference instead.
                LaunchParams p{};
                p.handle = static_cast<std::uint64_t>( scene.handle() ); p.rays = eng.rayDevicePtr();
                p.results = eng.resultDevicePtr(); p.flags = 0;
                pipe.launch( stream, p, static_cast<unsigned int>( cfg.batch ) );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                eng.downloadResultsSync( fullRef.data(), cfg.batch );
                for ( const HitResult& h : fullRef ) hits += h.hit ? 1 : 0;
            }
            else if ( ( m.flags & 2u ) != 0u )
            {
                std::vector<Packed8Result> pk( cfg.batch );
                launchMode();
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                eng.downloadPackedSync( pk.data(), cfg.batch );
                for ( std::size_t i = 0; i < cfg.batch; ++i )
                {
                    const bool hit = pk[i].packed >> 31 != 0;
                    hits += hit ? 1 : 0;
                    if ( hit != ( fullRef[i].hit != 0 ) || hit && ( ( pk[i].packed & 0x7FFFFFFFu ) != fullRef[i].primId || pk[i].t != fullRef[i].t ) )
                        ++mism;
                }
            }
            else
            {
                std::vector<MinimalResult> mini( cfg.batch );
                launchMode();
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                eng.downloadMinimalSync( mini.data(), cfg.batch );
                for ( std::size_t i = 0; i < cfg.batch; ++i )
                {
                    hits += mini[i].hit ? 1 : 0;
                    if ( mini[i].hit != fullRef[i].hit || mini[i].primId != fullRef[i].primId || mini[i].t != fullRef[i].t )
                        ++mism;
                }
            }
            const double perLaunch = loopMs / reps;
            const double rps = cfg.batch / ( perLaunch / 1000.0 );
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,%s,%.6f,%.3f,%.4f,%zu,%.1f,%zu,%zu,compact rays: tmin=0 tmax=inf in-kernel",
                           cfg.workload, cfg.batch, m.name, perLaunch, perLaunch * 1e6 / cfg.batch,
                           static_cast<double>( hits ) / cfg.batch, mism, rps * ( m.rayB + m.resB ) / 1e9, m.rayB, m.resB );
            csv.row( line );
            std::printf( "[compactrays] %-16s %-20s ns/ray=%.3f mism=%zu\n", cfg.workload, m.name, perLaunch * 1e6 / cfg.batch, mism );
        }
    }
}

static void benchE2E( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/e2e.csv", "workload,batch,mode,submit_ms,gpu_ms,download_ms,total_ms,primary_ms_per_1m_rays,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_hit", 1048576 }, { "incoherent_random", 1048576 }, { "coherent_miss", 4194304 } };
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        const int reps = 5;
        {
            std::vector<HitResult> out;
            BatchStats st{};
            for ( int r = 0; r < reps; ++r ) st = eng.executeSync( scene.handle(), rays, out );
            std::size_t hits = 0;
            for ( const auto& h : out ) hits += h.hit ? 1 : 0;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,full32,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,engine stats last of 5 executeSync (upload+launch+download)",
                           cfg.workload, cfg.batch, st.submitMs, st.gpuMs, st.downloadMs, st.totalMs,
                           st.totalMs * 1e6 / cfg.batch, static_cast<double>( hits ) / cfg.batch );
            csv.row( line );
        }
        {
            std::vector<MinimalResult> out;
            BatchStats st{};
            for ( int r = 0; r < reps; ++r ) st = eng.executeSyncMinimal( scene.handle(), rays, out );
            std::size_t hits = 0;
            for ( const auto& h : out ) hits += h.hit ? 1 : 0;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,minimal16,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,engine stats last of 5 executeSyncMinimal",
                           cfg.workload, cfg.batch, st.submitMs, st.gpuMs, st.downloadMs, st.totalMs,
                           st.totalMs * 1e6 / cfg.batch, static_cast<double>( hits ) / cfg.batch );
            csv.row( line );
        }
        {
            std::vector<Packed8Result> out;
            BatchStats st{};
            for ( int r = 0; r < reps; ++r ) st = eng.executeSyncPacked8( scene.handle(), rays, out );
            std::size_t hits = 0;
            for ( const auto& h : out ) hits += h.packed >> 31 ? 1 : 0;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,packed8,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,engine stats last of 5 executeSyncPacked8 (flat prim-only)",
                           cfg.workload, cfg.batch, st.submitMs, st.gpuMs, st.downloadMs, st.totalMs,
                           st.totalMs * 1e6 / cfg.batch, static_cast<double>( hits ) / cfg.batch );
            csv.row( line );
            std::printf( "[e2e] %s batch=%zu done\n", cfg.workload, cfg.batch );
        }
    }
}

// ---- Extreme-opt iter7: indexed vs soup geometry; iter8: ray sorting ----
static void benchIndexed( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/indexed.csv", "geometry_kind,tris,vertex_count,gas_bytes,geometry_bytes,workload,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;
    const int cells = 256;

    std::vector<float> soupVerts, idxVerts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, soupVerts, centroids );
    const int side = cells + 1;
    idxVerts.reserve( static_cast<std::size_t>( side ) * side * 3 );
    for ( int j = 0; j < side; ++j )
        for ( int i = 0; i < side; ++i )
            idxVerts.insert( idxVerts.end(), { static_cast<float>( i ), static_cast<float>( j ), 0.f } );
    std::vector<std::uint32_t> indices;
    indices.reserve( static_cast<std::size_t>( cells ) * cells * 6 );
    auto vid = [&]( int x, int y ) { return static_cast<std::uint32_t>( y * side + x ); };
    for ( int j = 0; j < cells; ++j )
        for ( int i = 0; i < cells; ++i )
        {
            const std::uint32_t a = vid( i, j ), b = vid( i + 1, j ), c = vid( i + 1, j + 1 ), d = vid( i, j + 1 );
            indices.insert( indices.end(), { a, b, c, a, c, d } );
        }

    struct G { const char* kind; bool indexed; };
    const G gs[2] = { { "soup", false }, { "indexed", true } };
    std::vector<HitResult> results( batch );
    for ( const G& g : gs )
    {
        RTScene scene;
        if ( g.indexed )
            scene.buildTriangles( ctx, idxVerts.data(), idxVerts.size() / 3, indices.data(), indices.size(), true );
        else
            scene.buildTriangles( ctx, soupVerts.data(), soupVerts.size() / 3, nullptr, 0, true );
        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
            std::vector<RayInput> rays;
            if ( wl == 0 )
                rays = genRays( "coherent_hit", batch, centroids, static_cast<float>( cells ) );
            else
                genRandomRaysLocal( batch, -10.f, cells + 10.f, -5.f, 10.f, rays );
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            eng.downloadResultsSync( results.data(), batch );
            std::size_t hits = 0;
            for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
            const double perLaunch = loopMs / reps;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,%zu,%zu,%zu,%s,%zu,%.6f,%.3f,%.4f,10 reps events; grid256 same triangles",
                           g.kind, scene.triangleCount(), g.indexed ? idxVerts.size() / 3 : soupVerts.size() / 3,
                           scene.gasBytes(), scene.geometryBytes(), wlName, batch, perLaunch, perLaunch * 1e6 / batch,
                           static_cast<double>( hits ) / batch );
            csv.row( line );
            std::printf( "[indexed] %-8s %-18s ns/ray=%.3f gas=%zuB geom=%zuB\n", g.kind, wlName, perLaunch * 1e6 / batch,
                         scene.gasBytes(), scene.geometryBytes() );
        }
    }
}

static void benchSorted( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/sorted.csv", "scene_kind,workload,order,batch,sort_host_ms,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    // random soup scene (same generator/seed as other modes)
    std::vector<float> verts;
    const std::size_t tris = 65536;
    XorShift rng; rng.s = 0x4242424242ull;
    verts.reserve( tris * 9 );
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );

    auto mortonKey = []( const RayInput& r ) {
        auto quant = []( float v, float lo, float hi ) {
            float t = ( v - lo ) / ( hi - lo );
            if ( t < 0.f ) t = 0.f;
            if ( t > 1.f ) t = 1.f;
            return static_cast<std::uint64_t>( t * 63.0f );
        };
        std::uint64_t x = quant( r.origin[0], -10.f, 110.f ), y = quant( r.origin[1], -10.f, 110.f ), z = quant( r.origin[2], -10.f, 110.f );
        std::uint64_t m = 0;
        for ( int b = 0; b < 6; ++b )
        {
            m |= ( ( x >> b ) & 1ull ) << ( 3 * b );
            m |= ( ( y >> b ) & 1ull ) << ( 3 * b + 1 );
            m |= ( ( z >> b ) & 1ull ) << ( 3 * b + 2 );
        }
        const std::uint64_t oct = static_cast<std::uint64_t>( ( r.direction[0] > 0 ? 4 : 0 ) | ( r.direction[1] > 0 ? 2 : 0 ) | ( r.direction[2] > 0 ? 1 : 0 ) );
        return ( oct << 18 ) | m;
    };

    std::vector<HitResult> results( batch );
    for ( int variant = 0; variant < 2; ++variant )
    {
        std::vector<RayInput> useRays = rays;
        double sortMs = 0.0;
        if ( variant == 1 )
        {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::pair<std::uint64_t, std::size_t>> keys;
            keys.reserve( batch );
            for ( std::size_t i = 0; i < batch; ++i ) keys.emplace_back( mortonKey( rays[i] ), i );
            std::sort( keys.begin(), keys.end() );
            std::vector<RayInput> sorted;
            sorted.reserve( batch );
            for ( auto& kv : keys ) sorted.push_back( rays[kv.second] );
            useRays = std::move( sorted );
            sortMs = wallMs( t0 );
        }
        eng.ensureRayCapacity( batch );
        eng.uploadRaysAsync( useRays.data(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        eng.downloadResultsSync( results.data(), batch );
        std::size_t hits = 0;
        for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
        const double perLaunch = loopMs / reps;
        char line[640];
        std::snprintf( line, sizeof( line ), "random_soup65k,incoherent_random,%s,%zu,%.3f,%.6f,%.3f,%.4f,same ray set; sorted=(dir octant, origin Morton)",
                       variant == 0 ? "original" : "sorted", batch, sortMs, perLaunch, perLaunch * 1e6 / batch,
                       static_cast<double>( hits ) / batch );
        csv.row( line );
        std::printf( "[sorted] variant=%d ns/ray=%.3f sort=%.1fms hits=%zu\n", variant, perLaunch * 1e6 / batch, sortMs, hits );
    }
}

// ---- Extreme-opt iter10: streaming cache hints; iter11: SER reorder ----
static void benchCacheSer( RTContext& ctx, RTPipeline& pipe, const std::string& outdir, bool serMode )
{
    Csv csv( outdir + ( serMode ? "/ser.csv" : "/cachehint.csv" ),
             "scene_kind,workload,mode,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,mismatches_vs_ref,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 4194304;
    const int reps = 5;

    // grid256 scene (coherent configs) + random soup (incoherent configs)
    struct SceneData { const char* kind; std::unique_ptr<RTScene> scene; std::vector<float> verts; std::vector<std::pair<float,float>> centroids; std::vector<std::array<float,3>> normals; bool randomSoup = false; };
    std::vector<SceneData> scenes;
    {
        SceneData s; s.kind = "grid256_131k";
        makeGridVerts( 256, s.verts, s.centroids );
        s.scene = std::make_unique<RTScene>();
        s.scene->buildTriangles( ctx, s.verts.data(), s.verts.size() / 3, nullptr, 0, true );
        scenes.push_back( std::move( s ) );
    }
    {
        SceneData s; s.kind = "random_soup65k"; s.randomSoup = true;
        const std::size_t tris = 65536;
        XorShift rng; rng.s = 0x4242424242ull;
        s.verts.reserve( tris * 9 ); s.normals.reserve( tris );
        for ( std::size_t i = 0; i < tris; ++i )
        {
            const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
            float v[3][3];
            for ( int k = 0; k < 3; ++k )
                for ( int a = 0; a < 3; ++a )
                    v[k][a] = ( a == 0 ? cx : a == 1 ? cy : cz ) + rng.uniform( -1.f, 1.f );
            const float e1[3] = { v[1][0]-v[0][0], v[1][1]-v[0][1], v[1][2]-v[0][2] };
            const float e2[3] = { v[2][0]-v[0][0], v[2][1]-v[0][1], v[2][2]-v[0][2] };
            float n[3] = { e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0] };
            float len = std::sqrt( n[0]*n[0] + n[1]*n[1] + n[2]*n[2] );
            if ( len < 1e-9f ) { n[0] = 0; n[1] = 0; n[2] = 1; len = 1.f; }
            s.normals.push_back( { n[0] / len, n[1] / len, n[2] / len } );
            for ( int k = 0; k < 3; ++k ) s.verts.insert( s.verts.end(), { v[k][0], v[k][1], v[k][2] } );
            s.centroids.emplace_back( ( v[0][0] + v[1][0] + v[2][0] ) / 3.f, ( v[0][1] + v[1][1] + v[2][1] ) / 3.f );
        }
        s.scene = std::make_unique<RTScene>();
        s.scene->buildTriangles( ctx, s.verts.data(), s.verts.size() / 3, nullptr, 0, true );
        scenes.push_back( std::move( s ) );
    }

    std::vector<RayInput> rays;
    std::vector<HitResult> fullRef( batch );
    for ( SceneData& s : scenes )
    {
        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
            rays.clear(); rays.reserve( batch );
            if ( wl == 0 && s.randomSoup )
            {
                for ( std::size_t i = 0; i < batch; ++i )
                {
                    const std::size_t t = i % s.normals.size();
                    const float cz = ( s.verts[t * 9 + 2] + s.verts[t * 9 + 5] + s.verts[t * 9 + 8] ) / 3.f;
                    const auto& n = s.normals[t];
                    rays.push_back( RayInput::make( s.centroids[t].first - n[0] * 5.f, s.centroids[t].second - n[1] * 5.f,
                                                    cz - n[2] * 5.f, n[0], n[1], n[2], 0.f, 100.f ) );
                }
            }
            else if ( wl == 0 )
            {
                rays = genRays( "coherent_hit", batch, s.centroids, 256.f );
            }
            else if ( s.randomSoup )
            {
                genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
            }
            else
            {
                genRays( "incoherent_random", batch, s.centroids, 256.f ).swap( rays );
            }
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );

            struct Mode { const char* name; std::uint32_t flags; };
            const Mode modes[4] = {
                { "std_minimal", 1u },
                { "streamcache_minimal", 1u | 32u },
                { "reorder_pre_minimal", 1u | 64u },
                { "reorder_post_minimal", 1u | 128u },
            };
            const int modeCount = serMode ? 4 : 2;
            for ( int mi = 0; mi < modeCount; ++mi )
            {
                const Mode& m = modes[serMode ? mi : ( mi == 0 ? 0 : 1 )];
                for ( int w = 0; w < 2; ++w ) eng.launchBatch( s.scene->handle(), batch, stream, m.flags );
                checkCuda( cudaStreamSynchronize( stream ), "sync" );
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
                checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
                checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
                for ( int r = 0; r < reps; ++r ) eng.launchBatch( s.scene->handle(), batch, stream, m.flags );
                checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
                checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
                float loopMs = 0.f;
                checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
                cudaEventDestroy( e0 ); cudaEventDestroy( e1 );

                std::size_t mism = 0, hits = 0;
                if ( std::strcmp( m.name, "std_minimal" ) == 0 )
                {
                    // reference: full-mode launch + download
                    eng.launchBatch( s.scene->handle(), batch, stream, 0u );
                    checkCuda( cudaStreamSynchronize( stream ), "sync" );
                    eng.downloadResultsSync( fullRef.data(), batch );
                    for ( const HitResult& h : fullRef ) hits += h.hit ? 1 : 0;
                }
                else
                {
                    std::vector<MinimalResult> mini( batch );
                    eng.downloadMinimalSync( mini.data(), batch );
                    for ( std::size_t i = 0; i < batch; ++i )
                    {
                        hits += mini[i].hit ? 1 : 0;
                        if ( mini[i].hit != fullRef[i].hit || mini[i].primId != fullRef[i].primId ||
                             mini[i].instanceId != fullRef[i].instanceId || mini[i].t != fullRef[i].t )
                            ++mism;
                    }
                }
                const double perLaunch = loopMs / reps;
                char line[640];
                std::snprintf( line, sizeof( line ), "%s,%s,%s,%zu,%.6f,%.3f,%.4f,%zu,5 reps events; minimal16 results",
                               s.kind, wlName, m.name, batch, perLaunch, perLaunch * 1e6 / batch,
                               static_cast<double>( hits ) / batch, mism );
                csv.row( line );
                std::printf( "[%s] %s %s %s ns/ray=%.3f mism=%zu\n", serMode ? "ser" : "cachehint", s.kind, wlName, m.name,
                             perLaunch * 1e6 / batch, mism );
            }
        }
    }
}

// ---- Extreme-opt iter12: triangle order for BVH locality; iter13: pinned e2e ----
static std::uint64_t morton3( float x, float y, float z, float lo, float hi )
{
    auto q = [&]( float v ) {
        float t = ( v - lo ) / ( hi - lo );
        t = t < 0.f ? 0.f : ( t > 1.f ? 1.f : t );
        return static_cast<std::uint64_t>( t * 1023.f );
    };
    std::uint64_t xs = q( x ), ys = q( y ), zs = q( z ), m = 0;
    for ( int b = 0; b < 10; ++b )
    {
        m |= ( ( xs >> b ) & 1ull ) << ( 3 * b );
        m |= ( ( ys >> b ) & 1ull ) << ( 3 * b + 1 );
        m |= ( ( zs >> b ) & 1ull ) << ( 3 * b + 2 );
    }
    return m;
}

static void benchTriOrder( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/triorder.csv", "order,tris,gas_bytes,build_wall_ms,workload,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    const std::size_t tris = 65536;
    std::vector<float> verts;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    std::vector<float> sortedVerts = verts;
    {
        std::vector<std::pair<std::uint64_t, std::size_t>> keys;
        keys.reserve( tris );
        for ( std::size_t i = 0; i < tris; ++i )
        {
            const float cx = ( verts[i*9+0] + verts[i*9+3] + verts[i*9+6] ) / 3.f;
            const float cy = ( verts[i*9+1] + verts[i*9+4] + verts[i*9+7] ) / 3.f;
            const float cz = ( verts[i*9+2] + verts[i*9+5] + verts[i*9+8] ) / 3.f;
            keys.emplace_back( morton3( cx, cy, cz, 0.f, 100.f ), i );
        }
        std::sort( keys.begin(), keys.end() );
        for ( std::size_t n = 0; n < tris; ++n )
            std::memcpy( &sortedVerts[n * 9], &verts[keys[n].second * 9], 9 * sizeof( float ) );
    }

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
    eng.ensureRayCapacity( batch );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    std::vector<HitResult> results( batch );
    for ( int v = 0; v < 2; ++v )
    {
        RTScene scene;
        const std::vector<float>& vv = v == 0 ? verts : sortedVerts;
        scene.buildTriangles( ctx, vv.data(), vv.size() / 3, nullptr, 0, true );
        for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        eng.downloadResultsSync( results.data(), batch );
        std::size_t hits = 0;
        for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
        const double perLaunch = loopMs / reps;
        char line[640];
        std::snprintf( line, sizeof( line ), "%s,%zu,%zu,%.3f,incoherent_random,%zu,%.6f,%.3f,%.4f,same triangles, order permuted by centroid Morton",
                       v == 0 ? "original" : "morton_sorted", tris, scene.gasBytes(), scene.buildMs(), batch, perLaunch,
                       perLaunch * 1e6 / batch, static_cast<double>( hits ) / batch );
        csv.row( line );
        std::printf( "[triorder] %s ns/ray=%.3f gas=%zuB\n", v == 0 ? "original" : "morton", perLaunch * 1e6 / batch, scene.gasBytes() );
    }
}

static void benchE2EPin( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/e2epin.csv", "workload,batch,path,total_ms,submit_ms,gpu_ms,download_ms,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );

    struct Cfg { const char* workload; std::size_t batch; };
    const Cfg cfgs[] = { { "coherent_hit", 1048576 }, { "coherent_miss", 4194304 }, { "incoherent_random", 1048576 } };
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<RayInput> rays = genRays( cfg.workload, cfg.batch, centroids, static_cast<float>( cells ) );
        const int reps = 5;
        // pageable reference (executeSyncPacked8)
        {
            std::vector<Packed8Result> out;
            BatchStats st{};
            for ( int r = 0; r < reps; ++r ) st = eng.executeSyncPacked8( scene.handle(), rays, out );
            std::size_t hits = 0;
            for ( const auto& h : out ) hits += h.packed >> 31 ? 1 : 0;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,pageable_executeSync,%.3f,%.3f,%.3f,%.3f,%.4f,last-rep engine stats (upload+launch+download)",
                           cfg.workload, cfg.batch, st.totalMs, st.submitMs, st.gpuMs, st.downloadMs,
                           static_cast<double>( hits ) / cfg.batch );
            csv.row( line );
        }
        // pinned source: submit() uploads async from pinned memory (true DMA, no staging)
        {
            PinnedBuffer pin( cfg.batch * sizeof( RayInput ) );
            std::memcpy( pin.data(), rays.data(), cfg.batch * sizeof( RayInput ) );
            std::vector<Packed8Result> out( cfg.batch );
            double tot = 0, sub = 0, gpu = 0, dl = 0;
            for ( int r = 0; r < reps; ++r )
            {
                const auto t0 = std::chrono::steady_clock::now();
                RayEngine::Submission s = eng.submit( scene.handle(), pin.dataAs<RayInput>(), cfg.batch, kFlagPacked8 );
                sub = eng.lastStats().submitMs;
                eng.wait( s );
                gpu = eng.lastStats().gpuMs;
                const auto td = std::chrono::steady_clock::now();
                eng.downloadPackedSync( out.data(), cfg.batch );
                dl = wallMs( td );
                tot = wallMs( t0 );
            }
            std::size_t hits = 0;
            for ( const auto& h : out ) hits += h.packed >> 31 ? 1 : 0;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%zu,pinned_submit,%.3f,%.3f,%.3f,%.3f,%.4f,last-rep stats; async DMA upload from pinned host rays",
                           cfg.workload, cfg.batch, tot, sub, gpu, dl, static_cast<double>( hits ) / cfg.batch );
            csv.row( line );
            std::printf( "[e2epin] %s batch=%zu done\n", cfg.workload, cfg.batch );
        }
    }
}

// ---- Extreme-opt iter14: GPU radix-sorted incoherent rays ----
static void benchGpuSort( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/gpusort.csv", "variant,batch,sort_total_ms,gpu_ms_per_launch,ns_per_ray,hit_frac,total_10_launches_ms,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    std::vector<float> verts;
    const std::size_t tris = 65536;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
    eng.ensureRayCapacity( batch );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    std::vector<HitResult> results( batch );
    auto timedLaunchLoop = [&]( const RayInput* rayPtr ) {
        auto launch = [&]() {
            LaunchParams p{};
            p.handle  = static_cast<std::uint64_t>( scene.handle() );
            p.rays    = rayPtr;
            p.results = eng.resultDevicePtr();
            pipe.launch( stream, p, static_cast<unsigned int>( batch ) );
        };
        for ( int w = 0; w < 2; ++w ) launch();
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) launch();
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        return loopMs / reps;
    };

    // unsorted
    double unsortedPer = timedLaunchLoop( eng.rayDevicePtr() );
    eng.downloadResultsSync( results.data(), batch );
    std::size_t hitsU = 0;
    for ( const HitResult& h : results ) hitsU += h.hit ? 1 : 0;
    {
        char line[640];
        std::snprintf( line, sizeof( line ), "unsorted,%zu,0,%.6f,%.3f,%.4f,%.3f,10-launch loop events; same ray set",
                       batch, unsortedPer, unsortedPer * 1e6 / batch, static_cast<double>( hitsU ) / batch, unsortedPer * reps );
        csv.row( line );
    }

    // GPU-sorted
    RTBuffer keyBuf, idxBuf, tempBuf, sortedBuf;
    keyBuf.ensureCapacity( batch * sizeof( std::uint64_t ) );
    idxBuf.ensureCapacity( batch * sizeof( std::uint32_t ) );
    tempBuf.ensureCapacity( gpuRadixSortTempBytes( static_cast<int>( batch ) ) );
    sortedBuf.ensureCapacity( batch * sizeof( RayInput ) );
    double sortMs = 0.0;
    {
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        gpuComputeRayKeys( eng.rayDevicePtr(), keyBuf.dataAs<std::uint64_t>(), idxBuf.dataAs<std::uint32_t>(),
                           static_cast<int>( batch ), stream );
        gpuRadixSortPairs( keyBuf.dataAs<std::uint64_t>(), idxBuf.dataAs<std::uint32_t>(), tempBuf.data(), tempBuf.capacity(),
                           static_cast<int>( batch ), stream );
        gpuGatherRays( eng.rayDevicePtr(), idxBuf.dataAs<std::uint32_t>(), sortedBuf.dataAs<RayInput>(),
                       static_cast<int>( batch ), stream );
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float ms = 0.f;
        checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        sortMs = ms;
    }
    double sortedPer = timedLaunchLoop( sortedBuf.dataAs<RayInput>() );
    eng.downloadResultsSync( results.data(), batch );
    std::size_t hitsS = 0;
    for ( const HitResult& h : results ) hitsS += h.hit ? 1 : 0;
    {
        char line[640];
        std::snprintf( line, sizeof( line ), "gpu_sorted,%zu,%.3f,%.6f,%.3f,%.4f,%.3f,sort=keygen+cub radix+gather (events); total10=sort+10 launches",
                       batch, sortMs, sortedPer, sortedPer * 1e6 / batch, static_cast<double>( hitsS ) / batch,
                       sortMs + sortedPer * reps );
        csv.row( line );
        std::printf( "[gpusort] unsorted=%.3f ns/ray | sorted=%.3f ns/ray sort=%.3fms hits %zu/%zu\n",
                     unsortedPer * 1e6 / batch, sortedPer * 1e6 / batch, sortMs, hitsU, hitsS );
    }
}

// ---- Extreme-opt iter14b: engine-level sorted execution e2e ----
static void benchSortedE2E( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/sortede2e.csv", "scene_kind,batch,mode,wall_ms_per_query,submit_ms,gpu_ms,download_ms,hit_frac,mismatches_vs_unsorted,notes" );
    RayEngine eng( ctx, pipe );
    const std::size_t batch = 1048576;
    const int reps = 5;

    std::vector<float> verts;
    const std::size_t tris = 65536;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );

    std::vector<HitResult> refOut, sortedOut;
    BatchStats stU{}, stS{};
    double wallU = 0, wallS = 0;
    {
        const auto t0 = std::chrono::steady_clock::now();
        for ( int r = 0; r < reps; ++r ) stU = eng.executeSync( scene.handle(), rays, refOut );
        wallU = wallMs( t0 ) / reps;
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        for ( int r = 0; r < reps; ++r ) stS = eng.executeSyncSorted( scene.handle(), rays, sortedOut );
        wallS = wallMs( t0 ) / reps;
    }
    std::size_t mism = 0, hits = 0;
    for ( std::size_t i = 0; i < batch; ++i )
    {
        hits += refOut[i].hit ? 1 : 0;
        if ( sortedOut[i].hit != refOut[i].hit || sortedOut[i].primId != refOut[i].primId ||
             sortedOut[i].instanceId != refOut[i].instanceId || sortedOut[i].t != refOut[i].t ||
             sortedOut[i].baryU != refOut[i].baryU || sortedOut[i].baryV != refOut[i].baryV )
            ++mism;
    }
    {
        char line[640];
        std::snprintf( line, sizeof( line ), "random_soup65k,%zu,unsorted,%.3f,%.3f,%.3f,%.3f,%.4f,0,mean wall over 5; engine stats last rep", batch,
                       wallU, stU.submitMs, stU.gpuMs, stU.downloadMs, static_cast<double>( hits ) / batch );
        csv.row( line );
    }
    {
        char line[640];
        std::snprintf( line, sizeof( line ), "random_soup65k,%zu,gpu_sorted,%.3f,%.3f,%.3f,%.3f,%.4f,%zu,mean wall over 5; sort+launch+unpermute on GPU; results identical per ray",
                       batch, wallS, stS.submitMs, stS.gpuMs, stS.downloadMs, static_cast<double>( hits ) / batch, mism );
        csv.row( line );
        std::printf( "[sortede2e] unsorted wall=%.3fms sorted wall=%.3fms mism=%zu\n", wallU, wallS, mism );
    }
}

// ---- Extreme-opt iter15: procedural (in-kernel generated) rays ----
static void benchProcedural( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/procedural.csv", "scene_kind,batch,mode,gpu_ms_per_launch,ns_per_ray,hit_frac,implied_GBps,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 4194304;
    const int reps = 5;

    std::vector<float> verts;
    const std::size_t tris = 65536;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    // host-generated reference rays (same distribution family as procedural kernel)
    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
    std::vector<PackedRay24> rays24( batch );
    for ( std::size_t i = 0; i < batch; ++i )
        for ( int a = 0; a < 3; ++a ) { rays24[i].origin[a] = rays[i].origin[a]; rays24[i].direction[a] = rays[i].direction[a]; }
    eng.ensureRayCapacity( batch );
    RTBuffer packedBuf;
    packedBuf.ensureCapacity( batch * sizeof( PackedRay24 ) );
    packedBuf.uploadAsync( rays24.data(), batch * sizeof( PackedRay24 ), stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    struct Mode { const char* name; std::uint32_t flags; std::size_t rayB; std::size_t resB; bool procedural; };
    const Mode modes[3] = { { "compact24_packed8", 8u | 2u, 24, 8, false },
                            { "procedural_packed8", 256u | 2u, 0, 8, true },
                            { "procedural_full32", 256u, 0, 32, true } };
    std::vector<Packed8Result> pk( batch );
    std::vector<HitResult> full( batch );
    for ( const Mode& m : modes )
    {
        auto launch = [&]() {
            LaunchParams p{};
            p.handle   = static_cast<std::uint64_t>( scene.handle() );
            p.rays     = m.procedural ? nullptr : reinterpret_cast<const RayInput*>( packedBuf.dataAs<PackedRay24>() );
            p.results  = eng.resultDevicePtr();
            p.flags    = m.flags;
            p.reserved = 12345u; // procedural seed
            pipe.launch( stream, p, static_cast<unsigned int>( batch ) );
        };
        for ( int w = 0; w < 2; ++w ) launch();
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) launch();
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        std::size_t hits = 0;
        if ( m.resB == 8 )
        {
            eng.downloadPackedSync( pk.data(), batch );
            for ( const auto& q : pk ) hits += q.packed >> 31 ? 1 : 0;
        }
        else
        {
            eng.downloadResultsSync( full.data(), batch );
            for ( const auto& h : full ) hits += h.hit ? 1 : 0;
        }
        const double perLaunch = loopMs / reps;
        const double rps = batch / ( perLaunch / 1000.0 );
        char line[640];
        std::snprintf( line, sizeof( line ), "random_soup65k,%zu,%s,%.6f,%.3f,%.4f,%.1f,procedural rays generated in-kernel from idx+seed (splitmix64); distribution-matched, different instances",
                       batch, m.name, perLaunch, perLaunch * 1e6 / batch, static_cast<double>( hits ) / batch,
                       rps * ( m.rayB + m.resB ) / 1e9 );
        csv.row( line );
        std::printf( "[procedural] %-22s ns/ray=%.3f hit=%.4f\n", m.name, perLaunch * 1e6 / batch,
                     static_cast<double>( hits ) / batch );
    }
}

// ---- v0.4 combined pipeline: compact24 + packed8 + pinned + double buffering ----
static void benchCombo( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/combo.csv", "workload,variant,batches,batch_rays,wall_ms_total,ms_per_batch,ns_per_ray_wall,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream0 = ctx.stream();

    const std::size_t batch = 65536;
    const int batches = 100;

    struct Variant { const char* name; int kind; }; // 0=seq pageable full,1=seq pageable packed8,2=seq pinned compact+packed,3=combo doublebuf
    const Variant variants[4] = { { "seq_pageable_full32", 0 }, { "seq_pageable_packed8", 1 },
                                  { "seq_pinned_compact_packed8", 2 }, { "combo_pinned_dbuf_compact_packed8", 3 } };

    for ( int wl = 0; wl < 2; ++wl )
    {
        const char* wlName = wl == 0 ? "coherent_hit" : "coherent_miss";
        std::vector<RayInput> rays32 = genRays( wlName, batch, centroids, static_cast<float>( cells ) );
        std::vector<PackedRay24> rays24( batch );
        for ( std::size_t i = 0; i < batch; ++i )
            for ( int a = 0; a < 3; ++a ) { rays24[i].origin[a] = rays32[i].origin[a]; rays24[i].direction[a] = rays32[i].direction[a]; }
        PinnedBuffer pin24( batch * sizeof( PackedRay24 ) );
        std::memcpy( pin24.data(), rays24.data(), batch * sizeof( PackedRay24 ) );

        for ( const Variant& var : variants )
        {
            const bool compact = var.kind >= 2;
            const bool packed = var.kind == 1 || var.kind >= 2;
            const std::size_t rayBytes = compact ? sizeof( PackedRay24 ) : sizeof( RayInput );
            const std::size_t resBytes = packed ? sizeof( Packed8Result ) : sizeof( HitResult );

            RTBuffer rayBufs[2], resBufs[2];
            for ( int b = 0; b < 2; ++b )
            {
                rayBufs[b].ensureCapacity( batch * rayBytes );
                resBufs[b].ensureCapacity( batch * resBytes );
            }
            auto paramsFor = [&]( int b ) {
                LaunchParams p{};
                p.handle  = static_cast<std::uint64_t>( scene.handle() );
                p.rays    = reinterpret_cast<const RayInput*>( rayBufs[b].data() );
                p.results = reinterpret_cast<HitResult*>( resBufs[b].data() );
                p.flags   = ( compact ? static_cast<std::uint32_t>( kFlagCompactRays ) : 0u ) |
                            ( packed ? static_cast<std::uint32_t>( kFlagPacked8 ) : 0u );
                return p;
            };

            double wall = 0.0;
            if ( var.kind == 3 )
            {
                cudaStream_t U = nullptr, C = nullptr;
                checkCuda( cudaStreamCreateWithFlags( &U, cudaStreamNonBlocking ), "cudaStreamCreate U" );
                checkCuda( cudaStreamCreateWithFlags( &C, cudaStreamNonBlocking ), "cudaStreamCreate C" );
                cudaEvent_t upEv[2] = { nullptr, nullptr }, compEv[2] = { nullptr, nullptr };
                for ( int b = 0; b < 2; ++b )
                {
                    checkCuda( cudaEventCreateWithFlags( &upEv[b], cudaEventDisableTiming ), "cudaEventCreate" );
                    checkCuda( cudaEventCreateWithFlags( &compEv[b], cudaEventDisableTiming ), "cudaEventCreate" );
                }
                const auto t0 = std::chrono::steady_clock::now();
                for ( int i = 0; i < batches; ++i )
                {
                    const int b = i % 2;
                    if ( i >= 2 )
                        checkCuda( cudaStreamWaitEvent( U, compEv[b], 0 ), "wait U<-comp" );
                    rayBufs[b].uploadAsync( pin24.data(), batch * rayBytes, U );
                    checkCuda( cudaEventRecord( upEv[b], U ), "record up" );
                    checkCuda( cudaStreamWaitEvent( C, upEv[b], 0 ), "wait C<-up" );
                    pipe.launch( C, paramsFor( b ), static_cast<unsigned int>( batch ) );
                    checkCuda( cudaEventRecord( compEv[b], C ), "record comp" );
                }
                checkCuda( cudaStreamSynchronize( U ), "sync U" );
                checkCuda( cudaStreamSynchronize( C ), "sync C" );
                wall = wallMs( t0 );
                for ( int b = 0; b < 2; ++b ) { cudaEventDestroy( upEv[b] ); cudaEventDestroy( compEv[b] ); }
                cudaStreamDestroy( U );
                cudaStreamDestroy( C );
            }
            else
            {
                const void* hostPtr = compact ? pin24.data() : static_cast<const void*>( rays32.data() );
                const auto t0 = std::chrono::steady_clock::now();
                for ( int i = 0; i < batches; ++i )
                {
                    rayBufs[0].uploadAsync( hostPtr, batch * rayBytes, stream0 );
                    pipe.launch( stream0, paramsFor( 0 ), static_cast<unsigned int>( batch ) );
                }
                checkCuda( cudaStreamSynchronize( stream0 ), "sync" );
                wall = wallMs( t0 );
            }

            std::size_t hits = 0;
            if ( packed )
            {
                std::vector<Packed8Result> out( batch );
                resBufs[var.kind == 3 ? 1 : 0].downloadSync( out.data(), batch * sizeof( Packed8Result ) );
                for ( const auto& q : out ) hits += q.packed >> 31 ? 1 : 0;
            }
            else
            {
                std::vector<HitResult> out( batch );
                resBufs[0].downloadSync( out.data(), batch * sizeof( HitResult ) );
                for ( const auto& h : out ) hits += h.hit ? 1 : 0;
            }
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%s,%d,%zu,%.3f,%.4f,%.3f,%.4f,streaming batches; wall incl final sync",
                           wlName, var.name, batches, batch, wall, wall / batches, wall * 1e6 / batches / batch,
                           static_cast<double>( hits ) / batch );
            csv.row( line );
            std::printf( "[combo] %-16s %-32s wall=%.2fms hit=%.3f\n", wlName, var.name, wall, static_cast<double>( hits ) / batch );
        }
    }
}

// ---- v0.4 sort internals: stage costs, amortization, key variants ----
static void benchSortCost( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/sortcost.csv", "item,batch,ms_total,ms_per_op,ns_per_ray,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int n = static_cast<int>( batch );

    std::vector<float> verts;
    const std::size_t tris = 65536;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
    eng.ensureRayCapacity( batch );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    RTBuffer keyBuf, idxBuf, tmpBuf, sortedBuf;
    keyBuf.ensureCapacity( batch * sizeof( std::uint64_t ) );
    idxBuf.ensureCapacity( batch * sizeof( std::uint32_t ) );
    tmpBuf.ensureCapacity( gpuRadixSortTempBytes( n ) );
    sortedBuf.ensureCapacity( batch * sizeof( RayInput ) );

    auto timed = [&]( const char* name, int reps, const std::function<void()>& fn, const char* notes ) {
        fn();
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) fn();
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float ms = 0.f;
        checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        char line[640];
        std::snprintf( line, sizeof( line ), "%s,%zu,%.3f,%.4f,%.3f,%s", name, batch, ms, ms / reps, ms * 1e6 / reps / batch, notes );
        csv.row( line );
        std::printf( "[sortcost] %-28s %.4f ms/op\n", name, ms / reps );
        return ms / reps;
    };

    auto* keys = keyBuf.dataAs<std::uint64_t>();
    auto* idxp = idxBuf.dataAs<std::uint32_t>();
    auto keygen = [&]() { gpuComputeRayKeys( eng.rayDevicePtr(), keys, idxp, n, stream ); };
    timed( "stage_keygen", 10, keygen, "event loop; device-resident rays" );
    timed( "stage_sort_copyback", 5, [&]() { gpuRadixSortPairs( keys, idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream ); }, "old API incl copy-back" );
    timed( "stage_sort_nocopy", 5, [&]() { gpuRadixSortPairsNoCopy( keys, idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream ); }, "new API; result in alt buffers" );
    const std::uint32_t* altIdx = gpuSortAltIdx( tmpBuf.data(), n );
    timed( "stage_gather_rays", 10, [&]() { gpuGatherRays( eng.rayDevicePtr(), altIdx, sortedBuf.dataAs<RayInput>(), n, stream ); }, "32B/ray gather" );
    gpuComputeRayKeys32( eng.rayDevicePtr(), keyBuf.dataAs<std::uint32_t>(), idxp, n, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );
    timed( "stage_sort32_nocopy", 5, [&]() { gpuRadixSortPairs32NoCopy( keyBuf.dataAs<std::uint32_t>(), idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream ); }, "32-bit keys, no copyback" );
    timed( "stage_keygen32", 10, [&]() { gpuComputeRayKeys32( eng.rayDevicePtr(), keyBuf.dataAs<std::uint32_t>(), idxp, n, stream ); }, "u32 midpoint keygen" );

    auto launchSorted = [&]() {
        LaunchParams p{};
        p.handle  = static_cast<std::uint64_t>( scene.handle() );
        p.rays    = sortedBuf.dataAs<RayInput>();
        p.results = eng.resultDevicePtr();
        pipe.launch( stream, p, static_cast<unsigned int>( batch ) );
    };
    auto launchUnsorted = [&]() { eng.launchBatch( scene.handle(), batch, stream ); };

    timed( "seq_unsorted_10launches", 1, [&]() { for ( int i = 0; i < 10; ++i ) launchUnsorted(); }, "10 launches total in ms_total" );
    {
        keygen();
        gpuRadixSortPairsNoCopy( keys, idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream );
        gpuGatherRays( eng.rayDevicePtr(), altIdx, sortedBuf.dataAs<RayInput>(), n, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
    }
    timed( "seq_sorted_once_10launches", 1, [&]() { for ( int i = 0; i < 10; ++i ) launchSorted(); }, "excl one-time sort (see stages)" );
    timed( "seq_resort_each_10x", 1,
           [&]() {
               for ( int i = 0; i < 10; ++i )
               {
                   keygen();
                   gpuRadixSortPairsNoCopy( keys, idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream );
                   gpuGatherRays( eng.rayDevicePtr(), altIdx, sortedBuf.dataAs<RayInput>(), n, stream );
                   launchSorted();
               }
           },
           "10x (keygen+sort+gather+launch) total in ms_total" );
}

static void benchKeyVar( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/keyvar.csv", "variant,batch,sort_total_ms,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int n = static_cast<int>( batch );
    const int reps = 10;

    std::vector<float> verts;
    const std::size_t tris = 65536;
    verts.reserve( tris * 9 );
    XorShift rng; rng.s = 0x4242424242ull;
    for ( std::size_t i = 0; i < tris; ++i )
    {
        const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
        for ( int k = 0; k < 3; ++k )
            verts.insert( verts.end(), { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
    }
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<RayInput> rays;
    genRandomRaysLocal( batch, -10.f, 110.f, -5.f, 110.f, rays );
    eng.ensureRayCapacity( batch );
    eng.uploadRaysAsync( rays.data(), batch, stream );
    checkCuda( cudaStreamSynchronize( stream ), "sync" );

    RTBuffer keyBuf, idxBuf, tmpBuf, sortedBuf;
    keyBuf.ensureCapacity( batch * sizeof( std::uint64_t ) );
    idxBuf.ensureCapacity( batch * sizeof( std::uint32_t ) );
    tmpBuf.ensureCapacity( gpuRadixSortTempBytes( n ) );
    sortedBuf.ensureCapacity( batch * sizeof( RayInput ) );
    auto* keys = keyBuf.dataAs<std::uint64_t>();
    auto* idxp = idxBuf.dataAs<std::uint32_t>();
    const std::uint32_t* altIdx = gpuSortAltIdx( tmpBuf.data(), n );

    std::vector<HitResult> results( batch );
    struct V { const char* name; int variant; };
    const V vars[5] = { { "unsorted", -1 }, { "octant_morton_origin", 0 }, { "morton_origin_only", 1 },
                        { "octant_morton_midpoint", 2 }, { "aila_interleave_od", 3 } };
    for ( const V& v : vars )
    {
        double sortMs = 0.0;
        const RayInput* launchRays = eng.rayDevicePtr();
        if ( v.variant >= 0 )
        {
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            gpuComputeRayKeysVariant( eng.rayDevicePtr(), keys, idxp, n, v.variant, stream );
            gpuRadixSortPairsNoCopy( keys, idxp, tmpBuf.data(), tmpBuf.capacity(), n, stream );
            gpuGatherRays( eng.rayDevicePtr(), altIdx, sortedBuf.dataAs<RayInput>(), n, stream );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float ms = 0.f;
            checkCuda( cudaEventElapsedTime( &ms, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            sortMs = ms;
            launchRays = sortedBuf.dataAs<RayInput>();
        }
        auto launch = [&]() {
            LaunchParams p{};
            p.handle  = static_cast<std::uint64_t>( scene.handle() );
            p.rays    = launchRays;
            p.results = eng.resultDevicePtr();
            pipe.launch( stream, p, static_cast<unsigned int>( batch ) );
        };
        for ( int w = 0; w < 2; ++w ) launch();
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) launch();
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        eng.downloadResultsSync( results.data(), batch );
        std::size_t hits = 0;
        for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
        const double perLaunch = loopMs / reps;
        char line[640];
        std::snprintf( line, sizeof( line ), "%s,%zu,%.3f,%.6f,%.3f,%.4f,launch timed only; sort event-timed separately",
                       v.name, batch, sortMs, perLaunch, perLaunch * 1e6 / batch, static_cast<double>( hits ) / batch );
        csv.row( line );
        std::printf( "[keyvar] %-24s ns/ray=%.3f sort=%.3fms\n", v.name, perLaunch * 1e6 / batch, sortMs );
    }
}

// ---- v0.4 iter: L2 persistence windows + tmax shaping ----
static void benchL2Persist( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/l2persist.csv", "mode,workload,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;

    std::size_t maxPersist = 0;
    int         maxWindow  = 0;
    {
        int mp = 0;
        checkCuda( cudaDeviceGetAttribute( &mp, cudaDevAttrMaxPersistingL2CacheSize, 0 ), "cudaDevAttrMaxPersistingL2CacheSize" );
        maxPersist = static_cast<std::size_t>( mp );
    }
    checkCuda( cudaDeviceGetAttribute( &maxWindow, cudaDevAttrMaxAccessPolicyWindowSize, 0 ), "cudaDevAttrMaxAccessPolicyWindowSize" );
    std::printf( "[l2] persistingL2 current=%zuB maxWindow=%dB\n", maxPersist, maxWindow );

    const int cells = 512;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );

    std::vector<HitResult> results( batch );
    auto setWindow = [&]( const void* ptr, std::size_t bytes, float hitRatio ) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr        = const_cast<void*>( ptr );
        attr.accessPolicyWindow.num_bytes       = bytes;
        attr.accessPolicyWindow.hitRatio        = hitRatio;
        attr.accessPolicyWindow.hitProp         = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp        = cudaAccessPropertyNormal;
        checkCuda( cudaStreamSetAttribute( stream, cudaStreamAttributeAccessPolicyWindow, &attr ), "cudaStreamSetAttribute(window)" );
    };
    auto clearWindow = [&]() {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr  = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio  = 0.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
        checkCuda( cudaStreamSetAttribute( stream, cudaStreamAttributeAccessPolicyWindow, &attr ), "cudaStreamSetAttribute(clear)" );
    };

    struct Mode { const char* name; int kind; }; // 0 none, 1 gas, 2 gas+verts
    const Mode modes[3] = { { "none", 0 }, { "persist_gas", 1 }, { "persist_gas_verts", 2 } };
    for ( const Mode& m : modes )
    {
        checkCuda( cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize, m.kind == 0 ? 0 : maxPersist ), "cudaDeviceSetLimit" );
        checkCuda( cudaCtxResetPersistingL2Cache(), "cudaCtxResetPersistingL2Cache" );
        if ( m.kind >= 1 )
            setWindow( scene.gasDevicePtr(), scene.gasBytes(), 1.0f );
        if ( m.kind >= 2 )
        {
            // second window not supported simultaneously; gas window already covers
            // GAS only - for mode2 we instead widen: re-set window to vertex buffer
            // (single window per stream) and note it.
            setWindow( scene.vertexDevicePtr(), scene.geometryBytes(), 1.0f );
        }
        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "aimed" : "incoherent_random";
            std::vector<RayInput> rays;
            if ( wl == 0 )
                rays = genRays( "coherent_hit", batch, centroids, static_cast<float>( cells ) );
            else
                genRandomRaysLocal( batch, -10.f, cells + 10.f, -5.f, 10.f, rays );
            eng.ensureRayCapacity( batch );
            eng.uploadRaysAsync( rays.data(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaStreamSynchronize( stream ), "sync" );
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
            checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
            checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
            for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
            checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
            checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
            float loopMs = 0.f;
            checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
            cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
            eng.downloadResultsSync( results.data(), batch );
            std::size_t hits = 0;
            for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
            const double perLaunch = loopMs / reps;
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%s,%zu,%.6f,%.3f,%.4f,single access-policy window per stream; carveout=%zuB",
                           m.name, wlName, batch, perLaunch, perLaunch * 1e6 / batch,
                           static_cast<double>( hits ) / batch, m.kind == 0 ? std::size_t( 0 ) : maxPersist );
            csv.row( line );
            std::printf( "[l2] %-18s %-18s ns/ray=%.3f\n", m.name, wlName, perLaunch * 1e6 / batch );
        }
        clearWindow();
    }
    checkCuda( cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize, 0 ), "cudaDeviceSetLimit(restore)" );
    checkCuda( cudaCtxResetPersistingL2Cache(), "cudaCtxResetPersistingL2Cache(restore)" );
}

static void benchTmax( RTContext& ctx, RTPipeline& pipe, const std::string& outdir )
{
    Csv csv( outdir + "/tmax.csv", "tmax,batch,gpu_ms_per_launch,ns_per_ray,hit_frac,notes" );
    const int cells = 256;
    std::vector<float> verts;
    std::vector<std::pair<float,float>> centroids;
    makeGridVerts( cells, verts, centroids );
    RTScene scene;
    scene.buildTriangles( ctx, verts.data(), verts.size() / 3, nullptr, 0, true );
    RayEngine eng( ctx, pipe );
    const CUstream stream = ctx.stream();
    const std::size_t batch = 1048576;
    const int reps = 10;
    const float tmaxes[4] = { 3.5f, 10.0f, 100.0f, 1e30f };
    std::vector<HitResult> results( batch );
    for ( float tmax : tmaxes )
    {
        std::vector<RayInput> rays;
        rays.reserve( batch );
        for ( std::size_t i = 0; i < batch; ++i )
        {
            const auto& c = centroids[i % centroids.size()];
            rays.push_back( RayInput::make( c.first, c.second, 3.f, 0, 0, -1, 0.f, tmax ) );
        }
        eng.ensureRayCapacity( batch );
        eng.uploadRaysAsync( rays.data(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        for ( int w = 0; w < 2; ++w ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaStreamSynchronize( stream ), "sync" );
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        checkCuda( cudaEventCreate( &e0 ), "cudaEventCreate" );
        checkCuda( cudaEventCreate( &e1 ), "cudaEventCreate" );
        checkCuda( cudaEventRecord( e0, stream ), "cudaEventRecord" );
        for ( int r = 0; r < reps; ++r ) eng.launchBatch( scene.handle(), batch, stream );
        checkCuda( cudaEventRecord( e1, stream ), "cudaEventRecord" );
        checkCuda( cudaEventSynchronize( e1 ), "cudaEventSynchronize" );
        float loopMs = 0.f;
        checkCuda( cudaEventElapsedTime( &loopMs, e0, e1 ), "cudaEventElapsedTime" );
        cudaEventDestroy( e0 ); cudaEventDestroy( e1 );
        eng.downloadResultsSync( results.data(), batch );
        std::size_t hits = 0;
        for ( const HitResult& h : results ) hits += h.hit ? 1 : 0;
        const double perLaunch = loopMs / reps;
        char line[640];
        std::snprintf( line, sizeof( line ), "%g,%zu,%.6f,%.3f,%.4f,aimed hits at t=3; segment vs ray box tests",
                       static_cast<double>( tmax ), batch, perLaunch, perLaunch * 1e6 / batch,
                       static_cast<double>( hits ) / batch );
        csv.row( line );
        std::printf( "[tmax] tmax=%g ns/ray=%.3f hit=%.3f\n", static_cast<double>( tmax ), perLaunch * 1e6 / batch,
                     static_cast<double>( hits ) / batch );
    }
}

// ---- v0.4: workload-auto path validation ----
static void benchAutoPath( RTContext& ctx, const std::string& outdir )
{
    (void)ctx;
    Csv csv( outdir + "/autopath.csv", "scene_kind,workload,batch,path_chosen,wall_ms_per_query,submit_ms,gpu_ms,download_ms,hit_frac,mismatches,notes" );

    struct Cfg { const char* kind; bool soup; };
    const Cfg cfgs[2] = { { "grid256_131k", false }, { "random_soup65k", true } };
    for ( const Cfg& cfg : cfgs )
    {
        std::vector<std::array<float,3>> verts;
        std::vector<std::array<std::uint32_t,3>> tris;
        std::vector<std::pair<float,float>> centroids;
        if ( !cfg.soup )
        {
            std::vector<float> vflat;
            makeGridVerts( 256, vflat, centroids );
            for ( std::size_t i = 0; i + 2 < vflat.size(); i += 3 )
            {
                const std::uint32_t base = static_cast<std::uint32_t>( verts.size() );
                verts.push_back( { vflat[i], vflat[i+1], vflat[i+2] } );
                verts.push_back( { vflat[i+3], vflat[i+4], vflat[i+5] } );
                verts.push_back( { vflat[i+6], vflat[i+7], vflat[i+8] } );
                tris.push_back( { base, base + 1, base + 2 } );
            }
        }
        else
        {
            XorShift rng; rng.s = 0x4242424242ull;
            for ( std::size_t t = 0; t < 65536; ++t )
            {
                const float cx = rng.uniform( 0.f, 100.f ), cy = rng.uniform( 0.f, 100.f ), cz = rng.uniform( 0.f, 100.f );
                const std::uint32_t base = static_cast<std::uint32_t>( verts.size() );
                for ( int k = 0; k < 3; ++k )
                    verts.push_back( { cx + rng.uniform( -1.f, 1.f ), cy + rng.uniform( -1.f, 1.f ), cz + rng.uniform( -1.f, 1.f ) } );
                tris.push_back( { base, base + 1, base + 2 } );
                centroids.emplace_back( cx, cy );
            }
        }
        rtccq::SpatialQueryEngine engine;
        engine.buildScene( verts, tris );

        const std::size_t batch = 1048576;
        for ( int wl = 0; wl < 2; ++wl )
        {
            const char* wlName = wl == 0 ? "coherent_aimed" : "incoherent_random";
            std::vector<RayInput> rays;
            if ( wl == 0 )
                rays = genRays( "coherent_hit", batch, centroids, 256.f );
            else
                genRandomRaysLocal( batch, -10.f, cfg.soup ? 110.f : 266.f, -5.f, cfg.soup ? 110.f : 10.f, rays );

            const int reps = 5;
            std::vector<rtccq::QueryHit> refOut, autoOut;
            double wallRef = 0, wallAuto = 0;
            {
                const auto t0 = std::chrono::steady_clock::now();
                for ( int r = 0; r < reps; ++r ) refOut = engine.query( rays, rtccq::ResultMode::Full );
                wallRef = wallMs( t0 ) / reps;
            }
            rtccq::QueryTimings at{};
            const char* path = "?";
            {
                const auto t0 = std::chrono::steady_clock::now();
                for ( int r = 0; r < reps; ++r ) autoOut = engine.queryAuto( rays, rtccq::ResultMode::Full );
                wallAuto = wallMs( t0 ) / reps;
                at = engine.lastTimings();
                path = engine.lastPath();
            }
            std::size_t mism = 0, hits = 0;
            for ( std::size_t i = 0; i < batch; ++i )
            {
                hits += refOut[i].hit ? 1 : 0;
                if ( autoOut[i].hit != refOut[i].hit || autoOut[i].primId != refOut[i].primId ||
                     autoOut[i].instanceId != refOut[i].instanceId || autoOut[i].t != refOut[i].t ||
                     autoOut[i].baryU != refOut[i].baryU || autoOut[i].baryV != refOut[i].baryV )
                    ++mism;
            }
            char line[640];
            std::snprintf( line, sizeof( line ), "%s,%s,%zu,%s,%.3f,%.3f,%.3f,%.3f,%.4f,%zu,auto vs direct wall; L2 persist window active in engine",
                           cfg.kind, wlName, batch, path, wallAuto, at.submitMs, at.gpuMs, at.downloadMs,
                           static_cast<double>( hits ) / batch, mism );
            csv.row( line );
            std::printf( "[autopath] %-14s %-18s path=%s wall=%.3fms (direct=%.3fms) mism=%zu\n", cfg.kind, wlName, path, wallAuto, wallRef, mism );
        }
    }
}

int main( int argc, char** argv )
{
    const std::string mode   = argc > 1 ? argv[1] : "all";
    std::string       outdir = "results";
    for ( int i = 2; i + 1 < argc; ++i )
        if ( std::strcmp( argv[i], "--outdir" ) == 0 )
            outdir = argv[++i];
#ifdef _WIN32
    CreateDirectoryA( outdir.c_str(), nullptr );
#else
    std::system( ( "mkdir -p " + outdir ).c_str() );
#endif
    std::printf( "rtcc_bench mode=%s pid=%lu start=%s outdir=%s\n", mode.c_str(),
#ifdef _WIN32
                 static_cast<unsigned long>( GetCurrentProcessId() ),
#else
                 0ul,
#endif
                 nowIso().c_str(), outdir.c_str() );
    std::fflush( stdout );

    try
    {
        if ( mode == "init" || mode == "all" )
            benchInit( outdir );
        if ( mode != "init" )
        {
            RTContext ctx;
            RTPipeline pipe;
            pipe.loadModule( ctx, resolvePtxPath() );
            pipe.build( ctx );
            if ( mode == "scene" || mode == "all" )
                benchScene( ctx, outdir );
            if ( mode == "scene-inst" || mode == "all" )
                benchSceneInst( ctx, outdir );
            if ( mode == "rays" || mode == "all" )
                benchRays( ctx, pipe, outdir );
            if ( mode == "launch" || mode == "all" )
                benchLaunch( ctx, pipe, outdir );
            if ( mode == "transfer" || mode == "all" )
                benchTransfer( ctx, outdir );
            if ( mode == "profile1" )
            {
                const char* wl = argc > 2 ? argv[2] : "coherent_hit";
                const std::size_t batch =
                    argc > 3 ? static_cast<std::size_t>( std::strtoull( argv[3], nullptr, 10 ) ) : 1048576;
                const bool minimal = argc > 4 && std::strcmp( argv[4], "minimal" ) == 0;
                benchProfile1( ctx, pipe, wl, batch, minimal );
            }
            if ( mode == "stream" )
                benchStream( ctx, pipe, outdir );
            if ( mode == "raysmin" )
                benchRaysMin( ctx, pipe, outdir );
            if ( mode == "streams" )
                benchStreams( ctx, pipe, outdir );
            if ( mode == "overlap" )
                benchOverlap( ctx, pipe, outdir );
            if ( mode == "graph" )
                benchGraph( ctx, pipe, outdir );
            if ( mode == "scenescale" )
                benchSceneScale( ctx, pipe, outdir );
            if ( mode == "buildflags" )
                benchBuildFlags( ctx, pipe, outdir );
            if ( mode == "gasdirect" )
                benchGasDirect( ctx, pipe, outdir );
            if ( mode == "hitobj" )
                benchHitObj( ctx, pipe, outdir );
            if ( mode == "packed" )
                benchPacked( ctx, pipe, outdir );
            if ( mode == "compactrays" )
                benchCompactRays( ctx, pipe, outdir );
            if ( mode == "e2e" )
                benchE2E( ctx, pipe, outdir );
            if ( mode == "indexed" )
                benchIndexed( ctx, pipe, outdir );
            if ( mode == "sorted" )
                benchSorted( ctx, pipe, outdir );
            if ( mode == "cachehint" )
                benchCacheSer( ctx, pipe, outdir, false );
            if ( mode == "ser" )
                benchCacheSer( ctx, pipe, outdir, true );
            if ( mode == "triorder" )
                benchTriOrder( ctx, pipe, outdir );
            if ( mode == "e2epin" )
                benchE2EPin( ctx, pipe, outdir );
            if ( mode == "gpusort" )
                benchGpuSort( ctx, pipe, outdir );
            if ( mode == "sortede2e" )
                benchSortedE2E( ctx, pipe, outdir );
            if ( mode == "procedural" )
                benchProcedural( ctx, pipe, outdir );
            if ( mode == "combo" )
                benchCombo( ctx, pipe, outdir );
            if ( mode == "sortcost" )
                benchSortCost( ctx, pipe, outdir );
            if ( mode == "keyvar" )
                benchKeyVar( ctx, pipe, outdir );
            if ( mode == "l2persist" )
                benchL2Persist( ctx, pipe, outdir );
            if ( mode == "tmax" )
                benchTmax( ctx, pipe, outdir );
            if ( mode == "autopath" )
                benchAutoPath( ctx, outdir );
            if ( mode == "smoke" )
            {
                RTScene scene;
                const float tri[9] = { -1,-1,0, 1,-1,0, 0,1,0 };
                scene.buildTriangles( ctx, tri, 3, nullptr, 0 );
                RayEngine eng( ctx, pipe );
                std::vector<RayInput> rays = { RayInput::make( 0,0,5, 0,0,-1, 0,100 ) };
                std::vector<HitResult> out;
                eng.executeSync( scene.handle(), rays, out );
                std::printf( "smoke: hit=%u t=%f\n", out[0].hit, out[0].t );
            }
        }
        std::printf( "rtcc_bench done end=%s\n", nowIso().c_str() );
        return 0;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s (end=%s)\n", e.what(), nowIso().c_str() );
        return 2;
    }
}