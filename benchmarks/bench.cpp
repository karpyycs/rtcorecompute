// bench.cpp — RTCoreCompute benchmark suite. Modes: init, scene, scene-inst,
// rays, launch, transfer, all. Each mode appends flushed CSV rows under the
// output directory (default: results/). CPU submission time, GPU event time
// and download time are always reported separately.
#define _CRT_SECURE_NO_WARNINGS 1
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