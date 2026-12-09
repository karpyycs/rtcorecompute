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
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif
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
struct ClusterScene
{
    OptixTraversableHandle gas = 0;
    std::vector<rtcc::RTBuffer> keep;
    std::size_t gasBytes = 0;
    std::size_t clusterBytes = 0;
    double buildWallMs = 0.0;
};

// Cluster saturation scene: numClusters clusters x trisPerCluster huge
// diagonal triangles (0,0,z),(100,0,z),(0,100,z) stacked in z. Every cluster
// AABB and every triangle AABB contains the miss ray (x+y>100), so a correct
// traversal visits every cluster and tests every triangle exactly once.
ClusterScene buildClusterSatScene( rtcc::RTContext& ctx, std::size_t numClusters, std::size_t trisPerCluster )
{
    const auto t0 = std::chrono::steady_clock::now();
    const CUstream stream = ctx.stream();
    unsigned int clusterSupport = 0;
    rtcc::checkOptix( optixDeviceContextGetProperty( ctx.optixContext(), OPTIX_DEVICE_PROPERTY_CLUSTER_ACCEL,
                                                     &clusterSupport, sizeof( clusterSupport ) ),
                      "cluster accel property" );
    std::printf( "[cluster] device property CLUSTER_ACCEL flags=%u (1=STANDARD supported)\n", clusterSupport );
    if ( clusterSupport == 0 )
        throw std::runtime_error( "cluster acceleration structures not supported on this device/driver" );

    ClusterScene scene;
    auto keepBuf = [&]( std::size_t bytes, const void* host ) {
        rtcc::RTBuffer b;
        b.ensureCapacity( bytes ? bytes : 1 );
        if ( bytes && host ) b.uploadSync( host, bytes );
        CUdeviceptr p = reinterpret_cast<CUdeviceptr>( b.data() );
        scene.keep.push_back( std::move( b ) );
        return p;
    };

    const std::size_t totalTris = numClusters * trisPerCluster;
    std::vector<float> verts( totalTris * 9 );
    for ( std::size_t t = 0; t < totalTris; ++t )
    {
        const float z = -0.01f * static_cast<float>( t );
        float* v = &verts[t * 9];
        v[0] = 0.f;   v[1] = 0.f;   v[2] = z;
        v[3] = 100.f; v[4] = 0.f;   v[5] = z;
        v[6] = 0.f;   v[7] = 100.f; v[8] = z;
    }
    // Indices are cluster-local (0-based within each cluster's vertex slice).
    std::vector<std::uint32_t> indices( totalTris * 3 );
    for ( std::size_t c = 0; c < numClusters; ++c )
        for ( std::size_t i = 0; i < trisPerCluster * 3; ++i )
            indices[c * trisPerCluster * 3 + i] = static_cast<std::uint32_t>( i );
    const CUdeviceptr vtxPtr = keepBuf( verts.size() * sizeof( float ), verts.data() );
    const CUdeviceptr idxPtr = keepBuf( indices.size() * sizeof( std::uint32_t ), indices.data() );

    std::vector<OptixClusterAccelBuildInputTrianglesArgs> args( numClusters );
    for ( std::size_t c = 0; c < numClusters; ++c )
    {
        OptixClusterAccelBuildInputTrianglesArgs& a = args[c];
        a.clusterId                      = static_cast<unsigned int>( c );
        a.clusterFlags                   = 0;
        a.triangleCount                  = static_cast<unsigned int>( trisPerCluster );
        a.vertexCount                    = static_cast<unsigned int>( trisPerCluster * 3 );
        a.positionTruncateBitCount       = 0;
        a.indexFormat                    = OPTIX_CLUSTER_ACCEL_INDICES_FORMAT_32BIT;
        a.opacityMicromapIndexFormat     = 0;
        a.basePrimitiveInfo.sbtIndex     = 0;
        a.basePrimitiveInfo.reserved     = 0;
        a.basePrimitiveInfo.primitiveFlags = 0;
        a.indexBufferStrideInBytes       = 0;
        a.vertexBufferStrideInBytes      = 0;
        a.primitiveInfoBufferStrideInBytes = 0;
        a.opacityMicromapIndexBufferStrideInBytes = 0;
        a.indexBuffer                    = idxPtr + c * trisPerCluster * 3 * sizeof( std::uint32_t );
        a.vertexBuffer                   = vtxPtr + c * trisPerCluster * 3 * sizeof( float ) * 3;
        a.primitiveInfoBuffer            = 0;
        a.opacityMicromapArray           = 0;
        a.opacityMicromapIndexBuffer     = 0;
        a.instantiationBoundingBoxLimit  = 0;
    }
    const CUdeviceptr argsPtr = keepBuf( args.size() * sizeof( OptixClusterAccelBuildInputTrianglesArgs ), args.data() );

    // Step 1: clusters from triangles (implicit destinations).
    OptixClusterAccelBuildInput input{};
    input.type                    = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_CLUSTERS_FROM_TRIANGLES;
    input.triangles.flags         = ( std::getenv( "RTCC_CLUSTER_FASTBUILD" ) && std::getenv( "RTCC_CLUSTER_FASTBUILD" )[0] == '1' )
        ? OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
    input.triangles.maxArgCount   = static_cast<unsigned int>( numClusters );
    input.triangles.vertexFormat  = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangles.maxSbtIndexValue = 0;
    input.triangles.maxUniqueSbtIndexCountPerArg = 1;
    input.triangles.maxTriangleCountPerArg = static_cast<unsigned int>( trisPerCluster );
    input.triangles.maxVertexCountPerArg   = static_cast<unsigned int>( trisPerCluster * 3 );
    input.triangles.maxTotalTriangleCount  = 0;
    input.triangles.maxTotalVertexCount    = 0;
    input.triangles.minPositionTruncateBitCount = 0;

    OptixAccelBufferSizes sizes{};
    rtcc::checkOptix( optixClusterAccelComputeMemoryUsage( ctx.optixContext(),
                                                           OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS,
                                                           &input, &sizes ),
                      "cluster sizes" );
    const CUdeviceptr clusterStorage = keepBuf( sizes.outputSizeInBytes, nullptr );
    const CUdeviceptr clusterHandles = keepBuf( numClusters * sizeof( CUdeviceptr ), nullptr );
    scene.clusterBytes = sizes.outputSizeInBytes;
    {
        rtcc::RTBuffer temp;
        temp.ensureCapacity( sizes.tempSizeInBytes ? sizes.tempSizeInBytes : 1 );
        OptixClusterAccelBuildModeDesc md{};
        md.mode = OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS;
        md.implicitDest.outputBuffer              = clusterStorage;
        md.implicitDest.outputBufferSizeInBytes   = sizes.outputSizeInBytes;
        md.implicitDest.tempBuffer                = reinterpret_cast<CUdeviceptr>( temp.data() );
        md.implicitDest.tempBufferSizeInBytes     = temp.capacity();
        md.implicitDest.outputHandlesBuffer       = clusterHandles;
        md.implicitDest.outputHandlesStrideInBytes = 0;
        md.implicitDest.outputSizesBuffer         = 0;
        md.implicitDest.outputSizesStrideInBytes  = 0;
        rtcc::checkOptix( optixClusterAccelBuild( ctx.optixContext(), stream, &md, &input, argsPtr, 0, 0 ),
                          "cluster build (from triangles)" );
        rtcc::checkCuda( cudaStreamSynchronize( stream ), "cluster build sync" );
    }

    // Step 2: GAS from clusters (implicit destinations).
    OptixClusterAccelBuildInputClustersArgs gargs{};
    gargs.clusterHandlesCount                 = static_cast<unsigned int>( numClusters );
    gargs.clusterHandlesBufferStrideInBytes   = 0;
    gargs.clusterHandlesBuffer                = clusterHandles;
    const CUdeviceptr gargsPtr = keepBuf( sizeof( gargs ), &gargs );

    OptixClusterAccelBuildInput input2{};
    input2.type                               = OPTIX_CLUSTER_ACCEL_BUILD_TYPE_GASES_FROM_CLUSTERS;
    input2.clusters.flags                     = ( std::getenv( "RTCC_CLUSTER_FASTBUILD" ) && std::getenv( "RTCC_CLUSTER_FASTBUILD" )[0] == '1' )
        ? OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_CLUSTER_ACCEL_BUILD_FLAG_PREFER_FAST_TRACE;
    input2.clusters.maxArgCount               = 1;
    input2.clusters.maxTotalClusterCount      = static_cast<unsigned int>( numClusters );
    input2.clusters.maxClusterCountPerArg     = static_cast<unsigned int>( numClusters );

    OptixAccelBufferSizes sizes2{};
    rtcc::checkOptix( optixClusterAccelComputeMemoryUsage( ctx.optixContext(),
                                                           OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS,
                                                           &input2, &sizes2 ),
                      "cluster GAS sizes" );
    const CUdeviceptr gasStorage = keepBuf( sizes2.outputSizeInBytes, nullptr );
    rtcc::RTBuffer gasHandles;
    gasHandles.ensureCapacity( sizeof( std::uint64_t ) );
    scene.gasBytes = sizes2.outputSizeInBytes;
    {
        rtcc::RTBuffer temp;
        temp.ensureCapacity( sizes2.tempSizeInBytes ? sizes2.tempSizeInBytes : 1 );
        OptixClusterAccelBuildModeDesc md{};
        md.mode = OPTIX_CLUSTER_ACCEL_BUILD_MODE_IMPLICIT_DESTINATIONS;
        md.implicitDest.outputBuffer              = gasStorage;
        md.implicitDest.outputBufferSizeInBytes   = sizes2.outputSizeInBytes;
        md.implicitDest.tempBuffer                = reinterpret_cast<CUdeviceptr>( temp.data() );
        md.implicitDest.tempBufferSizeInBytes     = temp.capacity();
        md.implicitDest.outputHandlesBuffer       = reinterpret_cast<CUdeviceptr>( gasHandles.data() );
        md.implicitDest.outputHandlesStrideInBytes = 0;
        md.implicitDest.outputSizesBuffer         = 0;
        md.implicitDest.outputSizesStrideInBytes  = 0;
        rtcc::checkOptix( optixClusterAccelBuild( ctx.optixContext(), stream, &md, &input2, gargsPtr, 0, 0 ),
                          "cluster GAS build" );
        rtcc::checkCuda( cudaStreamSynchronize( stream ), "cluster GAS build sync" );
    }
    std::uint64_t handle = 0;
    rtcc::checkCuda( cudaMemcpy( &handle, gasHandles.data(), sizeof( handle ), cudaMemcpyDeviceToHost ), "gas handle copy" );
    scene.keep.push_back( std::move( gasHandles ) );
    scene.gas = static_cast<OptixTraversableHandle>( handle );
    scene.buildWallMs = wallMs( t0 );
    std::printf( "[cluster] clusters=%zu tris/cluster=%zu totalTris=%zu clusterStorage=%zuB gas=%zuB build=%.1fms\n",
                 numClusters, trisPerCluster, totalTris, scene.clusterBytes, scene.gasBytes, scene.buildWallMs );
    return scene;
}
struct BoxScene
{
    OptixTraversableHandle gas = 0;
    std::vector<rtcc::RTBuffer> keep;
    std::size_t gasBytes = 0;
    double buildWallMs = 0.0;
};

// Custom-AABB saturation scene: numPrim AABBs [0,100]x[0,100]x[z_i,z_i+0.005]
// stacked in z. Every AABB intersects the miss ray, so the (empty)
// intersection program is invoked exactly numPrim times per trace.
BoxScene buildBoxScene( rtcc::RTContext& ctx, std::size_t numPrim )
{
    const auto t0 = std::chrono::steady_clock::now();
    const CUstream stream = ctx.stream();
    BoxScene scene;
    auto keepBuf = [&]( std::size_t bytes, const void* host ) {
        rtcc::RTBuffer b;
        b.ensureCapacity( bytes ? bytes : 1 );
        if ( bytes && host ) b.uploadSync( host, bytes );
        CUdeviceptr p = reinterpret_cast<CUdeviceptr>( b.data() );
        scene.keep.push_back( std::move( b ) );
        return p;
    };

    std::vector<OptixAabb> aabbs( numPrim );
    for ( std::size_t i = 0; i < numPrim; ++i )
    {
        const float z = -0.01f * static_cast<float>( i );
        aabbs[i] = { 0.f, 0.f, z, 100.f, 100.f, z + 0.005f };
    }
    const CUdeviceptr aabbPtr = keepBuf( aabbs.size() * sizeof( OptixAabb ), aabbs.data() );
    CUdeviceptr aabbArr[1] = { aabbPtr };
    unsigned int primFlags = OPTIX_GEOMETRY_FLAG_NONE;

    OptixBuildInput input{};
    input.type                             = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
    input.customPrimitiveArray.aabbBuffers = aabbArr;
    input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>( numPrim );
    input.customPrimitiveArray.strideInBytes = 0;
    input.customPrimitiveArray.flags         = &primFlags;
    input.customPrimitiveArray.numSbtRecords = 1;
    input.customPrimitiveArray.sbtIndexOffsetBuffer = 0;
    input.customPrimitiveArray.sbtIndexOffsetSizeInBytes = 0;
    input.customPrimitiveArray.sbtIndexOffsetStrideInBytes = 0;
    input.customPrimitiveArray.primitiveIndexOffset = 0;

    OptixAccelBuildOptions opts{};
    opts.operation  = OPTIX_BUILD_OPERATION_BUILD;
    opts.buildFlags = OPTIX_BUILD_FLAG_NONE;
    OptixAccelBufferSizes sizes{};
    rtcc::checkOptix( optixAccelComputeMemoryUsage( ctx.optixContext(), &opts, &input, 1, &sizes ), "box GAS sizes" );
    const CUdeviceptr outPtr = keepBuf( sizes.outputSizeInBytes, nullptr );
    scene.gasBytes = sizes.outputSizeInBytes;
    rtcc::RTBuffer temp;
    temp.ensureCapacity( sizes.tempSizeInBytes ? sizes.tempSizeInBytes : 1 );
    OptixTraversableHandle handle = 0;
    rtcc::checkOptix( optixAccelBuild( ctx.optixContext(), stream, &opts, &input, 1,
                                       reinterpret_cast<CUdeviceptr>( temp.data() ), temp.capacity(),
                                       outPtr, sizes.outputSizeInBytes, &handle, nullptr, 0 ),
                      "box GAS build" );
    rtcc::checkCuda( cudaStreamSynchronize( stream ), "box GAS build sync" );
    scene.gas = handle;
    scene.buildWallMs = wallMs( t0 );
    std::printf( "[box] custom AABBs=%zu GAS=%zuB build=%.1fms\n", numPrim, scene.gasBytes, scene.buildWallMs );
    return scene;
}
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
        const bool hitOrigin = ( sceneName == "hitcheck" || sceneName == "dmmhit" || sceneName == "cluhit" );
        const bool isCluster = ( sceneName == "clusat" || sceneName == "cluhit" );
        const bool isBox = ( sceneName == "boxsat" || sceneName == "boxcount" );
        const long long trisPerCluster = argc > 6 ? std::atoll( argv[6] ) : 85;
        const bool isDMM     = ( sceneName == "dmmsat" || sceneName == "dmmhit" );
        const int  dmmLevel  = argc > 6 ? std::atoi( argv[6] ) : 5;
        const unsigned int dmmFormat = argc > 7 ? static_cast<unsigned int>( std::atoi( argv[7] ) ) : 1u;
        const bool isTriSat  = ( sceneName == "trisat" || sceneName == "hitcheck" || sceneName == "trisatrand" || sceneName == "trisatident" || isDMM );

        RTContext  ctx;
        RTPipeline pipe;
        {
            if ( isCluster )
                pipe.setAllowClusteredGeometry( true );
            if ( isBox )
            {
                pipe.setCustomIntersectionEntry( "__intersection__is" );
                pipe.setPrimitiveTypeFlags( OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM );
            }
            if ( isDMM )
                pipe.setPrimitiveTypeFlags( OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE |
                                            OPTIX_PRIMITIVE_TYPE_FLAGS_DISPLACED_MICROMESH_TRIANGLE );
            const char* satEnv = std::getenv( "RTCC_SAT" );
            if ( isBox )
            {
                std::string satPath;
                {
#ifdef _WIN32
                    char exePath[MAX_PATH] = {};
                    GetModuleFileNameA( nullptr, exePath, MAX_PATH );
                    satPath = exePath;
#else
                    satPath = argv[0] ? argv[0] : "";
#endif
                }
                satPath = satPath.substr( 0, satPath.find_last_of( "\\/" ) + 1 ) + "rtcc_satcust.ptx";
                std::printf( "module: custom-prim saturation PTX (%s, payloads=1)\n", satPath.c_str() );
                pipe.loadModule( ctx, satPath, 1 );
            }
            else if ( isDMM || isCluster )
            {
                // DMM/cluster pipelines reject optixTraverse: use the trace-only lean module.
                std::string satPath;
                {
#ifdef _WIN32
                    char exePath[MAX_PATH] = {};
                    GetModuleFileNameA( nullptr, exePath, MAX_PATH );
                    satPath = exePath;
#else
                    satPath = argv[0] ? argv[0] : "";
#endif
                }
                satPath = satPath.substr( 0, satPath.find_last_of( "\\/" ) + 1 ) + "rtcc_satdmm.ptx";
                std::printf( "module: DMM lean saturation PTX (%s, payloads=1)\n", satPath.c_str() );
                pipe.loadModule( ctx, satPath, 1 );
            }
            else if ( satEnv && ( satEnv[0] == '1' || satEnv[0] == '2' ) )
            {
                std::string satPath;
                {
#ifdef _WIN32
                    char exePath[MAX_PATH] = {};
                    GetModuleFileNameA( nullptr, exePath, MAX_PATH );
                    satPath = exePath;
#else
                    satPath = argv[0] ? argv[0] : "";
#endif
                }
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

        ClusterScene clusterScene;
        BoxScene boxScene;
        rtcc::RTBuffer boxCounter;
        OptixTraversableHandle launchHandleOverride = 0;
        std::size_t numClustersActual = 0;
        long long triPerRay = 0;
        if ( isBox )
        {
            boxScene = buildBoxScene( ctx, static_cast<std::size_t>( nTriArg ) );
            launchHandleOverride = boxScene.gas;
            triPerRay = nTriArg;
        }
        else if ( isCluster )
        {
            numClustersActual = static_cast<std::size_t>( nTriArg / trisPerCluster );
            if ( numClustersActual == 0 ) numClustersActual = 1;
            clusterScene = buildClusterSatScene( ctx, numClustersActual, static_cast<std::size_t>( trisPerCluster ) );
            launchHandleOverride = clusterScene.gas;
            triPerRay = static_cast<long long>( numClustersActual ) * trisPerCluster;
        }
        else if ( isTriSat )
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
        else if ( sceneName == "trisatshared" )
        {
            // Shared-vertex combos: A_i=(0,0,z_i), B_j=(100,0,z_j), C_k=(0,100,z_k)
            // with side^3=N triangles A_i B_j C_k. Every triangle has xy AABB
            // [0,100]^2 and all its points satisfy x+y<=100, so miss rays
            // (x,y in [85,95]^2) visit every leaf and miss every triangle.
            const std::size_t N    = static_cast<std::size_t>( nTriArg );
            const std::size_t side = static_cast<std::size_t>( std::llround( std::cbrt( static_cast<double>( N ) ) ) );
            if ( side * side * side != N )
                throw std::runtime_error( "trisatshared: N must be a perfect cube" );
            std::vector<float> verts;
            verts.reserve( 3 * side * 3 );
            for ( std::size_t i = 0; i < side; ++i ) { const float z = -0.01f * static_cast<float>( i ); verts.insert( verts.end(), { 0.f, 0.f, z } ); }
            for ( std::size_t j = 0; j < side; ++j ) { const float z = -0.01f * static_cast<float>( j ); verts.insert( verts.end(), { 100.f, 0.f, z } ); }
            for ( std::size_t k = 0; k < side; ++k ) { const float z = -0.01f * static_cast<float>( k ); verts.insert( verts.end(), { 0.f, 100.f, z } ); }
            std::vector<std::uint32_t> idx;
            idx.reserve( N * 3 );
            for ( std::size_t i = 0; i < side; ++i )
                for ( std::size_t j = 0; j < side; ++j )
                    for ( std::size_t k = 0; k < side; ++k )
                    {
                        idx.push_back( static_cast<std::uint32_t>( i ) );
                        idx.push_back( static_cast<std::uint32_t>( side + j ) );
                        idx.push_back( static_cast<std::uint32_t>( 2 * side + k ) );
                    }
            scene.buildTriangles( ctx, verts.data(), verts.size() / 3, idx.data(), idx.size(), true );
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
                     ( isCluster || isBox ) ? triPerRay : static_cast<long long>( scene.triangleCount() ),
                     isCluster ? clusterScene.gasBytes : ( isBox ? boxScene.gasBytes : scene.gasBytes() ),
                     isCluster ? clusterScene.buildWallMs : ( isBox ? boxScene.buildWallMs : scene.buildMs() ),
                     threads, loops, reps );
        std::fflush( stdout );

        RayEngine eng( ctx, pipe );
        const CUstream stream = ctx.stream();
        eng.ensureRayCapacity( static_cast<std::size_t>( threads ), true );

        LaunchParams p{};
        p.handle   = static_cast<std::uint64_t>( launchHandleOverride ? launchHandleOverride : scene.handle() );
        p.rays     = eng.rayDevicePtr();
        p.results  = eng.resultDevicePtr();
        p.flags    = kFlagSaturationLoop | ( hitOrigin ? kFlagSatHitOrigin : 0u ) |
                     ( sceneName == "trisatrand" ? kFlagSatRandomOrigin : 0u ) |
                     ( sceneName == "trisatident" ? kFlagSatIdentOrigin : 0u );
        p.reserved = static_cast<std::uint32_t>( loops );
        if ( isBox )
        {
            const unsigned int zero = 0;
            boxCounter.ensureCapacity( sizeof( unsigned int ) );
            boxCounter.uploadSync( &zero, sizeof( zero ) );
            if ( sceneName == "boxcount" )
            {
                p.rays  = reinterpret_cast<const RayInput*>( boxCounter.data() );
                p.flags |= kFlagCountCandidates;
            }
        }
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
        if ( isBox )
            std::printf( "BOX: exact candidates/ray=%lld candidates/s=%.4g (triTestsPerS column = candidates/s)\n", triPerRay, triTestsPerS );
        if ( isDMM )
            std::printf( "DMM: level=%d format=%u micro/base=%d | nominal micro-tests/s if ALL micro-tris tested = %.4g (base-tri tests/s above = %.4g)\n",
                         dmmLevel, dmmFormat, 1 << ( 2 * dmmLevel ), microNominalPerS, triTestsPerS );
        std::printf( "clock: avg %.0f MHz (n=%zu) power %.1f W temp %.0f C | tri/SM/clock=%.3f (%.1f%% of 4/clk Ada spec) | tri-TF@46flops=%.3f | NVIDIA592 peak@clock=%.2f TFLOPS\n",
                     avgMHz, sampler.smMHz.size(), avgMW / 1000.0, avgTemp, triPerSmClock, fracTriPeak * 100.0, triTF46, nvidiaPeakAtClock );
        bool boxCountOk = true;
        if ( sceneName == "boxcount" )
        {
            unsigned int cnt = 0;
            checkCuda( cudaMemcpy( &cnt, boxCounter.data(), sizeof( cnt ), cudaMemcpyDeviceToHost ), "counter copy" );
            const unsigned long long expected = static_cast<unsigned long long>( 2 + reps ) *
                static_cast<unsigned long long>( threads ) * static_cast<unsigned long long>( loops ) *
                static_cast<unsigned long long>( nTriArg );
            boxCountOk = ( cnt == expected );
            std::printf( "BOXCOUNT: counter=%u expected=%llu (2 warmup + %lld reps launches, exact candidates) -> %s\n",
                         cnt, expected, reps, boxCountOk ? "PASS" : "FAIL" );
        }
        if ( mism > 0 )
        {
            std::printf( "validation detail (first mismatches):" );
            int shown = 0;
            for ( std::size_t i = 0; i < out.size() && shown < 8; ++i )
                if ( out[i].hit != expectMiss ) { std::printf( " [tid %zu hit=%u prim=%u inst=%u]", i, out[i].hit, out[i].primId, out[i].instanceId ); ++shown; }
            std::printf( "\n" );
        }
        std::printf( "validation: mismatched threads=%zu/%lld expected miss/thread=%u -> %s\n",
                     mism, threads, expectMiss, mism == 0 ? "PASS" : "FAIL" );
        std::fflush( stdout );

        char boxNote[128] = "";
        if ( isBox )
            std::snprintf( boxNote, sizeof( boxNote ), "customAABB exact candidates/ray=%lld counterValidated=%d", triPerRay, sceneName == "boxcount" ? 1 : 0 );
        char clusterNote[128] = "";
        if ( isCluster )
            std::snprintf( clusterNote, sizeof( clusterNote ), "cluster K=%lld C=%zu GASfromClusters; triTestsPerS=exact-if-all-clusters-visited", trisPerCluster, numClustersActual );
        char notesBuf[512];
        std::snprintf( notesBuf, sizeof( notesBuf ), "event timing; NVML clock avg; loops/thread in-launch; %s microNominalPerS=%.6g (DMM level=%d fmt=%u; triTestsPerS col = base-tri tests/s for DMM); %s",
                       isDMM ? "DMM;" : "-", microNominalPerS, dmmLevel, dmmFormat, clusterNote );
        char notesFull[640];
        std::snprintf( notesFull, sizeof( notesFull ), "%s; %s", notesBuf, boxNote );
        std::error_code ec;
        std::filesystem::create_directories( "results", ec );
        const bool fresh = !std::ifstream( "results/rtpeak.csv" ).good();
        std::ofstream csv( "results/rtpeak.csv", std::ios::app );
        if ( fresh )
            csv << "scene,nTri,threads,loops,reps,totalMs,msPerRep,raysPerS,triTestsPerS,avgSmMHz,avgPowerW,avgTempC,triPerSmClock,fracOf4PerClockPeak,triTF_at46flops,nvidia592PeakTF_atClock,mismatches,notes\n";
        csv << sceneName << "," << ( ( isCluster || isBox ) ? triPerRay : static_cast<long long>( scene.triangleCount() ) ) << "," << threads << "," << loops << "," << reps << ","
            << totalMs << "," << msPerRep << "," << raysPerS << "," << triTestsPerS << "," << avgMHz << ","
            << avgMW / 1000.0 << "," << avgTemp << "," << triPerSmClock << "," << fracTriPeak << "," << triTF46 << ","
            << nvidiaPeakAtClock << "," << mism << "," << notesFull << "\n";

        return ( mism == 0 && boxCountOk ) ? 0 : 1;
    }
    catch ( const std::exception& e )
    {
        std::fprintf( stderr, "EXCEPTION: %s\n", e.what() );
        return 2;
    }
}