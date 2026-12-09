// scene.cpp — see scene.hpp. One GAS (triangles) + one IAS (instances) per
// scene. Compaction uses the OPTIX_PROPERTY_TYPE_COMPACTED_SIZE emitted
// property (9.0 has no compactedSize field in OptixAccelBufferSizes).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <stdexcept>
#include "rtcorecompute/scene.hpp"

namespace rtcc
{
namespace
{

double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}

struct AccelResult
{
    std::size_t finalBytes = 0;
    double      gpuMs      = 0.0;
};

// Build one acceleration structure (and compact it if requested and smaller).
AccelResult buildAccel( RTContext& ctx, const OptixBuildInput& input, RTBuffer& outBuf,
                        OptixTraversableHandle& outHandle, bool compact, const char* what, unsigned int extraBuildFlags )
{
    OptixAccelBuildOptions opts{};
    opts.operation  = OPTIX_BUILD_OPERATION_BUILD;
    opts.buildFlags = ( compact ? OPTIX_BUILD_FLAG_ALLOW_COMPACTION : 0u ) | extraBuildFlags;

    OptixAccelBufferSizes sizes{};
    checkOptix( optixAccelComputeMemoryUsage( ctx.optixContext(), &opts, &input, 1, &sizes ), what );

    RTBuffer temp;
    temp.ensureCapacity( sizes.tempSizeInBytes ? sizes.tempSizeInBytes : 1 );
    outBuf.release();
    outBuf.ensureCapacity( sizes.outputSizeInBytes );

    RTBuffer emitBuf;
    OptixAccelEmitDesc emit{};
    const OptixAccelEmitDesc* emitPtr = nullptr;
    const unsigned int        emitCount = compact ? 1u : 0u;
    if ( compact )
    {
        emitBuf.ensureCapacity( sizeof( unsigned long long ) );
        emit.result = reinterpret_cast<CUdeviceptr>( emitBuf.data() );
        emit.type   = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
        emitPtr     = &emit;
    }

    const CUstream stream = ctx.stream();
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    checkCuda( cudaEventCreate( &ev0 ), "cudaEventCreate" );
    checkCuda( cudaEventCreate( &ev1 ), "cudaEventCreate" );
    OptixTraversableHandle newHandle = 0;
    checkCuda( cudaEventRecord( ev0, stream ), "cudaEventRecord" );
    checkOptix( optixAccelBuild( ctx.optixContext(), stream, &opts, &input, 1,
                                 reinterpret_cast<CUdeviceptr>( temp.data() ), temp.capacity(),
                                 reinterpret_cast<CUdeviceptr>( outBuf.data() ), outBuf.capacity(),
                                 &newHandle, emitPtr, emitCount ),
                what );
    checkCuda( cudaEventRecord( ev1, stream ), "cudaEventRecord" );
    checkCuda( cudaStreamSynchronize( stream ), "cudaStreamSynchronize(accel build)" );
    float gpuMs = 0.0f;
    checkCuda( cudaEventElapsedTime( &gpuMs, ev0, ev1 ), "cudaEventElapsedTime" );
    cudaEventDestroy( ev0 );
    cudaEventDestroy( ev1 );
    outHandle = newHandle;

    std::size_t finalBytes = sizes.outputSizeInBytes;
    if ( compact )
    {
        unsigned long long compacted = 0;
        emitBuf.downloadSync( &compacted, sizeof( compacted ) );
        if ( compacted > 0 && compacted < sizes.outputSizeInBytes )
        {
            RTBuffer compactBuf;
            compactBuf.ensureCapacity( static_cast<std::size_t>( compacted ) );
            OptixTraversableHandle compactHandle = 0;
            checkOptix( optixAccelCompact( ctx.optixContext(), stream, outHandle,
                                           reinterpret_cast<CUdeviceptr>( compactBuf.data() ),
                                           compactBuf.capacity(), &compactHandle ),
                        "optixAccelCompact" );
            checkCuda( cudaStreamSynchronize( stream ), "cudaStreamSynchronize(accel compact)" );
            outBuf    = std::move( compactBuf );
            outHandle = compactHandle;
            finalBytes = static_cast<std::size_t>( compacted );
        }
    }
    return { finalBytes, static_cast<double>( gpuMs ) };
}

void identityInstance( OptixInstance& inst, OptixTraversableHandle gas, std::uint32_t id,
                       const float translation[3], const float scale[3] = nullptr,
                       const float* matrix = nullptr )
{
    std::memset( &inst, 0, sizeof( inst ) );
    if ( matrix )
    {
        std::memcpy( inst.transform, matrix, sizeof( inst.transform ) );
        inst.instanceId        = id;
        inst.sbtOffset         = 0;
        inst.visibilityMask    = 0xFFu;
        inst.flags             = OPTIX_INSTANCE_FLAG_NONE;
        inst.traversableHandle = gas;
        return;
    }
    inst.transform[0]  = scale ? scale[0] : 1.0f;
    inst.transform[5]  = scale ? scale[1] : 1.0f;
    inst.transform[10] = scale ? scale[2] : 1.0f;
    inst.transform[3]  = translation[0];
    inst.transform[7]  = translation[1];
    inst.transform[11] = translation[2];
    inst.instanceId       = id;
    inst.sbtOffset        = 0;
    inst.visibilityMask   = 0xFFu;
    inst.flags            = OPTIX_INSTANCE_FLAG_NONE;
    inst.traversableHandle = gas;
}

} // namespace

void RTScene::buildGas( RTContext& ctx, bool compact )
{
    const CUdeviceptr vptr = reinterpret_cast<CUdeviceptr>( vertexBuf_.data() );
    unsigned int        primFlags = OPTIX_GEOMETRY_FLAG_NONE;

    OptixBuildInput input{};
    input.type                             = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    input.triangleArray.vertexBuffers      = &vptr;
    input.triangleArray.numVertices        = static_cast<unsigned int>( vertCount_ );
    input.triangleArray.vertexFormat       = OPTIX_VERTEX_FORMAT_FLOAT3;
    input.triangleArray.vertexStrideInBytes = 0;
    input.triangleArray.indexBuffer =
        idxCount_ ? reinterpret_cast<CUdeviceptr>( indexBuf_.data() ) : 0;
    input.triangleArray.numIndexTriplets =
        static_cast<unsigned int>( idxCount_ ? idxCount_ / 3 : 0 ); // 0 = non-indexed soup
    input.triangleArray.indexFormat       = idxCount_ ? OPTIX_INDICES_FORMAT_UNSIGNED_INT3
                                                      : OPTIX_INDICES_FORMAT_NONE;
    input.triangleArray.indexStrideInBytes = 0;
    input.triangleArray.preTransform       = 0;
    input.triangleArray.flags              = &primFlags;
    input.triangleArray.numSbtRecords      = 1;
    triCount_ = idxCount_ ? idxCount_ / 3 : vertCount_ / 3;
    if ( dmmEnabled_ )
    {
        dmmUsage_.count            = static_cast<unsigned int>( triCount_ );
        dmmUsage_.subdivisionLevel = dmmLevel_;
        dmmUsage_.format           = static_cast<OptixDisplacementMicromapFormat>( dmmFormat_ );
        OptixBuildInputDisplacementMicromap& dm = input.triangleArray.displacementMicromap;
        dm.indexingMode                      = OPTIX_DISPLACEMENT_MICROMAP_ARRAY_INDEXING_MODE_LINEAR;
        dm.displacementMicromapArray         = reinterpret_cast<CUdeviceptr>( dmmArrayBuf_.data() );
        dm.displacementMicromapIndexBuffer   = 0;
        dm.vertexDirectionsBuffer            = reinterpret_cast<CUdeviceptr>( dirBuf_.data() );
        dm.vertexBiasAndScaleBuffer          = 0;
        dm.triangleFlagsBuffer               = 0;
        dm.displacementMicromapIndexOffset   = 0;
        dm.displacementMicromapIndexStrideInBytes = 0;
        dm.displacementMicromapIndexSizeInBytes   = 0;
        dm.vertexDirectionFormat             = OPTIX_DISPLACEMENT_MICROMAP_DIRECTION_FORMAT_FLOAT3;
        dm.vertexDirectionStrideInBytes      = 0;
        dm.vertexBiasAndScaleFormat          = OPTIX_DISPLACEMENT_MICROMAP_BIAS_AND_SCALE_FORMAT_NONE;
        dm.vertexBiasAndScaleStrideInBytes   = 0;
        dm.triangleFlagsStrideInBytes        = 0;
        dm.numDisplacementMicromapUsageCounts = 1;
        dm.displacementMicromapUsageCounts   = &dmmUsage_;
    }

    AccelResult r = buildAccel( ctx, input, gasBuf_, gasHandle_, compact, "GAS build", extraFlags_ );
    gasBytes_ = r.finalBytes;
    accelMs_ += r.gpuMs;
}

void RTScene::buildIas( RTContext& ctx, bool compact )
{
    OptixBuildInput input{};
    input.type                            = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    input.instanceArray.instances         = reinterpret_cast<CUdeviceptr>( instanceBuf_.data() );
    input.instanceArray.numInstances      = static_cast<unsigned int>( instCount_ );
    input.instanceArray.instanceStride    = 0;

    AccelResult r = buildAccel( ctx, input, iasBuf_, handle_, compact, "IAS build", extraFlags_ );
    iasBytes_ = r.finalBytes;
    accelMs_ += r.gpuMs;
}

void RTScene::buildTriangles( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                              const std::uint32_t* indices, std::size_t nIndices, bool compact,
                              unsigned int extraBuildFlags )
{
    const auto t0 = std::chrono::steady_clock::now();
    if ( nVerts == 0 || ( nVerts % 3 != 0 && indices == nullptr ) )
        throw std::runtime_error( "RTScene::buildTriangles: bad vertex count" );

    vertexBuf_.release(); indexBuf_.release(); instanceBuf_.release();
    gasHandle_ = 0; handle_ = 0; accelMs_ = 0.0;
    extraFlags_ = extraBuildFlags;
    vertCount_ = nVerts;
    idxCount_  = indices ? nIndices : 0;
    instCount_ = 1;

    vertexBuf_.ensureCapacity( nVerts * 3 * sizeof( float ) );
    vertexBuf_.uploadSync( vertsXYZ, nVerts * 3 * sizeof( float ) );
    if ( indices )
    {
        indexBuf_.ensureCapacity( nIndices * sizeof( std::uint32_t ) );
        indexBuf_.uploadSync( indices, nIndices * sizeof( std::uint32_t ) );
    }

    buildGas( ctx, compact );

    OptixInstance inst{};
    const float zero[3] = { 0.0f, 0.0f, 0.0f };
    identityInstance( inst, gasHandle_, 0, zero );
    instanceBuf_.ensureCapacity( sizeof( OptixInstance ) );
    instanceBuf_.uploadSync( &inst, sizeof( OptixInstance ) );

    buildIas( ctx, compact );
    buildMs_ = wallMs( t0 );
}

void RTScene::buildTrianglesDMM( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                                 const float* dirsXYZ, int subdivisionLevel, unsigned int format,
                                 bool compact )
{
    const auto t0 = std::chrono::steady_clock::now();
    if ( nVerts == 0 || nVerts % 3 != 0 )
        throw std::runtime_error( "RTScene::buildTrianglesDMM: bad vertex count (soup only)" );
    if ( subdivisionLevel < 0 || subdivisionLevel > 5 )
        throw std::runtime_error( "RTScene::buildTrianglesDMM: level out of [0,5]" );
    if ( format < 1 || format > 3 )
        throw std::runtime_error( "RTScene::buildTrianglesDMM: bad format" );

    vertexBuf_.release(); indexBuf_.release(); instanceBuf_.release();
    dmmArrayBuf_.release(); dmmValuesBuf_.release(); dmmDescBuf_.release(); dirBuf_.release();
    gasHandle_ = 0; handle_ = 0; accelMs_ = 0.0;
    dmmEnabled_ = false;
    extraFlags_ = 0;
    vertCount_  = nVerts;
    idxCount_   = 0;
    instCount_  = 1;

    vertexBuf_.ensureCapacity( nVerts * 3 * sizeof( float ) );
    vertexBuf_.uploadSync( vertsXYZ, nVerts * 3 * sizeof( float ) );

    dirBuf_.ensureCapacity( nVerts * 3 * sizeof( float ) );
    if ( dirsXYZ )
    {
        dirBuf_.uploadSync( dirsXYZ, nVerts * 3 * sizeof( float ) );
    }
    else
    {
        std::vector<float> dirs( nVerts * 3 );
        for ( std::size_t i = 0; i < nVerts; ++i ) { dirs[i * 3 + 2] = 1.0f; }
        dirBuf_.uploadSync( dirs.data(), dirs.size() * sizeof( float ) );
    }

    const std::size_t numDMM = nVerts / 3;
    const std::size_t microPerBlock = ( format == 1 ) ? 64 : ( format == 2 ) ? 256 : 1024;
    const std::size_t blockBytes    = ( format == 1 ) ? 64 : 128;
    const std::size_t totalMicro    = std::size_t( 1 ) << ( 2 * subdivisionLevel );
    const std::size_t blocksPer     = totalMicro > microPerBlock ? totalMicro / microPerBlock : 1;

    // All-zero displacement amounts: valid for every level/format (anchors and
    // corrections are zero), giving a flat subdivision of each base triangle.
    const std::size_t valuesBytes = numDMM * blocksPer * blockBytes;
    dmmValuesBuf_.ensureCapacity( valuesBytes );
    {
        std::vector<unsigned char> zeros( valuesBytes, 0 );
        dmmValuesBuf_.uploadSync( zeros.data(), valuesBytes );
    }
    std::vector<OptixDisplacementMicromapDesc> descs( numDMM );
    for ( std::size_t i = 0; i < numDMM; ++i )
    {
        descs[i].byteOffset        = static_cast<unsigned int>( i * blocksPer * blockBytes );
        descs[i].subdivisionLevel  = static_cast<unsigned short>( subdivisionLevel );
        descs[i].format            = static_cast<unsigned short>( format );
    }
    dmmDescBuf_.ensureCapacity( descs.size() * sizeof( OptixDisplacementMicromapDesc ) );
    dmmDescBuf_.uploadSync( descs.data(), descs.size() * sizeof( OptixDisplacementMicromapDesc ) );

    OptixDisplacementMicromapHistogramEntry hist{};
    hist.count            = static_cast<unsigned int>( numDMM );
    hist.subdivisionLevel = static_cast<unsigned int>( subdivisionLevel );
    hist.format           = static_cast<OptixDisplacementMicromapFormat>( format );

    OptixDisplacementMicromapArrayBuildInput dmmInput{};
    dmmInput.flags                             = OPTIX_DISPLACEMENT_MICROMAP_FLAG_PREFER_FAST_TRACE;
    dmmInput.displacementValuesBuffer          = reinterpret_cast<CUdeviceptr>( dmmValuesBuf_.data() );
    dmmInput.perDisplacementMicromapDescBuffer = reinterpret_cast<CUdeviceptr>( dmmDescBuf_.data() );
    dmmInput.perDisplacementMicromapDescStrideInBytes = 0;
    dmmInput.numDisplacementMicromapHistogramEntries  = 1;
    dmmInput.displacementMicromapHistogramEntries     = &hist;

    OptixMicromapBufferSizes sizes{};
    checkOptix( optixDisplacementMicromapArrayComputeMemoryUsage( ctx.optixContext(), &dmmInput, &sizes ),
                "DMM array sizes" );
    dmmArrayBuf_.ensureCapacity( sizes.outputSizeInBytes ? sizes.outputSizeInBytes : 1 );
    RTBuffer temp;
    temp.ensureCapacity( sizes.tempSizeInBytes ? sizes.tempSizeInBytes : 1 );
    OptixMicromapBuffers bufs{};
    bufs.output            = reinterpret_cast<CUdeviceptr>( dmmArrayBuf_.data() );
    bufs.outputSizeInBytes = dmmArrayBuf_.capacity();
    bufs.temp              = reinterpret_cast<CUdeviceptr>( temp.data() );
    bufs.tempSizeInBytes   = temp.capacity();
    checkOptix( optixDisplacementMicromapArrayBuild( ctx.optixContext(), ctx.stream(), &dmmInput, &bufs ),
                "DMM array build" );
    checkCuda( cudaStreamSynchronize( ctx.stream() ), "DMM array build sync" );
    if ( const char* dbg = std::getenv( "RTCC_SCENE_DEBUG" ) )
        if ( dbg[0] == '1' )
            std::fprintf( stderr, "[scene] DMM array numDMM=%zu level=%d format=%u blocksPer=%zu array=%zuB\n",
                          numDMM, subdivisionLevel, format, blocksPer, sizes.outputSizeInBytes );

    dmmEnabled_ = true;
    dmmLevel_   = static_cast<unsigned int>( subdivisionLevel );
    dmmFormat_  = format;

    buildGas( ctx, compact );

    OptixInstance inst{};
    const float zero[3] = { 0.0f, 0.0f, 0.0f };
    identityInstance( inst, gasHandle_, 0, zero );
    instanceBuf_.ensureCapacity( sizeof( OptixInstance ) );
    instanceBuf_.uploadSync( &inst, sizeof( OptixInstance ) );

    buildIas( ctx, compact );
    buildMs_ = wallMs( t0 );
}
void RTScene::buildInstances( RTContext& ctx, const float* singleTriVertsXYZ,
                              const std::vector<InstanceSpec>& specs, bool compact,
                              unsigned int extraBuildFlags )
{
    const auto t0 = std::chrono::steady_clock::now();
    if ( specs.empty() )
        throw std::runtime_error( "RTScene::buildInstances: no instances" );

    vertexBuf_.release(); indexBuf_.release(); instanceBuf_.release();
    gasHandle_ = 0; handle_ = 0; accelMs_ = 0.0;
    extraFlags_ = extraBuildFlags;
    vertCount_ = 3;
    idxCount_  = 0;
    instCount_ = specs.size();

    vertexBuf_.ensureCapacity( 9 * sizeof( float ) );
    vertexBuf_.uploadSync( singleTriVertsXYZ, 9 * sizeof( float ) );

    buildGas( ctx, compact );

    std::vector<OptixInstance> instances( specs.size() );
    for ( std::size_t i = 0; i < specs.size(); ++i )
        identityInstance( instances[i], gasHandle_, specs[i].id, specs[i].translation, specs[i].scale,
                         specs[i].hasMatrix ? specs[i].matrix : nullptr );
    instanceBuf_.ensureCapacity( instances.size() * sizeof( OptixInstance ) );
    instanceBuf_.uploadSync( instances.data(), instances.size() * sizeof( OptixInstance ) );

    buildIas( ctx, compact );
    buildMs_ = wallMs( t0 );
}

void RTScene::buildInstancesSoup( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                                  const std::vector<InstanceSpec>& specs, bool compact,
                                  unsigned int extraBuildFlags )
{
    const auto t0 = std::chrono::steady_clock::now();
    if ( specs.empty() || nVerts == 0 || nVerts % 3 != 0 )
        throw std::runtime_error( "RTScene::buildInstancesSoup: bad input" );

    vertexBuf_.release(); indexBuf_.release(); instanceBuf_.release();
    gasHandle_ = 0; handle_ = 0; accelMs_ = 0.0;
    extraFlags_ = extraBuildFlags;
    vertCount_  = nVerts;
    idxCount_   = 0;
    instCount_  = specs.size();

    vertexBuf_.ensureCapacity( nVerts * 3 * sizeof( float ) );
    vertexBuf_.uploadSync( vertsXYZ, nVerts * 3 * sizeof( float ) );
    if ( const char* dbg = std::getenv( "RTCC_SCENE_DEBUG" ) )
        if ( dbg[0] == '1' ) std::fprintf( stderr, "[scene] soup GAS verts=%zu specs=%zu\n", nVerts, specs.size() );

    buildGas( ctx, compact );
    if ( const char* dbg = std::getenv( "RTCC_SCENE_DEBUG" ) )
        if ( dbg[0] == '1' ) std::fprintf( stderr, "[scene] soup GAS built tris=%zu handle=%llu\n", triCount_, static_cast<unsigned long long>( gasHandle_ ) );

    std::vector<OptixInstance> instances( specs.size() );
    for ( std::size_t i = 0; i < specs.size(); ++i )
        identityInstance( instances[i], gasHandle_, specs[i].id, specs[i].translation, specs[i].scale,
                         specs[i].hasMatrix ? specs[i].matrix : nullptr );
    instanceBuf_.ensureCapacity( instances.size() * sizeof( OptixInstance ) );
    instanceBuf_.uploadSync( instances.data(), instances.size() * sizeof( OptixInstance ) );

    buildIas( ctx, compact );
    buildMs_ = wallMs( t0 );
}

} // namespace rtcc