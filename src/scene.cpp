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