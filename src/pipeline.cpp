// pipeline.cpp — see pipeline.hpp.
#define _CRT_SECURE_NO_WARNINGS 1
#include <chrono>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif
#include <optix_stack_size.h>
#include "rtcorecompute/pipeline.hpp"

namespace rtcc
{
namespace
{

double wallMs( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}

bool fileExists( const std::string& path )
{
    std::ifstream f( path, std::ios::binary );
    return f.good();
}

OptixPipelineCompileOptions makeCompileOptions( int numPayloadValues = 6,
                                                   unsigned int primitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE,
                                                   bool allowClusteredGeometry = false )
{
    OptixPipelineCompileOptions popts{};
    popts.usesMotionBlur                   = 0;
    popts.traversableGraphFlags            = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS |
                                             OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    popts.numPayloadValues                 = static_cast<unsigned int>( numPayloadValues ); // 6 for raygen.cu, 1 for raygen_sat1.cu
    popts.numAttributeValues               = 2; // triangle barycentrics
    popts.exceptionFlags                   = OPTIX_EXCEPTION_FLAG_NONE;
    popts.pipelineLaunchParamsVariableName = "c_params";
    popts.usesPrimitiveTypeFlags           = primitiveTypeFlags;
    popts.allowOpacityMicromaps            = 0;
    popts.allowClusteredGeometry           = allowClusteredGeometry ? 1 : 0;
    return popts;
}

struct alignas( 16 ) SbtRecord
{
    unsigned char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

} // namespace

std::string resolvePtxPath()
{
    if ( const char* env = std::getenv( "RTCC_PTX" ) )
        if ( env[0] )
            return env;
#ifdef _WIN32
    char exePath[MAX_PATH] = {};
    if ( GetModuleFileNameA( nullptr, exePath, MAX_PATH ) > 0 )
    {
        std::string exe( exePath );
        const std::size_t slash = exe.find_last_of("\\/");
        if ( slash != std::string::npos )
        {
            const std::string candidate = exe.substr( 0, slash + 1 ) + "rtcc.ptx";
            if ( fileExists( candidate ) )
                return candidate;
        }
    }
#endif
    return "rtcc.ptx";
}

RTPipeline::~RTPipeline()
{
    if ( pipeline_ )
        optixPipelineDestroy( pipeline_ );
    for ( OptixProgramGroup g : groups_ )
        if ( g )
            optixProgramGroupDestroy( g );
    if ( module_ )
        optixModuleDestroy( module_ );
}

void RTPipeline::loadModule( RTContext& ctx, const std::string& ptxPath, int numPayloadValues, int maxRegisterCount )
{
    const auto t0 = std::chrono::steady_clock::now();
    ctx_ = &ctx;
    numPayloadValues_ = numPayloadValues;
    maxRegisterCount_ = maxRegisterCount;

    std::ifstream in( ptxPath, std::ios::binary );
    if ( !in )
        throw std::runtime_error( "RTPipeline::loadModule: cannot open PTX file: " + ptxPath );
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string ptx = ss.str();

    OptixModuleCompileOptions mopts{};
    mopts.maxRegisterCount = static_cast<unsigned int>( maxRegisterCount_ );
    OptixPipelineCompileOptions popts = makeCompileOptions( numPayloadValues_, primitiveTypeFlags_, allowClusteredGeometry_ );

    char   log[16384];
    size_t logSize = sizeof( log );
    const OptixResult r = optixModuleCreate( ctx.optixContext(), &mopts, &popts, ptx.data(), ptx.size(),
                                             log, &logSize, &module_ );
    if ( r != OPTIX_SUCCESS && logSize > 1 )
        std::fprintf( stderr, "[optix module] %s\n", log );
    checkOptix( r, "optixModuleCreate" );
    moduleLoadMs_ = wallMs( t0 );
}

void RTPipeline::build( RTContext& ctx )
{
    const auto t0 = std::chrono::steady_clock::now();
    ctx_          = &ctx;
    if ( !module_ )
        throw std::runtime_error( "RTPipeline::build: module not loaded" );

    OptixProgramGroupDesc descs[3]{};
    descs[0].kind                     = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descs[0].raygen.module            = module_;
    descs[0].raygen.entryFunctionName = "__raygen__rg";
    descs[1].kind                     = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descs[1].miss.module              = module_;
    descs[1].miss.entryFunctionName   = "__miss__ms";
    descs[2].kind                             = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descs[2].hitgroup.moduleCH                = module_;
    descs[2].hitgroup.entryFunctionNameCH     = "__closesthit__ch";
    descs[2].hitgroup.moduleAH                = nullptr;
    descs[2].hitgroup.entryFunctionNameAH     = nullptr;
    descs[2].hitgroup.moduleIS                = customISEntry_ ? module_ : nullptr;
    descs[2].hitgroup.entryFunctionNameIS     = customISEntry_;

    OptixProgramGroupOptions gopts{};
    char   log[16384];
    size_t logSize = sizeof( log );
    OptixResult r  = optixProgramGroupCreate( ctx.optixContext(), descs, 3, &gopts, log, &logSize, groups_ );
    if ( r != OPTIX_SUCCESS && logSize > 1 )
        std::fprintf( stderr, "[optix groups] %s\n", log );
    checkOptix( r, "optixProgramGroupCreate" );

    OptixPipelineCompileOptions popts = makeCompileOptions( numPayloadValues_, primitiveTypeFlags_, allowClusteredGeometry_ );
    OptixPipelineLinkOptions    lopts{};
    lopts.maxTraceDepth = 1;

    logSize = sizeof( log );
    r       = optixPipelineCreate( ctx.optixContext(), &popts, &lopts, groups_, 3, log, &logSize, &pipeline_ );
    if ( r != OPTIX_SUCCESS && logSize > 1 )
        std::fprintf( stderr, "[optix pipeline] %s\n", log );
    checkOptix( r, "optixPipelineCreate" );

    OptixStackSizes stackSizes{};
    for ( OptixProgramGroup g : groups_ )
        checkOptix( optixUtilAccumulateStackSizes( g, &stackSizes, pipeline_ ), "optixUtilAccumulateStackSizes" );
    unsigned int dft = 0, dstate = 0, cont = 0;
    checkOptix( optixUtilComputeStackSizes( &stackSizes, 1, 0, 0, &dft, &dstate, &cont ),
                "optixUtilComputeStackSizes" );
    checkOptix( optixPipelineSetStackSize( pipeline_, dft, dstate, cont, 2 ),
                "optixPipelineSetStackSize" );

    // SBT: [raygen][miss][hitgroup], each record 16-byte aligned.
    SbtRecord records[3]{};
    checkOptix( optixSbtRecordPackHeader( groups_[0], records[0].header ), "optixSbtRecordPackHeader(raygen)" );
    checkOptix( optixSbtRecordPackHeader( groups_[1], records[1].header ), "optixSbtRecordPackHeader(miss)" );
    checkOptix( optixSbtRecordPackHeader( groups_[2], records[2].header ), "optixSbtRecordPackHeader(hitgroup)" );

    sbtBuf_.release();
    sbtBuf_.ensureCapacity( sizeof( records ) );
    sbtBuf_.uploadAsync( records, sizeof( records ), ctx.stream() );
    checkCuda( cudaStreamSynchronize( ctx.stream() ), "cudaStreamSynchronize(SBT upload)" );

    const CUdeviceptr base = reinterpret_cast<CUdeviceptr>( sbtBuf_.data() );
    sbt_                   = {};
    sbt_.raygenRecord           = base;
    sbt_.exceptionRecord        = 0;
    sbt_.missRecordBase         = base + sizeof( SbtRecord );
    sbt_.missRecordStrideInBytes = static_cast<unsigned int>( sizeof( SbtRecord ) );
    sbt_.missRecordCount        = 1;
    sbt_.hitgroupRecordBase     = base + 2 * sizeof( SbtRecord );
    sbt_.hitgroupRecordStrideInBytes = static_cast<unsigned int>( sizeof( SbtRecord ) );
    sbt_.hitgroupRecordCount    = 1;
    sbt_.callablesRecordBase     = 0;
    sbt_.callablesRecordStrideInBytes = 0;
    sbt_.callablesRecordCount    = 0;

    buildMs_ = wallMs( t0 );
}

void RTPipeline::launch( CUstream stream, const LaunchParams& params, unsigned int width )
{
    if ( !pipeline_ )
        throw std::runtime_error( "RTPipeline::launch: pipeline not built" );
    auto it = streamSlots_.find( stream );
    std::size_t slot = 0;
    if ( it == streamSlots_.end() )
    {
        slot = paramsBufs_.size();
        streamSlots_.emplace( stream, slot );
        paramsBufs_.emplace_back();
    }
    else
        slot = it->second;
    RTBuffer& pbuf = paramsBufs_[slot];
    pbuf.ensureCapacity( sizeof( LaunchParams ) );
    pbuf.uploadAsync( &params, sizeof( LaunchParams ), stream );
    checkOptix( optixLaunch( pipeline_, stream, reinterpret_cast<CUdeviceptr>( pbuf.data() ),
                             sizeof( LaunchParams ), &sbt_, width, 1, 1 ),
                "optixLaunch" );
}

} // namespace rtcc