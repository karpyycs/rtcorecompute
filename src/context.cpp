// context.cpp — see context.hpp. This is the ONLY translation unit that includes
// the OptiX stub loader headers, so the runtime function table is defined once.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>

#include "rtcorecompute/context.hpp"

namespace rtcc
{
namespace
{
double msSince( std::chrono::steady_clock::time_point t0 )
{
    return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
}

void optixLogCb( unsigned int level, const char* tag, const char* message, void* /*cbdata*/ )
{
    std::fprintf( stderr, "[optix:%u:%s] %s\n", level, tag ? tag : "?", message ? message : "" );
}
} // namespace

void checkCuda( cudaError_t err, const char* what )
{
    if ( err != cudaSuccess )
        throw std::runtime_error( std::string( what ) + ": CUDA error " +
                                  std::to_string( static_cast<int>( err ) ) + " (" + cudaGetErrorString( err ) + ")" );
}

void checkDriver( CUresult err, const char* what )
{
    if ( err != CUDA_SUCCESS )
    {
        const char* s = nullptr;
        cuGetErrorString( err, &s );
        throw std::runtime_error( std::string( what ) + ": CUresult " + std::to_string( static_cast<int>( err ) ) +
                                  " (" + ( s ? s : "unknown" ) + ")" );
    }
}

const char* optixResultString( OptixResult err )
{
    const char* s = optixGetErrorString( err );
    return s ? s : "unknown OptiX error";
}

void checkOptix( OptixResult err, const char* what )
{
    if ( err != OPTIX_SUCCESS )
        throw std::runtime_error( std::string( what ) + ": OptixResult " + std::to_string( static_cast<int>( err ) ) +
                                  " (" + optixResultString( err ) + ")" );
}

RTContext::RTContext()
{
    const auto t0 = std::chrono::steady_clock::now();

    // CUDA driver: retain the primary context of device 0 and make it current.
    checkDriver( cuInit( 0 ), "cuInit" );
    checkDriver( cuDeviceGet( &device_, 0 ), "cuDeviceGet" );
    checkDriver( cuDevicePrimaryCtxRetain( &cudaCtx_, device_ ), "cuDevicePrimaryCtxRetain" );
    checkDriver( cuCtxSetCurrent( cudaCtx_ ), "cuCtxSetCurrent" );
    checkCuda( cudaSetDevice( 0 ), "cudaSetDevice" );
    cudaDeviceProp prop{};
    checkCuda( cudaGetDeviceProperties( &prop, 0 ), "cudaGetDeviceProperties" );
    std::memcpy( deviceName_, prop.name, sizeof( deviceName_ ) - 1 );

    const auto t1 = std::chrono::steady_clock::now();
    checkOptix( optixInit(), "optixInit" );
    const auto t2 = std::chrono::steady_clock::now();

    OptixDeviceContextOptions opts{};
    opts.logCallbackLevel = 3;
    opts.logCallbackFunction = &optixLogCb;
    checkOptix( optixDeviceContextCreate( cudaCtx_, &opts, &optixCtx_ ), "optixDeviceContextCreate" );
    const auto t3 = std::chrono::steady_clock::now();

    checkCuda( cudaStreamCreateWithFlags( &stream_, cudaStreamNonBlocking ), "cudaStreamCreateWithFlags" );

    timings_.cudaInitMs      = std::chrono::duration<double, std::milli>( t1 - t0 ).count();
    timings_.optixInitMs     = std::chrono::duration<double, std::milli>( t2 - t1 ).count();
    timings_.deviceContextMs = std::chrono::duration<double, std::milli>( t3 - t2 ).count();
    timings_.totalMs         = std::chrono::duration<double, std::milli>( t3 - t0 ).count();
}

RTContext::~RTContext()
{
    if ( stream_ )
    {
        cudaStreamSynchronize( stream_ );
        cudaStreamDestroy( stream_ );
        stream_ = nullptr;
    }
    if ( optixCtx_ )
    {
        optixDeviceContextDestroy( optixCtx_ );
        optixCtx_ = nullptr;
    }
    if ( cudaCtx_ )
    {
        cuCtxSetCurrent( nullptr );
        cuDevicePrimaryCtxRelease( device_ );
        cudaCtx_ = nullptr;
    }
}

} // namespace rtcc