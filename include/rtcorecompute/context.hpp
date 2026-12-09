// context.hpp — CUDA + OptiX device context ownership. One RTContext owns the
// CUDA context, OptiX device context, and the engine's default stream for its
// lifetime. Construction is the only place OptiX initialization happens.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>

namespace rtcc
{

struct InitTimings
{
    double cudaInitMs      = 0.0;
    double optixInitMs     = 0.0;
    double deviceContextMs = 0.0;
    double totalMs         = 0.0;
};

class RTContext
{
  public:
    RTContext();
    ~RTContext();
    RTContext( const RTContext& )            = delete;
    RTContext& operator=( const RTContext& ) = delete;

    OptixDeviceContext optixContext() const { return optixCtx_; }
    CUcontext          cudaContext() const { return cudaCtx_; }
    CUstream           stream() const { return stream_; }
    int                deviceOrdinal() const { return ordinal_; }
    const char*        deviceName() const { return deviceName_; }
    const InitTimings& initTimings() const { return timings_; }

  private:
    CUcontext          cudaCtx_  = nullptr;
    OptixDeviceContext optixCtx_ = nullptr;
    CUstream           stream_   = nullptr;
    CUdevice           device_   = 0;
    int                ordinal_  = 0;
    char               deviceName_[256] = {};
    InitTimings        timings_{};
};

// Error helpers: throw std::runtime_error with API + message on failure.
void        checkCuda( cudaError_t err, const char* what );
void        checkDriver( CUresult err, const char* what );
void        checkOptix( OptixResult err, const char* what );
const char* optixResultString( OptixResult err ); // wraps optixGetErrorString

} // namespace rtcc