// pipeline.hpp — OptiX module + program groups + pipeline + SBT, built once
// and reused for every launch. The SBT contains exactly 1 raygen, 1 miss and
// 1 hitgroup record; scenes are selected per launch through launch params.
#pragma once
#include <map>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <optix.h>
#include "rtcorecompute/buffer.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/types.hpp"

namespace rtcc
{

class RTPipeline
{
  public:
    RTPipeline() = default;
    ~RTPipeline();
    RTPipeline( const RTPipeline& )            = delete;
    RTPipeline& operator=( const RTPipeline& ) = delete;

    // Read PTX file and create the OptiX module (JIT happens here).
    // numPayloadValues must match the module's programs (default 6 = raygen.cu).
    void loadModule( RTContext& ctx, const std::string& ptxPath, int numPayloadValues = 6, int maxRegisterCount = 0 );
    // Create program groups, pipeline, stack sizes and SBT. Requires module.
    void build( RTContext& ctx );
    // Primitive-type flags for pipeline compile options (default: triangles
    // only). Set before loadModule() for displaced-micro-mesh scenes.
    void setPrimitiveTypeFlags( unsigned int flags ) { primitiveTypeFlags_ = flags; }
    // Enable clustered geometry (cluster AS) in pipeline compile options.
    // Set before loadModule().
    void setAllowClusteredGeometry( bool on ) { allowClusteredGeometry_ = on; }
    // Use a custom intersection program from the same module in the (single)
    // hitgroup, named by entry function (e.g. "__intersection__is"). nullptr
    // (default) = built-in intersection for triangles/DMM/clusters.
    void setCustomIntersectionEntry( const char* entry ) { customISEntry_ = entry; }

    // Enqueue one launch on `stream`. Params (<=32 B) are uploaded to a reused
    // device buffer on the same stream first, then optixLaunch is called.
    void launch( CUstream stream, const LaunchParams& params, unsigned int width );

    double moduleLoadMs() const { return moduleLoadMs_; }
    double buildMs() const { return buildMs_; }
    bool   ready() const { return pipeline_ != nullptr; }

  private:
    int                    numPayloadValues_ = 6;
    unsigned int           primitiveTypeFlags_ = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    bool                   allowClusteredGeometry_ = false;
    const char*            customISEntry_ = nullptr;
    int                    maxRegisterCount_ = 0;
    RTContext*             ctx_ = nullptr;
    OptixModule            module_   = nullptr;
    OptixProgramGroup      groups_[3] = { nullptr, nullptr, nullptr };
    OptixPipeline          pipeline_  = nullptr;
    RTBuffer               sbtBuf_;
    std::map<CUstream, std::size_t> streamSlots_;
    std::vector<RTBuffer>  paramsBufs_; // one params buffer per stream (multi-stream safe)
    OptixShaderBindingTable sbt_{};
    double                 moduleLoadMs_ = 0.0;
    double                 buildMs_      = 0.0;
};

// Locate rtcc.ptx: $RTCC_PTX env, then next to the running executable, then CWD.
std::string resolvePtxPath();

} // namespace rtcc