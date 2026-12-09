// scene.hpp — acceleration-structure scenes.
//
// A scene is always GAS -> IAS (a single identity instance for flat triangle
// meshes), so `handle()` is uniform and instanceId is meaningful (0 for flat
// scenes; the spec id for instanced scenes). Geometry/instance buffers stay
// alive inside the scene object for as long as the handle is used — the GAS
// references the vertex buffer during traversal.
//
// Compaction is on by default: builds emit OPTIX_PROPERTY_TYPE_COMPACTED_SIZE,
// then optixAccelCompact replaces the storage when smaller. Build wall time
// (including host->device upload and a confirming stream sync) is recorded.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <optix.h>
#include "rtcorecompute/buffer.hpp"
#include "rtcorecompute/context.hpp"

namespace rtcc
{

struct InstanceSpec
{
    float         translation[3] = { 0.0f, 0.0f, 0.0f };
    float         scale[3]       = { 1.0f, 1.0f, 1.0f };
    float         matrix[12]     = {}; // full 3x4 row-major if hasMatrix
    bool          hasMatrix      = false;
    std::uint32_t id             = 0;
};

class RTScene
{
  public:
    RTScene() = default;
    ~RTScene() = default;
    RTScene( const RTScene& )            = delete;
    RTScene& operator=( const RTScene& ) = delete;
    RTScene( RTScene&& )                 = delete;
    RTScene& operator=( RTScene&& )      = delete;

    // Flat triangle mesh. vertsXYZ: nVerts*3 floats. indices may be nullptr
    // (non-indexed triangle soup, nVerts divisible by 3).
    void buildTriangles( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                         const std::uint32_t* indices, std::size_t nIndices, bool compact = true,
                         unsigned int extraBuildFlags = 0 );

    // Triangle soup as displaced micro-mesh primitives: each base triangle
    // gets one displacement micromap (all-zero displacement amounts, i.e. a
    // flat subdivision) at the given level/format. dirsXYZ is per-vertex
    // float3 displacement directions (nullptr = (0,0,1) for every vertex).
    // format: 1=64-micro/64B, 2=256-micro/128B, 3=1024-micro/128B.
    void buildTrianglesDMM( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                            const float* dirsXYZ, int subdivisionLevel, unsigned int format,
                            bool compact = true );

    // One triangle (9 floats) replicated as instances at spec translations
    // with spec.id as OptixInstance.instanceId.
    void buildInstances( RTContext& ctx, const float* singleTriVertsXYZ,
                         const std::vector<InstanceSpec>& specs, bool compact = true,
                         unsigned int extraBuildFlags = 0 );

    // Multi-triangle soup GAS instanced with per-instance transforms/ids.
    void buildInstancesSoup( RTContext& ctx, const float* vertsXYZ, std::size_t nVerts,
                             const std::vector<InstanceSpec>& specs, bool compact = true,
                             unsigned int extraBuildFlags = 0 );

    // Raw GAS handle (skips the IAS level; valid for flat scenes, instanceId==0).
    OptixTraversableHandle gasHandle() const { return gasHandle_; }
    const void*            gasDevicePtr() const { return gasBuf_.data(); }
    const void*            vertexDevicePtr() const { return vertexBuf_.data(); }

    OptixTraversableHandle handle() const { return handle_; }
    std::size_t            gasBytes() const { return gasBytes_; }
    std::size_t            iasBytes() const { return iasBytes_; }
    std::size_t geometryBytes() const
    {
        return vertexBuf_.capacity() + indexBuf_.capacity() + instanceBuf_.capacity() +
               dmmArrayBuf_.capacity() + dmmValuesBuf_.capacity() + dirBuf_.capacity();
    }
    std::size_t            triangleCount() const { return triCount_; }
    std::size_t            instanceCount() const { return instCount_; }
    double                 buildMs() const { return buildMs_; }       // wall incl. upload+sync
    double                 accelBuildMs() const { return accelMs_; }  // GPU-event time in optixAccelBuild calls
    bool                   valid() const { return handle_ != 0; }

  private:
    void buildGas( RTContext& ctx, bool compact );
    void buildIas( RTContext& ctx, bool compact );

    RTBuffer vertexBuf_, indexBuf_, gasBuf_, iasBuf_, instanceBuf_;
    RTBuffer dmmArrayBuf_, dmmValuesBuf_, dmmDescBuf_, dirBuf_;
    bool     dmmEnabled_ = false;
    unsigned int dmmLevel_  = 0;
    unsigned int dmmFormat_ = 1;
    OptixDisplacementMicromapUsageCount dmmUsage_{};

    OptixTraversableHandle gasHandle_ = 0;
    OptixTraversableHandle handle_    = 0;
    std::size_t            gasBytes_  = 0;
    std::size_t            iasBytes_  = 0;
    std::size_t            triCount_  = 0;
    std::size_t            instCount_ = 0;
    std::size_t            vertCount_ = 0;
    std::size_t            idxCount_  = 0; // 0 = non-indexed
    double                 buildMs_   = 0.0;
    double                 accelMs_   = 0.0;
    unsigned int           extraFlags_ = 0;
};

} // namespace rtcc