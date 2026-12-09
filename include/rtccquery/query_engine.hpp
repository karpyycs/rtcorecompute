// query_engine.hpp — reusable spatial-query façade over RTCoreCompute.
//
// Persistent scene + repeated ray queries. Traversal/intersection run on RT
// cores (built-in triangles); this layer only converts buffers and splits the
// full (32 B) / minimal (16 B) result modes of the engine into a small API.
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "rtcorecompute/types.hpp"

namespace rtccq
{

enum class ResultMode
{
    Full,    // hit, primId, instanceId, t, barycentrics
    Minimal  // hit, primId, instanceId, t (barycentrics returned as 0)
};

struct QueryHit
{
    bool          hit        = false;
    std::uint32_t primId     = 0;
    std::uint32_t instanceId = 0;
    float         t          = -1.0f;
    float         baryU      = 0.0f;
    float         baryV      = 0.0f;
};

struct QueryTimings
{
    double submitMs   = 0.0;
    double gpuMs      = 0.0;
    double downloadMs = 0.0;
    double totalMs    = 0.0;
};

class SpatialQueryEngine
{
  public:
    // ptxPath empty -> rtcc::resolvePtxPath() (env RTCC_PTX / exe dir / cwd).
    explicit SpatialQueryEngine( const std::string& ptxPath = "" );
    ~SpatialQueryEngine();
    SpatialQueryEngine( const SpatialQueryEngine& )            = delete;
    SpatialQueryEngine& operator=( const SpatialQueryEngine& ) = delete;

    // Build (or replace) the persistent scene. verts: indexed vertex pool;
    // tris: index triplets into verts. Compaction is applied.
    void buildScene( const std::vector<std::array<float, 3>>& verts,
                     const std::vector<std::array<std::uint32_t, 3>>& tris );

    // Synchronous query against the persistent scene. Timings of the most
    // recent query are available via lastTimings().
    std::vector<QueryHit> query( const std::vector<rtcc::RayInput>& rays, ResultMode mode = ResultMode::Full );

    const QueryTimings& lastTimings() const { return timings_; }
    bool                ready() const { return ready_; }
    std::size_t         triangleCount() const { return triCount_; }
    double              sceneBuildMs() const { return sceneBuildMs_; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    QueryTimings          timings_{};
    std::size_t           triCount_     = 0;
    double                sceneBuildMs_ = 0.0;
    bool                  ready_        = false;
};

} // namespace rtccq