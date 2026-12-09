// batch.hpp — the batch execution engine.
// One submission = one optixLaunch over a whole ray buffer. Submission is
// asynchronous; completion and result retrieval are explicit separate calls.
// v1 contract: a single in-flight submission at a time on the context stream.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <cuda_runtime.h>
#include <optix.h>
#include "rtcorecompute/buffer.hpp"
#include "rtcorecompute/context.hpp"
#include "rtcorecompute/pipeline.hpp"
#include "rtcorecompute/types.hpp"

namespace rtcc
{

struct BatchStats
{
    double      submitMs   = 0.0; // host wall: submit() until optixLaunch enqueued
    double      gpuMs      = 0.0; // CUDA-event time on stream (upload+launch)
    double      downloadMs = 0.0; // host wall: result download (+ staging copy)
    double      totalMs    = 0.0; // host wall end-to-end for executeSync()
    std::size_t rays       = 0;
};

class RayEngine
{
  public:
    RayEngine( RTContext& ctx, RTPipeline& pipeline );
    ~RayEngine();
    RayEngine( const RayEngine& )            = delete;
    RayEngine& operator=( const RayEngine& ) = delete;

    struct Submission
    {
        cudaEvent_t startEvent = nullptr;
        cudaEvent_t endEvent   = nullptr;
        std::size_t count      = 0;
        bool        active     = false;
    };

    // Enqueue upload + launch on the context stream and return immediately.
    // No synchronization happens here.
    Submission submit( OptixTraversableHandle handle, const RayInput* hostRays, std::size_t count, std::uint32_t flags = 0 );
    // Block until the submission's end event completes. Events are engine-owned
    // and reused across submissions, never destroyed here.
    void wait( Submission& sub );
    // wait() + download results into hostOut (count HitResults). Uses pinned staging.
    void retrieve( Submission& sub, HitResult* hostOut );

    // Convenience: submit+wait+download with full timing breakdown.
    BatchStats executeSync( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<HitResult>& out );
    // Minimal-mode variant: results are MinimalResult (16 B/ray, no barycentrics).
    BatchStats executeSyncMinimal( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<MinimalResult>& out );
    // Packed-8B variant (flat-scene prim-only consumers; drops instanceId/bary).
    BatchStats executeSyncPacked8( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<Packed8Result>& out );
    // GPU radix-sorts rays by (dir octant, origin Morton) for traversal coherence,
    // launches with indirect indexing (results land in original order). Full 32B results, per-ray identical
    // to executeSync. Sort cost ~1.5ms/1M rays pays off after ~3 launches of a set.
    BatchStats executeSyncSorted( OptixTraversableHandle handle, const std::vector<RayInput>& rays, std::vector<HitResult>& out );

    // Device-resident fast path (benchmarks): explicit buffer management.
    void        ensureRayCapacity( std::size_t rays, bool minimal = false );
    RayInput*   rayDevicePtr() { return rays_.dataAs<RayInput>(); }
    HitResult*  resultDevicePtr() { return results_.dataAs<HitResult>(); }
    void        uploadRaysAsync( const RayInput* hostRays, std::size_t count, cudaStream_t stream );
    void        launchBatch( OptixTraversableHandle handle, std::size_t count, cudaStream_t stream, std::uint32_t flags = 0 );
    void        downloadMinimalSync( MinimalResult* hostOut, std::size_t count );
    void        downloadPackedSync( Packed8Result* hostOut, std::size_t count );
    void        downloadResultsSync( HitResult* hostOut, std::size_t count );

    const BatchStats& lastStats() const { return lastStats_; }
    RTContext&        context() { return ctx_; }

  private:
    RTContext&   ctx_;
    RTPipeline&  pipeline_;
    RTBuffer     rays_;
    RTBuffer     results_;
    PinnedBuffer staging_;
    RTBuffer     sortKeys_, sortIdx_, sortInv_, sortTmp_, sortedRays_, sortedResults_;
    BatchStats   lastStats_{};
    bool         inFlight_ = false;
    cudaEvent_t  startEvent_ = nullptr; // reused across submissions, created lazily
    cudaEvent_t  endEvent_   = nullptr;
    void         ensureEvents();
};

} // namespace rtcc