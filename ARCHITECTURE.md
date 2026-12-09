# ARCHITECTURE.md

## Design in one paragraph

Own expensive things once (context, pipeline, SBT, scenes, buffers), submit
work as whole batches (one launch), never synchronize in the submission path,
and measure submit / GPU / download separately. Everything else is subordinate
to those four rules, which come directly from the measured failure mode of the
previous per-query design (~30 µs of launch+sync overhead per query).

## Components

- **RTContext** (`context.hpp`) — retains the CUDA primary context of device 0,
  calls `optixInit`, creates the OptiX device context and one non-blocking
  stream. Records init-phase timings. The OptiX stub loader is included in
  exactly one TU (`src/context.cpp`) so the runtime function table is defined
  once; other TUs link against it.
- **RTBuffer / PinnedBuffer** (`buffer.hpp`) — grow-only RAII allocations.
  Growth frees the old allocation; contents are not preserved (documented).
  Checked extents on every transfer.
- **RTScene** (`scene.hpp`) — always GAS→IAS: flat triangle meshes get a
  single identity instance, so `handle()` is uniform and instance ids are
  meaningful. Geometry buffers stay alive inside the scene (the GAS references
  them during traversal). Builds are stream-ordered and confirmed with a sync
  so `buildMs` (wall, incl. upload) and `accelBuildMs` (GPU events around
  `optixAccelBuild` only) are both recorded. Compaction uses the emitted
  `OPTIX_PROPERTY_TYPE_COMPACTED_SIZE` (OptiX 9.0 has no sizes-struct field;
  `OPTIX_BUILD_FLAG_ALLOW_COMPACTION` must be set when emitting it).
- **RTPipeline** (`pipeline.hpp`) — module → 3 program groups (raygen, miss,
  closest-hit) → pipeline (payload=6, attributes=2, triangles only, launch
  params variable `c_params`, trace depth 1) → stack sizes via
  `optixUtilAccumulateStackSizes` + `optixUtilComputeStackSizes` → SBT with
  exactly 1+1+1 records. Per launch: upload the 32 B params struct on the
  caller's stream, then `optixLaunch`.
- **RayEngine** (`batch.hpp`) — owns ray/result device buffers (grow-only) and
  the submission lifecycle. `submit()` enqueues upload+launch and returns;
  `wait()` syncs the end event; `retrieve()` downloads through pinned staging.
  v1 contract: one in-flight submission at a time. A device-resident fast path
  (`uploadRaysAsync`/`launchBatch`/`downloadResultsSync`) serves benchmarks
  that reuse resident rays across reps.

## Data flow per batch

```
host rays ──async──▶ device ray buffer ──▶ optixLaunch (1 per batch)
   raygen (SM): load ray, optixTrace ──▶ RT cores traverse BVH + intersect
   miss/closest-hit (SM): payload = {hit, primId, instId, t, baryU, baryV}
   raygen stores HitResult[launchIndex] in device results buffer
device results ──async──▶ pinned staging ──▶ host out (retrieve path)
```

## Key constraints / gotchas found (also in RESEARCH_NOTES.md)

- Headers must match the driver runtime major (9.0 headers vs 9.0.2 runtime).
- PTX `.version` must be 8.8 for the 9.0.2 JIT with CUDA 13.5 nvcc output.
- Non-indexed triangle soup: `indexBuffer=0`, `numIndexTriplets=0`,
  `indexFormat=OPTIX_INDICES_FORMAT_NONE`; any other combination builds an
  empty GAS or fails validation. `numSbtRecords` must be 1.
- Instance transform is row-major 3×4 (translation at flat indices 3, 7, 11).
- Traversal depth is capped at 2 stack levels (IAS→GAS) in v1; deeper graphs
  need a stack-size/depth change in `RTPipeline::build`.
- No RT-specific Nsight Compute counters exist on this stack (metric query
  evidence in `results/`); utilization is established by controlled timing +
  SM/memory counters, never by kernel name alone.

## Deliberately not in v1

Multi-stream execution, CUDA Graphs, double buffering, hit-object path,
custom intersection programs, refit/update, motion, opacity micromaps.
Each needs a measured reason to exist first.