# RESEARCH_NOTES.md — RTCoreCompute phase-zero research

Date: 2026-12-09. Machine: RTX 4060 (Ada, sm_89, 8 GB), driver 580.88, CUDA 13.5,
MSVC 19.44, CMake 4.4.4, i5-14400F, Windows 11. OptiX runtime 9.0.2 (driver-bundled),
headers pinned to 9.0.0. Sources are tagged **[doc]**, **[hdr]** (verified in the
pinned 9.0 headers), **[obs]** (observed on this machine in prior sessions — context,
not results of this project), or **[open]** (unresolved, to be measured here).

## 1. OptiX architecture (smallest useful subset)

**[hdr]** Initialization: `optixInit()` loads the runtime (stub loader resolves
`nvoptix.dll`; on this machine it lives in the DriverStore, not System32 — the
NVIDIA stub's registry fallback handles this, as the prior project verified **[obs]**).
`optixDeviceContextCreate(cudaCtx, opts, &ctx)` binds an OptiX context to an existing
CUDA context: exactly one CUDA context per device is assumed. `optixDeviceContextDestroy`
at teardown.

**[doc]** Modules: PTX is JIT-compiled per device context by `optixModuleCreate`.
Modules cache compiled code on disk keyed by hash; first load on a cold cache is slow
(hundreds of ms) **[obs]**. Program groups (`optixProgramGroupCreate`) bind named entry
points (`__raygen__*`, `__miss__*`, `__closesthit__*`) to a module; pipeline creation
(`optixPipelineCreate`) links groups that are traced across, with compile options
(traversal depth, primitive flags, payload count — `numPayloadValues` must cover every
payload register used). `optixPipelineSetStackSize` sizes per-program stacks; for a
single-level trace with no recursion, small fixed sizes are appropriate **[hdr]**.

Version coupling **[obs, critical]**: CUDA 13.5 emits PTX `.version 8.9/9.x` which the
9.0.2 JIT rejects. Working recipe on this machine: compile with
`nvcc -ptx -arch=compute_89`, then rewrite the `.version` line to `8.8` before module
creation. Headers must also match the runtime major (9.0 headers vs 9.0.2 runtime;
9.1 headers produced ABI errors previously).

**[doc/hdr]** Shader Binding Table: device-memory array of records (16-byte aligned),
each prefixed by a header packed with `optixSbtRecordPackHeader(programGroup)`. Three
sections we need: raygen (1 record), miss (>=1), hitgroup (>=1 per traversed SBT offset).
SBT records are built once and reused across launches. Programs read launch params from
a small device params buffer uploaded per batch (<=64 B; prior microbenchmark showed
params upload inside the ~36 us launch floor, not dominant).

**[doc]** Ray flags control termination/reporting without payloads:
`OPTIX_RAY_FLAG_DISABLE_ANYHIT`, `TERMINATE_ON_FIRST_HIT`, `TERMINATE_ON_CLOSEST_HIT`.
Payload registers (uints via `optixGetPayload_N()`) are the classic result channel;
OptiX 9 additionally exposes hit objects (`optixHitObjectGetPrimitiveIndex`,
`...GetInstanceId`, `...GetTriangleBarycentrics`, `...GetRayTmax`) after `optixTrace`
in raygen **[hdr]**. This project uses the payload path with real miss/closest-hit
programs for the baseline engine (explicit, inspectable data flow); hit objects remain
an option for later experiments. Either way the intersection itself is fixed-function;
only packaging runs on SMs — engine docs must say so.

**[hdr]** Built-in triangles are the strict RT-Core baseline: no custom intersection
program, so traversal + ray/box + ray/triangle tests run in RT hardware.
`optixGetPrimitiveIndex()` returns the triangle index, `optixGetInstanceId()` the
instance id (0 for a bare GAS), and `optixGetTriangleBarycentrics()` the (u,v) of the
hit. Front/back-face culling is a build-time primitive flag — build scenes with culling
disabled unless a test says otherwise.

**Acceleration structures [hdr/doc]**: GAS over triangles
(`OPTIX_BUILD_INPUT_TYPE_TRIANGLES`, vertex buffer + optional index buffer,
`OPTIX_VERTEX_FORMAT_FLOAT3`, `OPTIX_INDEX_FORMAT_UNSIGNED_INT32`); IAS over instances
(`OPTIX_BUILD_INPUT_TYPE_INSTANCES`, `OptixInstance` array: transform, instanceId,
sbtOffset, flags, traversable handle). Flow: `optixAccelComputeMemoryUsage` -> allocate
output+temp -> `optixAccelBuild` -> optionally `optixAccelCompact` (query size first).
Handles are valid while backing storage lives; rebuilds on the same stream serialize
correctly. Compaction typically shrinks memory ~2x at a small extra pass; refit/update
only helps unchanged topology — deferred unless benchmarks justify it.

**[doc]** Launch: `optixLaunch(pipeline, stream, paramsBuf, paramsSize, &sbt, launches...)`
is enqueued on a CUDA stream like a kernel; execution is asynchronous. Launch dimensions
map to `optixGetLaunchIndex()`. No implicit sync. **[open]** CUDA Graph capture around
`optixLaunch` on OptiX 9.0.2/WDDM is unverified — test empirically; do not assume.

## 2. RT-core hardware architecture (Ada)

**[doc]** Ada's third-generation RT cores double ray-triangle intersection throughput
vs Ampere (NVIDIA Ada architecture page). Fixed-function units accelerate BVH node
traversal (ray/AABB tests) and triangle intersection; scheduling/issue live on SMs,
which run raygen/hit programs and consume results. Instance traversal transforms rays
into instance space in hardware. **[open]** NVIDIA publishes no per-SM RT node-test or
triangle-test rates; vendor "RT-TFLOPS" figures are aggregates over undisclosed ray
mixes and must not be quoted as compute rates.

**[obs, prior sessions, same machine]** A 4-instance gate scene sustained ~4.7e9 rays/s
and a 65,536-instance table ~3.5e9 rays/s in single large launches (GPU-resident
results), while per-query submission cost ~53 us/query dominated by launch+sync.
Nsight Compute named the kernel `optixLaunch`; SM/memory counters were readable under
WDDM. These bound what batched traversal can do and motivate the batch-first design;
they are NOT results of this project and will be re-measured by its benchmarks.

Coherence matters **[doc]**: rays sharing direction/neighbouring origins share BVH
prefix traversal; incoherent rays pay per-ray traversal. Early termination (tmax,
first-hit) prunes work. Scene layout is a first-order design variable.

## 3. Performance engineering findings

- **[obs]** Per-launch floor here ~36 us host-side (params upload + launch + sync);
  per-query round trips ~53 us. Batching (>=4,096 queries) makes the floor vanish.
- **[doc]** Streams/events: submit on one stream, record events around work, sync the
  tail event only when host needs results. Double-buffering overlaps upload of batch
  N+1 with execution of N without multi-stream complexity; measure single-stream first.
- **[doc]** Pinned host memory + async copies avoid staging; pageable async copies fall
  back to staged synchronous transfers. Grow-only reused device buffers beat per-batch
  allocation (API cost, fragmentation).
- **[doc]** Events separate GPU time from host submission; wall-clock around
  `optixLaunch` measures submission only. Benchmarks report submit / GPU-event /
  download separately — never conflate.
- **[doc]** Nsight Systems: API/launch timeline. Nsight Compute: metric discovery via
  `--query-metrics` is mandatory; RT-counter availability on Ada/WDDM is **[open]**.
  Replay invalidates absolute timing of the profiled launch; counters complement,
  never replace, event timing.

## 4. Existing implementations studied

| Source | What | Use here |
|---|---|---|
| NVIDIA OptiX programming guide 9.x (raytracing-docs.nvidia.com/optix9) | Pipeline/SBT/AS model, flags, payloads, hit objects | Primary API reference; cross-checked vs 9.0 headers |
| optix-dev headers 9.0.0 (local pin) | Exact signatures for ProgramGroupCreate, PipelineCreate, AccelBuild, SetStackSize, SBT packing | Ground truth; version-matched to runtime |
| NVIDIA OptiX_Apps (github.com/NVIDIA/OptiX_Apps) | Sample engine structure | Patterns only; nothing copied |
| Prior local microbenchmark (rt-core-quark-experiment/profiling) | Launch floor, ray rates, NCU kernel naming here | Calibrates expectations; code not reused (clean-room) |
| Prior rt-compute (read-only reference) | Per-query launching costs; PTX downgrade recipe | Anti-pattern catalogue + PTX fix; architecture not inherited |

Academic BVH-as-computation literature is phase-six material. **[open]** Whether any
published RT throughput figure was measured on Ada-class parts with comparable ray
mixes — re-measure locally regardless.

## 5. Design decisions for v1 (smallest reliable engine)

1. One launch per batch. Rays/results are engine-owned device buffers; raygen indexes
   them by launch index. No per-ray API calls anywhere.
2. Explicit async split: `submit()` enqueues and returns; `wait()`/`retrieve()` separate.
   Sync-on-submit is forbidden by construction.
3. Pipeline+scene reuse: module/groups/pipeline/SBT built once; scenes replaceable;
   params buffer is the only per-launch upload (<=64 B).
4. Payload path for v1 (miss/closest-hit write primId/instanceId/t/bary; raygen stores
   to results buffer). Hit-object variant is a later experiment.
5. Grow-only buffers reused across batches; pinned staging for downloads.
6. Timing built in: submit / GPU-event / download reported separately everywhere.
7. No abstraction ahead of measurement: no multi-stream, graphs, custom intersection,
   or refits until v1 numbers exist.

## 6. Unresolved questions (answered by benchmarks/profiling)

- RT-counter availability on Ada + WDDM via Nsight Compute metric query.
- `optixLaunch` CUDA-Graph capture on OptiX 9.0.2 / driver 580.88.
- GAS compaction size/time at 262k-1M triangles; IAS vs flat GAS rates, same geometry.
- Coherent vs incoherent rate ratio on a deep BVH.
- Payload path vs TERMINATE_ON_CLOSEST_HIT + hit-object path per-ray cost at large batch.
- Pinned vs pageable download crossover size on this PCIe link.