# RTCoreCompute

A clean-room, experimental OptiX engine for NVIDIA RT Cores on the RTX 4060
(Windows 11, driver 580.88, CUDA 13.5, OptiX 9.0.2 runtime / 9.0 headers).
Built independently of the earlier `rt-compute` experiment (which was read as a
reference; none of its architecture or code is used here). The earlier projects
(`rt-compute`, `llama.cpp-quark`) are untouched by this project.

## What it is

A minimal, reusable foundation for experiments that use **hardware ray
traversal/intersection** as the computational primitive:

- `RTContext` — CUDA + OptiX context and engine stream (RAII).
- `RTScene` — GAS (built-in triangles) + IAS (instances) acceleration
  structures, with optional compaction. Scenes are reusable handles.
- `RTPipeline` — one OptiX module (raygen/miss/closest-hit), program groups,
  pipeline and SBT, built once and reused for every launch.
- `RayEngine` — the batch executor: **one `optixLaunch` per batch**, fully
  asynchronous submission, explicit wait/retrieve, grow-only device buffers.
- `RTBuffer` / `PinnedBuffer` — RAII device/pinned-host buffers.

### Honest execution accounting

| Work | Runs on |
|---|---|
| BVH traversal, ray/AABB tests, ray/triangle intersection (built-in triangles) | **RT cores (fixed function)** |
| Raygen/miss/closest-hit programs: load ray, package primitive/instance ids, t, barycentrics into the results buffer | GPU SMs |
| Setup, submission, retrieval, verification | CPU |

There is no custom intersection program and no CUDA/Tensor-Core computation of
the result. The data-dependent result (hit/miss, primitive id, instance id,
t, barycentrics) comes from the hardware triangle-intersection path.

## Build & run

```bat
scripts\build.bat
scripts\test.bat          :: known-answer correctness suite (exit 0 = PASS)
scripts\benchmark.bat     :: all benchmarks -> results\*.csv
build\Release\rtcc_bench.exe rays
```

Requirements: Visual Studio 2022 (MSVC 19.44), CMake ≥3.24, CUDA toolkit 13.5
at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5` (override with
`-DCUDAToolkit_ROOT=...`). The device module is compiled with
`nvcc -ptx -arch=compute_89` and its `.version` is rewritten to 8.8, which is
what the driver-bundled OptiX 9.0.2 JIT accepts on this machine (see
`RESEARCH_NOTES.md`).

## Layout

```
include/rtcorecompute/   public API (context, scene, pipeline, batch, buffer, types)
src/                     implementation
device/                  raygen.cu (all device programs) + params.hpp
benchmarks/bench.cpp     init / scene / scene-inst / rays / launch / transfer modes
tests/correctness_test.cpp
results/                 CSVs + profiling summaries (regenerate via scripts)
RESEARCH_NOTES.md  ARCHITECTURE.md  REPORT.md
third_party/optix/       NVIDIA OptiX 9.0 headers (vendored, unmodified)
```

## Status (v0.2 — Phase 2 complete; see REPORT_PHASE2.md)

Minimal-result mode, streams/overlap/graph verdicts (graphs: not capturable
on OptiX 9.0.2), scene scaling, methodology audit with 3-trial repeats and
L2/DRAM byte-counter analysis, and the `rtccquery` spatial-query library
with a CUDA brute-force cross-check (131,072/131,072 agreement). v0.1 tag
remains the stable baseline.

## Status (first milestone)

Verified: real built-in-triangle traversal on the RTX 4060; 16/16 correctness
checks; scene reuse; single-launch batches up to 4,194,304 rays; peak measured
throughput 5.2e9 rays/s (coherent miss) and 2.8e9 rays/s (coherent hit) with
results resident on GPU. See `REPORT.md` for the full measured numbers,
profiling findings (including which hardware counters do **not** exist), and
the bottleneck analysis. Phase 6 (computational experiments on top of the
engine) has deliberately not started yet.