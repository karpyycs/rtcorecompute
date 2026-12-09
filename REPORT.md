# REPORT.md — RTCoreCompute first milestone

Date: 2026-12-09. Hardware/software: RTX 4060 (AD107, sm_89, 8 GB), driver
580.88, CUDA 13.5.79, MSVC 19.44, CMake 4.4.4, OptiX runtime 9.0.2 (driver
bundle) with 9.0.0 headers. All numbers below are measured by this project's
own benchmarks (`results/*.csv`) unless explicitly marked as development
observations. Run-to-run variance at peak ray rates is roughly ±15–20%.

## Milestone checklist (§12 of the brief) — evidence

| # | Requirement | Status / evidence |
|---|---|---|
| 1 | Independent project configures | `scripts\build.bat` (CMake + VS2022), exit 0 |
| 2 | Builds with installed toolchain | Release build green; PTX via nvcc + `.version 8.8` rewrite |
| 3 | OptiX initializes | `RTContext`: cuda init 79.5 ms first cycle, optixInit 2.5 ms, device ctx 80 ms first / ~44 ms repeat (`results/init.csv`) |
| 4 | Built-in triangle AS created | GAS+IAS scenes, 1 to 1,048,576 triangles (`results/scene.csv`) |
| 5 | Ray-generation pipeline created | module+3 groups+pipeline+SBT; module load 0.21–0.40 ms cached (first-ever JIT during development: 191 ms), pipeline build 11.4–12.7 ms |
| 6 | Large batches submitted | 1 launch per batch, up to 4,194,304 rays (`results/rays.csv`) |
| 7 | Hit/miss correct | 16/16 known-answer checks PASS (`tests/correctness_test.cpp`, exit 0) |
| 8 | Primitive IDs correct | 512-triangle grid: every centroid ray returns its own primId at t=3; instances return ids 7/8/9 |
| 9 | Results in GPU buffers | HitResult[] device buffer written by raygen; download only on retrieve |
| 10 | No per-ray CPU sync | structural: submit/wait/retrieve split; launch bench quantifies the floor this avoids (~31 µs) |
| 11 | Pipeline+scene reused | all benchmarks reuse one pipeline/scene across reps; repeat execution bit-identical |
| 12 | 1M-ray test | batches 1,048,576 and 4,194,304 in every workload; hit fractions sane |
| 13 | CSV results | `results/{init,scene,scene_inst,rays,launch,transfer}.csv`, flushed per row |
| 14 | Submit / GPU / download separated | BatchStats + launch/rays CSV columns keep them apart |
| 15 | Profiling evidence | Nsight Systems + Nsight Compute runs; summaries in `results/` (below) |
| 16 | Reproducible scripts | `scripts/{build,test,run,benchmark,profile}.bat` |
| 17 | Prior projects untouched | `rt-compute` git status identical before/after (pre-existing local edits only); `llama.cpp-quark` clean on `quark`; Quark GGUF not accessed (note: it is no longer present at the previously documented Desktop path — moved/removed outside this work) |

## Correctness (built-in triangle path)

`rtcc_test.exe` — **16 checks, 0 failures**, exit 0 (reproduced after every
change, including the Phase-5 experiment and its revert):

- Single triangle: center hit (prim 0, inst 0, t=5.000000, bary (0.25, 0.5)
  exact), outside miss, behind miss, near-vertex hit, tmin exclusion miss,
  tmax exclusion miss, back-face hit (no culling with `OPTIX_RAY_FLAG_NONE`).
- Async submit/retrieve path returns identical results.
- 16×16-cell grid (512 triangles): all 512 centroid rays hit their own
  triangle at t=3; repeated execution bit-identical.
- Instanced scene: 3 instances → instance ids 7/8/9, prim 0, t=4.

Two real bugs were found and fixed by these tests during bring-up (both in
scene construction): non-indexed soup needs `indexFormat=NONE` +
`numIndexTriplets=0` (otherwise an empty GAS is built silently), and the
compacted-size emit property requires `OPTIX_BUILD_FLAG_ALLOW_COMPACTION`.

## Benchmark results

### Initialization (`results/init.csv`, 5 cycles in one process, destruct/recreate)

| Phase | Cycle 0 | Cycles 1–4 |
|---|---|---|
| CUDA init | 79.5 ms | ~0.006 ms |
| optixInit | 2.5 ms | ~0.13 ms |
| Device context create | 80.1 ms | 42–46 ms |
| Module load (JIT) | 0.40 ms (disk-cached) | 0.21–0.26 ms |
| Pipeline+groups+SBT build | 12.7 ms | 11.4–12.1 ms |

The first-ever module JIT on this machine (cold cache, observed during
development before the disk cache existed) took ≈191 ms. cudaMalloc 64 MiB:
0.14 ms; cudaMallocHost 64 MiB: 7.4 ms.

### Scenes (`results/scene.csv`, `scene_inst.csv`)

| Triangles | GAS raw | GAS compacted | Build wall (compact) | Accel GPU (compact) |
|---:|---:|---:|---:|---:|
| 1 | 2,304 B | 896 B | 0.31 ms | 0.13 ms |
| 65,536 | 4,269,824 B | 2,339,072 B | 1.59 ms | 0.44 ms |
| 1,048,576 | 68,275,712 B | 38,416,768 B | 13.12 ms | 4.52 ms |

Compaction saves ~44% at 1M triangles. IAS for 65,536 instances of one
triangle: 10,956,928 B, build wall 3.87 ms (accel GPU 0.59 ms). Vertex storage
for the 1M-triangle soup is 37,748,816 B on top of the GAS.

### Ray throughput (`results/rays.csv`; 131,072-triangle grid, rays resident on GPU)

Peak rates per workload (event-timed loops; upload excluded, download timed
separately in launch mode):

| Workload | Peak | At batch | ns/ray | Hit frac |
|---|---:|---:|---:|---:|
| coherent_hit | 2.78e9 rays/s | 4,194,304 | 0.360 | 1.00 |
| coherent_miss | 5.22e9 rays/s | 262,144 | 0.192 | 0.00 |
| mixed (50/50) | 2.93e9 rays/s | 1,048,576 | 0.342 | 0.50 |
| incoherent_hit | 2.56e9 rays/s | 1,048,576 | 0.390 | 1.00 |
| incoherent_random | 3.12e9 rays/s | 4,194,304 | 0.321 | 0.41 |

Batch scaling is the story: at batch=1 every workload costs ~20–27 µs/ray
(the launch floor); at 4,096 rays ~5–9 ns/ray; at ≥65,536 rays ≤0.65 ns/ray.
Coherence gains are small on this shallow plane BVH (incoherent_hit is within
~10% of coherent_hit at large batch) — the large-batch regime is bounded by
memory traffic (32 B ray read + 32 B result write per ray), not traversal
coherence. See Profiling.

### Launch overhead (`results/launch.csv`; 1-triangle scene, means over batches 1–4096)

| Mode | Mean µs/launch | Range |
|---|---:|---:|
| submit only (host wall, enqueued) | 23.2 | 17.0–29.8 |
| launch + stream sync | 30.8 | 29.3–34.2 |
| launch + sync + download | 31.9 | 28.3–38.2 |

Batch-independent up to 4,096 rays: any per-query submission design pays
~31 µs per ray. This is the number the batch architecture exists to avoid.

### Transfers (`results/transfer.csv`, best of 5, reused buffers)

At 64 MiB: pinned async 13,245 MB/s H2D and 13,177 MB/s D2H (≈ PCIe gen4 x16
practical rate); pageable sync 11,764 / 12,297 MB/s. Pinned wins clearly from
64 KiB upward in D2H (8,533 vs 3,779 MB/s at 64 KiB); at 4 KiB both are
latency-dominated (2–9 µs absolute).

## Profiling

**Nsight Systems** (`scripts/profile.bat`, `results/nsys_stats.txt`): launch
mode shows 14,000 `optixLaunch` kernels (99.9% of GPU kernel time, avg
4.8 µs at these small batches) and API time dominated by per-launch traffic:
14,007 `cudaMemcpyAsync` (our 32 B params uploads, avg 8.2 µs API time each
including OptiX-internal staging visible as 14,000 `cuMemcpyDtoDAsync_v2`) and
event/sync calls. No synchronization exists in the submission path; syncs in
the profile are the benchmark's own deliberate launch_sync measurements.

**Nsight Compute**: metric discovery first — `--query-metrics` lists 4,686
lines for this device/driver and contains **no RT/trace/ray/BVH/intersection
counters at all** (full query saved as `results/ncu_metrics_query.txt`).
RT-core utilization therefore cannot be read from a counter on this stack;
it is established here by (a) controlled workloads whose answers depend on
hardware traversal/intersection, and (b) SM/memory counters:

- Tiny launches (7 / 1 / 512 rays): durations 13.7 / 11.6 / 12.9 µs,
  SM throughput 0.04% / 0.04% / 0.44%, DRAM 1.09% / 1.23% / 3.26% — latency
  bound, as expected.
- A ~1M-ray coherent-hit launch (via `--launch-skip`): 462 µs under replay,
  SM throughput 26.7%, DRAM/memory throughput 56.0%, warps active 30.9%.
  The kernel appears as `optixLaunch`; that name alone is not evidence of
  RT utilization — the evidence is the workload construction plus these
  counters plus timing.

## Bottlenecks and the Phase-5 experiment

Top three costs, in order:

1. **Launch submission floor (~23 µs host, ~31 µs with sync)** — dominates
   everything below ~4,096 rays/batch; amortized to <0.01 ns/ray at 4M rays.
2. **Memory traffic at large batch** — 64 B/ray minimum (ray in + result out);
   at 2.8e9 rays/s that is ~179 GB/s of the ~272 GB/s DRAM peak, consistent
   with the 56% DRAM figure above. The next lever is result-layout size,
   not traversal.
3. **Cold module JIT (~191 ms first-ever)** — once per module per machine;
   ~0.2 ms from disk cache thereafter. Amortized by pipeline reuse.

Controlled experiment (one factor: skip the per-launch params upload when
params are unchanged): submit-only mean went from **20.83 µs (before,
`results/launch_before.csv`) to 21.19 µs (after)** — no genuine benefit; the
32 B async upload is not the launch cost, `optixLaunch` submission itself is.
**The change was reverted** per the keep-only-if-beneficial rule; the shipped
code always uploads params. Correctness passed both before and after.

## Limitations and next steps (not done here)

- Single in-flight submission; traversal depth capped at IAS→GAS (2 levels);
  payload path only (hit-object variant untested); no CUDA Graphs (capture
  compatibility of `optixLaunch` on 9.0.2/WDDM still unverified); no
  double-buffering overlap measurements.
- No RT-specific hardware counters exist on this stack — future utilization
  claims must keep using controlled-workload timing + SM/memory counters.
- Phase 6 candidates, in suggested order: (a) result-layout shrink
  (e.g. pack barycentrics/ids) to attack bottleneck #2 with a before/after
  rays run; (b) hit-object termination path vs payload path at 4M rays;
  (c) CUDA Graph capture test for repeated identical launches; (d) only then
  computational experiments (lookup/classification/search) on the engine,
  each with RT/SM/CPU accounting as in `README.md`.

## Reproduce

```bat
scripts\build.bat
scripts\test.bat
scripts\benchmark.bat          :: or: build\Release\rtcc_bench.exe rays
scripts\profile.bat            :: Nsight Systems (optional)
```

Preservation: this project was built in `C:\Users\Administrator\RTCoreCompute`
as its own Git repository. `C:\Users\Administrator\rt-compute` and
`C:\Users\Administrator\llama.cpp-quark` were not modified (verified by
`git status` before/after; rt-compute shows only its pre-existing local edits).