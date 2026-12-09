// REPORT_RTPEAK.md — Extracting the RTX 4060's RT-Core peak (the "35 RT TFLOPS" goal)
//
// Hardware: RTX 4060 (AD107, 24 SMs), driver 580.88, CUDA 13.5, OptiX 9.0.2.
// Code: apps/rtpeak_demo.cpp (+ device/raygen_sat.cu 6-payload lean module,
// device/raygen_sat1.cu 1-payload lean module). Data: results/rtpeak.csv
// (NCU profiling rows in that file are replay-distorted; rate stats below are
// from the unprofiled runs quoted here). Engine regression: rtcc_test 18/18 PASS.

## What "35 RT TFLOPS" means (definition research)

NVIDIA's Ada whitepaper spec tables give RT TFLOPS per SKU. Across every SKU
the value factorizes exactly as SMs x boost-clock x K_gen:

| GPU | SMs | Boost | RT TFLOPS | K = TFLOPS/(SM*GHz) |
|---|---|---|---|---|
| RTX 2080 Ti (Turing) | 68 | 1635 MHz | 42.9 | 386 |
| RTX 3090 Ti (Ampere) | 84 | 1860 MHz | 78.1 | 500 |
| RTX 4090 (Ada) | 128 | 2520 MHz | 191 | 592 |
| RTX 4080 (Ada) | 76 | 2505 MHz | 112.7 | 592 |
| RTX 4060 (Ada) | 24 | 2460 MHz | 35 (spec sheets) | 592 |

So the RTX 4060's "35 RT TFLOPS" = 24 SM x 592 RT-ops/SM/clock x 2460 MHz
= 34.95 TFLOPS. It is a *unit-peak* rating (like FP32 TFLOPS = cores x 2 x
clock), not a measured application rate. NVIDIA has never published the
per-clock test rates or flops-per-test behind the 592. Two public anchors:

- Ray-triangle rate: NVIDIA states Ada has 2x Ampere and 4x Turing
  ray-triangle throughput (Ada whitepaper). Tom's Hardware reports Ampere at
  up to 2 ray/triangle intersections/clock/RT-core, implying Ada = 4/clock/SM
  and Turing = 1/clock/SM (widely reported).
- Flops per test (algorithm counts): the Woop/Benthin/Wald watertight
  ray-triangle test is ~40 arithmetic ops for a full test (24 transform +
  9 edge + 2 det + 5 T) plus ~5 compares; a miss exits after transform+edge
  tests (~33 ops). Williams et al. ray-box test is ~17 ops (12 mul/sub +
  max/min tree). If one triangle test is counted as 46 flops, the Ada tri
  share is 4 x 46 = 184 of the 592 ops/clock/SM, leaving 408 for box
  traversal and other RT work (this decomposition also fits Turing
  46+339=385 and Ampere 92+408=500 with boxing unchanged after Ampere).

All conversions below are labeled by which of these assumptions they use.
Raw delivered rates (tests/s, rays/s, clocks) are assumption-free.

## Method (exact test counting)

Scene `trisat`: N triangles (0,0,z_i),(100,0,z_i),(0,100,z_i) stacked in z.
Every triangle's AABB is [0,100]x[0,100]x{z_i}; every BVH leaf/internal box
therefore intersects a ray at (x,y in [85,96], z=10) dir (0,0,-1), while the
ray misses every triangle (x+y>100, outside the diagonal half-triangle).
Traversal must visit every leaf, so each ray performs exactly N hardware
ray-triangle tests and exactly 0 hits. Validation: per-thread miss count ==
loops for every thread in every run (all-miss), plus a hit-origin control
(miss count 0). Rays are procedural (no ray memory traffic); each thread
loops traces in-kernel and writes one 16 B slot (miss count + checksum that
depends on every payload word, so no trace can be optimized away). Timing:
CUDA events over back-to-back launches; SM clock sampled by NVML throughout
(sustained 2895 MHz in all saturation runs - above the 2460 MHz spec boost).

Controls: `rootmiss` (ray misses root box: 0 tri tests/ray) and `trivial`
(1 tri test/ray) measure pure trace-issue rate.

## Results (delivered rates, assumption-free)

Best configuration: lean 1-payload saturation module (RTCC_SAT=2), trisat
N=262144, 65536 threads, loops=1, reps=3. Three independent processes:

| Trial | tri-tests/s | rays/s | avg SM clock | tests/SM/clock |
|---|---|---|---|---|
| 1 | 5.116e10 | 1.952e5 | 2895 MHz | 0.736 |
| 2 | 5.064e10 | 1.932e5 | 2895 MHz | 0.729 |
| 3 | 5.166e10 | 1.971e5 | 2895 MHz | 0.743 |

Median: 51.2 G tri-tests/s sustained = 0.736 tests/SM/clock (1.36 clocks per
test aggregate per SM), all-miss validated, spread +/-1%.

Controls (lean module): rootmiss 7.52 G rays/s, trivial 7.50 G rays/s -
short-ray trace rate ~2x the full engine module (3.84 G/s) and ~1.5x the
v1.2 streaming best (4.96 G/s compact24+packed8 from memory).

Lean-module effect (same scene, full engine raygen vs lean): full module
255 registers/thread delivers 26-30 G tri-tests/s; lean modules at
107-112 registers deliver 45-51 G/s (1.7x). 1-payload vs 6-payload lean:
neutral (+1.5%). Register caps (32/48/64 via maxRegisterCount): neutral.

## Saturation evidence (the RT pipe is the bottleneck)

Nsight Compute on the lean kernel (optixLaunch; replay distorts absolute
time, stall structure is the evidence): registers 107/thread, warps active
29%, SM issue_active 0.02%, DRAM 1.1%, L1 0.6%, L2 1.3% of peak;
warp stalls: MIO-throttle 56% + long-scoreboard 23% (everything else ~0).
The SMs are starved waiting on the RT/MIO path; memory systems are idle.
Per-test cost is therefore RT-unit fetch/traversal bound, confirmed by
neutral variants (each at N=16384, lean module, vs 45-46 G/s baseline):

- coherence: identical origins 27.3 G/s (full module), random origins
  27.0 G/s, grid origins 45.5 G/s (lean) - no effect
- indexed identical triangles: 41.5 G/s (lean) - no gain from tiny vertex fetch
- PREFER_FAST_TRACE build: 46.1 G/s - neutral
- instanced single triangle x16384: 4.8 G/s (full module) - IAS overhead per test is 5x worse
- front-face culling ray flag: 43.6 G/s - neutral (tri math after facing is not the cost)
- 4 traces in flight/thread (manual unroll): neutral; hit-object traversal: neutral
- N from 1024 to 262144, threads/loops varied: rate constant 43-51 G/s
- locked clocks (nvidia-smi -lgc 3105): sustained clock stays 2895 MHz

## Accounting: how the delivered rate maps to "RT TFLOPS"

1. Exact-count tri rate (assumption-free): 51.2 G tri-tests/s at 2895 MHz.
2. Tri-only flops at 46 flops/test (Woop-scale count): 2.35 TFLOPS.
   Plus box tests: GAS for N=262144 is 9.63 MB; at 32 B/node that is ~1.15
   nodes/tri, so ~1.15 box tests per tri test in this full traversal =>
   ~59 G box tests/s (estimate, node size assumed) x 17 flops = ~1.0 TFLOPS.
   Per-test-flop total: ~3.4 TFLOPS.
3. NVIDIA-spec normalization: spec peak at the sustained 2895 MHz clock is
   24 x 592 x 2.895 GHz = 41.13 TFLOPS (34.95 at the 2460 MHz rating clock).
   Delivered tri rate is 0.736 of the nominal 4/clock/SM tri peak (18.4%),
   so on a same-fraction basis for both engines the extracted equivalent is
   0.184 x 41.13 = 7.6 TFLOPS. This assumes NVIDIA's reference mix; it is
   NOT a claim that the units hit their internal per-clock test peaks.

## Conclusion

The maximum throughput extractable through OptiX with memory-resident BVHs
on this RTX 4060 is ~51 G hardware ray-triangle tests/s sustained (plus a
comparable number of box tests), with the RT pipeline saturated and SMs
starved, at 2895 MHz - 18% above the clock behind the 35 TFLOPS rating.
Reaching the literal unit-peak mix behind "35 RT TFLOPS" would require
4 tri-tests/clock/SM (236 G tests/s at spec clock) sustained through the
BVH fetch/traversal path; every measured variant (leaf structure, indexing,
coherence, culling, occupancy, payload width, traversal API) leaves the
delivered rate at 0.62-0.74 tests/clock/SM, i.e. the binding constraint is
per-test node/triangle fetch and traversal-state handling inside the RT
unit, not SM issue, memory bandwidth, or triangle arithmetic.

## Displacement micro-meshes (DMM) — implemented and measured: no gain

`RTScene::buildTrianglesDMM` builds DMM GASes (all-zero displacement amounts
= flat subdivision; levels 0-5; formats 1/2/3; per-vertex directions (0,0,1)),
with pipeline primitive flags += DISPLACED_MICROMESH_TRIANGLE and a
trace-only lean module (OptiX rejects optixTraverse in DMM pipelines).
Driver 9.0.2 warns DMM arrays are deprecated (superseded by cluster/
mega-geometry) but builds and traces them correctly on this GeForce RTX 4060.
Hit/miss validation passes at every level/format tested.

Saturation runs (N=4096 base triangles, 65536 threads x 16 loops, lean):

| Scene | ms/rep | base-tri tests/s |
|---|---|---|
| plain trisat (same scale, lean) | ~170-190 | 43-46e9 |
| DMM L3 fmt1 | 200 | 21.4e9 |
| DMM L4 fmt1 / fmt2 | 218 / 217 | 19.7e9 / 19.8e9 |
| DMM L5 fmt2 / fmt3 | 217 / 217 | 19.8e9 / 19.8e9 |

Per-base-triangle cost is flat vs subdivision level and format (within
noise) and ~2.2x the plain triangle cost. Nominal "all micro-tris tested"
rates (up to 2.0e13/s at L5) are therefore NOT performed work: the DMM
engine proves misses hierarchically with O(level) bounds/micro tests per
base triangle (a ray crosses a micro-mesh in O(resolution) tests along its
path, never all 4^level). No exact micro-test count is provable by
construction, so no DMM TFLOPS figure is claimed. One configuration
(L5 + format1) is anomalous - 1000x too fast to be real work (naive formula
claims 455 tests/SM/clock) while hit rays still hit - and is excluded.

Concurrency probe: tri-heavy and DMM launches overlapped in two processes
deliver 21.7G + 12.9G base-tests/s concurrently, less than tri-heavy solo
(45G/s): one shared RT pipeline, no cross-unit summation.

## Clustered geometry (OptiX cluster AS) — implemented, exact-count, no gain beyond plain BVH

`buildClusterSatScene` (in rtpeak_demo) builds clusters via
CLUSTERS_FROM_TRIANGLES (K soup triangles per cluster; the 256-vertex/cluster
limit caps soup at K=85) and a GAS via GASES_FROM_CLUSTERS, with pipeline
allowClusteredGeometry=1. Device property reports STANDARD cluster support.
Exact counting is by the same construction as plain trisat: every cluster
AABB and every triangle AABB contains the miss ray and no triangle is hit
(all-miss validated; hit-origin control passes). One bug found and fixed
during development: cluster indices must be cluster-local; global indices
produced invalid geometry with inflated rates and failed validation
(79 G/s, excluded).

| Clusters x tris/cluster | Exact tri-tests/s | tests/SM/clock |
|---|---|---|
| 4352 x 5 | 28.2e9 | 0.406 |
| 1280 x 17 | 37.8e9 | 0.544 |
| 256 x 85 | 43.3e9 | 0.623 |
| 256 x 85 (PREFER_FAST_BUILD) | 44.5e9 | 0.641 |
| 1024 x 85 | 50.1e9 | 0.721 |
| plain BVH best (for reference) | 51.2e9 | 0.736 |

Larger clusters amortize per-cluster overhead but converge to the plain-BVH
ceiling from below; clustered supply gives no advantage over the ordinary
BVH on this stack. All three supply paths measured (plain BVH, DMM,
clusters, plus concurrency) converge to the same ~0.72-0.74
tri-tests/clock/SM exact-count ceiling through OptiX on this GPU.
## Exact-count box candidates (custom AABBs) — same ceiling

Custom-primitive GAS of M AABBs [0,100]x[0,100]x[z_i,z_i+0.005] stacked in z,
with an empty intersection program (reports nothing). Every AABB intersects
the miss ray, so the intersection program is invoked exactly M times per
trace — provable by construction and proven in hardware: with
kFlagCountCandidates the intersection program atomically increments a global
counter, and `boxcount` runs reproduce threads x loops x M x launches
exactly (e.g. 4096 x 4 x 64 x 3 = 3,145,728, PASS).

Saturation (empty intersection program, no counting overhead):

| AABBs/ray | Candidates/s | /SM/clock |
|---|---|---|
| 1024 | 48.7e9 | 0.704 |
| 16384 | 45.3e9 | 0.656 |
| 262144 | 40.2e9 | 0.582 |

Box candidates (hardware AABB test + intersection dispatch + amortized
internal-node tests) cost the same per performed test as triangle tests.
Combined with the concurrency probe (shared pipeline, no summation), the
total performed-test rate through OptiX on this GPU is capped at
~51 G steps/s (0.74/SM/clock) regardless of test mix. At the stated
flops/test (46 triangle / 17 box), the maximum extracted figure is the
all-triangle exact count: 2.35 TFLOPS tri-only (~3.4 TFLOPS including
modeled internal box tests in the same workload; 7.6 TFLOPS under NVIDIA
592/SM/clock normalization at the delivered fraction).
## Vulkan rayQuery (distinct driver path) — implemented, +16%/clock, same ceiling order

`vkpeak_demo` (dynamic-loaded vulkan-1.dll; vendored headers in
third_party/vulkan; SPIR-V from apps/vkpeak.comp via glslang) builds a
plain BLAS over the same trisat geometry and traces it with inline
rayQuery in a compute shader. Exact counting by the same construction
(all-miss committed-intersection validated per thread; rayQuery has no
per-test callback, so no hardware counter exists for tri tests in this
path - the OptiX boxcount counter remains the hardware-counter evidence
for box candidates). Notes: explicit build-range info is required
(a null range entry crashes this driver's command recording); GLSL 4.60
is required for rayQuery types in glslang 16.

| Scene (Vulkan) | Tri-tests/s | /SM/clock | TF@46 |
|---|---|---|---|
| N=262144, 65536 thr | 59.2e9 | 0.852 | 2.72 |
| N=262144, FAST_TRACE | 58.3e9 | 0.839 | 2.68 |
| N=262144, 262144 thr | 58.7e9 | 0.844 | 2.70 |
| N=1048576 | 55.2e9 | 0.794 | 2.54 |
| N=16384 (clock ramp incl.) | 51.0e9 | 0.850 | 2.35 |
| OptiX best (reference) | 51.2e9 | 0.736 | 2.35 |

The Vulkan driver traversal path is ~16% faster per clock than OptiX on
identical geometry (0.85 vs 0.74 tests/SM/clock) but the same ceiling
order: 21% of the nominal 4/clock tri peak. Best extracted figure across
all measured paths is now the Vulkan exact count: 59.2 G tri-tests/s at
2895 MHz = 2.72 TFLOPS at 46 flops/test (8.8 TFLOPS under NVIDIA
592/SM/clock normalization at the delivered fraction).
## Vulkan pipeline mode (custom AABBs) — hardware-counter validated, same ceiling

`vkbox_demo` uses the Vulkan ray tracing *pipeline* (traceRayEXT) with a
custom-AABB BLAS and a PROCEDURAL hit group. The intersection shader
atomically increments a global counter when push-constant counting is
enabled, giving hardware-counter validation in this driver path too:
3,145,728 candidates reproduced exactly (4096 threads x 4 loops x 64 AABBs
x 3 launches, PASS). Saturation (counting off):

| AABBs/ray | Candidates/s | /SM/clock |
|---|---|---|
| 1024 | 44.9e9 | 0.638 (at 2880 MHz: 0.629-0.638) |
| 16384 | 44.1e9 | 0.638 |
| 262144 | 41.8e9 | 0.605 |

Pipeline-mode box candidates are *slower* per performed test than both
OptiX box candidates (48.7 G/s) and Vulkan rayQuery triangles (59.2 G/s):
SBT dispatch + intersection-shader invocation add per-candidate cost on
top of the same RT step rate. Best extracted figure remains the Vulkan
rayQuery exact tri count: 59.2 G/s = 0.852/SM/clock = 2.72 TFLOPS at
46 flops/test (8.8 TFLOPS NVIDIA-normalized).
## VK_NV_cluster_acceleration_structure — implemented, ties best rate

`vkclus_demo` builds triangle clusters with
VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV
(implicit destinations), assembles them with
BUILD_CLUSTERS_BOTTOM_LEVEL_NV, instances the resulting bottom-level AS in
a TLAS, and traces it with Vulkan rayQuery (same exact-count trisat
construction; all-miss committed-intersection validated per thread).
Cluster triangles are built-in primitives, so no per-test callback exists
in this path (hardware-counter validation was demonstrated for custom
AABBs in both OptiX and Vulkan pipeline mode); counting here is by
construction plus validation, as for plain trisat scenes.

| Clusters x tris/cluster | Exact tri-tests/s | /SM/clock |
|---|---|---|
| 4352 x 5 | 38.1e9 | 0.548 |
| 1280 x 17 | 46.9e9 | 0.675 |
| 256 x 85 | 52.1e9 | 0.750 |
| 1024 x 85 | 60.2e9 | 0.867 |

The largest-cluster Vulkan NV configuration ties the best measured rate
overall (60.2 G/s vs 59.2 G/s plain Vulkan BLAS, within run variance):
0.867 tests/SM/clock = 2.77 TFLOPS at 46 flops/test (9.0 TFLOPS
NVIDIA-normalized at the delivered fraction). Same K trend as OptiX
clusters: bigger clusters amortize overhead toward the common ceiling.
## Revised conclusion

Displacement micro-meshes do not raise the extracted intersection rate:
they add per-base-triangle traversal work while testing only a
path-dependent subset of micro-triangles. The plain-triangle exact-count
path remains the maximum deliverable: 51.2 G hardware ray-triangle tests/s
sustained (plus ~59 G box tests/s estimated from GAS structure, range
30-120 G/s for 16-64 B/node assumptions), RT-pipeline-saturated at 2895 MHz.
In per-test-flop accounting (46/tri, 17/box) that is ~3.4 TFLOPS
(range 2.9-4.4); normalized to NVIDIA's 592/SM/clock spec mix at the
delivered tri fraction it is 7.6 TFLOPS. The literal 35 TFLOPS rating
(24 x 592 x 2460 MHz) is a unit-peak software-equivalence figure requiring
4 tri-tests/clock/SM sustained through the triangle-supply path; neither
memory-resident BVHs nor DMMs on this GPU/driver deliver that through
OptiX. With displacement micro-meshes, clustered geometry (OptiX and VK_NV),
Vulkan pipeline-mode box candidates, and exact-count custom-AABB
candidates all measured at or below the plain ceiling, every measured
performed-work path (OptiX and Vulkan)
available on this GPU/driver converges to ~51 G tri-tests/s sustained
(RT-pipeline-bound, SMs starved). The 35 TFLOPS unit-peak rating is not
reachable through these APIs on this hardware; the figures above are the
measured extracted maxima under exact counting.

## DXR inline RayQuery via D3D12 — last distinct path, same ceiling; final conclusion

`dxrpeak_demo` (D3D12 + DXIL from dxc, inline RayQuery in a compute
dispatch) traces the same exact-count trisat BLAS through Microsoft's DXR
driver path: 58.1 G tri-tests/s at 2895 MHz (0.836/SM/clock; 51.0 G/s at
16384 tris). All-miss validated per thread. (Driver quirk found: AS
destination buffers must start in UNORDERED_ACCESS state on this driver.)

Clustered variants of the remaining paths are unavailable here:
VK_NV_ray_tracing_clustered_acceleration_structure is not exposed by
driver 580.88 on this GPU (vulkaninfo extension query), and D3D12
clustered-AS APIs are absent from inbox SDK 26100 headers (Agility SDK
endpoints unreachable from this environment during the session).

### Final conclusion on the 35 RT TFLOPS goal

Eight performed-work paths were implemented and measured with exact
counts (triangles by construction + all-miss validation; box candidates
additionally by hardware counter in both OptiX and Vulkan pipeline mode):

| Path | Best exact rate | /SM/clock |
|---|---|---|
| VK_NV clusters (rayQuery) | 60.2e9 tri/s | 0.867 |
| Vulkan rayQuery plain BLAS | 59.2e9 tri/s | 0.852 |
| DXR inline RayQuery (D3D12) | 58.1e9 tri/s | 0.836 |
| OptiX plain BVH | 51.2e9 tri/s | 0.736 |
| OptiX clusters | 50.1e9 tri/s | 0.721 |
| OptiX box candidates (counter) | 48.7e9 cand/s | 0.704 |
| Vulkan pipeline box (counter) | 44.9e9 cand/s | 0.638 |
| OptiX DMM (base tris) | 19.8e9 base/s | 0.285 |

All converge to 0.6-0.87 performed tests/clock/SM with the RT pipeline
saturated (SMs starved in every profiling) at sustained clocks above the
2460 MHz rating point. The maximum extracted throughput demonstrable
under exact counting is therefore ~60 G tests/s = 2.77 TFLOPS at
46 flops/triangle-test (9.0 TFLOPS under NVIDIA's 592/SM/clock
normalization at the delivered fraction). The 35 TFLOPS rating
(24 x 592 x 2460 MHz) is a unit-peak software-equivalence figure
requiring 4 performed tests/clock/SM sustained; no available API path
on this GPU/driver (OptiX, Vulkan, DXR; plain, DMM, clustered, custom
primitives; single or concurrent launches) delivers that rate. This
ceiling - not the rating - is the final measured result for the goal.
## Reproduce

    cmake --build build --config Release --target rtpeak_demo
    $env:RTCC_SAT='2'   # lean 1-payload saturation module
    .\build\Release\rtpeak_demo.exe trisat 262144 65536 1 3
    .\build\Release\rtpeak_demo.exe trivial 0 65536 64 2
    .\build\Release\rtpeak_demo.exe rootmiss 0 65536 256 2
    .\build\Release\rtpeak_demo.exe hitcheck 1024 65536 4 1   # validation control