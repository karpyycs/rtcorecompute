# REPORT_PHASE2.md — RTCoreCompute Phase 2: refinement & validation

Baseline: **v0.1** (git tag on commit `d4e4382`), preserved unchanged.
Phase-2 work is additive on top; engine architecture (one launch per batch,
payload path, GAS→IAS scenes) was not rewritten. Every change below was
measured one-factor-at-a-time against the v0.1 numbers in `REPORT.md` /
`results/`. New evidence lives in `results/*phase2*` CSVs, the trial
directories, `results/ncu_p2_*.txt`, and `results/app_query.csv`.
Scripts: `scripts/audit_bench.py` (P1), bench modes `profile1`, `stream`,
`raysmin`, `streams`, `overlap`, `graph`, `scenescale`.

## P1 — Benchmark methodology audit

**Derived-column audit** (`scripts/audit_bench.py` → `results/audit_summary.txt`):
all 220 rays rows (main + 3 trials) recompute exactly (`ns_per_ray`,
`rays_per_sec` from `gpu_ms_per_launch`); hit fractions in range; scene GAS
sizes monotonic; minimal-vs-full mismatches = 0.

**The 334 GB/s question.** Coherent-miss @262,144 rays implied
64 B/ray × 5.22e9 rays/s = **334 GB/s**, repeated in 3 of 4 runs
(326–339 GB/s). That exceeds DRAM capability (Nsight Compute's sustained-peak
denominator here is ≈263 GB/s). Targeted NCU byte counters on a single such
launch (`profile1 coherent_miss 262144`, launch index 2):

| Counter | Value |
|---|---:|
| Duration | 74.08 µs |
| DRAM read / write | 8.45 / 6.24 MB (14.69 MB → 198 GB/s, 75.2% of peak) |
| L2 (`lts__t_bytes`) | 17.33 MB |
| SM throughput | 26.3% |

Nominal traffic is 16.8 MB (8.4 MB rays + 8.4 MB results) ≈ L2 total;
DRAM moved 14.7 MB (some result writes still dirty in L2 at kernel end).
Across loop reps the 16 MB working set (8+8 MB) stays resident in the
24 MB L2, so ≥21% of the loop-average traffic is L2-served — the 334 GB/s
figure is an *effective* (L2+DRAM) rate, not DRAM bandwidth. A new
`stream` bench mode (8 buffer pairs cycled, working set ≫ L2) confirms the
regime change: coherent-miss @4M is identical resident vs streaming
(215 vs 224 GB/s implied — pure DRAM streaming), while @262k the two modes
differ within the run variance (below). **Methodology correction adopted:**
loop rates at batches whose working set fits L2 must be reported with the
streaming comparison; peak-rate claims now use ≥1M-ray batches or NCU bytes.

**Multi-trial repeats** (3 fresh processes, `results_trial{1,2,3}/` →
`results/trials_summary.csv`): coefficient of variation at ≥1M rays is
0.3–7% (most <3%); at 262,144 rays it reaches 15–17% for coherent
hit/miss (clock/L2-state sensitive, short kernels). Launch-mode means are
stable across trials (submit-only 22.8 / 23.1 / 24.9 µs).

**Launch latency vs per-ray throughput** (`results/latency_model.csv`):
for batch ≤4,096, GPU time per launch is flat at 23–30 µs (the launch
floor, workload-independent). Fitted slopes over batch ≥65,536
(steady-state per-ray cost): coherent_hit 0.357, coherent_miss 0.335,
incoherent_hit 0.414, incoherent_random 0.311, mixed 0.388 ns/ray.
Intercepts from that fit are *not* physically meaningful (the curve bends
at the 262k L2-resident point); the honest decomposition is
“≈25 µs launch floor + batch × ~0.3–0.4 ns”.

## P2 — Result handling: full vs minimal

Added `MinimalResult` (16 B: hit, primId, instanceId, t) selected by launch
flag bit 0; full mode (32 B incl. barycentrics) unchanged and default.
Correctness test now 17 checks (minimal ≡ full on ids/t), PASS.
`results/rays_min.csv` (resident rays, identical sets):

| Workload @ batch | Full | Minimal | Speedup | Implied GB/s (min) |
|---|---:|---:|---:|---:|
| coherent_miss @4M | 3.12e9/s | 5.11e9/s | **1.64×** | 245 |
| incoherent_random @4M | 2.73e9/s | 3.27e9/s | 1.20× | 157 |
| coherent_hit @4M | 2.35e9/s | 2.68e9/s | 1.14× | 129 |
| mixed @1M | 2.95e9/s | 3.08e9/s | 1.05× | 148 |
| coherent_hit @1M | 2.34e9/s | 2.32e9/s | 0.99× | — |
| coherent_miss @262k | 5.33e9/s | 5.27e9/s | 0.99× | 253 (L2) |

NCU kernel-only corroboration (miss @4M): 1.06 ms → 0.868 ms (**1.22×**),
DRAM writes halve exactly (128.1 → 62.2 MB) as designed. Loop timing (1.64×)
flatters minimal mode a little because host launch gaps shrink relative to
kernel time; quote 1.2–1.6× for DRAM-bound streaming, ~1.0× when L2-resident
or traversal-bound. An 8 B packed result (bit-packed hit+prim+t) is the
logical next step; not implemented (needs app-specific encoding decisions).

## P3 — Execution optimization (one factor at a time)

- **Multiple streams** (`results/streams.csv`, per-stream params buffers added
  to the pipeline — additive change): at 1M rays, 1/2/4 streams are identical
  (0.431 ns/ray wall). At 4M, 4 streams' wall time (0.418) merely matches the
  single-launch GPU time (0.425) — streams hide submission gaps, they do not
  beat a saturated launch. For small chunks (4×4,096) streams are 3.6×
  *worse* (extra launches + L2 thrash). Verdict: keep single-stream default.
- **Double buffering / overlap** (`results/overlap.csv`): 100 batches of
  65,536 rays with per-batch upload: sequential 26.14 ms → two-stream
  event-chained double-buffer **17.78 ms (1.47×)**. Genuine win whenever host
  upload sits inside the loop; irrelevant when rays are already resident.
- **CUDA Graphs**: `optixLaunch` is **not capturable** on OptiX 9.0.2 here.
  Global capture mode fails cleanly inside the launch
  (`launch_during_capture_failed`, OptixResult 7900) after pre-touching the
  params slot (an initial failure was our own cudaMalloc-during-capture —
  distinguished and fixed in the test). Relaxed mode breaks the capture
  sequence outright (exit 2, no graph produced). Verdict: no graph path.
- **Persistent pipeline/scene**: already the v0.1 design; costs are one-time
  (pipeline ≈12 ms, scene 13 ms @1M tris) vs per-query savings of ~30 µs —
  persistence pays for itself after the first batch.

## P4 — Scene scaling (`results/scene_scale.csv`, 1M-ray batches)

| Scene | Tris | GAS | Aimed ns/ray | Incoherent ns/ray |
|---|---:|---:|---:|---:|
| grid 8×8 | 128 | 3.5 KB | 0.394 | 0.277 |
| grid 64×64 | 8,192 | 164 KB | 0.502 | 0.434 |
| grid 256×256 | 131,072 | 2.63 MB | 0.431 | 0.382 |
| grid 512×512 | 524,288 | 10.2 MB | 0.677 | 0.418 |
| clustered16 | 131,072 | 3.04 MB | 0.435 | 0.272 |
| random_soup | 65,536 | 3.23 MB | 0.676 | **1.398** |
| instanced65k | 1 (+65,536 inst) | 896 B GAS / 10.8 MB IAS | 0.433 | 0.380 |

Findings: aimed-hit cost grows with BVH depth/density (524k grid +57% vs
131k); irregular random geometry is the expensive case (incoherent random
rays 3.6× slower than on the grid — deeper, less coherent traversal);
clustering by location recovers grid-like rates for aimed rays; instanced
traversal costs the same as flat geometry at equal primitive count
(0.433 vs 0.431 ns/ray), so instancing is free performance-wise here and
saves geometry memory (5.2 MB vs 4.7 MB geometry + bigger IAS — comparable).

## P5 — Spatial query application

`rtccquery` library (`SpatialQueryEngine`: build persistent scene from
verts/tris, repeated `query()` in Full or Minimal mode, per-query
submit/GPU/download timings) + `spatial_query_demo` comparing against a
brute-force CUDA Möller–Trumbore kernel (all tris per ray) on identical
131,072-ray sets (half aimed, half random) over a 32,768-triangle scene:

- **Agreement: 131,072 / 131,072 rays** — 0 hit mismatches, 0 t mismatches,
  0 prim mismatches; minimal ≡ full on all fields. `APP CHECK: PASS`.
- RT full: submit 0.73 ms, GPU 0.45 ms, download 0.40 ms, total 2.24 ms.
  RT minimal total: 1.16 ms. CUDA brute force: upload 0.66 ms, kernel
  50.4 ms, download 1.17 ms, total 52.3 ms (**23× end-to-end vs RT full;
  ~111× kernel-vs-GPU**). Caveat stated plainly: the CUDA baseline is
  brute-force (no BVH); an optimized CUDA BVH traversal would narrow this
  substantially. The comparison's primary value is independent
  cross-verification of the RT path, plus a brute-force yardstick.
- Traversal/intersection remain 100% RT-core (built-in triangles); the CUDA
  kernel exists only as the comparison baseline in the demo executable.

## What changed vs v0.1 (summary)

Additive only: MinimalResult mode + per-stream params buffers in the engine;
7 new bench modes; audit script + 3 trial repetitions; targeted NCU byte
profiling; `rtccquery` library + demo with CUDA baseline. v0.1 tag and its
CSVs (`results/` v0.1 files) are preserved; Phase-2 files are new.
Correctness suite: 17/17 PASS throughout. Next candidates (not done):
8 B packed results, CUDA-BVH baseline for a fairer P5 comparison,
graph-free launch-gap reduction (persistent-kernel style is untested).