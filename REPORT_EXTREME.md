# REPORT_EXTREME.md — RTCoreCompute extreme-optimization iterations (on v0.2)

Tags v0.1/v0.2 preserved. Each iteration: one factor, before/after bench,
correctness re-verified (`rtcc_test` 17/17 PASS after every keeper). Regressed
or neutral changes were reverted; their measurements stay in `results/`.

## Profiling baseline (v0.2, re-confirmed)

- Large launches are memory/traversal bound, not launch bound: hit@4M
  DRAM 58% / SM 28%, L2 traffic 670 MB; miss@4M DRAM 94% (pure streaming).
- Raygen uses 112 regs/thread (OptiX-managed; `maxRegisterCount` cap has zero
  effect — tested, iter9), capping occupancy at ~31% warps.
- Launch submission floor ≈23 µs (optixLaunch itself; params transmit is not
  the cost — Phase-2 experiment).

## Iterations

| # | Change | Verdict | Evidence |
|---|---|---|---|
| 1 | GAS build flags: PREFER_FAST_TRACE / +ALLOW_RANDOM_VERTEX_ACCESS / PREFER_FAST_BUILD | **Rejected** — no reliable gain; fast_build worse (2.5× GAS on grids, slowest traversal on soup) | `results/buildflags.csv` |
| 2 | GAS-direct traversal (skip IAS level, flat scenes) | **Rejected** — IAS equal/better in 3 of 4 configs | `results/gasdirect.csv` |
| 3 | Hit-object trace (`optixTraverse`, closest-hit, no payload round-trip) | Correct (0 mismatches) but **neutral** vs payload+CH (within noise); earlier 1.2× was first-hit semantics change. Kept as flag option, not default | `results/hitobj.csv` |
| 4 | Packed8 results (8 B/ray: hit+prim31+t) | **Kept** (flag). Kernel ≈ minimal16; wins on download/e2e. 0 mismatches | `results/packed.csv` |
| 5 | Compact 24 B rays (tmin=0/tmax=∞ in kernel) + packed8 | **Kept** (flag). Smallest traffic config (32 B/ray total) fastest/tied: miss@4M 0.202 ns/ray (~4.9e9/s) | `results/compactrays.csv` |
| 6 | Module optLevel=LEVEL_3 | Neutral (noise) — reverted to default | `results/packed_before_opt3.csv` vs packed runs |
| 7 | Indexed vs soup geometry | Traversal equal; indexed halves geometry memory (2.37 vs 4.72 MB @131k tris) — guidance: prefer indexed | `results/indexed.csv` |
| 8 | Ray sorting (dir-octant + origin Morton) before launch | **1.66× on incoherent soup** (1.315→0.791 ns/ray, identical answers); CPU sort 106 ms/1M rays limits single-shot use — pays for persistent/repeated sets; GPU radix sort is the follow-up | `results/sorted.csv` |
| 9 | Register cap 64 | No effect (still 112; driver-managed) — reverted | NCU launch stats |

## Best measured configurations (kernel-only, GPU-resident rays)

| Workload | Best config | Rate |
|---|---|---:|
| coherent miss @4M | compact24 + packed8 | **4.96e9 rays/s** (0.202 ns/ray, 158 GB/s implied) |
| coherent hit @4M | compact24 + packed8 | 2.60e9 rays/s (0.384 ns/ray) |
| incoherent random @4M | packed8 (payload) | 3.00e9 rays/s (0.333 ns/ray) |
| incoherent soup @1M | sorted + full | 1.26e9 rays/s (0.791 ns/ray; unsorted 0.76e9) |

End-to-end (pageable upload + launch + download, `results/e2e.csv`):
packed8 wins everywhere — hit@1M 5.17 vs 6.84 ms (full32), miss@4M
15.8 vs 24.5 ms. Upload (pageable staging) is the largest e2e term for
full32; pinned staging + double-buffer overlap (Phase 2: 1.47×) address it
for streaming pipelines.

## What actually matters, in order

1. **Traffic per ray** (rays-in + results-out): 64 B → 32 B (compact24+packed8)
   is worth up to ~1.6× on streaming configs. Ray-read bytes now dominate;
   further shrink needs app-specific encodings (e.g. procedural rays).
2. **Traversal coherence**: sorting incoherent rays is worth 1.66× on hard
   scenes — the single biggest remaining lever for irregular workloads.
3. **Launch floor** (~23 µs submission): irreducible via OptiX API surface
   found so far; amortize by batching (already the design).
4. Everything else tried (build flags, GAS-direct, hit-objects, optLevel,
   regcap) is noise-level on this GPU/driver. Occupancy is capped by
   OptiX-managed register state (112/thread), not by our device code.

## Iterations 10-14 (continued sprint)

| # | Change | Verdict | Evidence |
|---|---|---|---|
| 10 | Streaming cache hints (__ldcs/__stcs) | Rejected - within noise everywhere | results/cachehint.csv |
| 11 | SER optixReorder pre-trace (hint) and post-trace | Rejected - harmful here (+7-22%); property reports STANDARD supported, but single-trace store-only work has no divergence left to regroup. Correctness preserved (0 mismatches) | results/ser.csv |
| 12 | Triangle reordering by centroid Morton before GAS build | Rejected - identical traversal (builder normalizes order) | results/triorder.csv |
| 13 | Pinned-source uploads (submit from pinned memory) | Submit 2.9-11.5 ms -> 0.04 ms; e2e wall -9-11% (DMA bandwidth itself remains; combine with double-buffer overlap for streaming pipelines) | results/e2epin.csv |
| 14 | GPU radix sort of rays (CUB) + engine executeSyncSorted (sort, launch, un-permute on GPU) | Launch 1.43x faster sorted (1.669->1.164 ns/ray); sort cost 1.51 ms/1M rays, breakeven ~4-5 launches of the same set; single-shot e2e slower (9.2->11.4 ms), repeated-query wins. Results bit-identical per ray (18/18 tests) | results/gpusort.csv, results/sortede2e.csv |

| 15 | Procedural in-kernel rays (splitmix64 from idx+seed, zero ray-buffer reads) | Only 1.03x on traversal-dominated soup - kept as scoped option for formula-generated ray sets | results/procedural.csv |

Updated best-known configurations: streaming/miss-bound -> compact24+packed8
(4.96e9 rays/s @4M); hit-heavy -> packed8 (2.51e9/s @4M, 0.399 ns/ray);
incoherent irregular -> GPU-sorted rays (1.43x launch-only, amortizes over
repeated launches). Cross-process clock variance on this machine reaches
+-25-40%; every verdict above rests on within-process A/B timing.

Reproduce: scripts\build.bat, scripts\test.bat, and
build\Release\rtcc_bench.exe with modes packed, compactrays, e2e, sorted,
indexed, buildflags, gasdirect, hitobj, cachehint, ser, triorder, e2epin,
gpusort, sortede2e.

## Iterations 16-21 (v0.4 continued: combinations + sort internals + workload paths)

| # | Change | Verdict | Evidence |
|---|---|---|---|
| 16 | Combined streaming pipeline: compact24 + packed8 + pinned uploads + double-buffer overlap | **1.90x hit / 1.79x miss end-to-end** vs sequential pageable full32 (29.7->15.6 ms and 25.8->14.4 ms per 100x65536 batches). Components compose multiplicatively | results/combo.csv |
| 17 | Sort stage breakdown + no-copyback radix sort | Stages @1M: keygen 0.18-0.22 ms, sort 0.49-0.70 ms, gather 0.61-0.63 ms. No-copyback validated (copy-back removal). Sort-once + 10 launches: 12.5 vs 17.6 ms unsorted | results/sortcost.csv |
| 18 | Sort key variants (octant+Morton-origin, Morton-only, midpoint two-point, Aila interleave) | Midpoint (origin+dir*10 Morton + octant) best on average of 2 runs (1.019 vs 1.061 octant-origin vs 1.051 Aila ns/ray); Morton-only clearly worse. Midpoint adopted as engine default key | results/keyvar.csv + results_keyvar2/keyvar.csv |
| 19 | L2 persistence window (max carveout 17.3 MB over GAS) | -7.0% aimed / -5.6% incoherent (within-run A/B) - adopted best-effort in SpatialQueryEngine::buildScene, restored on destruction | results/l2persist.csv |
| 20 | tmax tightening (3.5 / 10 / 100 / 1e30) | No effect (0.677-0.679 ns/ray all) - rejected | results/tmax.csv |
| 21 | Workload-auto path (queryAuto coherence heuristic) | Selector correct (coherent->direct, incoherent->sorted) but sorted-through-API loses e2e (re-sorts per call; 24.99 vs 21.78 ms) - queryAuto revised to direct-only + coherence reporting; sorting kept for device-resident repeated launches where it wins (iter17) | results/autopath.csv |
| 22 | 32-bit sort keys (21-bit key space) | Sort stage 0.493 -> 0.171 ms; total sort pipeline ~1.53 -> ~1.03 ms/1M rays; breakeven ~2 launches. Adopted in executeSyncSorted | results/sortcost.csv |

Best-known configurations (updated): streaming batches -> combo pipeline
(pinned + double-buffer + compact24 + packed8); single-shot host queries ->
packed8 (smallest download); traversal-heavy persistent scenes -> L2 GAS
window via query engine; incoherent repeated device-resident launches ->
GPU-sorted (midpoint key, u32 radix, sort once). Remaining gains are at or
below cross-run clock variance (+-25-40% between processes on this machine);
within-process A/B differences above ~5% were the adoption threshold.