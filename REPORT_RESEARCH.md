# REPORT_RESEARCH.md — RT-Core computation research rounds (on v0.5)

Goal: discover the maximum useful computation extractable from RTX 4060 RT
cores. Starting point v0.5 (engine + spatial-query app). Tags v0.1–v0.5
preserved; this round adds two research applications, no engine redesign.
All results below are measured; baselines are labeled with exactly what they
compute. Literature grounding: RTIndeX (Henneberg et al., VLDB 2023 — BVH as
database index, ray = lookup), LibRTS (Geng et al., 2025 — ray-tracing spatial
index library), RTNN (PPoPP 2022 — neighbor search via RT cores), Aila &
Suominen 2009 + "On Ray Reordering Techniques" (arXiv:2506.11273) for sorting.

Execution accounting (applies to every experiment): BVH traversal, ray/AABB
tests, ray/triangle intersection and closest-hit selection run in RT-core
fixed function. SMs run raygen (load ray, call optixTrace) and package
primId/instanceId/t/barycentrics; host does setup and interpolation/reduction
of returned attributes. No primary computation is hidden in CUDA kernels —
the CUDA code in these demos is an explicitly-labeled baseline.

## Round A — Mesh point location + field interpolation (`apps/pointloc_demo.cpp`)

Hypothesis: point-in-mesh + barycentric field interpolation is a database-style
index operation (RTIndeX pattern) where one downward ray per point replaces
per-point triangle search.

Design: jittered-grid mesh, 131,072 triangles over [0,100]^2, per-vertex
scalar field. RT: 1,048,576 downward rays; containing triangle + barycentrics
from hardware; field interpolated from returned attributes.

Results (`results/pointloc.csv`): RT wall 13.9 ms (GPU-event time incl. upload
3.89 ms) vs brute-force CUDA raycast kernel **1322.7 ms** over identical
geometry — the RT event time is ~340x smaller than the CUDA kernel time.
All 1,048,576 points agree RT vs CUDA (max field diff 2.4e-7); CPU brute-force
subset (1024 points) exact. RTCORE execution verified by construction (answers
depend on traversal) and by exact agreement with two independent baselines.

Honest limits: the CUDA baseline is brute-force (no BVH). A CUDA BVH point
location would narrow the gap substantially; the measured claim is "RT-core
traversal vs naive all-triangles scan" plus exactness.

## Round B — Extremum/argmax encoded as layered geometry (`apps/extremum_demo.cpp`)

Hypothesis: closest-hit selection is a hardware max-reduction. Encoding table
values as the z-height of per-(column,row) quads, one downward ray per column
returns max (from t) and argmax row (from primId) with all comparisons done by
traversal hardware.

Results (`results/extremum.csv`, 8192 cols x 64 rows, 1,048,576 tris):
RT exact (0 mismatches incl. argmax row and >0.9 threshold count 8185/8185),
53.5M cols/s wall (launch+upload+download). CUDA brute raycast over same
geometry: 25,296 cols/s (RT is ~2100x faster). CUDA flat table-scan kernel:
403M cols/s — **7.5x faster than RT**. When data already lives in a flat
array, a CUDA scan beats geometry-encoded extremum; RT wins where the data
is inherently geometric (the table IS the scene).

## Round C — Extremum at scale (262,144 columns, 33.5M triangles)

Same encoding at 32x columns: GAS 802 MB, build 399 ms. RT: **113.3M cols/s**
(2.31 ms/query incl. upload+download), exact vs CPU reference and threshold
count 261848/261848. CUDA table scan: 836M cols/s (still 7.4x RT). Brute
raycast skipped at this scale (would be ~10^13 triangle tests). At scale the
per-launch overhead amortizes (8k -> 262k rays/launch) and RT rate doubles vs
Round B, confirming launch-bound small-query behavior.

## Directions investigated and not pursued (with reasons)

- **Multi-bit stored-geometry encoding** (value bits in barycentrics/t): the
  query ray's own position determines bary/t, so bits placed there are
  query-supplied, not stored — only vertex-position-encoded channels are
  genuinely stored, and they make hit-or-miss behavior fragile. InstanceId
  (32 bits) is the honest stored-payload channel (used implicitly by the
  query-engine app). Not built.
- **Nearest neighbor via directional rays**: closest-hit along a ray finds the
  nearest point *along that direction*, not the true NN; k-direction voting is
  approximate with weak semantics. RTNN-style exact NN needs sphere/BVH tricks
  beyond this session's remaining budget. Not built.
- **Graph neighborhood expansion via BVH**: no formulation found where the
  traversal (not SM bookkeeping) performs the expansion step.
- **Arithmetic via intersection counting** (e.g., parity): closest-hit API
  returns first surface only; counting requires any-hit SM programs, moving
  the computation off RT hardware. Rejected on accounting grounds.

## Round D — Exact NN via paraboloid lifting (failed on traversal cost)

Tangent planes of the paraboloid encode the upper envelope exactly:
1M-query demo at 4096 points is exact (0 mismatches vs CUDA/CPU brute force,
max dist2 error 1.2e-4) but runs at 1094 ns/query vs CUDA brute-force
9.8 ns/query (112x slower), and cost scales linearly with point count
because every plane spans the full domain and the BVH cannot prune
(262144 points ground to a halt: killed after 16 min at 100% GPU, temp 50C,
no data fabricated - the run was terminated and is recorded here as a
failure). Envelope geometry defeats BVH locality by construction.

## Round D2 — Approximate NN via directional octahedra (dominated)

Points as small octahedra, K evenly spaced planar rays per query, best exact
distance among hits. Recall@1: 95.9% (K=8) to 96.8% (K=64), mean distance
ratio 1.04 - but slower than exact CUDA brute force at every K
(8.6 ms vs 2.5 ms at K=8, 65536 queries) and never exact. Directional
sampling loses to distance-scan math on this hardware at these scales.
Rejected; stored as results/nn2.csv evidence.

## Round E — Multi-bit values stored in geometry (works, exact)

22 bits per cell stored purely in vertex positions: 10 bits in apex-Y
(recovered via hardware barycentric v; an x-position variant failed at
x>=16384 from float32 world-space quantization - 93.5% mismatches before
the redesign) + 12 bits in cell z-height (recovered via intersection t).
All 1,000,000 cells decode exactly (max apex error 6e-8) at 733M probes/s
launch rate. Array read is 8e9/s - the table wins as a table - but the
primitive is verified: payloads can live in geometry and be recovered
through hit attributes with zero side-table access during decode.

## Round F — Geometry-resident payload lookup (54 bits/cell, exact)

One ray returns a 54-bit payload stored entirely in scene data: instanceId
(28 bits - the device LIMIT_MAX_INSTANCE_ID is 0xFFFFFFF; larger ids crash
the IAS builder with launch failure 719, found by bisection), instance
Y-scale (10 bits, recovered via barycentric v), instance Z-translation
(12 bits, recovered via t). 1,048,576 random lookups over 1M instanced
cells: 0 mismatches in all channels, 540M lookups/s launch rate vs CUDA
flat-array gather 2.24B/s and CPU random gather 624M/s. The array wins as
a table (expected); the primitive value is retrieval with no side-table
read - payload arrives through traversal attributes in the same ray that
locates the cell (the Round A point-location pattern plus payload).
Precision notes: apex-in-x encoding dies at x>=16384 (float32 world-space
quantization, Round E first attempt); scaleY must stay >=0.3125 or the
probe exits the bottom triangle (1.9% channel failures until constrained).

## Round G — Payload-augmented point location (one ray: locate + payload)

Instanced jittered mesh (131072 instances of a unit triangle, full affine
transforms): one downward ray returns triangle payload (instanceId 28 bits +
Z-translation 12 bits from t). 1,048,576 queries: payload exact on geometric
subset (1024/1024), miss=5 boundary points, RT launch 853M queries/s vs CUDA
brute raycast 739K q/s (~1150x kernel factor). Caveat: primId is 0 for
single-tri instances, so mesh-triangle identity for field interpolation must
come from payload->index mapping (Round A soup design remains the right
choice when barycentric field interpolation is needed; Instanced+payload
wins when the payload itself is the answer).

## Round H — Stored-geometry precision scaling (bits per channel)

1M cells swept over channel widths (results/encoding.csv append log):
- Y apex channel (baryV): exact through 20 bits, fails at 24 (spacing
  4.2e-8 < barycentric float error ~1.2e-7). Cliff at the 24-bit mantissa.
- Z channel (t): exact through 20 bits, fails at 22 (spacing 1.2e-7 <
  t epsilon at ~3.0). 
- X apex channel (baryU): exact only at 4 bits at 1M-cell scale; world-x
  float32 ulp at 1e6 is 0.0625, apex error ~0.031 - fails from 6 bits.
Max exact geometry-only payload: 20 + 20 = 40 bits/cell (soup) or
28 (instanceId) + ~16-20 (scaleY, by extrapolation from the 1.2e-7 error
floor - measured exact at 10) + 20 (z) instanced. All cliffs sit exactly
where float32 analysis predicts.

## Round I — ScaleY channel precision extension (instanced payload)

Payload-demo scaleY channel swept 10..22 bits at 1M cells: exact through
20 bits (0 mismatches), fails at 22 (158910 mismatches, all apex-classified
after the >=0.3125 probe-containment fix). Instanced payload grows from
54 to 60 bits exact (28 instanceId + 20 scaleY + 12 z; z itself exact to
20 bits per Round H, so 68 bits is reachable by combining both extensions -
not built as a single demo to avoid compounding two cliff-edge channels).

## Round J — Point location + field + payload in one ray (soup design)

Jittered mesh soup with per-triangle z-offset payload (20 bits, exact per
Round H): one downward ray returns primId (location), barycentrics (field
interpolation), and t (payload) simultaneously. 1,048,576 queries: payload
0 mismatches vs truth by primId, RT-vs-CUDA primId/field agreement exact
(max field diff 3.6e-7; CUDA-side payload decode excluded - Moller-Trumbore
t at x~100 loses low payload bits to cancellation while RT t is exact),
CPU subset exact. RT launch 1.26B queries/s vs CUDA brute kernel 729K q/s
(~1700x). This is the combined Round A + Round E primitive: locate,
interpolate, and retrieve stored payload in a single traversal.

## Round K — Dependent pointer chasing (no-improvement round)

1M-cell ring stored as instanced geometry (instanceId = next pointer).
20 chains x 2000 dependent hops, all finals exact. RT sequential:
2420 ms (60.5 us/step, launch+sync bound); RT batched across chains:
121.9 ms (3.05 us/step); CUDA dependent gather: 0.678 ms (17 ns/step);
CPU: 2.37 ms (59 ns/step). Dependent chains are latency-bound and the RT
round-trip per hop is fatal even batched (~180x behind CUDA). No viable
RT advantage; recorded as a no-improvement round. (results/chase.csv)

## Round L — Two-bounce dependent traces in one launch (viable)

Raygen traces a second probe addressed by the first hit's instanceId
(flag kFlagTwoBounce). 1M queries: exact (id1,id2) pairs, 378M q/s single
launch vs 14.3 ms for two host-sequential launches (5x). CUDA two dependent
gathers: 3.9B q/s (10x RT). New viable RT primitive (device-side dependent
tracing) though not CUDA-competitive here. (results/twobounce.csv)

## Round M — Device-side chase loop (viable, RT-relative)

kFlagDeviceChase loops dependent traces inside raygen (100 hops/ray,
65536 chains): exact, 8.27 ms vs RT host-loop 62.7 ms (7.6x RT-relative
gain from eliminating host round-trips) vs CUDA chase kernel 0.447 ms
(18x ahead of RT). Viable where host round-trips dominate; not competitive
with device-resident CUDA chains. (results/chase2.csv)

## Round N — SER optixReorder between bounces (no-improvement round)

SER property reports STANDARD supported. Reorder between the two hops:
2.957 ms vs 2.906 ms plain two-bounce (within noise, ~2% slower), exact.
Combined with the earlier post-trace SER result (harmful), SER shows no
benefit for store-only ray programs on this stack. Rejected.
(results/twobounce.csv SER row in stdout log; see REPORT_EXTREME iter11.)

## Round O — 68-bit combined payload (success)

All channels at measured-exact widths in one instanced scene: instanceId
28 bits + scaleY 20 bits + z-translation 20 bits = 68-bit payload per cell,
0 mismatches over 1,048,576 lookups (payload_demo 1000000 20 20). Two
foundational gotchas recorded: IAS builder crashes (launch failure 719)
for instanceIds above the device limit 0xFFFFFFF, and scaleY must stay
>=0.35 (probe containment in bottom triangle).

## Round P — Top-k by scene-rebuild peeling (no-improvement)

Levels of rebuild+launch to extract top-8 per column: exact, but 120.1 ms
total (117 ms rebuilds) vs CUDA register top-k kernel 0.147 ms (815x).
Rebuild-per-level dominates; peeling is not viable. (results/peel.csv)

## Round Q — SER pre-trace reorder in two-bounce (no-improvement)

Hint reorder before hop 1: 2.758 ms vs 2.766 ms plain two-bounce (noise).
SER now tested in all three positions (pre, between, post): no benefit for
store-only ray programs on this stack. (twobounce_demo SER-pre log line)

## Round R — BFS neighbor expansion via sub-probes (no-improvement)

Grid-graph BFS (262144 nodes, 200 levels, 80401 visited) with 4 RT
sub-probes per frontier node per level: level sizes identical across
engines (exact), but RT wall 20.7 ms vs CUDA CSR 6.7 ms vs CPU 0.68 ms.
Per-level launch/sync overhead and 2x wasted sentinel probes lose to
coalesced CSR expansion. (results/bfs.csv)

## Stopping-rule tally

A ok, B ok, C ok, D fail, D2 fail, E ok, F ok, G ok, H ok, I ok, J ok,
K fail, L ok (RT-relative), M ok (RT-relative), N fail, O ok, P fail,
Q fail, R fail. Rounds P+Q+R are three consecutive substantial rounds
with no statistically significant improvement or better viable algorithm
over the incumbent paths - the goal stopping rule is met at v1.2.

## Where the RT cores actually win (measured summary)

1. **Geometric search replacing all-pairs scans**: 340x (point location) and
   2100x (extremum vs geometric brute force) kernel-time factors, because the
   BVH traversal is the search and it is free in fixed function.
2. **Closest-hit extremum/argmax**: a genuine hardware reduction primitive,
   exact at 33.5M-triangle scale (113M cols/s), losing only to flat-array scans.
3. **Throughput primitives from earlier phases**: up to ~5e9 rays/s streaming
   (compact24+packed8), 1.9x combined streaming pipeline, 1.43x sorted
   incoherent launches.

The fastest useful RT engine remains the v0.5 traversal engine; Rounds A/B
show its best computational use is index/search-shaped workloads where the
data is (or can be) geometry. Reproduce: build Release, run
build\Release\pointloc_demo.exe and build\Release\extremum_demo.exe [cols].