#!/usr/bin/env python3
"""Phase-2 methodology audit for RTCoreCompute CSVs (pure stdlib).

- Recomputes derived columns in results/rays.csv and flags inconsistencies.
- Aggregates the 3 independent trials (results_trial1..3) per workload/batch.
- Fits latency model gpu_ms(batch) = intercept + slope*batch per workload.
- Writes results/audit_summary.txt, results/trials_summary.csv, results/latency_model.csv.
"""
import csv, math, os, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def load(p):
    with open(os.path.join(ROOT, p), newline='') as f:
        return list(csv.DictReader(f))

out_lines = []
def say(s=""):
    out_lines.append(s); print(s)

def check_rays(path, tag):
    rows = load(path)
    bad = 0; flagged = []
    for r in rows:
        b = int(r['batch']); gpu = float(r['gpu_ms_per_launch']); ns = float(r['ns_per_ray']); rps = float(r['rays_per_sec'])
        ns_exp = gpu * 1e6 / b
        rps_exp = b / (gpu / 1000.0)
        if abs(ns - ns_exp) > 0.011 * max(ns_exp, 1e-9) or abs(rps - rps_exp) > 0.011 * max(rps_exp, 1e-9):
            bad += 1
            flagged.append(f"  DERIVED-MISMATCH {tag} {r['workload']} batch={b}: ns={ns} exp={ns_exp:.3f} rps={rps} exp={rps_exp:.6g}")
        hf = float(r['hit_frac'])
        if not (0.0 <= hf <= 1.0):
            bad += 1; flagged.append(f"  HITFRAC-OUT-OF-RANGE {tag} {r['workload']} batch={b}: {hf}")
        gbps = rps * 64 / 1e9
        if gbps > 272.0:
            flagged.append(f"  IMPLIED-TRAFFIC>DRAMpeak {tag} {r['workload']} batch={b}: {gbps:.0f} GB/s at {rps:.3g} rays/s (needs L2 reuse)")
    say(f"[{tag}] rays.csv rows={len(rows)} derived/hitfrac errors={bad}")
    for f in flagged: say(f)
    return rows

say("=== RTCoreCompute Phase-2 CSV audit ===")
say(f"files under {ROOT}")
main_rows = check_rays('results/rays.csv', 'main')
trial_rows = {}
for t in (1, 2, 3):
    trial_rows[t] = check_rays(f'results_trial{t}/rays.csv', f'trial{t}')

# Trials aggregation
say("\n=== 3-trial rays statistics (rays/sec) ===")
agg = {}
for t, rows in trial_rows.items():
    for r in rows:
        agg.setdefault((r['workload'], int(r['batch'])), []).append(float(r['rays_per_sec']))
with open(os.path.join(ROOT, 'results/trials_summary.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['workload','batch','mean_rays_per_sec','std_rays_per_sec','cv_pct','min_rays_per_sec','max_rays_per_sec','trials'])
    for (wl, b) in sorted(agg):
        v = agg[(wl, b)]
        m = statistics.mean(v); sd = statistics.pstdev(v) if len(v) > 1 else 0.0
        w.writerow([wl, b, f"{m:.6g}", f"{sd:.6g}", f"{100*sd/m:.2f}" if m else "0", f"{min(v):.6g}", f"{max(v):.6g}", len(v)])
for (wl, b) in sorted(agg):
    v = agg[(wl, b)]; m = statistics.mean(v); sd = statistics.pstdev(v) if len(v) > 1 else 0.0
    if b in (262144, 1048576, 4194304):
        say(f"  {wl:18s} batch={b:8d} mean={m:.4g} cv={100*sd/m if m else 0:.1f}% range=[{min(v):.4g},{max(v):.4g}]")

# Latency model per workload (main file): fit on batch>=65536
say("\n=== latency model: gpu_ms = intercept_us + slope_ns_per_ray * batch (fit batch>=65536, main rays.csv) ===")
with open(os.path.join(ROOT, 'results/latency_model.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['workload','intercept_us','slope_ns_per_ray','flat_region_mean_us_batch_le_4096','batches_used'])
    byw = {}
    for r in main_rows: byw.setdefault(r['workload'], []).append(r)
    for wl, rows in sorted(byw.items()):
        pts = [(int(r['batch']), float(r['gpu_ms_per_launch'])) for r in rows if int(r['batch']) >= 65536]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
        sxy = sum((x-mx)*(y-my) for x, y in pts); sxx = sum((x-mx)**2 for x in xs)
        slope_ms = sxy/sxx if sxx else 0.0
        intercept_ms = my - slope_ms*mx
        flat = [float(r['gpu_ms_per_launch'])*1000 for r in rows if int(r['batch']) <= 4096]
        flat_mean = sum(flat)/len(flat) if flat else 0.0
        w.writerow([wl, f"{intercept_ms*1000:.2f}", f"{slope_ms*1e6:.4f}", f"{flat_mean:.2f}", n])
        say(f"  {wl:18s} intercept={intercept_ms*1000:8.2f} us  slope={slope_ms*1e6:7.3f} ns/ray  flat(batch<=4096) mean={flat_mean:.1f} us")

# Launch trials
say("\n=== launch trials: submit_only us/launch, mean over batches 1..4096 per trial ===")
for t in (1, 2, 3):
    rows = load(f'results_trial{t}/launch.csv')
    for mode in ('submit_only', 'launch_sync'):
        v = [float(r['us_per_launch']) for r in rows if r['mode'] == mode]
        say(f"  trial{t} {mode:12s} mean={sum(v)/len(v):.2f} us range=[{min(v):.2f},{max(v):.2f}]")

# Other CSV sanity
say("\n=== other CSV sanity ===")
ss = load('results/scene_scale.csv')
for r in ss:
    hf = float(r['hit_frac'])
    assert 0.0 <= hf <= 1.0, r
say(f"  scene_scale.csv rows={len(ss)} hit_frac in range OK")
rm = load('results/rays_min.csv')
mm = [r for r in rm if int(r['mismatches_vs_full']) != 0]
say(f"  rays_min.csv rows={len(rm)} minimal-vs-full mismatches total={sum(int(r['mismatches_vs_full']) for r in rm)} (rows with mismatches: {len(mm)})")
sc = load('results/scene.csv')
raw = [(int(r['triangles']), int(r['gas_bytes'])) for r in sc if r['compact'] == '0']
mono = all(raw[i][1] <= raw[i+1][1] for i in range(len(raw)-1))
say(f"  scene.csv raw GAS bytes monotonic in triangles: {mono} ({len(raw)} sizes)")
ov = load('results/overlap.csv')
say(f"  overlap.csv modes: {[(r['mode'], r['wall_ms_total']) for r in ov]}")
gr = load('results/graph.csv')
say(f"  graph.csv (Global capture): {[(r['mode'], r['status']) for r in gr]}")

with open(os.path.join(ROOT, 'results/audit_summary.txt'), 'w') as f:
    f.write("\n".join(out_lines) + "\n")
say("\nwrote results/audit_summary.txt, results/trials_summary.csv, results/latency_model.csv")