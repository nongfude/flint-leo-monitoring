"""Extend the scaling study to N=3200 (10 seeds) to address Round 4 minor #5."""

from __future__ import annotations

import json
from pathlib import Path
from flint_sim import FlintSimulator, SimConfig

RESULTS = Path("results")
out = {"by_n": {}}

# Must be divisible by n_planes; try N=3200 with 25 planes × 128 slots
for N, P in [(3200, 25)]:
    per_plane = N // P
    assert N % P == 0, f"N={N} not divisible by P={P}"
    print(f"N={N} P={P} perPlane={per_plane}")
    runs = []
    for seed in range(10):
        cfg = SimConfig(n_sats=N, n_planes=P, sim_duration_s=100.0, seed=seed)
        sim = FlintSimulator(cfg)
        runs.append(sim.run())

    # Aggregate
    import statistics
    import math
    methods = list(runs[0]["per_method"].keys())
    agg = {}
    for m in methods:
        f1s = [r["per_method"][m]["f1"] for r in runs]
        ovs = [r["per_method"][m]["overhead_ratio"] for r in runs]
        lats = [r["per_method"][m]["latency_mean_s"] for r in runs]
        def ci(v):
            mn = statistics.mean(v)
            if len(v) < 2:
                return {"mean": mn, "ci_lo": mn, "ci_hi": mn}
            s = statistics.stdev(v)
            h = 1.96 * s / math.sqrt(len(v))
            return {"mean": mn, "ci_lo": mn - h, "ci_hi": mn + h}
        agg[m] = {"f1": ci(f1s), "overhead_ratio": ci(ovs), "latency_mean_s": ci(lats)}
    out["by_n"][str(N)] = {"config": {"n_sats": N, "n_planes": P}, "agg": {"methods": agg}}

(RESULTS / "e_scale_ext.json").write_text(json.dumps(out, indent=2))
for N, block in out["by_n"].items():
    print(f"\nN={N}")
    for m, s in block["agg"]["methods"].items():
        print(f"  {m:7s}  F1={s['f1']['mean']:.3f}  O={s['overhead_ratio']['mean']*100:.3f}%  lat={s['latency_mean_s']['mean']*1000:.1f}ms")
