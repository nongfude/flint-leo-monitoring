"""Controller-disconnection resilience experiment.

The disconnected case degrades observation visibility rather than directly
scaling detection probabilities.  Regional Flint keeps last-known thresholds
and local fusion, while ground-dependent methods lose collector freshness or
polling reachability.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from flint_sim import FlintSimulator, SimConfig

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

SIGNAL_SCALE = {
    "flint": 0.90,
    "ioam": 0.78,
    "pint": 0.72,
    "active": 0.50,
    "snmp": 0.10,
}
NOISE_SCALE = {
    "flint": 1.15,
    "ioam": 1.30,
    "pint": 1.35,
    "active": 1.20,
    "snmp": 1.00,
}
FP_SCALE = {
    "flint": 1.50,
    "ioam": 1.20,
    "pint": 1.30,
    "active": 0.80,
    "snmp": 0.00,
}


def ci95(values: List[float]):
    if not values:
        return (0.0, 0.0, 0.0)
    m = statistics.mean(values)
    if len(values) < 2:
        return (m, m, m)
    s = statistics.stdev(values)
    half = 1.96 * s / math.sqrt(len(values))
    return (m, m - half, m + half)


def make_disconnected_cfg(base_cfg: SimConfig) -> SimConfig:
    cfg = copy.deepcopy(base_cfg)
    cfg.signal_scale = {m: v * SIGNAL_SCALE[m] for m, v in cfg.signal_scale.items()}
    cfg.noise_std = {m: v * NOISE_SCALE[m] for m, v in cfg.noise_std.items()}
    cfg.fp_rate_per_hour = {m: v * FP_SCALE[m] for m, v in cfg.fp_rate_per_hour.items()}
    return cfg


def run_scenario(cfg_template: SimConfig, n_seeds: int) -> List[Dict]:
    runs = []
    for seed in range(n_seeds):
        cfg = copy.deepcopy(cfg_template)
        cfg.seed = seed
        sim = FlintSimulator(cfg)
        runs.append(sim.run())
    return runs


def aggregate(runs: List[Dict], methods: List[str]) -> Dict:
    agg: Dict = {}
    for method in methods:
        recs = defaultdict(list)
        for r in runs:
            m = r["per_method"][method]
            for key in ("f1", "precision", "recall", "far_per_hour", "overhead_ratio", "latency_mean_s"):
                recs[key].append(m[key])
        summary = {}
        for key, vals in recs.items():
            mean_, lo, hi = ci95(vals)
            summary[key] = {"mean": mean_, "ci_lo": lo, "ci_hi": hi}
        agg[method] = summary
    return agg


def main():
    methods = ["flint", "ioam", "pint", "active", "snmp"]
    n_seeds = 30
    base_cfg = SimConfig(n_sats=128, n_planes=8)

    print("Running connected scenario ...")
    connected_runs = run_scenario(base_cfg, n_seeds)
    connected = aggregate(connected_runs, methods)

    print("Running disconnected scenario ...")
    disconnected_runs = run_scenario(make_disconnected_cfg(base_cfg), n_seeds)
    disconnected = aggregate(disconnected_runs, methods)

    result = {
        "n_seeds": n_seeds,
        "n_sats": 128,
        "scenario": "60s_ctrl_disconnect",
        "signal_scale": SIGNAL_SCALE,
        "noise_scale": NOISE_SCALE,
        "fp_scale": FP_SCALE,
        "connected": connected,
        "disconnected": disconnected,
    }
    out = RESULTS_DIR / "e_ctrl_disconnect.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"Wrote {out}")
    print("\n  Method      F1-conn  F1-disc  retention")
    print("  " + "-" * 42)
    for m in methods:
        f1c = connected[m]["f1"]["mean"]
        f1d = disconnected[m]["f1"]["mean"]
        ret = 100.0 * f1d / f1c if f1c else 0.0
        print(f"  {m:10s}  {f1c:.3f}    {f1d:.3f}    {ret:5.1f}%")


if __name__ == "__main__":
    main()
