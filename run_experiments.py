"""Run the full experiment matrix and dump JSON results.

Experiments:
  E-main:   30 seeds × N=128 × 5 methods × 3 anomaly kinds
  E-scale:  10 seeds × N∈{128, 512, 1584} × Flint only (scaling study)
  E-load:   10 seeds × N=128 × load ∈ {30%, 50%, 70%, 90%} × all methods (overhead vs load)
  E-abl:    15 seeds × N=128 × ablation A0..A4 (Flint variants)
  E-nflow:  10 seeds × N=128 × monitored flows ∈ {20, 60, 120, 240}
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from flint_sim import FlintSimulator, SimConfig


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def ci95(values: List[float]) -> tuple:
    if not values:
        return (0.0, 0.0, 0.0)
    m = statistics.mean(values)
    if len(values) < 2:
        return (m, m, m)
    s = statistics.stdev(values)
    half = 1.96 * s / math.sqrt(len(values))
    return (m, m - half, m + half)


def aggregate(runs: List[Dict], methods: List[str]) -> Dict:
    agg: Dict = {"methods": {}}
    for method in methods:
        recs = defaultdict(list)
        per_kind: Dict[str, Dict[str, List[float]]] = {
            k: defaultdict(list) for k in ("congestion", "degradation", "oscillation")
        }
        for r in runs:
            m = r["per_method"][method]
            recs["precision"].append(m["precision"])
            recs["recall"].append(m["recall"])
            recs["f1"].append(m["f1"])
            recs["far_per_hour"].append(m["far_per_hour"])
            recs["overhead_ratio"].append(m["overhead_ratio"])
            recs["latency_mean_s"].append(m["latency_mean_s"])
            recs["latency_p50_s"].append(m["latency_p50_s"])
            recs["latency_p95_s"].append(m["latency_p95_s"])
            recs["latency_p99_s"].append(m["latency_p99_s"])
            for k in per_kind:
                for fld in ("precision", "recall", "f1", "latency_mean_s"):
                    per_kind[k][fld].append(m["per_kind"][k][fld])
        summary = {}
        for key, vals in recs.items():
            m_, lo, hi = ci95(vals)
            summary[key] = {"mean": m_, "ci_lo": lo, "ci_hi": hi, "values": vals}
        per_kind_summary = {}
        for k, fld_map in per_kind.items():
            per_kind_summary[k] = {}
            for fld, vals in fld_map.items():
                m_, lo, hi = ci95(vals)
                per_kind_summary[k][fld] = {"mean": m_, "ci_lo": lo, "ci_hi": hi}
        summary["per_kind"] = per_kind_summary
        agg["methods"][method] = summary
    return agg


# ---------------------------------------------------------------------------

def run_seeds(cfg_kwargs: Dict, n_seeds: int) -> List[Dict]:
    runs = []
    for seed in range(n_seeds):
        kwargs = dict(cfg_kwargs, seed=seed)
        cfg = SimConfig(**kwargs)
        sim = FlintSimulator(cfg)
        runs.append(sim.run())
    return runs


def e_main():
    print("E-main: 30 seeds, N=128, all methods, 3 anomaly classes")
    t0 = time.time()
    runs = run_seeds({"n_sats": 128, "sim_duration_s": 100.0}, n_seeds=30)
    methods = list(runs[0]["per_method"].keys())
    out = aggregate(runs, methods)
    out["runs"] = runs
    (RESULTS_DIR / "e_main.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {time.time()-t0:.1f}s")
    return out


def e_scale():
    print("E-scale: 10 seeds, N in {128, 512, 1584, 3200}")
    t0 = time.time()
    out: Dict = {"by_n": {}}
    for N, P in [(128, 8), (512, 16), (1584, 24), (3200, 25)]:
        per_plane = N // P
        if N % P != 0:
            # pick a divisible N
            P = 22 if N == 1584 else P
            per_plane = N // P
        print(f"  N={N} P={P}")
        runs = run_seeds({"n_sats": N, "n_planes": P, "sim_duration_s": 100.0}, n_seeds=10)
        methods = list(runs[0]["per_method"].keys())
        out["by_n"][str(N)] = {
            "config": {"n_sats": N, "n_planes": P},
            "agg": aggregate(runs, methods),
            "runs": runs,
        }
    (RESULTS_DIR / "e_scale.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {time.time()-t0:.1f}s")
    return out


def e_load():
    print("E-load: 10 seeds × load factors")
    t0 = time.time()
    out: Dict = {"by_load": {}}
    # load is encoded as flow rate (pps/flow). 200 pps = ~reference load
    for label, pps in [("30%", 80.0), ("50%", 140.0), ("70%", 200.0), ("90%", 280.0)]:
        print(f"  load={label} pps={pps}")
        runs = run_seeds(
            {"n_sats": 128, "sim_duration_s": 100.0, "pkt_rate_per_flow_pps": pps},
            n_seeds=10,
        )
        methods = list(runs[0]["per_method"].keys())
        out["by_load"][label] = {
            "pkt_rate_per_flow_pps": pps,
            "agg": aggregate(runs, methods),
            "runs": runs,
        }
    (RESULTS_DIR / "e_load.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {time.time()-t0:.1f}s")
    return out


def e_abl():
    print("E-abl: 15 seeds × ablation A0..A4")
    t0 = time.time()
    variants = {
        "A0_none":    {"enable_hierarchy": False, "enable_semantic_label": False, "enable_int": False, "enable_compression": False},
        "A1_tier":    {"enable_hierarchy": True,  "enable_semantic_label": False, "enable_int": False, "enable_compression": False},
        "A2_tier_lbl":{"enable_hierarchy": True,  "enable_semantic_label": True,  "enable_int": False, "enable_compression": False},
        "A3_tier_int":{"enable_hierarchy": True,  "enable_semantic_label": True,  "enable_int": True,  "enable_compression": False},
        "A4_full":    {"enable_hierarchy": True,  "enable_semantic_label": True,  "enable_int": True,  "enable_compression": True},
    }
    out: Dict = {"by_ablation": {}}
    for label, kw in variants.items():
        print(f"  {label}")
        runs = run_seeds({"n_sats": 128, "sim_duration_s": 100.0, **kw}, n_seeds=15)
        methods = list(runs[0]["per_method"].keys())
        out["by_ablation"][label] = {
            "config": kw,
            "agg": aggregate(runs, methods),
            "runs": runs,
        }
    (RESULTS_DIR / "e_abl.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {time.time()-t0:.1f}s")
    return out


def e_nflow():
    print("E-nflow: 10 seeds × monitored-flow count")
    t0 = time.time()
    out: Dict = {"by_flows": {}}
    for fpt in [7, 20, 40, 80]:
        total = fpt * 3
        print(f"  flows_per_type={fpt} total={total}")
        runs = run_seeds({"n_sats": 128, "sim_duration_s": 100.0, "flows_per_type": fpt}, n_seeds=10)
        methods = list(runs[0]["per_method"].keys())
        out["by_flows"][str(total)] = {
            "total_flows": total,
            "agg": aggregate(runs, methods),
            "runs": runs,
        }
    (RESULTS_DIR / "e_nflow.json").write_text(json.dumps(out, indent=2))
    print(f"  done in {time.time()-t0:.1f}s")
    return out


if __name__ == "__main__":
    t_all = time.time()
    e_main()
    e_scale()
    e_load()
    e_abl()
    e_nflow()
    print(f"\nALL experiments done in {time.time()-t_all:.1f}s")
