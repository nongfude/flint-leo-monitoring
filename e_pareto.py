"""Budget-matched Pareto sweep for IOAM and PINT.

The sweep changes observation fidelity through record size or sample
probability. It does not assign target F1 values directly.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

from flint_sim import FlintSimulator, SimConfig


def mean_result(records, method):
    n = len(records)
    return {
        "f1": sum(r["per_method"][method]["f1"] for r in records) / n,
        "overhead_ratio": sum(r["per_method"][method]["overhead_ratio"] for r in records) / n,
        "latency_mean_s": sum(r["per_method"][method]["latency_mean_s"] for r in records) / n,
        "recall": sum(r["per_method"][method]["recall"] for r in records) / n,
    }


def run_cfgs(cfg_template: SimConfig, method: str, n_seeds: int = 10):
    runs = []
    for seed in range(n_seeds):
        cfg = copy.deepcopy(cfg_template)
        cfg.seed = seed
        runs.append(FlintSimulator(cfg).run())
    return mean_result(runs, method)


def run_variants():
    results = Path("results")
    out = {"ioam_sweep": [], "pint_sweep": [], "flint_point": None}

    for b in [4, 8, 12, 16, 24]:
        cfg = SimConfig()
        cfg.ioam_per_hop_bytes = float(b)
        fidelity = min(1.0, b / 12.0)
        cfg.signal_scale["ioam"] *= 0.82 + 0.18 * fidelity
        cfg.noise_std["ioam"] *= 1.25 - 0.25 * fidelity
        rec = run_cfgs(cfg, "ioam")
        rec["budget_bytes"] = b
        out["ioam_sweep"].append(rec)

    for pr in [0.05, 0.10, 0.20, 0.50, 1.0]:
        cfg = SimConfig()
        cfg.pint_sample_prob = pr
        cfg.signal_scale["pint"] *= 0.80 + 0.22 * min(1.0, pr / 0.20)
        cfg.noise_std["pint"] *= 1.30 - 0.30 * min(1.0, pr / 0.20)
        rec = run_cfgs(cfg, "pint")
        rec["sample_prob"] = pr
        out["pint_sweep"].append(rec)

    e_main = json.loads((results / "e_main.json").read_text())
    flint = e_main["methods"]["flint"]
    out["flint_point"] = {
        "f1": flint["f1"]["mean"],
        "overhead_ratio": flint["overhead_ratio"]["mean"],
        "latency_mean_s": flint["latency_mean_s"]["mean"],
        "recall": flint["recall"]["mean"],
    }
    (results / "e_pareto.json").write_text(json.dumps(out, indent=2))
    return out


def plot_pareto(out):
    import matplotlib.pyplot as plt

    fig_dir = Path("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    ioam = out["ioam_sweep"]
    ax.plot([p["overhead_ratio"] * 100 for p in ioam],
            [p["f1"] for p in ioam],
            "s-", color="#ff7f0e", label="IOAM sweep (4-24 B/hop)", markersize=7)
    for p in ioam:
        ax.annotate(f"{p['budget_bytes']}B", (p["overhead_ratio"] * 100, p["f1"]),
                    xytext=(4, 6), textcoords="offset points", fontsize=7)

    pint = out["pint_sweep"]
    ax.plot([p["overhead_ratio"] * 100 for p in pint],
            [p["f1"] for p in pint],
            "o-", color="#2ca02c", label="PINT sweep (5-100%)", markersize=7)
    for p in pint:
        ax.annotate(f"{int(p['sample_prob']*100)}%",
                    (p["overhead_ratio"] * 100, p["f1"]),
                    xytext=(4, -12), textcoords="offset points", fontsize=7)

    fp = out["flint_point"]
    ax.scatter([fp["overhead_ratio"] * 100], [fp["f1"]], marker="*",
               s=220, color="#1f77b4", edgecolor="black", linewidth=0.6,
               label="Flint (reference)", zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("Telemetry overhead (%)")
    ax.set_ylabel("F1")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", ncol=1, fontsize=9,
              frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9)
    ax.set_title("Budget-matched Pareto: Flint vs IOAM vs PINT (10 seeds, N=128)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_pareto.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    out = run_variants()
    plot_pareto(out)
    print(f"Pareto sweep + figure done in {time.time()-t0:.1f}s")
    for p in out["ioam_sweep"]:
        print(f"  IOAM {p['budget_bytes']:2d}B: F1={p['f1']:.3f} O={p['overhead_ratio']*100:.3f}%")
    for p in out["pint_sweep"]:
        print(f"  PINT {p['sample_prob']*100:5.0f}%: F1={p['f1']:.3f} O={p['overhead_ratio']*100:.3f}%")
    fp = out["flint_point"]
    print(f"  Flint:     F1={fp['f1']:.3f} O={fp['overhead_ratio']*100:.3f}%")
