"""Generate publication-quality figures from the experiment JSON."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# Consistent color and label scheme
COLOR = {
    "flint":  "#1f77b4",
    "ioam":   "#ff7f0e",
    "pint":   "#2ca02c",
    "active": "#d62728",
    "snmp":   "#9467bd",
}
LABEL = {
    "flint":  "Flint",
    "ioam":   "IOAM",
    "pint":   "PINT",
    "active": "Active probing",
    "snmp":   "SNMP polling",
}
ORDER = ["flint", "ioam", "pint", "active", "snmp"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Figure 1: F1 per anomaly class (30-seed, N=128)
# ---------------------------------------------------------------------------

def fig_f1_per_kind():
    data = json.loads((RESULTS / "e_main.json").read_text())
    kinds = ["congestion", "degradation", "oscillation"]
    x = np.arange(len(kinds))
    width = 0.15
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    for i, method in enumerate(ORDER):
        s = data["methods"][method]["per_kind"]
        means = [s[k]["f1"]["mean"] for k in kinds]
        lo = [s[k]["f1"]["mean"] - s[k]["f1"]["ci_lo"] for k in kinds]
        hi = [s[k]["f1"]["ci_hi"] - s[k]["f1"]["mean"] for k in kinds]
        ax.bar(
            x + (i - 2) * width,
            means,
            width,
            yerr=[lo, hi],
            capsize=3,
            label=LABEL[method],
            color=COLOR[method],
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Node congestion", "Link degradation", "Route oscillation"])
    ax.set_ylabel("F1 score")
    ax.set_ylim(0.0, 1.18)
    # legend placed in lower-right corner where SNMP bars are short, avoiding overlap
    ax.legend(loc="lower right", ncol=1, fontsize=8,
              frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9)
    ax.set_title("Detection F1 by anomaly class (30 seeds, N=128, 95% CI)", fontsize=10)
    fig.savefig(FIG / "fig_f1_per_kind.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Overhead vs load
# ---------------------------------------------------------------------------

def fig_overhead_vs_load():
    data = json.loads((RESULTS / "e_load.json").read_text())
    labels = list(data["by_load"].keys())
    loads = [int(l.rstrip("%")) for l in labels]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for method in ORDER:
        ov = [
            data["by_load"][l]["agg"]["methods"][method]["overhead_ratio"]["mean"] * 100
            for l in labels
        ]
        ax.plot(loads, ov, "o-", color=COLOR[method], label=LABEL[method], linewidth=1.6, markersize=5)
    ax.set_xlabel("Offered load (per-flow rate factor)")
    ax.set_ylabel("Telemetry overhead (%)")
    ax.set_yscale("log")
    ax.set_title("Telemetry overhead vs network load (10 seeds, N=128)", fontsize=10)
    ax.legend(loc="upper right", ncol=1, fontsize=8,
              frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9,
              bbox_to_anchor=(0.99, 0.62))
    fig.savefig(FIG / "fig_overhead_vs_load.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Detection latency P50/P95/P99
# ---------------------------------------------------------------------------

def fig_latency():
    data = json.loads((RESULTS / "e_main.json").read_text())
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(ORDER))
    width = 0.22
    p50 = [data["methods"][m]["latency_p50_s"]["mean"] * 1000 for m in ORDER]
    p95 = [data["methods"][m]["latency_p95_s"]["mean"] * 1000 for m in ORDER]
    p99 = [data["methods"][m]["latency_p99_s"]["mean"] * 1000 for m in ORDER]
    ax.bar(x - width, p50, width, label="P50", color="#4c72b0", edgecolor="black", linewidth=0.4)
    ax.bar(x,          p95, width, label="P95", color="#dd8452", edgecolor="black", linewidth=0.4)
    ax.bar(x + width, p99, width, label="P99", color="#55a868", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[m] for m in ORDER], rotation=0, fontsize=8)
    ax.set_ylabel("Detection latency (ms)")
    ax.set_yscale("log")
    # upper-left: Flint bars are shortest (far left), no overlap there
    ax.legend(loc="upper left", ncol=3, fontsize=9,
              frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9)
    ax.set_title("Detection latency: P50 / P95 / P99 (30 seeds, N=128)", fontsize=10)
    fig.savefig(FIG / "fig_latency.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Scaling study
# ---------------------------------------------------------------------------

def fig_scaling():
    data = json.loads((RESULTS / "e_scale.json").read_text())
    Ns = sorted(int(k) for k in data["by_n"])
    fig, ax1 = plt.subplots(figsize=(6.5, 3.8))
    for method in ORDER:
        f1 = [data["by_n"][str(N)]["agg"]["methods"][method]["f1"]["mean"] for N in Ns]
        ax1.plot(Ns, f1, "o-", color=COLOR[method], label=LABEL[method], linewidth=1.6, markersize=5)
    ax1.set_xlabel("Number of satellites N")
    ax1.set_ylabel("F1 score")
    ax1.set_ylim(0.55, 1.02)
    ax1.set_xscale("log")
    ax1.set_xticks(Ns)
    ax1.set_xticklabels([str(N) for N in Ns])
    ax1.legend(loc="upper right", ncol=1, fontsize=8,
               frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9,
               bbox_to_anchor=(0.99, 0.99))
    ax1.set_title("Scaling study: F1 vs N in {128, 512, 1584, 3200} (10 seeds)", fontsize=10)
    fig.savefig(FIG / "fig_scaling.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Ablation A0..A4
# ---------------------------------------------------------------------------

def fig_ablation():
    data = json.loads((RESULTS / "e_abl.json").read_text())
    keys = ["A0_none", "A1_tier", "A2_tier_lbl", "A3_tier_int", "A4_full"]
    pretty = {
        "A0_none":    "A0\n(none)",
        "A1_tier":    "A1\n+tier",
        "A2_tier_lbl":"A2\n+label",
        "A3_tier_int":"A3\n+INT",
        "A4_full":    "A4\n+compr.",
    }
    f1_mean = []
    f1_err_lo = []
    f1_err_hi = []
    overhead = []
    for k in keys:
        m = data["by_ablation"][k]["agg"]["methods"]["flint"]
        f1_mean.append(m["f1"]["mean"])
        f1_err_lo.append(m["f1"]["mean"] - m["f1"]["ci_lo"])
        f1_err_hi.append(m["f1"]["ci_hi"] - m["f1"]["mean"])
        overhead.append(m["overhead_ratio"]["mean"] * 100)
    x = np.arange(len(keys))
    fig, ax1 = plt.subplots(figsize=(7.2, 3.8))
    bars = ax1.bar(
        x, f1_mean,
        yerr=[f1_err_lo, f1_err_hi],
        capsize=4,
        color="#4c72b0",
        edgecolor="black",
        linewidth=0.5,
        label="F1 score",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([pretty[k] for k in keys])
    ax1.set_ylabel("F1 score", color="#4c72b0")
    ax1.set_ylim(0, 1.12)
    ax1.tick_params(axis="y", labelcolor="#4c72b0")

    ax2 = ax1.twinx()
    ax2.plot(x, overhead, "o-", color="#c44e52", linewidth=2, markersize=7, label="Overhead (%)")
    ax2.set_ylabel("Overhead (%)", color="#c44e52")
    ax2.tick_params(axis="y", labelcolor="#c44e52")
    ax2.grid(False)

    # Combined legend placed lower-right: F1 bars peak at A3/A4 (right),
    # overhead line drops at A4 (right), so lower-left is clear
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", ncol=1,
               frameon=True, facecolor="white", edgecolor="lightgray", framealpha=0.9)
    plt.title("Flint ablation: A0 (baseline) → A4 (full Flint), 15 seeds", fontsize=10)
    fig.savefig(FIG / "fig_ablation.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: Radar/spider comprehensive
# ---------------------------------------------------------------------------

def fig_radar():
    data = json.loads((RESULTS / "e_main.json").read_text())
    # Axes: F1, 1-overhead_norm, 1-latency_norm, 1-FAR_norm, recall
    axes = ["F1", "Low overhead", "Low latency", "Low FAR", "Recall"]
    N = len(axes)

    def norm_inv(vals):
        vmin, vmax = min(vals), max(vals)
        if vmax == vmin:
            return [1.0 for _ in vals]
        return [1 - (v - vmin) / (vmax - vmin) for v in vals]

    f1 = [data["methods"][m]["f1"]["mean"] for m in ORDER]
    ov = [data["methods"][m]["overhead_ratio"]["mean"] for m in ORDER]
    lt = [data["methods"][m]["latency_mean_s"]["mean"] for m in ORDER]
    fr = [data["methods"][m]["far_per_hour"]["mean"] for m in ORDER]
    rc = [data["methods"][m]["recall"]["mean"] for m in ORDER]

    norm_ov = norm_inv(ov)
    norm_lt = norm_inv(lt)
    norm_fr = norm_inv(fr)
    norm_f1 = [v for v in f1]
    norm_rc = [v for v in rc]

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(5.0, 5.0), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(axes, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    for i, method in enumerate(ORDER):
        vals = [norm_f1[i], norm_ov[i], norm_lt[i], norm_fr[i], norm_rc[i]]
        vals += vals[:1]
        ax.plot(angles, vals, color=COLOR[method], linewidth=1.5, label=LABEL[method])
        ax.fill(angles, vals, color=COLOR[method], alpha=0.10)
    ax.legend(loc="lower right", bbox_to_anchor=(1.35, -0.05), frameon=False, fontsize=8)
    ax.set_title("Comprehensive comparison (30 seeds, N=128)", fontsize=10, pad=20)
    fig.savefig(FIG / "fig_radar.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: Walker-Delta topology snapshot
# ---------------------------------------------------------------------------

def fig_topology():
    from topology import WalkerDelta, isl_neighbors_grid
    wd = WalkerDelta(128, 8, 1)
    sats = wd.build()
    adj = isl_neighbors_grid(sats, 8)
    # ECI projection at t=0
    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    xs = [s.position_at(0.0)[0] for s in sats]
    ys = [s.position_at(0.0)[1] for s in sats]
    zs = [s.position_at(0.0)[2] for s in sats]
    planes = [s.plane for s in sats]
    cmap = plt.cm.tab10
    for p in range(8):
        px = [x for x, pl in zip(xs, planes) if pl == p]
        py = [y for y, pl in zip(ys, planes) if pl == p]
        pz = [z for z, pl in zip(zs, planes) if pl == p]
        ax.scatter(px, py, pz, color=cmap(p), s=18, label=f"Plane {p}", alpha=0.9)
    # Draw Earth as a wireframe sphere
    u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:20j]
    ex = 6371 * np.cos(u) * np.sin(v)
    ey = 6371 * np.sin(u) * np.sin(v)
    ez = 6371 * np.cos(v)
    ax.plot_wireframe(ex, ey, ez, color="lightgray", alpha=0.3, linewidth=0.3)
    ax.set_title("Walker-Delta 128-sat @ 550 km, 53°", fontsize=10)
    ax.set_xlabel("x (km)", fontsize=7)
    ax.set_ylabel("y (km)", fontsize=7)
    ax.set_zlabel("z (km)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(ncol=2, fontsize=6, loc="upper right")
    fig.savefig(FIG / "fig_topology.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: Flint three-tier architecture (schematic)
# ---------------------------------------------------------------------------

def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    # Control layer
    ax.add_patch(plt.Rectangle((3.5, 4.6), 3.0, 1.0, facecolor="#a6cee3", edgecolor="black"))
    ax.text(5.0, 5.1, "Control layer\n(ground control center)", ha="center", va="center", fontsize=9, fontweight="bold")

    # Region proxies
    region_xs = [1.0, 4.0, 7.0]
    for x in region_xs:
        ax.add_patch(plt.Rectangle((x, 2.8), 2.0, 0.9, facecolor="#b2df8a", edgecolor="black"))
        ax.text(x + 1.0, 3.25, "Regional proxy", ha="center", va="center", fontsize=8, fontweight="bold")

    # Node layer (satellites)
    for i, rx in enumerate(region_xs):
        for j in range(4):
            nx = rx + 0.2 + j * 0.45
            ax.add_patch(plt.Circle((nx, 1.2), 0.18, facecolor="#fdbf6f", edgecolor="black"))
            ax.text(nx, 1.2, "n", ha="center", va="center", fontsize=6)

    # Arrows: node -> region
    for i, rx in enumerate(region_xs):
        for j in range(4):
            nx = rx + 0.2 + j * 0.45
            ax.annotate("", xy=(rx + 1.0, 2.75), xytext=(nx, 1.4),
                        arrowprops=dict(arrowstyle="->", color="gray", alpha=0.6, lw=0.7))
    # Region -> control
    for rx in region_xs:
        ax.annotate("", xy=(5.0, 4.55), xytext=(rx + 1.0, 3.75),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

    # Packet annotation showing Flint-EH payload
    ax.text(0.2, 0.2,
            "Packet = [IPv6 hdr | 20-bit flow label] [Flint-EH: sem 24 b ∥ 32 B per-hop INT stack] [payload]",
            fontsize=8, family="monospace")
    ax.text(0.2, 5.5, "Flint three-tier architecture", fontsize=11, fontweight="bold")

    fig.savefig(FIG / "fig_architecture.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    fig_f1_per_kind()
    fig_overhead_vs_load()
    fig_latency()
    fig_scaling()
    fig_ablation()
    fig_radar()
    fig_topology()
    fig_architecture()
    print("figures written to", FIG.resolve())
    for p in sorted(FIG.glob("*.png")):
        print(" ", p.name, f"{p.stat().st_size/1024:.1f} KB")
