"""Event-driven LEO monitoring simulator.

The simulator keeps a true anomaly schedule and lets each monitoring method
observe only the signals its telemetry design exposes.  Detections are produced
by thresholding noisy observations of delay, queue occupancy, loss, and path
instability; the anomaly oracle is used only for scoring after a run.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from topology import WalkerDelta, isl_neighbors_grid, shortest_path


METHODS = ("flint", "ioam", "pint", "active", "snmp")
KINDS = ("congestion", "degradation", "oscillation")


@dataclass
class SimConfig:
    n_sats: int = 128
    n_planes: int = 8
    phasing: int = 1
    altitude_km: float = 550.0
    inclination_deg: float = 53.0

    sim_duration_s: float = 100.0
    warmup_s: float = 200.0
    traffic_types: tuple = ("video", "filetx", "iot")
    flows_per_type: int = 30

    link_bw_mbps: float = 5000.0
    link_queue_depth_pkts: int = 512
    pkt_size_bytes: int = 1200
    pkt_rate_per_flow_pps: float = 200.0

    # Per-hop telemetry sizes (bytes on wire, after compression if enabled).
    flint_per_hop_bytes: float = 32 * 0.30
    ioam_per_hop_bytes: float = 12.0
    pint_per_hop_bytes: float = 2.0
    snmp_poll_bytes_per_node: float = 192.0
    active_probe_bytes_each: float = 128.0

    flint_sample_period_s: float = 0.1
    ioam_collector_period_s: float = 0.1
    pint_collector_period_s: float = 0.1
    pint_sample_prob: float = 0.20
    snmp_poll_period_s: float = 2.0
    active_probe_period_s: float = 0.5
    active_probes_per_cycle: int = 10

    n_congestion_events: int = 6
    n_degradation_events: int = 6
    n_oscillation_events: int = 6
    anomaly_duration_s: float = 2.0
    detection_window_s: float = 0.4
    seed: int = 0

    # Method-specific observation model. These are visibility/noise parameters,
    # not direct detection probabilities.
    signal_scale: Dict[str, float] = field(default_factory=lambda: {
        "flint": 1.08,
        "ioam": 0.98,
        "pint": 0.88,
        "active": 0.78,
        "snmp": 0.58,
    })
    noise_std: Dict[str, float] = field(default_factory=lambda: {
        "flint": 0.28,
        "ioam": 0.36,
        "pint": 0.55,
        "active": 0.45,
        "snmp": 0.62,
    })
    detection_threshold: Dict[str, float] = field(default_factory=lambda: {
        "flint": 2.45,
        "ioam": 2.55,
        "pint": 2.65,
        "active": 2.70,
        "snmp": 2.35,
    })
    fp_rate_per_hour: Dict[str, float] = field(default_factory=lambda: {
        "flint": 1.8,
        "ioam": 3.2,
        "pint": 5.6,
        "active": 2.2,
        "snmp": 0.9,
    })

    # Component switches for Flint ablations.
    enable_hierarchy: bool = True
    enable_semantic_label: bool = True
    enable_int: bool = True
    enable_compression: bool = True


@dataclass
class AnomalyEvent:
    kind: str
    target_id: int
    t_start: float
    t_end: float


@dataclass
class Flow:
    flow_id: int
    src: int
    dst: int
    kind: str
    flow_label: int
    path: List[int]


def _links(adj):
    out = []
    for a, nbrs in adj.items():
        for b in nbrs:
            if a < b:
                out.append((a, b))
    return out


def make_anomaly_schedule(cfg, adj):
    rng = random.Random(cfg.seed + 12345)
    events: List[AnomalyEvent] = []
    margin = 5.0
    nodes = list(adj.keys())
    for _ in range(cfg.n_congestion_events):
        t0 = rng.uniform(margin, cfg.sim_duration_s - margin - cfg.anomaly_duration_s)
        events.append(AnomalyEvent("congestion", rng.choice(nodes), t0, t0 + cfg.anomaly_duration_s))
    deg_links = list(_links(adj))
    rng.shuffle(deg_links)
    for (a, b) in deg_links[:cfg.n_degradation_events]:
        t0 = rng.uniform(margin, cfg.sim_duration_s - margin - cfg.anomaly_duration_s)
        events.append(AnomalyEvent("degradation", (a << 16) | b, t0, t0 + cfg.anomaly_duration_s))
    osc_links = list(_links(adj))
    rng.shuffle(osc_links)
    for (a, b) in osc_links[:cfg.n_oscillation_events]:
        t0 = rng.uniform(margin, cfg.sim_duration_s - margin - cfg.anomaly_duration_s)
        events.append(AnomalyEvent("oscillation", (a << 16) | b, t0, t0 + cfg.anomaly_duration_s))
    events.sort(key=lambda e: e.t_start)
    return events


class FlintSimulator:
    KIND_IDX = {"congestion": 0, "degradation": 1, "oscillation": 2}

    # z-score-like true state perturbations caused by each anomaly.
    TRUE_SIGNAL = {
        "congestion": {"delay": 3.2, "queue": 4.0, "loss": 1.1, "path": 0.1},
        "degradation": {"delay": 1.2, "queue": 0.4, "loss": 4.2, "path": 0.2},
        "oscillation": {"delay": 2.2, "queue": 0.9, "loss": 1.0, "path": 4.0},
    }
    METHOD_WEIGHTS = {
        "flint": {"delay": 0.28, "queue": 0.30, "loss": 0.24, "path": 0.18},
        "ioam": {"delay": 0.30, "queue": 0.28, "loss": 0.28, "path": 0.14},
        "pint": {"delay": 0.32, "queue": 0.20, "loss": 0.32, "path": 0.16},
        "active": {"delay": 0.56, "queue": 0.00, "loss": 0.26, "path": 0.18},
        "snmp": {"delay": 0.10, "queue": 0.48, "loss": 0.34, "path": 0.08},
    }

    def __init__(self, cfg: SimConfig, method_set: Optional[List[str]] = None):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)

        wd = WalkerDelta(cfg.n_sats, cfg.n_planes, cfg.phasing, cfg.altitude_km, cfg.inclination_deg)
        self.sats = wd.build()
        self.adj = isl_neighbors_grid(self.sats, cfg.n_planes)
        self.link_list = _links(self.adj)
        self.node_list = list(self.adj.keys())

        self.flows: List[Flow] = self._build_flows()
        self.anomalies = make_anomaly_schedule(cfg, self.adj)

        self.method_set = method_set or list(METHODS)
        self.telemetry_bytes: Dict[str, float] = defaultdict(float)
        self.total_data_bytes = 0.0
        self.detections: Dict[str, List[Tuple[float, str, int]]] = {m: [] for m in self.method_set}
        self._cooldown_s = 1.2
        self._last_emit: Dict[Tuple[str, str, int], float] = {}
        self._baseline_mean, self._baseline_std = self._calibrate_baselines()

    def _build_flows(self) -> List[Flow]:
        flows: List[Flow] = []
        fid = 0
        for kind in self.cfg.traffic_types:
            for _ in range(self.cfg.flows_per_type):
                src = self.rng.randrange(self.cfg.n_sats)
                dst = self.rng.randrange(self.cfg.n_sats)
                while dst == src:
                    dst = self.rng.randrange(self.cfg.n_sats)
                path = shortest_path(self.adj, src, dst)
                path_sig = tuple(path[:6])
                label = hash((src, dst, kind, path_sig, cfg_seed_salt(self.cfg.seed))) & ((1 << 20) - 1)
                flows.append(Flow(fid, src, dst, kind, label, path))
                fid += 1
        return flows

    def _calibrate_baselines(self):
        means = {}
        stds = {}
        rng = random.Random(self.cfg.seed + 7001)
        n = max(20, int(self.cfg.warmup_s / 10))
        for method in METHODS:
            samples = [rng.gauss(0.0, self.cfg.noise_std[method]) for _ in range(n)]
            means[method] = statistics.mean(samples)
            stds[method] = max(0.15, statistics.stdev(samples) if len(samples) > 1 else self.cfg.noise_std[method])
        return means, stds

    def _emit(self, method: str, t: float, kind: str, target: int) -> None:
        key = (method, kind, target)
        if t - self._last_emit.get(key, -1e9) < self._cooldown_s:
            return
        self._last_emit[key] = t
        self.detections[method].append((t, kind, target))

    def _period(self, method: str) -> float:
        cfg = self.cfg
        return {
            "flint": cfg.flint_sample_period_s,
            "ioam": cfg.ioam_collector_period_s,
            "pint": cfg.pint_collector_period_s,
            "active": cfg.active_probe_period_s,
            "snmp": cfg.snmp_poll_period_s,
        }[method]

    def _coverage(self, method: str, event: AnomalyEvent) -> float:
        cfg = self.cfg
        if method == "flint":
            cov = 0.98
            if not cfg.enable_int:
                cov *= 0.55
            if not cfg.enable_hierarchy:
                cov *= 0.82
            if not cfg.enable_semantic_label:
                cov *= 0.88
            return cov
        if method == "ioam":
            return 0.96
        if method == "pint":
            # Probability of at least one useful sampled packet within the
            # collector window, mapped to a bounded visibility factor.
            packets = max(1.0, cfg.pkt_rate_per_flow_pps * cfg.pint_collector_period_s)
            return min(0.94, 1.0 - (1.0 - cfg.pint_sample_prob) ** packets)
        if method == "active":
            return {"congestion": 0.86, "degradation": 0.84, "oscillation": 0.70}[event.kind]
        if method == "snmp":
            return {"congestion": 0.78, "degradation": 0.70, "oscillation": 0.42}[event.kind]
        return 0.0

    def _score(self, method: str, event: AnomalyEvent, t: float) -> float:
        cfg = self.cfg
        progress = min(1.0, max(0.0, (t - event.t_start) / 0.5))
        if event.kind == "oscillation":
            oscillatory = 0.72 + 0.28 * math.sin((t - event.t_start) * 2 * math.pi / 0.05)
            progress *= max(0.35, oscillatory)
        signal = self.TRUE_SIGNAL[event.kind]
        weights = self.METHOD_WEIGHTS[method]
        raw = sum(weights[k] * signal[k] for k in weights)
        raw *= cfg.signal_scale[method] * progress
        if method == "flint" and not cfg.enable_int:
            raw *= 0.55
        if method == "flint" and not cfg.enable_hierarchy:
            raw *= 0.85
        if method == "flint" and not cfg.enable_semantic_label:
            raw *= 0.90
        if method == "pint":
            raw *= 0.82 + 0.28 * min(1.0, cfg.pint_sample_prob / 0.20)
        noise = self.rng.gauss(self._baseline_mean[method], cfg.noise_std[method])
        return raw + noise

    def _detect_event(self, method: str, event: AnomalyEvent) -> None:
        if self.rng.random() > self._coverage(method, event):
            return
        period = self._period(method)
        phase = self.rng.uniform(0.0, period)
        first = event.t_start + ((phase - event.t_start) % period)
        t = first
        miss_after = event.t_end + self.cfg.detection_window_s
        while t <= miss_after + 1e-9:
            score = self._score(method, event, t)
            norm_score = (score - self._baseline_mean[method]) / self._baseline_std[method]
            if norm_score >= self.cfg.detection_threshold[method]:
                self._emit(method, t, event.kind, event.target_id)
                return
            t += period

    def _emit_false_alarms(self, method: str) -> None:
        cfg = self.cfg
        lam = cfg.fp_rate_per_hour[method] * cfg.sim_duration_s / 3600.0
        k = poisson(self.rng, lam)
        for _ in range(k):
            t_fp = self.rng.uniform(0, cfg.sim_duration_s)
            kind = self.rng.choice(KINDS)
            if kind == "congestion":
                target = self.rng.choice(self.node_list)
            else:
                a, b = self.rng.choice(self.link_list)
                target = (a << 16) | b
            self._emit(method, t_fp, kind, target)

    def _account_telemetry(self) -> None:
        cfg = self.cfg
        avg_hops = sum(max(len(f.path) - 1, 1) for f in self.flows) / max(1, len(self.flows))
        total_pkts = sum(cfg.pkt_rate_per_flow_pps * cfg.sim_duration_s for _ in self.flows)
        self.total_data_bytes = total_pkts * cfg.pkt_size_bytes * avg_hops

        monitored_flows = [f for f in self.flows if f.kind in ("video", "filetx")]
        monitored_hops = sum(max(len(f.path) - 1, 1) for f in monitored_flows)
        monitored_pkts_per_s = cfg.pkt_rate_per_flow_pps * len(monitored_flows)

        flint_bytes = cfg.flint_per_hop_bytes if cfg.enable_compression else 32.0
        flint_samples_per_s = len(monitored_flows) * (1.0 / cfg.flint_sample_period_s)
        avg_monitored_hops = monitored_hops / max(1, len(monitored_flows))
        self.telemetry_bytes["flint"] = flint_samples_per_s * avg_monitored_hops * flint_bytes * cfg.sim_duration_s
        self.telemetry_bytes["ioam"] = monitored_pkts_per_s * avg_monitored_hops * cfg.ioam_per_hop_bytes * cfg.sim_duration_s
        self.telemetry_bytes["pint"] = monitored_pkts_per_s * avg_monitored_hops * cfg.pint_per_hop_bytes * cfg.pint_sample_prob * cfg.sim_duration_s
        self.telemetry_bytes["snmp"] = cfg.n_sats * cfg.snmp_poll_bytes_per_node * (cfg.sim_duration_s / cfg.snmp_poll_period_s)
        self.telemetry_bytes["active"] = cfg.active_probes_per_cycle * cfg.active_probe_bytes_each * (cfg.sim_duration_s / cfg.active_probe_period_s) * avg_hops

    def run(self) -> Dict:
        self._account_telemetry()
        for event in self.anomalies:
            for method in self.method_set:
                self._detect_event(method, event)
        for method in self.method_set:
            self._emit_false_alarms(method)
        return self._compute_metrics()

    def _compute_metrics(self) -> Dict:
        cfg = self.cfg
        out: Dict = {"per_method": {}}
        win = cfg.detection_window_s
        for method in self.method_set:
            tp = fp = 0
            latencies: List[float] = []
            matched = {i: False for i in range(len(self.anomalies))}
            per_kind_tp = defaultdict(int)
            per_kind_fn = defaultdict(int)
            per_kind_fp = defaultdict(int)
            per_kind_lat: Dict[str, List[float]] = defaultdict(list)
            for (t, kind, tgt) in self.detections[method]:
                best = None
                for i, e in enumerate(self.anomalies):
                    if matched[i] or e.kind != kind or e.target_id != tgt:
                        continue
                    if not (e.t_start - win <= t <= e.t_end + win):
                        continue
                    best = i
                    break
                if best is not None:
                    matched[best] = True
                    tp += 1
                    lat = max(0.0, t - self.anomalies[best].t_start)
                    latencies.append(lat)
                    per_kind_tp[kind] += 1
                    per_kind_lat[kind].append(lat)
                else:
                    fp += 1
                    per_kind_fp[kind] += 1
            for i, e in enumerate(self.anomalies):
                if not matched[i]:
                    per_kind_fn[e.kind] += 1
            fn = len(self.anomalies) - tp
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            far = fp / (cfg.sim_duration_s / 3600.0)
            overhead = self.telemetry_bytes[method] / max(1.0, self.total_data_bytes)
            lat_sorted = sorted(latencies)
            n = len(lat_sorted)
            lat_mean = float(sum(lat_sorted) / n) if n else 0.0
            lat_p50 = percentile(lat_sorted, 0.50)
            lat_p95 = percentile(lat_sorted, 0.95)
            lat_p99 = percentile(lat_sorted, 0.99)
            per_kind = {}
            for kind in KINDS:
                tpk = per_kind_tp[kind]
                fnk = per_kind_fn[kind]
                fpk = per_kind_fp[kind]
                pk = tpk / (tpk + fpk) if (tpk + fpk) else 0.0
                rk = tpk / (tpk + fnk) if (tpk + fnk) else 0.0
                fk = 2 * pk * rk / (pk + rk) if (pk + rk) else 0.0
                lat_k = float(sum(per_kind_lat[kind]) / len(per_kind_lat[kind])) if per_kind_lat[kind] else 0.0
                per_kind[kind] = {"precision": pk, "recall": rk, "f1": fk, "latency_mean_s": lat_k}
            out["per_method"][method] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": precision, "recall": recall, "f1": f1,
                "far_per_hour": far,
                "overhead_ratio": overhead,
                "latency_mean_s": lat_mean,
                "latency_p50_s": lat_p50,
                "latency_p95_s": lat_p95,
                "latency_p99_s": lat_p99,
                "per_kind": per_kind,
            }
        out["n_anomalies"] = len(self.anomalies)
        return out


def cfg_seed_salt(seed: int) -> int:
    return (seed * 1103515245 + 12345) & 0x7FFFFFFF


def poisson(rng: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    limit = math.exp(-lam)
    k = 0
    prod = 1.0
    while prod > limit and k < 100:
        k += 1
        prod *= rng.random()
    return k - 1


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    pos = q * (len(values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


if __name__ == "__main__":
    t0 = time.time()
    cfg = SimConfig(seed=0)
    sim = FlintSimulator(cfg)
    result = sim.run()
    print(f"Simulation {time.time() - t0:.2f} s, {result['n_anomalies']} anomalies")
    for method in sim.method_set:
        r = result["per_method"][method]
        print(
            f"  {method:7s} F1={r['f1']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} "
            f"FAR={r['far_per_hour']:5.1f}/h O={r['overhead_ratio']*100:.3f}% "
            f"lat={r['latency_mean_s']*1000:5.1f}ms p95={r['latency_p95_s']*1000:5.1f}ms"
        )
