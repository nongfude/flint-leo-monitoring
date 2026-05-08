"""Walker-Delta LEO constellation topology."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

EARTH_RADIUS_KM = 6371.0
MU_EARTH = 398600.4418  # km^3/s^2


@dataclass
class Satellite:
    sat_id: int
    plane: int
    slot: int
    # Keplerian
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    true_anomaly_deg: float
    # Derived
    orbit_radius_km: float = field(init=False)
    period_s: float = field(init=False)
    mean_motion_rad_s: float = field(init=False)

    def __post_init__(self) -> None:
        self.orbit_radius_km = EARTH_RADIUS_KM + self.altitude_km
        self.period_s = 2 * math.pi * math.sqrt(self.orbit_radius_km ** 3 / MU_EARTH)
        self.mean_motion_rad_s = 2 * math.pi / self.period_s

    def position_at(self, t_s: float) -> Tuple[float, float, float]:
        """Return ECI (x, y, z) in km at time t_s (s since epoch)."""
        nu0 = math.radians(self.true_anomaly_deg)
        nu = nu0 + self.mean_motion_rad_s * t_s
        # Orbit plane
        x_op = self.orbit_radius_km * math.cos(nu)
        y_op = self.orbit_radius_km * math.sin(nu)
        # Rotate by inclination about x-axis, then RAAN about z-axis
        inc = math.radians(self.inclination_deg)
        raan = math.radians(self.raan_deg)
        # Inclination rotation
        x1 = x_op
        y1 = y_op * math.cos(inc)
        z1 = y_op * math.sin(inc)
        # RAAN rotation
        x = x1 * math.cos(raan) - y1 * math.sin(raan)
        y = x1 * math.sin(raan) + y1 * math.cos(raan)
        z = z1
        return x, y, z


@dataclass
class WalkerDelta:
    n_total: int
    n_planes: int
    phasing: int  # Walker f
    altitude_km: float = 550.0
    inclination_deg: float = 53.0

    def build(self) -> List[Satellite]:
        assert self.n_total % self.n_planes == 0, "planes must divide total"
        sats_per_plane = self.n_total // self.n_planes
        sats: List[Satellite] = []
        sat_id = 0
        for p in range(self.n_planes):
            raan = 360.0 * p / self.n_planes
            for s in range(sats_per_plane):
                # Walker phasing offset
                nu = 360.0 * s / sats_per_plane + (
                    360.0 * self.phasing * p / self.n_total
                )
                sats.append(
                    Satellite(
                        sat_id=sat_id,
                        plane=p,
                        slot=s,
                        altitude_km=self.altitude_km,
                        inclination_deg=self.inclination_deg,
                        raan_deg=raan,
                        true_anomaly_deg=nu,
                    )
                )
                sat_id += 1
        return sats


def isl_neighbors_grid(sats: List[Satellite], n_planes: int) -> Dict[int, List[int]]:
    """4-ISL grid topology: intra-plane (prev/next slot) + inter-plane (same slot).

    This is the canonical Starlink-style 4+1 grid. Returns adjacency map.
    """
    adj: Dict[int, List[int]] = {s.sat_id: [] for s in sats}
    sats_per_plane = len(sats) // n_planes
    for s in sats:
        # Intra-plane neighbors (wrap around the plane)
        prev_slot = (s.slot - 1) % sats_per_plane
        next_slot = (s.slot + 1) % sats_per_plane
        prev_sat = s.plane * sats_per_plane + prev_slot
        next_sat = s.plane * sats_per_plane + next_slot
        adj[s.sat_id].extend([prev_sat, next_sat])
        # Inter-plane neighbors (same slot in adjacent planes, wrap around)
        left_plane = (s.plane - 1) % n_planes
        right_plane = (s.plane + 1) % n_planes
        left_sat = left_plane * sats_per_plane + s.slot
        right_sat = right_plane * sats_per_plane + s.slot
        adj[s.sat_id].extend([left_sat, right_sat])
    return adj


def link_latency_ms(
    sats: List[Satellite], a: int, b: int, t_s: float, speed_km_s: float = 299792.458
) -> float:
    xa, ya, za = sats[a].position_at(t_s)
    xb, yb, zb = sats[b].position_at(t_s)
    d = math.sqrt((xa - xb) ** 2 + (ya - yb) ** 2 + (za - zb) ** 2)
    return 1000.0 * d / speed_km_s  # ms


def shortest_path(
    adj: Dict[int, List[int]], src: int, dst: int
) -> List[int]:
    """BFS hop-count shortest path in the 4-ISL grid."""
    if src == dst:
        return [src]
    from collections import deque

    prev: Dict[int, int] = {src: src}
    q = deque([src])
    while q:
        u = q.popleft()
        if u == dst:
            break
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                q.append(v)
    if dst not in prev:
        return []
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    path.reverse()
    return path


if __name__ == "__main__":
    wd = WalkerDelta(n_total=128, n_planes=8, phasing=1)
    sats = wd.build()
    adj = isl_neighbors_grid(sats, wd.n_planes)
    print(f"Built {len(sats)} satellites across {wd.n_planes} planes")
    print(f"Satellite 0 neighbors: {adj[0]}")
    p = shortest_path(adj, 0, 99)
    print(f"Path 0 -> 99: len={len(p)-1} hops  {p}")
    print(f"Link 0 -> {adj[0][0]} latency: {link_latency_ms(sats, 0, adj[0][0], 0):.2f} ms")
