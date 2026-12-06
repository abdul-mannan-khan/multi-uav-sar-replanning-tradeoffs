#!/usr/bin/env python3
"""
Communication model for the UAV team: GCS <-> UAV (air-to-ground) and
UAV <-> UAV (air-to-air) links over terrain, multi-hop relaying, and an
optional GCS <-> cloud backhaul.

Per link: free-space path loss plus terrain diffraction loss from the most
obstructing point of the path (single knife-edge, ITU-R P.526 approximation
J(v) = 6.9 + 20 log10(sqrt((v-0.1)^2 + 1) + v - 0.1) for v > -0.78),
evaluated on the scenario's elevation map, giving an SNR.
The SNR sets the packet error rate (logistic approximation) and the PHY rate
(Shannon capacity scaled by an implementation efficiency). Messages are routed
to the GCS over the path with the fewest expected transmissions (ETX); each hop
retries up to ``max_tx`` times. UAVs with no usable path form disconnected
groups, which the agent must serve from edge compute only.
"""

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

C_LIGHT = 299_792_458.0
BOLTZMANN_DBM_HZ = -174.0          # thermal noise density at 290 K (dBm/Hz)


@dataclass
class RadioParams:
    freq_hz: float = 2.4e9
    tx_power_dbm: float = 23.0
    antenna_gain_dbi: float = 2.0         # per end
    bandwidth_hz: float = 10e6
    noise_figure_db: float = 7.0
    los_excess_db: float = 1.0            # fixed margin (antenna/body losses)
    snr_min_db: float = 5.0               # link considered usable above this
    per_snr50_db: float = 6.0             # SNR at which PER = 0.5
    per_slope: float = 1.2                # logistic slope (1/dB)
    efficiency: float = 0.5               # fraction of Shannon capacity achieved
    max_tx: int = 4                       # transmissions per hop (1 + retries)
    mac_overhead_s: float = 2e-3          # per-transmission access + ack
    hop_processing_s: float = 1e-3
    gcs_mast_m: float = 3.0               # GCS antenna height above ground
    los_samples: int = 32                 # minimum; also >= one sample per terrain cell
    diffraction: str = 'single'           # 'single' knife-edge or 'deygout' (3 edges)
    shadow_sigma_db: float = 0.0          # log-normal shadowing per link per snapshot (truth)
    fade_margin_db: float = 0.0           # planning margin added to snr_min (planner model)


@dataclass
class BackhaulParams:
    """GCS <-> cloud link (cellular or satellite)."""
    one_way_latency_s: float = 0.30
    jitter_s: float = 0.10
    rate_bps: float = 2e6
    outage_prob: float = 0.05


@dataclass
class LinkState:
    snr_db: float
    per: float
    rate_bps: float
    los: bool

    @property
    def usable(self) -> bool:
        return np.isfinite(self.snr_db)

    @property
    def etx(self) -> float:
        return 1.0 / max(1.0 - self.per, 1e-6)


class Terrain:
    """Elevation lookup in metres, area frame (x east, y north).

    Bilinear interpolation between grid nodes at x = j*res, y = i*res (the node
    convention of the coverage model), clamped at the edges. A continuous
    surface matters: a nearest-cell staircase would give transit references
    vertical jumps no autopilot can fly.
    """

    def __init__(self, elevation_map: np.ndarray, resolution_m: float):
        self.z = np.asarray(elevation_map, dtype=np.float64)
        self.res = float(resolution_m)

    def height(self, x, y):
        h, w = self.z.shape
        fy = np.clip(np.asarray(y, dtype=np.float64) / self.res, 0.0, h - 1.0)
        fx = np.clip(np.asarray(x, dtype=np.float64) / self.res, 0.0, w - 1.0)
        i0 = np.minimum(fy.astype(int), h - 2) if h > 1 else np.zeros_like(fy, dtype=int)
        j0 = np.minimum(fx.astype(int), w - 2) if w > 1 else np.zeros_like(fx, dtype=int)
        ty, tx = fy - i0, fx - j0
        i1 = np.minimum(i0 + 1, h - 1)
        j1 = np.minimum(j0 + 1, w - 1)
        z = self.z
        return ((1 - ty) * ((1 - tx) * z[i0, j0] + tx * z[i0, j1])
                + ty * ((1 - tx) * z[i1, j0] + tx * z[i1, j1]))

    def line_of_sight(self, a: np.ndarray, b: np.ndarray, samples: int) -> bool:
        """True if the straight segment a->b (absolute heights) clears the terrain."""
        return self.max_obstruction(a, b, samples, 1.0)[0] <= 0.0

    def max_obstruction(self, a, b, samples: int, wavelength: float):
        """(max Fresnel-Kirchhoff parameter v along a->b, its clearance h in m)."""
        d = float(np.linalg.norm(b - a))
        if d < 1.0:                      # co-located nodes: no path to obstruct
            return -np.inf, -np.inf
        t = np.linspace(0.0, 1.0, samples)[1:-1]
        pts = a[None, :] + t[:, None] * (b - a)[None, :]
        h = self.height(pts[:, 0], pts[:, 1]) - pts[:, 2]      # >0: terrain above ray
        d1, d2 = t * d, (1 - t) * d
        v = h * np.sqrt(2.0 / wavelength * (d1 + d2) / (d1 * d2))
        k = int(np.argmax(v))
        return float(v[k]), float(h[k])


def knife_edge_loss_db(v: float) -> float:
    """ITU-R P.526 single knife-edge diffraction loss approximation."""
    if v <= -0.78:
        return 0.0
    return 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)


class NetworkModel:
    """Link and routing model for one snapshot of UAV positions."""

    def __init__(self, terrain: Terrain, gcs_xy: Tuple[float, float],
                 radio: Optional[RadioParams] = None,
                 backhaul: Optional[BackhaulParams] = None,
                 rng: Optional[np.random.Generator] = None):
        self.terrain = terrain
        self.rng = rng
        self.radio = radio or RadioParams()
        self.backhaul = backhaul or BackhaulParams()
        gx, gy = gcs_xy
        self.gcs = np.array([gx, gy, float(terrain.height(gx, gy)) + self.radio.gcs_mast_m])
        r = self.radio
        self.noise_dbm = BOLTZMANN_DBM_HZ + 10 * np.log10(r.bandwidth_hz) + r.noise_figure_db

    @classmethod
    def from_scenario(cls, scenario, **kwargs) -> 'NetworkModel':
        terrain = Terrain(scenario.elevation_map, scenario.grid_resolution)
        return cls(terrain, scenario.launch_position, **kwargs)

    # ------------------------------------------------------------------ links
    def absolute(self, positions: np.ndarray) -> np.ndarray:
        """(N, 3) area positions with z AGL -> absolute heights."""
        p = np.array(positions, dtype=np.float64).reshape(-1, 3)
        p[:, 2] = p[:, 2] + self.terrain.height(p[:, 0], p[:, 1])
        return p

    def link(self, a: np.ndarray, b: np.ndarray) -> LinkState:
        r = self.radio
        d = max(float(np.linalg.norm(a - b)), 1.0)
        fspl = 20 * np.log10(d) + 20 * np.log10(r.freq_hz) + 20 * np.log10(4 * np.pi / C_LIGHT)
        samples = max(r.los_samples, int(np.ceil(d / self.terrain.res)) + 2)
        lam = C_LIGHT / r.freq_hz
        v, clearance = self.terrain.max_obstruction(a, b, samples, lam)
        los = clearance <= 0.0
        diff = knife_edge_loss_db(v)
        if r.diffraction == 'deygout' and v > -0.78:
            diff += self._deygout_side_losses(a, b, samples, lam)
        loss = fspl + r.los_excess_db + diff
        if r.shadow_sigma_db > 0 and self.rng is not None:
            loss += self.rng.normal(0.0, r.shadow_sigma_db)
        snr = r.tx_power_dbm + 2 * r.antenna_gain_dbi - loss - self.noise_dbm
        if not np.isfinite(snr) or snr < r.snr_min_db + r.fade_margin_db:
            return LinkState(snr_db=-np.inf, per=1.0, rate_bps=0.0, los=los)
        per = 1.0 / (1.0 + np.exp(r.per_slope * (snr - r.per_snr50_db)))
        rate = r.efficiency * r.bandwidth_hz * np.log2(1.0 + 10 ** (snr / 10.0))
        return LinkState(snr_db=float(snr), per=float(per), rate_bps=float(rate), los=los)

    def _deygout_side_losses(self, a, b, samples, lam):
        """Deygout: add knife-edge losses of the dominant edges on either side of
        the main edge (one level of recursion, i.e. up to three edges)."""
        t = np.linspace(0.0, 1.0, samples)[1:-1]
        pts = a[None, :] + t[:, None] * (b - a)[None, :]
        h = self.terrain.height(pts[:, 0], pts[:, 1]) - pts[:, 2]
        d = float(np.linalg.norm(b - a))
        v = h * np.sqrt(2.0 / lam * d / (t * d * (1 - t) * d))
        k = int(np.argmax(v))
        edge = pts[k].copy()
        edge[2] = max(edge[2], self.terrain.height(edge[0], edge[1]))   # top of the edge
        extra = 0.0
        for p0, p1 in ((a, edge), (edge, b)):
            seg = float(np.linalg.norm(p1 - p0))
            if seg < 2 * self.terrain.res:
                continue
            ns = max(8, int(np.ceil(seg / self.terrain.res)) + 2)
            vv, _ = self.terrain.max_obstruction(p0, p1, ns, lam)
            extra += knife_edge_loss_db(vv)
        return extra

    def snapshot(self, positions: np.ndarray) -> 'NetworkSnapshot':
        """Compute all links for the given (N, 3) deployment (z AGL)."""
        p = self.absolute(positions)
        nodes = np.vstack([self.gcs[None, :], p])            # node 0 = GCS
        n = len(nodes)
        links: Dict[Tuple[int, int], LinkState] = {}
        for i in range(n):
            for j in range(i + 1, n):
                ls = self.link(nodes[i], nodes[j])
                if ls.usable:
                    links[(i, j)] = links[(j, i)] = ls
        return NetworkSnapshot(self, n, links)


class NetworkSnapshot:
    """Routing to/from the GCS (node 0); UAV k is node k + 1."""

    def __init__(self, model: NetworkModel, n_nodes: int, links: Dict):
        self.model = model
        self.n = n_nodes
        self.links = links
        self.dist, self.prev = self._dijkstra()

    def _dijkstra(self):
        dist = np.full(self.n, np.inf)
        prev = np.full(self.n, -1, dtype=int)
        dist[0] = 0.0
        heap = [(0.0, 0)]
        adj: Dict[int, List[int]] = {}
        for (i, j) in self.links:
            adj.setdefault(i, []).append(j)
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for v in adj.get(u, []):
                nd = d + self.links[(u, v)].etx
                if nd < dist[v]:
                    dist[v], prev[v] = nd, u
                    heapq.heappush(heap, (nd, v))
        return dist, prev

    def connected(self, uav: int) -> bool:
        return bool(np.isfinite(self.dist[uav + 1]))

    def disconnected_uavs(self) -> List[int]:
        return [k for k in range(self.n - 1) if not self.connected(k)]

    def route(self, uav: int) -> List[int]:
        """Node path GCS -> UAV (node indices), empty if disconnected."""
        node = uav + 1
        if not np.isfinite(self.dist[node]):
            return []
        path = [node]
        while path[-1] != 0:
            path.append(int(self.prev[path[-1]]))
        return path[::-1]

    def hops(self, uav: int) -> int:
        return max(len(self.route(uav)) - 1, 0)

    def expected_latency(self, uav: int, n_bytes: int) -> float:
        """Mean one-way delivery time GCS -> UAV (s); inf if disconnected."""
        path = self.route(uav)
        if not path:
            return np.inf
        r = self.model.radio
        t = 0.0
        for a, b in zip(path[:-1], path[1:]):
            ls = self.links[(a, b)]
            per_tx = n_bytes * 8 / ls.rate_bps + r.mac_overhead_s
            t += ls.etx * per_tx + r.hop_processing_s
        return t

    def sample_delivery(self, uav: int, n_bytes: int,
                        rng: np.random.Generator) -> Tuple[bool, float]:
        """Sample one GCS -> UAV delivery: (delivered, latency_s)."""
        path = self.route(uav)
        if not path:
            return False, np.inf
        r = self.model.radio
        t = 0.0
        for a, b in zip(path[:-1], path[1:]):
            ls = self.links[(a, b)]
            per_tx = n_bytes * 8 / ls.rate_bps + r.mac_overhead_s
            for attempt in range(1, r.max_tx + 1):
                t += per_tx
                if rng.random() >= ls.per:
                    break
            else:
                return False, t
            t += r.hop_processing_s
        return True, t

    def broadcast(self, n_bytes: int, rng: np.random.Generator) -> Dict[int, Tuple[bool, float]]:
        """Send an n_bytes plan update to every UAV; per-UAV (delivered, latency)."""
        return {k: self.sample_delivery(k, n_bytes, rng) for k in range(self.n - 1)}

    def gcs_connectivity_penalty(self) -> float:
        """Number of UAVs without a usable route to the GCS (0 = fully connected)."""
        return float(len(self.disconnected_uavs()))


def sample_backhaul(params: BackhaulParams, n_bytes: int,
                    rng: np.random.Generator) -> Tuple[bool, float]:
    """One GCS <-> cloud request/response: (available, round-trip seconds)."""
    if rng.random() < params.outage_prob:
        return False, np.inf
    one_way = max(params.one_way_latency_s + rng.normal(0.0, params.jitter_s), 0.0)
    return True, 2 * one_way + n_bytes * 8 / params.rate_bps


class ConnectivityPenalty:
    """Route-to-GCS penalty for optimiser objectives, using the exact link model.

    All GCS-UAV and UAV-UAV links are evaluated at once (vectorised terrain
    profiles sampled at least once per grid cell, knife-edge diffraction, SNR
    threshold), so the optimiser and the verifier see identical link physics.
    Returns the number of UAVs with no usable route to the GCS.
    """

    def __init__(self, model: NetworkModel, scenario):
        self.model = model
        r = model.radio
        self.lam = C_LIGHT / r.freq_hz
        h, w = scenario.grid_size
        res = scenario.grid_resolution
        diag = np.hypot(h * res, w * res)
        self.t = np.linspace(0.0, 1.0, max(r.los_samples, int(np.ceil(diag / res)) + 2))[1:-1]
        self.fspl_1m = 20 * np.log10(r.freq_hz) + 20 * np.log10(4 * np.pi / C_LIGHT)
        self.budget = r.tx_power_dbm + 2 * r.antenna_gain_dbi - r.los_excess_db \
            - model.noise_dbm - r.snr_min_db - r.fade_margin_db

    def usable(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Vectorised usability of links a[k] <-> b[k] (absolute positions, (K, 3))."""
        d = np.linalg.norm(b - a, axis=1)
        seg = a[:, None, :] + self.t[None, :, None] * (b - a)[:, None, :]
        clear = self.model.terrain.height(seg[..., 0], seg[..., 1]) - seg[..., 2]
        dd = np.maximum(d, 1.0)[:, None]
        d1, d2 = self.t[None, :] * dd, (1 - self.t[None, :]) * dd
        v = (clear * np.sqrt(2.0 / self.lam * (d1 + d2) / (d1 * d2))).max(axis=1)
        v = np.where(d < 1.0, -np.inf, v)
        vc = np.maximum(v, -0.78)                        # evaluate J only where it applies
        j = np.where(v > -0.78, 6.9 + 20 * np.log10(np.sqrt((vc - 0.1) ** 2 + 1) + vc - 0.1), 0.0)
        loss = 20 * np.log10(np.maximum(d, 1.0)) + self.fspl_1m + j
        return loss <= self.budget

    def __call__(self, positions: np.ndarray, subset=None) -> float:
        """Number of UAVs (optionally only those in ``subset``) without a route."""
        p = self.model.absolute(np.asarray(positions, dtype=float).reshape(-1, 3))
        n = len(p)
        reached = self.usable(np.repeat(self.model.gcs[None, :], n, axis=0), p)
        link = np.zeros((n, n), dtype=bool)
        i, j = np.triu_indices(n, 1)
        if len(i):
            ok = self.usable(p[i], p[j])
            link[i[ok], j[ok]] = link[j[ok], i[ok]] = True
        frontier = list(np.flatnonzero(reached))
        while frontier:
            k = frontier.pop()
            new = np.flatnonzero(link[k] & ~reached)
            reached[new] = True
            frontier.extend(new.tolist())
        if subset is not None:
            return float((~reached[list(subset)]).sum())
        return float((~reached).sum())


class MeshSnapshot:
    """Links and routes among several ground stations and the UAVs (for the
    distributed setting). Nodes 0..G-1 are ground stations, G.. are UAVs; any
    node may relay."""

    def __init__(self, model: NetworkModel, grounds_xy, uav_positions):
        r = model.radio
        g = [np.array([x, y, float(model.terrain.height(x, y)) + r.gcs_mast_m])
             for x, y in grounds_xy]
        u = model.absolute(uav_positions) if len(uav_positions) else np.zeros((0, 3))
        self.model, self.G = model, len(g)
        self.nodes = np.vstack([np.array(g), u]) if len(u) else np.array(g)
        n = len(self.nodes)
        self.links = {}
        for i in range(n):
            for j in range(i + 1, n):
                ls = model.link(self.nodes[i], self.nodes[j])
                if ls.usable:
                    self.links[(i, j)] = self.links[(j, i)] = ls

    def _dijkstra(self, src):
        n = len(self.nodes)
        dist = np.full(n, np.inf)
        prev = np.full(n, -1, dtype=int)
        dist[src] = 0.0
        heap = [(0.0, src)]
        adj = {}
        for (i, j) in self.links:
            adj.setdefault(i, []).append(j)
        while heap:
            d, x = heapq.heappop(heap)
            if d > dist[x]:
                continue
            for y in adj.get(x, []):
                nd = d + self.links[(x, y)].etx
                if nd < dist[y]:
                    dist[y], prev[y] = nd, x
                    heapq.heappush(heap, (nd, y))
        return dist, prev

    def route(self, src, dst):
        dist, prev = self._dijkstra(src)
        if not np.isfinite(dist[dst]):
            return []
        path = [dst]
        while path[-1] != src:
            path.append(int(prev[path[-1]]))
        return path[::-1]

    def connected(self, src, dst) -> bool:
        return bool(self.route(src, dst))

    def sample_delivery(self, src, dst, n_bytes, rng):
        """(delivered, latency_s) for one message src -> dst."""
        path = self.route(src, dst)
        if not path:
            return False, np.inf
        r = self.model.radio
        t = 0.0
        for a, b in zip(path[:-1], path[1:]):
            ls = self.links[(a, b)]
            per_tx = n_bytes * 8 / ls.rate_bps + r.mac_overhead_s
            for _ in range(r.max_tx):
                t += per_tx
                if rng.random() >= ls.per:
                    break
            else:
                return False, t
            t += r.hop_processing_s
        return True, t
