#!/usr/bin/env python3
"""
Shared transit trajectory model (planner, verifier, mission loop and PX4 bridge).

A transit is a straight line in the area frame at terrain-following altitude
(z above ground interpolated linearly between the endpoints), timed by a speed
profile that respects the autopilot's limits on every segment of the path:
horizontal speed, separate climb and descent speeds (PX4 MPC_Z_VEL_MAX_UP /
MPC_Z_VEL_MAX_DN) and an acceleration limit. Because the verifier checks separation on exactly the
reference the bridge sends to PX4, the plan that is verified is the plan that
is flown; the remaining difference is the autopilot's tracking error, which
the verifier covers with an explicit margin.
"""

import math
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np


@dataclass
class TransitLimits:
    v_h: float = 12.0       # horizontal speed (m/s); PX4 MPC_XY_VEL_MAX default 12
    v_up: float = 3.0       # climb speed (m/s); PX4 MPC_Z_VEL_MAX_UP default 3
    v_dn: float = 1.0       # descent speed (m/s); PX4 MPC_Z_VEL_MAX_DN default 1
    a_max: float = 1.5      # reference acceleration (m/s^2)


def trapezoid(vf: float, af: float, dt: float) -> np.ndarray:
    """Path fraction f(t) every dt for peak rate vf (1/s), acceleration af (1/s^2)."""
    t_acc = vf / af
    if af * t_acc ** 2 >= 1.0:                     # never reaches cruise
        t_acc = math.sqrt(1.0 / af)
        T = 2 * t_acc
        vf = af * t_acc
    else:
        T = 1.0 / vf + t_acc
    t = np.append(np.arange(0.0, T, dt), T)
    f = np.where(t < t_acc, 0.5 * af * t ** 2,
                 np.where(t < T - t_acc, 0.5 * af * t_acc ** 2 + vf * (t - t_acc),
                          1.0 - 0.5 * af * (T - t) ** 2))
    return np.clip(f, 0.0, 1.0)


def transit(a, b, height: Callable, limits: TransitLimits = TransitLimits(),
            dt: float = 0.5, profile_samples: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Reference for a -> b (area frame, z above ground).

    The path is split into short segments (5 m, or ``profile_samples``
    segments); each segment
    gets its own speed limit from the horizontal, climb and descent limits, and
    a forward/backward pass enforces the acceleration limit. Every part of the
    reference is therefore flyable within the autopilot's limits, including the
    steepest terrain.

    Args:
        a, b: (3,) start and goal, x/y in metres, z AGL.
        height: terrain height function h(x, y) (vectorised).
    Returns:
        (area, absolute): (K, 3) samples every dt; ``area`` has z AGL (what the
        bridge converts to the simulator frame), ``absolute`` has z above datum
        (used for separation checks).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    h_len = float(np.linalg.norm(b[:2] - a[:2]))
    n_seg = profile_samples or max(8, int(np.ceil(h_len / 5.0)))
    s = np.linspace(0.0, 1.0, n_seg + 1)
    path = a + s[:, None] * (b - a)
    z_abs = path[:, 2] + height(path[:, 0], path[:, 1])
    dxy = h_len / n_seg
    dz = np.diff(z_abs)
    seg = np.hypot(dxy, dz)                                  # 3-D segment lengths
    if seg.sum() < 1e-6:
        return a[None, :].copy(), (a + [0, 0, height(a[0:1], a[1:2])[0]])[None, :]
    # Speed limit along the path (m/s) per segment, from each axis' limit.
    vz_lim = np.where(dz >= 0, limits.v_up, limits.v_dn)
    with np.errstate(divide='ignore', invalid='ignore'):
        v_seg = np.minimum(np.where(dxy > 1e-9, limits.v_h * seg / max(dxy, 1e-9), np.inf),
                           np.where(np.abs(dz) > 1e-9, vz_lim * seg / np.abs(dz), np.inf))
    v_seg = np.minimum(v_seg, np.hypot(limits.v_h, limits.v_up))
    # Node speeds: start/end at rest, acceleration-limited forward/backward passes.
    v = np.minimum(np.append(v_seg, 0.0), np.insert(v_seg, 0, 0.0))
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * limits.a_max * seg[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * limits.a_max * seg[i]))
    # Time per segment with linear speed change between nodes.
    t_seg = 2 * seg / np.maximum(v[:-1] + v[1:], 1e-9)
    t_nodes = np.concatenate([[0.0], np.cumsum(t_seg)])
    t = np.append(np.arange(0.0, t_nodes[-1], dt), t_nodes[-1])
    # Arc position at time t: within a segment speed varies linearly.
    k = np.clip(np.searchsorted(t_nodes, t, side='right') - 1, 0, len(seg) - 1)
    tau = t - t_nodes[k]
    acc = (v[k + 1] ** 2 - v[k] ** 2) / (2 * np.maximum(seg[k], 1e-9))
    d_in = np.clip(v[k] * tau + 0.5 * acc * tau ** 2, 0.0, seg[k])
    frac = s[k] + (d_in / np.maximum(seg[k], 1e-9)) * (s[k + 1] - s[k])
    frac[-1] = 1.0
    area = a + frac[:, None] * (b - a)
    absolute = area.copy()
    absolute[:, 2] = area[:, 2] + height(area[:, 0], area[:, 1])
    return area, absolute


def duration(a, b, height: Callable, limits: TransitLimits = TransitLimits(),
             dt: float = 0.5) -> float:
    """Transit time (s) of the reference a -> b."""
    return (len(transit(a, b, height, limits, dt)[0]) - 1) * dt


# ---------------------------------------------------------------------------
# Routing around known no-fly zones
#
# A transit whose straight line would cross a known no-fly zone is replaced by
# the shortest polyline around the zones, found on a visibility graph over
# points placed just outside each zone inflated by ``margin``. A UAV that starts
# inside a zone (a zone declared on top of it) first leaves it radially. The
# planner, verifier, mission loop and PX4 bridge all use these waypoints, so the
# path that is verified is the path that is flown.

ROUTE_MARGIN_M = 10.0     # routing clearance from a zone edge (> verifier check margin)
_RING = 16                # points per zone on the visibility graph


def _seg_clear(p, q, zones):
    """True if segment p-q (2-D) stays outside every circle (cx, cy, R)."""
    d = q - p
    L2 = float(d @ d)
    for cx, cy, R in zones:
        c = np.array([cx, cy])
        s = 0.0 if L2 < 1e-12 else float(np.clip((c - p) @ d / L2, 0.0, 1.0))
        if np.linalg.norm(p + s * d - c) < R - 1e-6:
            return False
    return True


def escape_points(p, no_fly_zones, clearance: float, bounds=None, n_dirs: int = 72,
                  step: float = 5.0):
    """Exit points from the union of no-fly zones for a UAV at p (x, y), shortest first.

    For each of ``n_dirs`` bearings, the first point along the ray that is at least
    ``clearance`` outside every zone (and inside ``bounds``). Returns a list of
    (distance, (2,) point) sorted by distance; empty if p is outside all zones.
    """
    p = np.asarray(p, float)[:2]
    zones = np.asarray([(cx, cy, r) for cx, cy, r in no_fly_zones], float).reshape(-1, 3)
    if not len(zones) or np.all(np.hypot(p[0] - zones[:, 0], p[1] - zones[:, 1]) >= zones[:, 2]):
        return []
    reach = float(zones[:, 2].max() * 2 * len(zones) + 2 * clearance)
    t = np.arange(step, reach + step, step)
    out = []
    for ang in np.arange(n_dirs) * 2 * np.pi / n_dirs:
        q = p + t[:, None] * np.array([np.cos(ang), np.sin(ang)])
        free = np.all(np.hypot(q[:, 0, None] - zones[:, 0], q[:, 1, None] - zones[:, 1])
                      >= zones[:, 2] + clearance, axis=1)
        if bounds is not None:
            inb = (q[:, 0] >= 0) & (q[:, 0] <= bounds[0]) & (q[:, 1] >= 0) & (q[:, 1] <= bounds[1])
            free &= inb
            # a ray that leaves the area before clearing the zones is not an exit
            first_out = np.flatnonzero(~inb)
            if len(first_out):
                free[first_out[0]:] = False
        k = np.flatnonzero(free)
        if len(k):
            out.append((float(t[k[0]]), q[k[0]]))
    out.sort(key=lambda x: x[0])
    return out


def route(a, b, no_fly_zones, margin: float = ROUTE_MARGIN_M, bounds=None) -> np.ndarray:
    """Waypoints (M, 3) from a to b (area frame, z AGL) that avoid ``no_fly_zones``.

    Zones are (cx, cy, r). Each zone is inflated by ``margin``, reduced where
    needed so that neither endpoint lies inside an inflated zone it is outside
    of. A start inside a zone first leaves the union of zones by the shortest
    straight escape (``escape_points``). If b lies inside a zone, or no route exists, the straight segment is
    returned (the verifier then rejects it). z is interpolated linearly in
    horizontal arc length between a and b.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    zones = [(float(cx), float(cy), float(r)) for cx, cy, r in (no_fly_zones or [])]
    if not zones:
        return np.vstack([a, b])
    pts = [a[:2].copy()]
    # A UAV inside a zone (declared on top of it) first leaves the union of zones
    # by the shortest straight escape.
    esc = escape_points(a, zones, margin, bounds)
    if esc:
        pts.append(esc[0][1])
    p0, goal = pts[-1], b[:2]
    if any(np.hypot(goal[0] - cx, goal[1] - cy) < r for cx, cy, r in zones):
        return _lift(np.vstack(pts + [goal]), a, b)
    infl = []
    for cx, cy, r in zones:
        R = r + margin
        for p in (p0, goal):
            dp = float(np.hypot(p[0] - cx, p[1] - cy))
            if dp >= r:
                R = min(R, max(r, dp - 0.5))
        infl.append((cx, cy, R))
    if _seg_clear(p0, goal, infl):
        return _lift(np.vstack(pts + [goal]), a, b)
    # Visibility graph: ring points just outside each inflated zone.
    nodes = [p0, goal]
    k = np.arange(_RING) * 2 * np.pi / _RING
    for cx, cy, R in infl:
        rr = 1.02 * R / np.cos(np.pi / _RING)
        for q in np.c_[cx + rr * np.cos(k), cy + rr * np.sin(k)]:
            if bounds is not None and not (0 <= q[0] <= bounds[0] and 0 <= q[1] <= bounds[1]):
                continue
            if all(np.hypot(q[0] - x, q[1] - y) >= R for x, y, R in infl):
                nodes.append(q)
    n = len(nodes)
    dist = np.full(n, np.inf)
    prev = np.full(n, -1)
    dist[0] = 0.0
    done = np.zeros(n, bool)
    for _ in range(n):
        i = int(np.argmin(np.where(done, np.inf, dist)))
        if not np.isfinite(dist[i]) or i == 1:
            break
        done[i] = True
        for j in range(n):
            if done[j] or j == i:
                continue
            w = float(np.linalg.norm(nodes[j] - nodes[i]))
            if dist[i] + w < dist[j] and _seg_clear(nodes[i], nodes[j], infl):
                dist[j] = dist[i] + w
                prev[j] = i
    if not np.isfinite(dist[1]):
        return _lift(np.vstack(pts + [goal]), a, b)
    chain, j = [], 1
    while j > 0:
        chain.append(nodes[j])
        j = prev[j]
    return _lift(np.vstack(pts + chain[::-1]), a, b)


def _lift(xy, a, b):
    """Attach z (AGL) linearly in horizontal arc length; exact endpoints."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    f = s / s[-1] if s[-1] > 1e-9 else np.zeros_like(s)
    out = np.c_[xy, a[2] + f * (b[2] - a[2])]
    out[0], out[-1] = a, b
    keep = np.concatenate([[True], np.linalg.norm(np.diff(out, axis=0), axis=1) > 1e-6])
    keep[-1] = True
    return out[keep] if len(out[keep]) >= 2 else np.vstack([a, b])


def transit_path(waypoints, height: Callable, limits: TransitLimits = TransitLimits(),
                 dt: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Reference along a waypoint polyline: ``transit`` per segment (stopping at
    each waypoint), concatenated. Returns (area, absolute) like ``transit``."""
    wp = np.asarray(waypoints, float)
    areas, absos = [], []
    for i in range(len(wp) - 1):
        ar, ab = transit(wp[i], wp[i + 1], height, limits, dt)
        if i > 0:
            ar, ab = ar[1:], ab[1:]
        areas.append(ar)
        absos.append(ab)
    if not areas:
        return transit(wp[0], wp[0], height, limits, dt)
    return np.vstack(areas), np.vstack(absos)


def path_duration(waypoints, height: Callable, limits: TransitLimits = TransitLimits(),
                  dt: float = 0.5) -> float:
    """Transit time (s) of the reference along ``waypoints``."""
    return (len(transit_path(waypoints, height, limits, dt)[0]) - 1) * dt
