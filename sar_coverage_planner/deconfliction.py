#!/usr/bin/env python3
"""
Temporal deconfliction of UAV repositioning transits.

Implements the inter-UAV collision avoidance described in the paper
(Discussion, "Inter-UAV Collision Avoidance"):
  1. spatial separation: every UAV pair keeps a 3D distance >= min_sep;
  2. temporal deconfliction: departures are sequenced so UAVs with longer
     paths depart first, and a UAV passing through a point another UAV's track
     crosses (horizontally within min_sep, vertically within min_sep) does so
     at least crossing_gap seconds before or after it.

Paths are given as trajectories sampled at a fixed dt from each UAV's own
departure; the scheduler only chooses departure delays (multiples of
delay_step), so the geometry produced by the planner is never altered.
"""

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class Schedule:
    delays_s: np.ndarray        # departure delay per UAV (s)
    order: List[int]            # departure priority (longest path first)
    min_separation_m: float     # min 3D distance between moving/stationary pairs
    min_crossing_gap_s: float   # min time gap at track crossings (inf if none)
    feasible: bool              # all constraints met within max_delay_s


def _timeline(traj, delay_steps, length):
    """Position of one UAV at every global step (waits before, holds after)."""
    idx = np.clip(np.arange(length) - delay_steps, 0, len(traj) - 1)
    moving = (np.arange(length) >= delay_steps) & (np.arange(length) < delay_steps + len(traj) - 1)
    return traj[idx], moving


def _pair_stats(ti, di, tj, dj, dt, min_sep, sub):
    """(min 3D separation while either moves, min time gap at track crossings)."""
    length = max(di + len(ti), dj + len(tj))
    pi, mi = _timeline(ti, di, length)
    pj, mj = _timeline(tj, dj, length)
    active = mi | mj
    d = np.linalg.norm(pi - pj, axis=1)
    sep = float(d[active].min()) if active.any() else float(d.min())
    # Track crossings: moving samples of i and j that pass the same place
    ki = np.flatnonzero(mi)[::sub]
    kj = np.flatnonzero(mj)[::sub]
    gap = np.inf
    if len(ki) and len(kj):
        h = np.linalg.norm(pi[ki, None, :2] - pj[None, kj, :2], axis=-1)
        v = np.abs(pi[ki, None, 2] - pj[None, kj, 2])
        near = (h < min_sep) & (v < min_sep)
        if near.any():
            gap = float((np.abs(ki[:, None] - kj[None, :]) * dt)[near].min())
    return sep, gap


def _near_local(ti, tj, min_sep, sub):
    """Local sample-index pairs (a, b) of the moving parts of two trajectories that pass the same
    place (horizontally and vertically within min_sep). Delay-independent: with delays di, dj the
    global steps are a + di and b + dj, and the moving samples subsampled by ``sub`` from the first
    moving step are exactly the local indices 0, sub, 2 sub, ... < len - 1 (as in _pair_stats)."""
    a = np.arange(0, len(ti) - 1)[::sub]
    b = np.arange(0, len(tj) - 1)[::sub]
    if not len(a) or not len(b):
        return a[:0], b[:0]
    h = np.linalg.norm(ti[a, None, :2] - tj[None, b, :2], axis=-1)
    v = np.abs(ti[a, None, 2] - tj[None, b, 2])
    ia, ib = np.nonzero((h < min_sep) & (v < min_sep))
    return a[ia], b[ib]


def _pair_stats_cached(ti, di, tj, dj, dt, near):
    """_pair_stats with the crossing pairs precomputed by _near_local (identical results)."""
    length = max(di + len(ti), dj + len(tj))
    pi, mi = _timeline(ti, di, length)
    pj, mj = _timeline(tj, dj, length)
    active = mi | mj
    d = np.linalg.norm(pi - pj, axis=1)
    sep = float(d[active].min()) if active.any() else float(d.min())
    a, b = near
    gap = float(np.abs((a + di) - (b + dj)).min() * dt) if len(a) else np.inf
    return sep, gap


def _greedy(trajs, order, dt, step, min_sep, crossing_gap, max_delay_s, sub, cache=None):
    """Delays (steps) placing UAVs one by one in ``order``; (delays, feasible, first blocked)."""
    delays = np.zeros(len(trajs), dtype=int)
    done, feasible, blocked = [], True, None
    cache = {} if cache is None else cache
    for i in order:
        d = 0
        while True:
            ok = True
            for j in done:
                if (i, j) not in cache:
                    cache[(i, j)] = _near_local(trajs[i], trajs[j], min_sep, sub)
                sep, gap = _pair_stats_cached(trajs[i], d, trajs[j], delays[j], dt, cache[(i, j)])
                if sep < min_sep or gap < crossing_gap:
                    ok = False
                    break
            if ok:
                break
            d += step
            if d * dt > max_delay_s:
                if feasible:
                    blocked = int(i)
                feasible = False
                break
        delays[i] = d
        done.append(i)
    return delays, feasible, blocked


def schedule_departures(trajs: List[np.ndarray], dt: float, min_sep: float = 10.0,
                        crossing_gap: float = 5.0, delay_step: float = 0.5,
                        max_delay_s: float = 120.0, crossing_subsample: int = 3) -> Schedule:
    """Choose departure delays for simultaneous transits.

    Args:
        trajs: per-UAV (K_i, 3) positions sampled every dt from departure
            (first sample = start position, last = goal). Any consistent
            Cartesian frame in metres.
        dt: sample period (s).
        min_sep: required 3D separation (m).
        crossing_gap: required time separation at track crossings (s).
        delay_step: delay resolution (s).
        max_delay_s: give up (feasible=False) beyond this delay.

    Returns:
        Schedule with per-UAV delays and achieved separation statistics.
    """
    n = len(trajs)
    trajs = [np.asarray(t, float) for t in trajs]
    lengths = [float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum()) for t in trajs]
    order = list(np.argsort(lengths)[::-1])       # longer paths depart first
    step = max(1, int(round(delay_step / dt)))
    # Greedy in priority order; if a UAV cannot be placed (e.g. another's track
    # passes its waiting position), move it to the front and try again (<= n times).
    cache = {}
    for _ in range(max(n, 1)):
        delays, feasible, blocked = _greedy(trajs, order, dt, step, min_sep, crossing_gap,
                                            max_delay_s, crossing_subsample, cache)
        if feasible:
            break
        order = [blocked] + [i for i in order if i != blocked]

    min_sep_seen, min_gap_seen = np.inf, np.inf
    for a in range(n):
        for b in range(a + 1, n):
            s, g = _pair_stats(trajs[a], delays[a], trajs[b], delays[b], dt, min_sep,
                               crossing_subsample)
            min_sep_seen, min_gap_seen = min(min_sep_seen, s), min(min_gap_seen, g)
    return Schedule(delays_s=delays * dt, order=[int(k) for k in order],
                    min_separation_m=float(min_sep_seen), min_crossing_gap_s=float(min_gap_seen),
                    feasible=feasible)
