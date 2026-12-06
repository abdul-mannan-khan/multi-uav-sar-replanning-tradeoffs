#!/usr/bin/env python3
"""
Edge (onboard) lost-link behaviour - deterministic and bounded-time.

When a UAV has no usable route to the GCS it cannot receive new plans. Three
behaviours are compared:

  hold    keep the current position (default of many autopilots' loiter).
  rtl     return to launch (the conventional lost-link procedure).
  repair  pick, from a fixed candidate set, the position that maximises team
          coverage (other UAVs fixed) subject to regaining a route to the GCS
          and satisfying all constraints. The candidate set and evaluation
          count are fixed, so run time is bounded and the result is
          reproducible - no learning, no stochastic search.

The belief used onboard is the one the UAV held at its last contact; the
repair cannot use messages it never received.
"""

from typing import List, Optional

import numpy as np

from ..sensor_model import altitude_bounds, check_constraints, compute_coverage_score

LOST_LINK = ('hold', 'rtl', 'repair')


def candidate_grid(scenario, current, per_side: int = 9, radius_frac: float = 0.35):
    """Candidates: a square lattice around the UAV (shrinking toward the GCS) at 3 altitudes."""
    area = scenario.grid_size[0] * scenario.grid_resolution
    lo, hi = altitude_bounds(scenario)
    r = radius_frac * area
    xs = np.clip(np.linspace(current[0] - r, current[0] + r, per_side), 0, area)
    ys = np.clip(np.linspace(current[1] - r, current[1] + r, per_side), 0, area)
    gx, gy = scenario.launch_position
    # Points along the straight line back toward the GCS guarantee a fallback.
    line = [(current[0] + t * (gx - current[0]), current[1] + t * (gy - current[1]))
            for t in np.linspace(0.1, 1.0, per_side)]
    pts = [(x, y) for x in xs for y in ys] + line
    return np.array([(x, y, z) for (x, y) in pts for z in (lo, 0.5 * (lo + hi), hi)])


def rtl_slot(scenario, k: int) -> np.ndarray:
    """Return-to-launch holding point for UAV slot k: a small ring around the
    launch site with altitude layering, so returning UAVs keep separation."""
    lo, hi = altitude_bounds(scenario)
    sep = max(getattr(scenario, 'min_separation_m', 0.0), 10.0)
    layers = max(int((hi - lo) // (1.5 * sep)), 1)
    ang = 2 * np.pi * (k % 8) / 8
    rad = 2 * sep * (1 + k // 8)
    lx, ly = scenario.launch_position
    area = scenario.grid_size[0] * scenario.grid_resolution
    return np.array([np.clip(lx + rad * np.cos(ang), 0, area),
                     np.clip(ly + rad * np.sin(ang), 0, area),
                     hi - (k % layers) * 1.5 * sep])


PAD_SPACING_M = 17.5      # launch-pad grid (d_sep 10 m + tracking margin 7.5 m), as in SITL
PADS_PER_ROW = 4
STAGE_STEP_M = 10.0       # staging altitude step between vehicles, as in SITL


def stage_step(lo: float, hi: float, n: int, step: float = STAGE_STEP_M) -> float:
    """Staging altitude step: STAGE_STEP_M, reduced so that all n vehicles fit between the
    altitude bounds (distinct staging altitudes; unchanged for n <= 16 with 50-200 m)."""
    return min(step, (hi - lo) / max(n - 1, 1))


def launch_staging(scenario, n: int, spacing: Optional[float] = None) -> np.ndarray:
    """Hover points after take-off (area frame, z AGL): a pad grid starting at the launch
    point and growing into the area, vehicle k at alt_min + k * STAGE_STEP_M (capped at
    alt_max). Same layout as the PX4 SITL harness (sim/airsim/px4)."""
    lo, hi = altitude_bounds(scenario)
    lx, ly = scenario.launch_position
    step = stage_step(lo, hi, n)
    sp = PAD_SPACING_M if spacing is None else float(spacing)
    out = []
    for k in range(n):
        r, c = divmod(k, PADS_PER_ROW)
        out.append((lx + c * sp, ly + r * sp, min(lo + k * step, hi)))
    return np.array(out, float)


def repair(positions: np.ndarray, lost: List[int], scenario, penalty_fn,
           per_side: int = 9) -> np.ndarray:
    """Relocate each lost UAV (in index order) to its best reconnecting candidate."""
    pos = np.array(positions, dtype=float)
    for k in lost:
        best, best_score = None, -np.inf
        for c in candidate_grid(scenario, pos[k], per_side):
            trial = pos.copy()
            trial[k] = c
            if penalty_fn(trial) > penalty_fn(pos) - 1:      # must reduce disconnection
                continue
            if check_constraints(trial, scenario)[1] > 0:
                continue
            s = compute_coverage_score(trial, scenario)
            if s > best_score:
                best, best_score = c, s
        if best is None:                                      # nothing reconnects: go home
            best = rtl_slot(scenario, k)
        pos[k] = best
    return pos


def in_known_zone(points, scenario) -> np.ndarray:
    """Boolean per point (x, y): inside a no-fly zone of ``scenario``."""
    p = np.asarray(points, float).reshape(-1, 3)
    out = np.zeros(len(p), bool)
    for cx, cy, r in scenario.no_fly_zones:
        out |= np.hypot(p[:, 0] - cx, p[:, 1] - cy) < r
    return out


def evacuation_plans(current: np.ndarray, goals: np.ndarray, scenario,
                     clearance: float = 15.0):
    """Deterministic fallback plans when a new restriction makes the current plan
    inadmissible (a UAV, or its goal, inside a known no-fly zone).

    Each affected UAV inside a zone is sent to an exit point ``clearance`` outside
    the union of zones: the shortest straight escape (``trajectory.escape_points``)
    that is at least ``2 * separation`` from the other exits and from the UAVs that
    do not move (the shortest escape if none is). An affected UAV outside the zones
    (only its goal is inside) stops where it is. Yields two candidates, both to be
    verified before dispatch: (1) unaffected UAVs keep their goals; (2) unaffected
    UAVs hold their current positions (easier to deconflict).
    """
    from ..trajectory import escape_points
    cur, gl = np.asarray(current, float), np.asarray(goals, float)
    affected = in_known_zone(cur, scenario) | in_known_zone(gl, scenario)
    if not affected.any():
        return []
    area = scenario.grid_size[0] * scenario.grid_resolution
    spacing = 2 * max(getattr(scenario, 'min_separation_m', 0.0), 10.0)
    plans = []
    for others in (gl, cur):
        fixed = [others[k, :2] for k in np.flatnonzero(~affected)]
        exits = cur.copy()
        for k in np.flatnonzero(affected):
            esc = escape_points(cur[k], scenario.no_fly_zones, clearance, (area, area))
            if not esc:
                fixed.append(cur[k, :2])                 # outside: stop here
                continue
            pick = next((q for _, q in esc if all(np.linalg.norm(q - f) >= spacing
                                                   for f in fixed)), esc[0][1])
            exits[k, :2] = pick
            fixed.append(pick)
        plans.append(np.where(affected[:, None], exits, others))
    return plans
