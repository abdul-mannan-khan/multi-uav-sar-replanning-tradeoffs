#!/usr/bin/env python3
"""
Plan verifier: the gate between any planner (LLM or optimiser) and the UAVs.

A deployment is released only if
  1. it satisfies the operational constraints (bounds, altitude, no-fly zones,
     energy reserve, mesh separation, 3-D separation) - ``check_constraints``;
  2. the transits from the current positions (routed around known no-fly zones,
     ``trajectory.route``) stay outside every known zone by a tracking margin,
     except while leaving the zones the UAV starts in, and can be sequenced
     without violating separation - ``schedule_departures`` (temporal
     deconfliction);
  3. every UAV keeps a usable route to the GCS, unless the plan was produced
     at the edge for a group that is already disconnected (reported, not
     rejected, because the GCS cannot reach it anyway).
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..comms import Terrain
from ..deconfliction import schedule_departures
from ..sensor_model import check_constraints
from ..sensor_model import position_bounds
from ..trajectory import TransitLimits, route, transit_path

# Pairwise margin for autopilot tracking error: 2 x the p95 per-vehicle tracking
# error measured in PX4 SITL (3.65 m, docs/preregistrations/SITL_BRINGUP.md).
TRACK_MARGIN_M = 7.5
# Clearance a transit reference must keep from a known no-fly zone: the p95
# per-vehicle tracking error (3.65 m), rounded up. Routing uses a larger margin.
NFZ_TRANSIT_MARGIN_M = 4.0


@dataclass
class Verdict:
    accepted: bool
    reasons: List[str] = field(default_factory=list)
    penalty: float = 0.0
    departure_delays_s: Optional[np.ndarray] = None
    transit_time_s: float = 0.0
    disconnected: List[int] = field(default_factory=list)
    waypoints: Optional[list] = None      # per-UAV verified waypoints when they differ from the routed ones
    layered: bool = False                 # altitude-layer fallback used


def geofence_penalty(plan, scenario) -> float:
    """Bounds, altitude and no-fly-zone violations only (no separation, energy,
    deconfliction or connectivity)."""
    from ..sensor_model import altitude_bounds, position_bounds
    x, y, z = plan[:, 0], plan[:, 1], plan[:, 2]
    w, h = position_bounds(scenario)
    lo, hi = altitude_bounds(scenario)
    pen = float(np.sum(np.maximum(-x, 0) + np.maximum(x - w, 0) + np.maximum(-y, 0)
                       + np.maximum(y - h, 0) + np.maximum(lo - z, 0) + np.maximum(z - hi, 0)))
    for cx, cy, r in scenario.no_fly_zones:
        pen += float(np.sum(np.maximum(r - np.hypot(x - cx, y - cy), 0)))
    return pen


def transit_waypoints(a, b, scenario):
    """Waypoints of the transit a -> b around the scenario's known no-fly zones."""
    return route(a, b, scenario.no_fly_zones, bounds=position_bounds(scenario))


def layered_waypoints(a, b, layer, scenario):
    """Transit a -> b through altitude layer ``layer`` (m AGL): climb or descend at the start,
    cruise at the layer along the no-fly-zone route, descend or climb at the goal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    mid = np.asarray(route(np.r_[a[:2], layer], np.r_[b[:2], layer], scenario.no_fly_zones,
                           bounds=position_bounds(scenario)), float)
    wp = [a] + [p for p in mid] + [b]
    out = [wp[0]]
    for p in wp[1:]:
        if np.linalg.norm(p - out[-1]) > 1e-6:
            out.append(p)
    return np.array(out)


def reference_transits(start, goal, scenario, dt: float,
                       limits: Optional[TransitLimits] = None, area: bool = False):
    """Per-UAV transit references (absolute coordinates, or area frame with
    ``area=True``) along the routed waypoints: the ones PX4 will fly."""
    terrain = Terrain(scenario.elevation_map, scenario.grid_resolution)
    lim = limits or TransitLimits(v_h=min(scenario.transit_speed_ms, TransitLimits().v_h))
    return [transit_path(transit_waypoints(a, b, scenario), terrain.height, lim, dt)[0 if area else 1]
            for a, b in zip(start, goal)]


def transit_nfz_violations(trajs_area, scenario, margin: float = NFZ_TRANSIT_MARGIN_M,
                           goal_tol_m: float = 5.0) -> List[int]:
    """Indices of transits that enter a known no-fly zone (inflated by ``margin``).

    Allowed: the initial part of a transit that starts inside a zone, while it
    is still inside (leaving the zone); the last ``goal_tol_m`` before the goal,
    which is checked against the zone itself by the constraint check.
    """
    bad = []
    zones = list(scenario.no_fly_zones)
    if not zones:
        return bad
    for k, tr in enumerate(trajs_area):
        xy = tr[:, :2]
        near_goal = np.linalg.norm(xy - xy[-1], axis=1) < goal_tol_m
        d = np.stack([np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) - r for cx, cy, r in zones])
        inside = (d < margin).any(axis=0)
        if inside[0]:           # leaving the zones it starts in: allow the initial run
            out = np.flatnonzero(~inside)
            inside[:out[0] if len(out) else len(inside)] = False
        inside &= ~(near_goal & (d >= 0).all(axis=0))
        if inside.any():
            bad.append(k)
    return bad


def verify(plan: np.ndarray, scenario, current: Optional[np.ndarray] = None,
           network=None, allow_disconnected: bool = False, dt: float = 0.5,
           crossing_gap: float = 5.0, track_margin: float = TRACK_MARGIN_M,
           limits: Optional[TransitLimits] = None, max_delay_s: float = 300.0,
           scope: str = 'full', route_subset=None, layer_fallback: bool = False) -> Verdict:
    """Check a (N, 3) deployment before dispatch.

    Args:
        plan: proposed positions (area frame, z AGL), rows in fleet order.
        scenario: scenario the plan is for (constraints, speed, separation).
        current: current positions in the same row order, for deconfliction.
        network: optional comms.NetworkModel for the route-to-GCS check.
        allow_disconnected: accept plans that leave UAVs without a GCS route.
    """
    plan = np.asarray(plan, dtype=float).reshape(-1, 3)
    reasons = []
    if scope == 'geofence':
        # Baseline gate in the style of LLM-UAV constraint layers: area bounds,
        # altitude limits and no-fly zones only.
        penalty = geofence_penalty(plan, scenario)
        if penalty > 0:
            reasons.append(f'geofence penalty {penalty:.3g}')
        return Verdict(accepted=not reasons, reasons=reasons, penalty=float(penalty),
                       departure_delays_s=np.zeros(len(plan)), transit_time_s=0.0)
    feasible, penalty = check_constraints(plan, scenario)
    if not feasible:
        reasons.append(f'constraint penalty {penalty:.3g}')

    delays, transit, layered, waypoints = None, 0.0, False, None
    if current is not None and len(current) == len(plan):
        min_sep = max(getattr(scenario, 'min_separation_m', 0.0), 1.0) + track_margin
        cur = np.asarray(current, float)
        trajs_area = reference_transits(cur, plan, scenario, dt, limits, area=True)
        terrain = Terrain(scenario.elevation_map, scenario.grid_resolution)
        trajs = [np.c_[t[:, :2], t[:, 2] + terrain.height(t[:, 0], t[:, 1])] for t in trajs_area]
        crossing = transit_nfz_violations(trajs_area, scenario)
        if crossing:
            reasons.append(f'transits of UAVs {crossing} enter a known no-fly zone')
        if len(cur) > 1:
            starts = np.array([t[0] for t in trajs])
            d0 = np.linalg.norm(starts[:, None, :] - starts[None, :, :], axis=-1)
            start_min = float(d0[np.triu_indices(len(cur), 1)].min())
            if start_min < min_sep:
                # Pre-existing loss of separation (e.g. after recovery): require that
                # transits never make it worse, so the fleet can spread out again.
                min_sep = max(0.9 * start_min, 0.5)
        sch = schedule_departures(trajs, dt, min_sep=min_sep, crossing_gap=crossing_gap,
                                  max_delay_s=max_delay_s)
        if not sch.feasible and layer_fallback and len(cur) > 1:
            # Altitude-layer fallback (as in the benchmark's movement model): UAVs are
            # assigned in order of decreasing path length to layers min_sep + 2 m apart,
            # and the departure schedule is recomputed for the layered references.
            from ..sensor_model import altitude_bounds
            lo, hi = altitude_bounds(scenario)
            step = min_sep + 2.0
            n_layers = max(1, int((hi - lo) // step) + 1)
            order = np.argsort(-np.linalg.norm(plan[:, :2] - cur[:, :2], axis=1))
            lay = np.empty(len(cur))
            for r_, i in enumerate(order):
                lay[i] = lo + step * (r_ % n_layers)
            lim = limits or TransitLimits(v_h=min(scenario.transit_speed_ms, TransitLimits().v_h))
            wps = [layered_waypoints(a, b, l_, scenario) for a, b, l_ in zip(cur, plan, lay)]
            tl_area = [transit_path(w, terrain.height, lim, dt)[0] for w in wps]
            if not transit_nfz_violations(tl_area, scenario):
                tl = [np.c_[t[:, :2], t[:, 2] + terrain.height(t[:, 0], t[:, 1])] for t in tl_area]
                sch2 = schedule_departures(tl, dt, min_sep=min_sep, crossing_gap=crossing_gap,
                                           max_delay_s=max_delay_s)
                if sch2.feasible:
                    sch, trajs, layered, waypoints = sch2, tl, True, [w.tolist() for w in wps]
        if not sch.feasible:
            reasons.append('transits cannot be deconflicted within the delay limit')
        delays = sch.delays_s
        transit = float(max(d + (len(t) - 1) * dt for d, t in zip(sch.delays_s, trajs)))

    disconnected: List[int] = []
    if network is not None:
        disconnected = network.snapshot(plan).disconnected_uavs()
        if route_subset is not None:          # only these UAVs must reach this station
            disconnected = [k for k in disconnected if k in set(route_subset)]
        if disconnected and not allow_disconnected:
            reasons.append(f'UAVs {disconnected} would lose their route to the GCS')

    return Verdict(accepted=not reasons, reasons=reasons, penalty=float(penalty),
                   departure_delays_s=delays, transit_time_s=transit,
                   disconnected=disconnected, waypoints=waypoints, layered=layered)
