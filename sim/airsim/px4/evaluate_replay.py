#!/usr/bin/env python3
"""
Evaluate a px4_bridge.py log against the planned replay.

Planned coverage: positions from the dispatches exactly as MissionRunner models
them (hold at the current point until `depart`, straight line to the goal at
scenario.transit_speed_ms; initial legs start at the launch point at alt_min).
Executed coverage: AirSim ground-truth positions in the area frame
(x east, y north, z AGL over the calibrated terrain map).
Both are scored with compute_coverage_score against the same scenario object
(make_scenario(idx, n, area, base_seed)), with the replay's truth_updates
applied at their times, over the active call signs of the timeline, every
--dt s, and integrated with the trapezoid rule (as MissionRunner._integrate).

Reports: executed/planned mission-integrated coverage ratio, per-dispatch
latency (dispatch -> motion start, depart -> PX4 ack, depart -> motion), min
pairwise 3-D separation, collisions (AirSim), battery used (PX4 simulated
battery + modelled energy), tracking and EKF errors, real-time factor.

Usage:
  evaluate_replay.py LOG.jsonl [--replay R.json] [--out summary.json] [--plot cov.png]
"""

import argparse
import json
import os

import numpy as np

from px4_common import load_replay, scenario_from_replay
from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.sensor_model import (check_constraints, compute_coverage_score,
                                               precompute_scenario)


CELLS, V_EMPTY, V_FULL = 4, 3.6, 4.05      # PX4 v1.14 SITL BAT1_* defaults


def read_log(path):
    meta, samples, events, disp, end = None, [], [], [], None
    with open(path) as f:
        for line in f:
            o = json.loads(line)
            t = o.get('type')
            if t == 'meta':
                meta = o
            elif t == 'sample':
                samples.append(o)
            elif t == 'event':
                events.append(o)
            elif t == 'dispatch':
                disp.append(o)
            elif t == 'end':
                end = o
    return meta, samples, events, disp, end


class Leg:
    """MissionRunner._Leg: hold at a until t0, then along the waypoints (uniform in
    path length) to b, arriving at t1; straight a -> b without waypoints."""
    def __init__(self, a, b, t0, t1, wp=None):
        self.a, self.b, self.t0, self.t1 = np.asarray(a, float), np.asarray(b, float), t0, t1
        self.wp = None if wp is None else np.asarray(wp, float)

    def at(self, t):
        if t <= self.t0:
            return self.a
        if t >= self.t1:
            return self.b
        f = (t - self.t0) / (self.t1 - self.t0)
        if self.wp is None or len(self.wp) <= 2:
            return self.a + (self.b - self.a) * f
        seg = np.linalg.norm(np.diff(self.wp, axis=0), axis=1)
        s_ = np.concatenate([[0.0], np.cumsum(seg)])
        x = f * s_[-1]
        i = min(int(np.searchsorted(s_, x, side='right')) - 1, len(seg) - 1)
        return self.wp[i] + (self.wp[i + 1] - self.wp[i]) * ((x - s_[i]) / max(seg[i], 1e-9))


def planned_positions(rep, scen, ts):
    """{call sign: (T, 3)} planned positions, MissionRunner's leg model: a received
    dispatch takes over at its departure epoch 't_dep' (at receipt 't' for records
    without it); the UAV holds at waypoints[0] until 'depart', then follows the stored
    PX4-feasible reference (trajectory.transit_path on the waypoints, 0.5 s samples,
    TransitLimits(v_h=min(transit_speed, 12)), scenario terrain); straight transit for
    replays without waypoints. Initial legs start at the launch point at alt_min."""
    from sar_coverage_planner.comms import Terrain
    from sar_coverage_planner.trajectory import TransitLimits, transit_path
    terrain = Terrain(scen.elevation_map, scen.grid_resolution)
    lim = TransitLimits(v_h=min(scen.transit_speed_ms, TransitLimits().v_h))
    launch = np.array([*scen.launch_position, scen.alt_min])
    dt = 0.5

    class RefLeg:
        def __init__(self, ref, t0):
            self.ref, self.t0 = ref, t0

        def at(self, t):
            if t <= self.t0:
                return self.ref[0]
            x = (t - self.t0) / dt
            if x >= len(self.ref) - 1:
                return self.ref[-1]
            i = int(x)
            return self.ref[i] + (self.ref[i + 1] - self.ref[i]) * (x - i)

    seq = {}
    for d in rep['dispatches']:
        seq.setdefault(d['uav'], []).append(d)
    out = {}
    for uid, ds in seq.items():
        ds = sorted(ds, key=lambda d: (d.get('t_dep', d['t']), d['t']))
        pos = np.zeros((len(ts), 3))
        cur, k = None, 0
        for j, t in enumerate(ts):
            while k < len(ds) and ds[k].get('t_dep', ds[k]['t']) <= t + 1e-9:
                d = ds[k]
                goal = np.asarray(d['goal'], float)
                if d.get('waypoints'):
                    wp = np.asarray(d['waypoints'], float)
                else:
                    start = launch.copy() if cur is None else cur.at(d['t'])
                    wp = np.vstack([start, goal])
                ref, _ = transit_path(wp, terrain.height, lim, dt)
                cur = RefLeg(ref, d['depart'])
                k += 1
            pos[j] = cur.at(t) if cur is not None else launch
        out[uid] = pos
    return out


def executed_positions(samples, ts, n):
    tm = np.array([s['t_mis'] for s in samples])
    gta = np.array([[v['gta'] for v in s['v']] for s in samples])     # (S, n, 3)
    out = {}
    for i in range(n):
        out[i + 1] = np.column_stack([np.interp(ts, tm, gta[:, i, k]) for k in range(3)])
    return out


def scenario_timeline(rep, scen0):
    """[(t, scenario)] with truth updates applied in time order."""
    out = [(0.0, scen0)]
    s, active = scen0, list(range(1, scen0.n_uavs + 1))
    for u in sorted(rep.get('truth_updates', []), key=lambda u: u['t']):
        s, active = apply_update(s, u['truth'], active)
        out.append((float(u['t']), s))
    return out


def active_at(tl, t):
    act = tl[0]['active']
    for e in tl:
        if e['t'] <= t + 1e-9:
            act = e['active']
    return act


def coverage_series(pos, rep, stl, ts):
    change = [c[0] for c in stl]
    caches = {}
    vals, infeas = [], 0
    for j, t in enumerate(ts):
        k = int(np.searchsorted(change, t, side='right')) - 1
        scen = stl[k][1]
        ids = [u for u in active_at(rep['timeline'], t) if u in pos]
        if not ids:
            vals.append(0.0)
            continue
        if k not in caches:
            caches[k] = precompute_scenario(scen)
        P = np.array([pos[u][j] for u in ids])
        vals.append(float(compute_coverage_score(P, scen, cache=caches[k])))
        ok, _ = check_constraints(P, scen)
        infeas += int(not ok)
    return np.array(vals), infeas


def stats(x):
    x = np.asarray([v for v in x if v is not None], float)
    if not len(x):
        return None
    return {'n': int(len(x)), 'mean': round(float(x.mean()), 3),
            'median': round(float(np.median(x)), 3), 'p95': round(float(np.percentile(x, 95)), 3),
            'max': round(float(x.max()), 3), 'min': round(float(x.min()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--replay', help='replay JSON (default: path stored in the log)')
    ap.add_argument('--dt', type=float, default=5.0, help='score step (s), as MissionRunner')
    ap.add_argument('--out')
    ap.add_argument('--plot')
    a = ap.parse_args()
    meta, samples, events, disp, end = read_log(a.log)
    if meta is None or not samples:
        raise SystemExit('log has no meta/samples (bridge aborted?)')
    rep = load_replay(a.replay or meta['replay'])
    scen = scenario_from_replay(rep)
    n = len(meta['names'])
    H = float(meta['horizon_s'])
    mis = [s for s in samples if s['phase'] == 'mission']
    if not mis:
        raise SystemExit('no mission samples in log')
    t_last = mis[-1]['t_mis']
    H_eval = min(H, t_last)
    ts = np.arange(0.0, H_eval + 1e-9, a.dt)
    stl = scenario_timeline(rep, scen)
    plan = planned_positions(rep, scen, ts)
    exe = executed_positions(mis, ts, n)
    cov_p, inf_p = coverage_series(plan, rep, stl, ts)
    cov_e, inf_e = coverage_series(exe, rep, stl, ts)
    trap = getattr(np, 'trapezoid', None) or np.trapz
    Jp, Je = float(trap(cov_p, ts)), float(trap(cov_e, ts))

    # latency
    lat = {'motion_from_dispatch_s': [], 'motion_from_depart_s': [], 'ack_from_depart_s': [],
           'ack_lag_s': [], 'motion_lag_s': []}
    per_disp = []
    for d in disp:
        moving = (d.get('leg_len_m') or 0) >= 5.0
        row = {k: d.get(k) for k in ('idx', 'uav', 't', 'depart', 'source', 'leg_len_m',
                                      'leg_duration_s', 'skipped',
                                      'latency_motion_from_dispatch_s',
                                      'latency_motion_from_depart_s',
                                      'latency_ack_from_depart_s', 'ack_lag_s', 'bridge_delay_s',
                                      'motion_lag_s')}
        per_disp.append(row)
        if moving and not d.get('skipped'):
            lat['motion_from_dispatch_s'].append(d.get('latency_motion_from_dispatch_s'))
            lat['motion_from_depart_s'].append(d.get('latency_motion_from_depart_s'))
            lat['ack_from_depart_s'].append(d.get('latency_ack_from_depart_s'))
            lat['ack_lag_s'].append(d.get('ack_lag_s'))
            lat['motion_lag_s'].append(d.get('motion_lag_s'))

    # separation among airborne vehicles: mission phase, and every flight phase
    def min_sep(rows):
        best = (np.inf, None, None)
        for s in rows:
            gt = np.array([v['gt'] for v in s['v']])
            agl = np.array([v['gta'][2] for v in s['v']])
            air = np.flatnonzero(agl > 2.0)
            if len(air) < 2:
                continue
            dd = np.linalg.norm(gt[air, None] - gt[None, air], axis=-1)
            np.fill_diagonal(dd, np.inf)
            k = np.unravel_index(np.argmin(dd), dd.shape)
            if dd[k] < best[0]:
                best = (float(dd[k]), s['t_mis'] if s['t_mis'] is not None else None,
                        [int(air[k[0]]) + 1, int(air[k[1]]) + 1], s['phase'])
        return {'value': round(best[0], 2) if np.isfinite(best[0]) else None,
                't_mis': best[1], 'uavs': best[2], 'phase': best[3] if len(best) > 3 else None}
    sep_mission = min_sep(mis)
    RET = ('rtl', 'lost-rtl', 'rtl-wait', 'lost-rtl-wait', 'rtl-hover')
    LAND = ('landing', 'lost-landing')
    sep_cat = {'takeoff': [np.inf, None], 'mission': [np.inf, None], 'return': [np.inf, None],
               'final_landing': [np.inf, None]}
    for s_ in samples:
        if s_['phase'] not in ('takeoff', 'mission', 'landing'):
            continue
        gt = np.array([v['gt'] for v in s_['v']])
        agl = np.array([v['gta'][2] for v in s_['v']])
        st = [v['st'] for v in s_['v']]
        air = np.flatnonzero(agl > 2.0)
        for x_ in range(len(air)):
            for y_ in range(x_ + 1, len(air)):
                i_, j_ = air[x_], air[y_]
                if st[i_] in LAND or st[j_] in LAND:
                    cat = 'final_landing'
                elif st[i_] in RET or st[j_] in RET:
                    cat = 'return'
                else:
                    cat = 'takeoff' if s_['phase'] == 'takeoff' else 'mission'
                dd = float(np.linalg.norm(gt[i_] - gt[j_]))
                if dd < sep_cat[cat][0]:
                    sep_cat[cat] = [dd, {'t_mis': s_['t_mis'], 'uavs': [int(i_) + 1, int(j_) + 1],
                                         'status': [st[i_], st[j_]]}]
    sep_by_activity = {k: {'value': round(v[0], 2) if np.isfinite(v[0]) else None,
                           'at': v[1]} for k, v in sep_cat.items()}
    sep_phase = {ph: min_sep([s for s in samples if s['phase'] == ph])
                 for ph in ('takeoff', 'mission', 'landing')}
    # vertical deviation from the reference (ground truth D - reference D; >0 = below)
    dz = [v['gt'][2] - v['ref'][2] for s in mis for v in s['v']
          if v['st'] == 'active' and v['ref'] is not None]
    dz_all = [v['gt'][2] - v['ref'][2] for s in samples for v in s['v']
              if v['ref'] is not None and v['st'] in ('active', 'rtl', 'lost-rtl', 'takeoff')]
    vert = {'mission_max_below_ref_m': round(max(dz), 2) if dz else None,
            'mission_max_above_ref_m': round(-min(dz), 2) if dz else None,
            'mission_max_abs_m': round(max(abs(x) for x in dz), 2) if dz else None,
            'mission_p95_abs_m': round(float(np.percentile(np.abs(dz), 95)), 2) if dz else None,
            'all_phases_max_abs_m': round(max(abs(x) for x in dz_all), 2) if dz_all else None}
    # executed positions vs the TRUE no-fly zones (scenario NFZs + NFZ truth updates,
    # applied at world time), for every airborne vehicle (AGL > 2 m), by phase
    change_t = [c[0] for c in stl]
    nfz_uav_s = {'takeoff': 0.0, 'mission': 0.0, 'landing': 0.0}
    air_uav_s = {'takeoff': 0.0, 'mission': 0.0, 'landing': 0.0}
    nfz_entries, max_pen = {}, 0.0
    # per (uav, zone): 'popup' if the vehicle was already inside when the zone
    # appeared, 'entered' if it crossed into a zone that was already active
    inside_prev, zone_seen, crossings = {}, set(), {'popup': [], 'entered': []}
    prev_t = None
    for s_ in samples:
        ph = s_['phase']
        if ph not in nfz_uav_s:
            continue
        dt_ = 0.0 if prev_t is None else min(max(s_['t_sim'] - prev_t, 0.0), 1.0)
        prev_t = s_['t_sim']
        tw = s_['t_mis'] if s_['t_mis'] is not None else 0.0
        k = int(np.searchsorted(change_t, tw, side='right')) - 1
        zones = np.asarray(stl[max(k, 0)][1].no_fly_zones, float).reshape(-1, 3)
        new_zones = [z for z in range(len(zones)) if z not in zone_seen]
        for i, v in enumerate(s_['v']):
            x, y, zagl = v['gta']
            ins = set(np.flatnonzero(np.hypot(zones[:, 0] - x, zones[:, 1] - y)
                                     < zones[:, 2]).tolist()) if len(zones) and zagl > 2.0 \
                else set()
            for z in ins - inside_prev.get(i, set()):
                kind = 'popup' if z in new_zones else 'entered'
                crossings[kind].append({'uav': i + 1, 't_mis': s_['t_mis'], 'phase': ph,
                                        'status': v['st'], 'zone': zones[z].round(1).tolist()})
            inside_prev[i] = ins
            if zagl <= 2.0:
                continue
            air_uav_s[ph] += dt_
            if len(zones):
                d = np.hypot(zones[:, 0] - x, zones[:, 1] - y)
                pen = zones[:, 2] - d
                j = int(np.argmax(pen))
                if pen[j] > 0:
                    nfz_uav_s[ph] += dt_
                    max_pen = max(max_pen, float(pen[j]))
                    nfz_entries.setdefault(i + 1, {'first_t_mis': s_['t_mis'], 'phase': ph,
                                                   'zone': zones[j].round(1).tolist()})
        zone_seen.update(range(len(zones)))
    nfz = {'uav_s_by_phase': {k: round(v, 2) for k, v in nfz_uav_s.items()},
           'fraction_of_airborne_uav_time_mission': (round(nfz_uav_s['mission'] /
                                                           air_uav_s['mission'], 6)
                                                     if air_uav_s['mission'] else None),
           'entered_true_nfz': bool(nfz_entries), 'max_penetration_m': round(max_pen, 2),
           'entries': nfz_entries,
           'caught_by_popup': crossings['popup'],
           'entered_active_zone': crossings['entered'],
           'entered_active_zone_by_phase': {p_: sum(c['phase'] == p_ for c in crossings['entered'])
                                            for p_ in ('takeoff', 'mission', 'landing')},
           'mission_loop_nfz_violation_fraction': rep.get('nfz_violation_fraction')}
    # planned (MissionRunner leg model) UAV-time inside true NFZs, same zones and scoring
    # grid as the coverage (active call signs, every --dt s)
    p_s, p_prev, p_seen, p_cross, p_popup = 0.0, {}, set(), [], []
    ts_f = np.arange(0.0, H_eval + 1e-9, 1.0)              # 1 s grid: short chords count
    plan_f = planned_positions(rep, scen, ts_f)
    for j, t in enumerate(ts_f):
        k = int(np.searchsorted(change_t, t, side='right')) - 1
        zones = np.asarray(stl[max(k, 0)][1].no_fly_zones, float).reshape(-1, 3)
        new_z = [z for z in range(len(zones)) if z not in p_seen]
        for u in active_at(rep['timeline'], t):
            if u not in plan_f or not len(zones):
                continue
            x, y = plan_f[u][j][:2]
            ins = set(np.flatnonzero(np.hypot(zones[:, 0] - x, zones[:, 1] - y)
                                     < zones[:, 2]).tolist())
            if ins:
                p_s += 1.0
            for z in ins - p_prev.get(u, set()):
                if z not in new_z:
                    p_cross.append({'uav': u, 't': float(t), 'zone': zones[z].round(1).tolist()})
                else:
                    p_popup.append({'uav': u, 't': float(t), 'zone': zones[z].round(1).tolist()})
            p_prev[u] = ins
        p_seen.update(range(len(zones)))
    nfz['planned_uav_s_mission'] = round(p_s, 1)
    nfz['planned_entered_active_zone'] = p_cross
    # attribute each executed entry into an already-active zone:
    #   harness_return - the bridge's own return legs (lost-UAV or end-of-mission RTL,
    #                    straight lines to the pads; not planned or verified by the agent)
    #   planned_leg    - the dispatched plan enters the same zone with the same UAV
    #                    (planner leg model on a 1 s grid, within 120 s: executed legs
    #                    trail the linear model because of the acceleration ramps)
    #   execution      - only the flown vehicle enters (tracking / wind)
    for c in nfz['entered_active_zone']:
        if c['status'] in ('rtl', 'lost-rtl', 'landing', 'lost-landing') or c['phase'] == 'landing':
            c['cause'] = 'harness_return'
        elif any(pc['uav'] == c['uav'] and abs(pc['t'] - (c['t_mis'] or 0)) <= 120
                 and pc['zone'] == c['zone'] for pc in p_cross):
            c['cause'] = 'planned_leg'
        elif any(pp['uav'] == c['uav'] and pp['zone'] == c['zone'] for pp in p_popup):
            c['cause'] = 'popup_boundary'     # plan was caught inside the pop-up zone; the
            #                                   flown vehicle, a few m off, entered after
        else:
            c['cause'] = 'execution'
    nfz['entered_by_cause'] = {k: sum(c.get('cause') == k for c in nfz['entered_active_zone'])
                               for k in ('planned_leg', 'popup_boundary', 'execution',
                                         'harness_return')}
    nfz['planned_caught_by_popup'] = p_popup
    # round-3 categories for every executed entry of an airborne vehicle into a true zone:
    #   a_popup          zone appeared on top of the vehicle (or of its plan: boundary case)
    #   b_known_crossing agent-dispatched leg entered a zone the agent knew when it
    #                    dispatched that leg (belief zone within 60 m of the true centre)
    #   c_unknown_zone   the zone was not (yet) in the agent's belief when that leg was
    #                    dispatched (message not yet delivered/confirmed, or misread)
    #   d_return         the bridge's return-to-pad / landing phase
    #   e_execution      known zone, plan clear of it, flown vehicle entered (tracking)
    btl = rep.get('belief_nfz_timeline') or [{'t': 0.0, 'zones': [list(q) for q in
                                                                   scen.no_fly_zones]}]

    def known_at(t, zone, tol=60.0):
        z = btl[0]['zones']
        for e in btl:
            if e['t'] <= t + 1e-9:
                z = e['zones']
        return any(np.hypot(q[0] - zone[0], q[1] - zone[1]) <= tol for q in z)

    disp_by = {}
    for d in rep['dispatches']:
        disp_by.setdefault(d['uav'], []).append(d)
    cats = {'a_popup': [], 'b_known_crossing': [], 'c_unknown_zone': [], 'd_return': [],
            'e_execution': []}
    for c in nfz['caught_by_popup']:
        (cats['d_return'] if c['phase'] == 'landing' else cats['a_popup']).append(c)
    for c in nfz['entered_active_zone']:
        if c.get('cause') == 'harness_return' or c['phase'] == 'landing' or \
                c['status'] in ('rtl', 'lost-rtl', 'rtl-wait', 'lost-rtl-wait', 'rtl-hover',
                                'landing', 'lost-landing'):
            cats['d_return'].append(c)
            continue
        if c.get('cause') == 'popup_boundary':
            cats['a_popup'].append(c)
            continue
        legs = [d for d in disp_by.get(c['uav'], []) if d['t'] <= (c['t_mis'] or 0) + 1e-6]
        t_disp = legs[-1]['t'] if legs else 0.0
        c['leg_dispatch_t'] = t_disp
        c['zone_known_at_dispatch'] = known_at(t_disp, c['zone'])
        if not c['zone_known_at_dispatch']:
            cats['c_unknown_zone'].append(c)
        elif c.get('cause') == 'planned_leg':
            cats['b_known_crossing'].append(c)
        else:
            cats['e_execution'].append(c)
    nfz['categories'] = {k: len(v) for k, v in cats.items()}
    nfz['category_entries'] = cats

    # separation of the dispatched (verified) references: the planner's leg model
    # (t_dep takeover, hold at waypoints[0] until depart, stored PX4-feasible reference),
    # 0.5 s samples, absolute altitude (z AGL + scenario terrain), active call signs
    from sar_coverage_planner.comms import Terrain as _T
    _ter = _T(scen.elevation_map, scen.grid_resolution)
    ts_r = np.arange(0.0, H_eval + 1e-9, 0.5)
    plan_r = planned_positions(rep, scen, ts_r)
    first_dep = {}
    for d in rep['dispatches']:
        if d.get('source') == 'initial':
            first_dep[d['uav']] = d['depart']
    ref_sep = {'all': [np.inf, None], 'excl_staging': [np.inf, None]}
    below = {'all': {'27.5': 0.0, '10': 0.0}, 'excl_staging': {'27.5': 0.0, '10': 0.0}}
    for j, t in enumerate(ts_r):
        ids = [u for u in active_at(rep['timeline'], t) if u in plan_r]
        if len(ids) < 2:
            continue
        P = np.array([plan_r[u][j] for u in ids])
        P[:, 2] += _ter.height(P[:, 0], P[:, 1])
        dd = np.linalg.norm(P[:, None] - P[None], axis=-1)
        for a_ in range(len(ids)):
            for b_ in range(a_ + 1, len(ids)):
                d_ = float(dd[a_, b_])
                staging = t < first_dep.get(ids[a_], 0.0) or t < first_dep.get(ids[b_], 0.0)
                for key in (('all',) if staging else ('all', 'excl_staging')):
                    if d_ < ref_sep[key][0]:
                        ref_sep[key] = [d_, {'t': float(t), 'uavs': [ids[a_], ids[b_]]}]
                    if d_ < 27.5:
                        below[key]['27.5'] += 0.5
                    if d_ < 10.0:
                        below[key]['10'] += 0.5
    # per dispatch round (grouped by t_dep; the initial round t_dep = 0 is excluded):
    # minimum pairwise 3-D separation of the dispatched references of all active
    # call signs from the round's t_dep to the next round's, against that round's
    # verifier threshold (27.5 m, or 0.9 x the start separation when the UAVs start
    # closer, as agent/verifier.verify relaxes it)
    t_rounds = sorted({round(d.get('t_dep', d['t']), 3) for d in rep['dispatches']})
    rr = []
    for k_, t0_ in enumerate(t_rounds):
        if t0_ == 0.0:
            continue
        t1_ = t_rounds[k_ + 1] if k_ + 1 < len(t_rounds) else H_eval
        j0_, j1_ = int(round(t0_ / 0.5)), min(int(round(t1_ / 0.5)), len(ts_r))
        if j0_ >= len(ts_r):
            continue
        ids_ = [u for u in active_at(rep['timeline'], t0_) if u in plan_r]
        if len(ids_) < 2:
            continue
        iu_ = np.triu_indices(len(ids_), 1)

        def absq(j):
            Q = np.array([plan_r[u][j] for u in ids_])
            Q[:, 2] += _ter.height(Q[:, 0], Q[:, 1])
            return Q
        Q0 = absq(j0_)
        start_min = float(np.linalg.norm(Q0[:, None] - Q0[None], axis=-1)[iu_].min())
        thr = 27.5 if start_min >= 27.5 else max(0.9 * start_min, 0.5)
        m_ = np.inf
        for j in range(j0_, max(j1_, j0_ + 1)):
            Q = absq(j)
            m_ = min(m_, float(np.linalg.norm(Q[:, None] - Q[None], axis=-1)[iu_].min()))
        rr.append({'t_dep': t0_, 'n_active': len(ids_), 'start_min_m': round(start_min, 2),
                   'threshold_m': round(thr, 2), 'min_m': round(m_, 2),
                   'below_threshold': bool(m_ < thr - 0.05)})
    reference_separation_replan = {
        'min_m': min((r['min_m'] for r in rr), default=None),
        'rounds': len(rr), 'rounds_below_threshold': sum(r['below_threshold'] for r in rr),
        'per_round': rr,
        'definition': 'dispatched references (planner leg model: t_dep takeover, hold at '
                      'waypoints[0] until depart, stored reference), absolute altitude, all '
                      'active call signs, from each re-plan round t_dep to the next; initial '
                      'departure (t_dep = 0) excluded'}
    reference_separation = {k: {'min_m': round(v[0], 2) if np.isfinite(v[0]) else None,
                                'at': v[1], 'pair_s_below_27_5m': below[k]['27.5'],
                                'pair_s_below_10m': below[k]['10']}
                            for k, v in ref_sep.items()}
    agl_active = [v['gta'][2] for s in mis for v in s['v'] if v['st'] == 'active']
    vert['mission_min_agl_active_m'] = round(min(agl_active), 2) if agl_active else None
    sep_all = min_sep([s for s in samples if s['phase'] in ('takeoff', 'mission', 'landing')])

    # collisions: classify by the vehicle's AGL in the nearest sample
    st = np.array([s['t_sim'] for s in samples])
    cols = []
    for e in events:
        if e['what'] != 'collision':
            continue
        j = int(np.clip(np.searchsorted(st, e['t_sim']), 0, len(samples) - 1))
        v = samples[j]['v'][e['uav']]
        # pad contacts during the first metres of the climb are ground contact
        airborne = v['gta'][2] > 3.0 and v['st'] in ('takeoff', 'active', 'lost-rtl', 'rtl')
        cols.append({'uav': e['uav'] + 1, 't_sim': e['t_sim'], 't_mis': e.get('t_mis'),
                     'object': e.get('object'), 'agl_m': round(v['gta'][2], 2),
                     'status': v['st'], 'airborne': bool(airborne)})

    # battery and energy
    bat = []
    dt_s = np.diff(st, prepend=st[0])
    for i in range(n):
        b = [s['v'][i]['bat'] for s in samples if s['v'][i]['bat'] is not None]
        bv = [s['v'][i]['batV'] for s in samples if s['v'][i]['batV']]
        # PX4 battery_simulator: V = cells * (V_empty + (V_full - V_empty) * soc), linear
        # drain over SIM_BAT_DRAIN s while armed (a time model, not physics)
        soc = [(v / CELLS - V_EMPTY) / (V_FULL - V_EMPTY) for v in bv]
        mah = [s['v'][i]['mAh'] for s in samples if s['v'][i]['mAh'] not in (None, -1)]
        e_wh = 0.0
        for s, dt in zip(samples, dt_s):
            v = s['v'][i]
            if v['armed'] and v['gta'][2] > 0.5 and v['px4v'] is not None:
                sp = float(np.hypot(*v['px4v'][:2]))
                e_wh += (scen.cruise_power_w if sp > 1.0 else scen.hover_power_w) * dt / 3600
        bat.append({'uav': i + 1, 'px4_pct_start': b[0] if b else None,
                    'px4_pct_end': b[-1] if b else None,
                    'px4_pct_used': (b[0] - b[-1]) if b else None,
                    'px4_mAh_consumed': mah[-1] if mah else None,
                    'px4_voltage_start_end': [bv[0], bv[-1]] if bv else None,
                    'px4_sim_soc_used_from_voltage': round(soc[0] - soc[-1], 4) if soc else None,
                    'model_energy_wh': round(e_wh, 2),
                    'model_battery_frac': round(e_wh / scen.battery_wh, 4)})

    # tracking (reference vs ground truth) and EKF (PX4 local + offset vs ground truth)
    trk, ekf = [], []
    for s in mis:
        for v in s['v']:
            if v['st'] != 'active':
                continue
            if v['ref'] is not None:
                trk.append(float(np.linalg.norm(np.subtract(v['gt'], v['ref']))))
            if v['px4w'] is not None:
                ekf.append(float(np.linalg.norm(np.subtract(v['gt'], v['px4w']))))

    # real-time factor over the mission
    rtf = (mis[-1]['t_sim'] - mis[0]['t_sim']) / max(mis[-1]['t_wall'] - mis[0]['t_wall'], 1e-9)
    # final positions vs last goals
    final_err = {}
    last_goal = {}
    for d in rep['dispatches']:
        last_goal[d['uav']] = d['goal']
    for uid, g in last_goal.items():
        if uid in active_at(rep['timeline'], H_eval):
            final_err[uid] = round(float(np.linalg.norm(exe[uid][-1] - np.asarray(g))), 2)

    summary = {
        'log': os.path.abspath(a.log), 'env': meta['env'], 'scenario': meta['scenario'],
        'n_vehicles': n, 'clock_speed': meta['clock_speed'], 'horizon_s': H,
        'evaluated_s': H_eval, 'score_dt_s': a.dt,
        'J_planned': round(Jp, 2), 'J_executed': round(Je, 2),
        'J_mission_loop': rep.get('J_model'),
        'verifier': rep.get('verifier'),
        'scenario_elevation_range_m': list(scen.elevation_range),
        'coverage_ratio_exec_over_plan': round(Je / Jp, 4) if Jp > 0 else None,
        'coverage_final_planned': round(float(cov_p[-1]), 3),
        'coverage_final_executed': round(float(cov_e[-1]), 3),
        'constraint_violation_samples': {'planned': inf_p, 'executed': inf_e,
                                         'total': int(len(ts))},
        'latency': {k: stats(v) for k, v in lat.items()},
        'dispatches': per_disp,
        'min_separation_3d_m': sep_mission,
        'min_separation_ge_10m': (sep_mission['value'] is not None
                                  and sep_mission['value'] >= 10.0),
        'min_separation_3d_m_all_phases': sep_all,
        'min_separation_3d_m_by_phase': sep_phase,
        'min_separation_3d_m_by_activity': sep_by_activity,
        'reference_separation': reference_separation,
        'reference_separation_replan_rounds': reference_separation_replan,
        'vertical_deviation': vert,
        'nfz_executed': nfz,
        'return_schedules': [{k: e.get(k) for k in (
            't_mis', 'uavs', 'kind', 'check_feasible', 'check_sep_only_feasible',
            'check_min_sep_m', 'check_failing_pairs', 'nfz_clearance_violations',
            'known_zones', 'schedule_feasible', 'schedule_min_sep_m', 'schedule')}
            for e in events if e['what'] == 'home_scheduled'],
        'agent': rep.get('agent'), 'wind_ned': (meta['settings'].get('Wind') or None),
        'n_dispatches': len(rep['dispatches']),
        'code_commit': rep.get('code_commit'),
        # dispatch holds (cross-check 2d0260c): trip-wire fired, neither channel located
        # the restriction -> operator query, no dispatch until the answer (or 300 s)
        'held_events': sum(1 for e in (rep.get('events') or [])
                           if (e.get('verdict') or {}).get('held')),
        'held_event_times': [round(e['t'], 1) for e in (rep.get('events') or [])
                             if (e.get('verdict') or {}).get('held')],
        'operator_queries_loop': rep.get('operator_queries_loop'),
        'operator_answers': rep.get('operator_answers'),
        'xcheck_agreement': rep.get('xcheck_agreement'),
        'true_violations_loop': rep.get('true_violations'),
        'collisions_airborne': [c for c in cols if c['airborne']],
        'collisions_ground_contact': len([c for c in cols if not c['airborne']]),
        'battery': bat,
        'tracking_err_m': stats(trk), 'ekf_err_m': stats(ekf),
        'final_pos_err_m': final_err,
        'real_time_factor_mission': round(rtf, 3),
        'wall_s_total': end['wall_s'] if end else None,
        'final_status': end['status'] if end else None,
        'statustext_warnings': sorted({e['text'].strip() for e in events
                                       if e['what'] == 'statustext' and e.get('severity', 6) <= 4}),
    }
    print(json.dumps({k: v for k, v in summary.items() if k != 'dispatches'}, indent=1))
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(summary | {'series': {'t': ts.tolist(), 'planned': cov_p.round(4).tolist(),
                                            'executed': cov_e.round(4).tolist()}}, f, indent=1)
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.plot(ts, cov_p, label=f'planned (J={Jp:.0f})')
        ax.plot(ts, cov_e, label=f'executed, PX4 SITL (J={Je:.0f})')
        for u in rep.get('truth_updates', []):
            ax.axvline(u['t'], color='0.7', lw=0.8, ls='--')
        ax.set_xlabel('mission time (s)')
        ax.set_ylabel('coverage score')
        ax.set_title(f"{meta['env']}: {n} PX4 UAVs, ratio {Je / Jp:.3f}")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)


if __name__ == '__main__':
    main()
