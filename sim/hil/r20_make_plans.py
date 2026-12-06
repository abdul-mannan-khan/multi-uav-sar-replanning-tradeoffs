#!/usr/bin/env python3
"""
R20 - hardware comparison of replanners: plans for the Pixhawk replay (docs/preregistrations/R20_HIL_PREREGISTRATION.md).

Rebuilds the state of the 16-UAV demonstration mission (scenario 13, base seed 6000) just before the no-fly zone
declared at 900 s, applies that zone, takes the verified immediate exit (common to all methods), and lets three
replanners plan from the same positions:

  sws-r        sparse warm start, lambda = 1 (primary configuration of R19)
  de-wsr       DE warm start with feasibility repair, 4000 evaluations (R18/R19 configuration for the 20-UAV class)
  greedy+ls    greedy re-placement with minimum-distance assignment and local search

Each plan goes through the mission verifier (routes around zones, departure delays, altitude-layer fallback).
Writes r20_plans.json (everything) and one replay per method, r20_<method>.json, in the format hil_fly.py reads.

Usage (from the repository root): python3 sim/hil/r20_make_plans.py REPLAY.json OUTDIR [greedyls]
"""
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'experiments', 'ras')]

from common import make_scenario                                   # noqa: E402
from r9_revision import params_for, selected                       # noqa: E402
from r11_revision import eff_cov, lattice                          # noqa: E402
from r13_revision import local_search                              # noqa: E402

from sar_coverage_planner.agent.edge import evacuation_plans, in_known_zone   # noqa: E402
from sar_coverage_planner.agent.updates import apply_update        # noqa: E402
from sar_coverage_planner.agent.verifier import transit_waypoints, verify     # noqa: E402
from sar_coverage_planner.baselines_ras import assign_goals        # noqa: E402
from sar_coverage_planner.sensor_model import check_constraints, precompute_scenario   # noqa: E402
from sar_coverage_planner.solvers import solve                     # noqa: E402
from sar_coverage_planner.sparse_ws import sparse_warm_start       # noqa: E402

T_EVENT, LEAD = 900.0, 12.0          # event time; dispatch lead of the mission loop
MOVE_MIN_M = 1.0                     # a UAV whose goal is closer than this to its position is not flown
SEED = 13                            # mission index, as in the demonstration mission


def main():
    replay, outdir = sys.argv[1], sys.argv[2]
    rep = json.load(open(replay))
    sc = rep['scenario']
    n = sc['n_uavs']
    scen = make_scenario(sc['idx'], n, sc['area_m'], base_seed=sc['base_seed'],
                         min_separation_m=sc['min_separation_m'])
    for u in rep['truth_updates']:
        if u['t'] < T_EVENT:
            scen, _ = apply_update(scen, u['truth'])
    # positions before the event: the last goal dispatched to each UAV before 900 s (rows: UAV 1..n)
    prev = np.zeros((n, 3))
    for d in sorted(rep['dispatches'], key=lambda x: x['t']):
        if d['t'] < T_EVENT:
            prev[d['uav'] - 1] = d['goal'][:3]
    zone = [u['truth'] for u in rep['truth_updates'] if u['t'] == T_EVENT][0]
    if len(sys.argv) > 3 and sys.argv[3] == 'greedyls':
        # state B (amendment of 6 Dec 2026): well-placed team, no-fly zone over the deployed UAV nearest the zone
        lat0 = lattice(scen)
        prev = np.asarray(local_search(lat0, lat0.greedy(n)[0], rounds=3)[0], float)
        k = int(np.argmin(np.hypot(prev[:, 0] - zone['x'], prev[:, 1] - zone['y'])))
        zone = dict(zone, x=float(prev[k, 0]), y=float(prev[k, 1]))
    new, _ = apply_update(scen, zone)
    vkw = dict(layer_fallback=True)

    # immediate exit (common to all methods)
    inside = in_known_zone(prev, new)
    start, exit_rec = prev.copy(), None
    if inside.any():
        for cand in evacuation_plans(prev, prev, new):
            vx = verify(cand, new, current=prev, **vkw)
            if vx.accepted:
                start = np.array(cand, float)
                exit_rec = {'uavs': [int(k) + 1 for k in np.flatnonzero(inside)], 'goal': start.tolist(),
                            'delays_s': np.asarray(vx.departure_delays_s).tolist(),
                            'transit_s': float(vx.transit_time_s)}
                break
        else:
            raise SystemExit('no verified exit plan')

    cache = precompute_scenario(new, downsample=1)
    lat = lattice(new)
    t0 = time.perf_counter()
    gre, _ = lat.greedy(n)
    g_ms = (time.perf_counter() - t0) * 1000
    ub, _ = lat.upper_bound(gre, n)

    plans = {}
    t0 = time.perf_counter()
    goal, st = sparse_warm_start(lat, start, new, lam_pct=1.0)
    plans['sws-r'] = (np.asarray(goal, float), (time.perf_counter() - t0) * 1000,
                      {'moves': int(st['moves']), 'moved_uavs': int(st['moved_uavs'])})
    cfg = selected('replan', 'de', 20)
    kw = {'warm_fraction': cfg['rho'], 'warm_sigma': cfg['sigma']} if 'rho' in cfg else {}
    r = solve(new, 'de', 'ws', budget=4000, prev_positions=start, seed=SEED, repair=True,
              params=params_for('de', cfg, 3 * n), search_cell_m=20.0, **kw)
    plans['de-wsr'] = (np.asarray(r.positions, float), float(r.solve_time_ms), {})
    t0 = time.perf_counter()
    gls, _, _ = local_search(lat, assign_goals(start, gre), rounds=1)
    plans['greedy+ls'] = (np.asarray(gls, float), g_ms + (time.perf_counter() - t0) * 1000, {})

    out = {'meta': {'host': platform.node(), 'python': sys.version.split()[0], 'replay': os.path.basename(replay),
                    'made': time.strftime('%Y-%m-%d %H:%M:%S'), 't_event': T_EVENT, 'lead_s': LEAD, 'seed': SEED},
           'zone': zone, 'prev': prev.tolist(), 'start': start.tolist(), 'exit': exit_rec,
           'upper_bound': float(ub), 'cov_start': float(eff_cov(start, new, cache)),
           'cov_before_exit': float(eff_cov(prev, new, cache)), 'methods': {}}
    os.makedirs(outdir, exist_ok=True)
    for name, (goal, ms, extra) in plans.items():
        v = verify(goal, new, current=start, **vkw)
        dist = np.linalg.norm(goal - start, axis=1)
        delays = np.zeros(n) if v.departure_delays_s is None else np.asarray(v.departure_delays_s, float)
        disp = []
        for k in range(n):
            if dist[k] < MOVE_MIN_M:
                continue
            wp = np.asarray(v.waypoints[k] if v.waypoints is not None else transit_waypoints(start[k], goal[k], new),
                            float)
            path = float(np.linalg.norm(np.diff(wp, axis=0), axis=1).sum())
            disp.append({'t': T_EVENT, 'uav': k + 1, 'goal': goal[k].tolist(), 'waypoints': wp.tolist(),
                         't_dep': T_EVENT + LEAD, 'depart': T_EVENT + LEAD + float(delays[k]),
                         'path_m': path, 'source': 'r20'})
        out['methods'][name] = {
            'goal': goal.tolist(), 'solve_ms': ms, 'accepted': bool(v.accepted), 'reasons': list(v.reasons),
            'layered': bool(v.layered), 'feasible': bool(check_constraints(goal, new)[0]),
            'cov': float(eff_cov(goal, new, cache)), 'dist_sum_m': float(dist.sum()), 'dist_max_m': float(dist.max()),
            'moved_uavs': int((dist >= MOVE_MIN_M).sum()), 'delays_s': delays.tolist(),
            'transit_s': float(v.transit_time_s), 'path_sum_m': float(sum(d['path_m'] for d in disp)), **extra}
        json.dump({'scenario': sc, 'dispatches': disp}, open(os.path.join(outdir, f'r20_{name}.json'), 'w'))
        m = out['methods'][name]
        print(f"{name:10s} cov {100 * m['cov'] / ub:5.1f} %  dist {m['dist_sum_m']:7.0f} m  moved {m['moved_uavs']:2d}  "
              f"accepted {m['accepted']} layered {m['layered']}  solve {ms:8.0f} ms  {m['reasons']}")
    json.dump(out, open(os.path.join(outdir, 'r20_plans.json'), 'w'), indent=1)
    print('exit:', exit_rec and exit_rec['uavs'], ' start coverage', round(100 * out['cov_start'] / ub, 1), '%')


if __name__ == '__main__':
    main()
