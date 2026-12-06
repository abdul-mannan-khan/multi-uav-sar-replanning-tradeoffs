#!/usr/bin/env python3
"""
R5 - Temporal deconfliction of the replanning transitions.

For every replanning case of the R1 file (incumbent -> DE warm-start result at
budget 500, per change type and team size), the repositioning legs are built with
the planner's transit reference (trajectory.transit on the scenario terrain,
PX4-like limits) and scheduled with deconfliction.schedule_departures
(min_sep 10 m, crossing gap 5 s). Reported per case: minimum pairwise 3-D
separation and number of separating-violating pairs with simultaneous departure
(no scheduling), the same after scheduling, the departure delays, the scheduler's
feasibility flag and its wall time. Also the verifier's end-to-end verdict for the
same plan (agent.verifier.verify, which routes around no-fly zones and uses the
tracking margin), as flown in the SITL campaign.

Usage:
  python3 experiments/ras/r5_deconfliction.py --r1 results/ras/r1_benchmark_*.jsonl --workers 120
"""

import argparse
import glob
import json
import time

import numpy as np

from common import RESULTS, Recorder, make_scenario, run_parallel

from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.agent.verifier import verify
from sar_coverage_planner.comms import Terrain
from sar_coverage_planner.deconfliction import schedule_departures
from sar_coverage_planner.trajectory import TransitLimits, transit

MIN_SEP, GAP, DT = 10.0, 5.0, 0.5


def pair_min_sep(trajs, delays, dt):
    """Minimum 3-D separation over time between all pairs (UAVs wait at their
    start before departing and hold at their goal after arriving)."""
    steps = [int(round(d / dt)) for d in delays]
    length = max(s + len(t) for s, t in zip(steps, trajs))
    tl = []
    for s, t in zip(steps, trajs):
        idx = np.clip(np.arange(length) - s, 0, len(t) - 1)
        tl.append(t[idx])
    tl = np.stack(tl)                       # (n, T, 3)
    n = len(tl)
    dmin, viol = np.inf, 0
    for a in range(n):
        for b in range(a + 1, n):
            d = np.linalg.norm(tl[a] - tl[b], axis=1).min()
            dmin = min(dmin, d)
            viol += d < MIN_SEP
    return float(dmin), int(viol)


def task(args):
    idx, n, area, kind, upd, prev, plans = args
    scen = make_scenario(idx, n, area)
    new, _ = apply_update(scen, upd)
    terrain = Terrain(new.elevation_map, new.grid_resolution)
    lim = TransitLimits(v_h=min(new.transit_speed_ms, 12.0))
    prev = np.asarray(prev, float)
    rows = []
    for mode, plan in plans.items():
        plan = np.asarray(plan, float)
        trajs = [transit(p, q, terrain.height, lim, dt=DT)[0] for p, q in zip(prev, plan)]
        d0, v0 = pair_min_sep(trajs, np.zeros(len(trajs)), DT)
        t0 = time.perf_counter()
        sch = schedule_departures(trajs, DT, min_sep=MIN_SEP, crossing_gap=GAP)
        ms = (time.perf_counter() - t0) * 1000
        d1, v1 = pair_min_sep(trajs, sch.delays_s, DT)
        t1 = time.perf_counter()
        vd = verify(plan, new, current=prev, limits=lim, allow_disconnected=True)
        vms = (time.perf_counter() - t1) * 1000
        leg_s = [float((len(t) - 1) * DT) for t in trajs]
        rows.append({'scenario': idx, 'n_uavs': n, 'area_m': area, 'perturbation': kind,
                     'mode': mode, 'n_active': int(len(plan)),
                     'min_sep_unscheduled_m': d0, 'violating_pairs_unscheduled': v0,
                     'min_sep_scheduled_m': d1, 'violating_pairs_scheduled': v1,
                     'sched_min_sep_m': sch.min_separation_m,
                     'sched_min_gap_s': None if not np.isfinite(sch.min_crossing_gap_s)
                     else float(sch.min_crossing_gap_s),
                     'sched_feasible': bool(sch.feasible),
                     'delays_s': [round(float(x), 1) for x in sch.delays_s],
                     'max_delay_s': float(sch.delays_s.max()), 'mean_delay_s': float(sch.delays_s.mean()),
                     'leg_s_max': max(leg_s), 'leg_s_mean': float(np.mean(leg_s)),
                     'sched_ms': ms, 'verify_accepted': bool(vd.accepted),
                     'verify_reasons': vd.reasons, 'verify_ms': vms,
                     'verify_transit_s': float(vd.transit_time_s)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r1', default=None)
    ap.add_argument('--workers', type=int, default=120)
    a = ap.parse_args()
    path = a.r1 or sorted(f for f in glob.glob(str(RESULTS / 'r1_benchmark_*.jsonl'))
                          if 'quick' not in f)[-1]
    inc, plans = {}, {}
    for line in open(path):
        r = json.loads(line)
        if r.get('_meta') or r.get('phase') != 'replan' or 'positions' not in r:
            continue
        key = (r['scenario'], r['n_uavs'], r['area_m'], r['perturbation'])
        if r['mode'] == 'incumbent':
            inc[key] = (r['update'], r['positions'])
        elif r['algo'] == 'de' and r['mode'] in ('ws', 'wsr') and int(r['budget']) == 500:
            plans.setdefault(key, {})[r['mode']] = r['positions']
    tasks = [(k[0], k[1], k[2], k[3], inc[k][0], inc[k][1], plans[k]) for k in inc if k in plans]
    tasks.sort(key=lambda t: -t[1])
    rec = Recorder('r5_deconfliction', {'r1': path.split('/')[-1], 'min_sep': MIN_SEP,
                                        'crossing_gap': GAP, 'dt': DT, 'cases': len(tasks)})
    run_parallel(task, tasks, a.workers, rec, log_every=50)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
