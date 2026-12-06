#!/usr/bin/env python3
"""
R15 - Connected coverage: an objective without a greedy guarantee (offline benchmark).

Design fixed in docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md (section R15). The UAVs and the base
station (scenario.launch_position) must form a connected relay graph: two nodes are linked when
their horizontal distance is <= R_c. The primary metric is the connected coverage (coverage of
the UAVs connected to the base) as a percentage of the unconstrained normaliser of R11 (the
Nemhauser bound at the plain greedy deployment on the 50 x 50 x 16 lattice).

  initial  N = 10 (1 km), 20, 50 (2 km); scenarios 7000+; R_c in {0.15 L, 0.25 L}:
           connected greedy, connected greedy + connectivity-preserving LS (3 rounds, 150 m),
           DE (cold), CFDE (DE, 'cf') and CMA-ES (cold) at 4000 evaluations with the R9-selected
           settings (results/ras/r9_selected_before_r13.json) and the MST relay penalty.
  replan   incumbent: the connected-greedy deployment; the 7 single changes of R11; DE WS-R and
           CMA-ES WS-R (500), connected greedy re-placement (Hungarian assignment), DE from
           scratch (4000, cold), repair only, do nothing.

Usage: python3 experiments/ras/r15_connected.py {initial|replan} --workers 124 [--scenarios 15 --seeds 5]
"""

import argparse
import copy
import json
import time

import numpy as np

from common import RESULTS, Recorder, make_scenario, run_parallel
from r9_revision import CLASSES, make_change, movement, run_solve

from sar_coverage_planner.baselines_ras import (CoverageLattice, assign_goals, connected_block_ls,
                                                connected_coverage, connected_greedy)
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import repair_incumbent

SETTINGS = [(10, 1000.0), (20, 2000.0), (50, 2000.0)]
IDX0 = 7000                                     # scenario indices 7000+ (disjoint from tuning/test)
RC_FRAC = (0.15, 0.25)                          # R_c as a fraction of the area side L
STEP, NZ = 2, 16                                # R11 lattice (normaliser and greedy methods)
LS_ROUNDS, LS_RADIUS = 3, 150.0
B_INIT, B_WSR = 4000, 500
SELECTED = 'r9_selected_before_r13.json'        # the settings R9 used
CHANGES = ('survivor_near', 'survivor_far', 'uav_loss_random', 'uav_loss_max', 'double_loss',
           'nfz_on_uav', 'nfz_random')         # the seven single changes (R11)
INIT_POP = [('de', 'cold', 'DE'), ('de', 'cf', 'CFDE'), ('cmaes', 'cold', 'CMA-ES')]

_SEL = None


def selected(kind, algo, n):
    global _SEL
    if _SEL is None:
        _SEL = json.load(open(RESULTS / SELECTED))
    return _SEL[kind][str(CLASSES[n])][algo]['cfg']


def scenarios(idx, n, area, frac):
    """(plain scenario, copy with relay_range_m set). The plain one feeds the lattice (normaliser,
    greedy) so that its partial-deployment checks carry no relay penalty."""
    scen = make_scenario(idx, n, area)
    scen_r = copy.deepcopy(scen)
    scen_r.relay_range_m = frac * area
    return scen, scen_r


def lattice(scen):
    return CoverageLattice(scen, step=STEP, nz=NZ)


def normaliser(lat, n):
    g, _ = lat.greedy(n)
    ub, fg = lat.upper_bound(g, n)
    return ub, fg


def metrics(pos, scen_r, ub, cache=None):
    """Raw objective, connected coverage (absolute and % of the normaliser), connectivity."""
    pos = np.asarray(pos, float).reshape(-1, 3)
    rc = scen_r.relay_range_m
    cc, mask = connected_coverage(scen_r, pos, rc, cache=cache)
    keep = mask.copy()
    for cx, cy, r in scen_r.no_fly_zones:        # connected AND outside every no-fly zone
        keep &= np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) >= r
    ce = float(compute_coverage_score(pos[keep], scen_r, cache=cache)) if keep.any() else 0.0
    feas, pen = check_constraints(pos, scen_r)
    return {'raw': float(compute_coverage_score(pos, scen_r, cache=cache)), 'conn_cov': cc,
            'conn_pct': 100.0 * cc / ub if ub > 0 else float('nan'),
            'conn_eff_pct': 100.0 * ce / ub if ub > 0 else float('nan'),
            'all_connected': bool(mask.all()), 'n_connected': int(mask.sum()),
            'feasible': bool(feas), 'penalty': float(pen)}


# ================================================================ initial
def task_initial(args):
    idx, n, area, frac, what, seeds = args
    scen, scen_r = scenarios(idx, n, area, frac)
    rc = scen_r.relay_range_m
    tag = {'scenario': idx, 'n_uavs': n, 'area_m': area, 'rc_frac': frac, 'rc_m': rc, 'change': None}
    lat = lattice(scen)
    rows = []
    if what == 'lattice':
        t0 = time.perf_counter()
        ub, fg = normaliser(lat, n)
        rows.append({'bound': True, 'upper_bound': ub, 'greedy_lattice_score': fg, 'mass': lat.total,
                     'bound_ms': (time.perf_counter() - t0) * 1000,
                     'lattice': {'step': STEP, 'nz': NZ, 'n_cand': len(lat.cand)}, **tag})
        t0 = time.perf_counter()
        g, gev, placed = connected_greedy(lat, n, rc, scen.launch_position)
        gms = (time.perf_counter() - t0) * 1000
        rows.append({'method': 'connected greedy', 'seed': 0, 'budget': 0, 'time_ms': gms, 'evals': gev,
                     'n_placed': placed, **metrics(g, scen_r, ub), **tag})
        t0 = time.perf_counter()
        gl, lev, mv = connected_block_ls(lat, g, rc, scen.launch_position, rounds=LS_ROUNDS, radius_m=LS_RADIUS)
        rows.append({'method': 'connected greedy+LS', 'seed': 0, 'budget': 0,
                     'time_ms': gms + (time.perf_counter() - t0) * 1000, 'evals': gev + lev, 'ls_moves': mv,
                     'n_placed': placed, **metrics(gl, scen_r, ub), **tag})
        return rows
    algo, mode, name = INIT_POP[what]
    cfg = selected('initial', algo, n)
    ub, _ = normaliser(lat, n)                  # deterministic; recomputed so the rows are self-contained
    for sd in range(seeds):
        r = run_solve(scen_r, algo, mode, B_INIT, 1000 * idx + sd, cfg)
        rows.append({'method': name, 'algo': algo, 'mode': mode, 'seed': sd, 'budget': B_INIT, 'cfg': cfg,
                     'time_ms': r.solve_time_ms, 'evals': r.evals_used, 'upper_bound': ub,
                     **metrics(r.positions, scen_r, ub), **tag})
    return rows


# ================================================================ replan
def task_replan(args):
    idx, n, area, frac, ci, seeds = args
    kind = CHANGES[ci]
    scen, scen_r = scenarios(idx, n, area, frac)
    rc = scen_r.relay_range_m
    inc, _, inc_placed = connected_greedy(lattice(scen), n, rc, scen.launch_position)
    rng = np.random.default_rng(10 * idx + ci + 1)          # as R11
    new_r, prev, upd, lost = make_change(scen_r, inc, kind, rng)
    new = copy.deepcopy(new_r)
    new.relay_range_m = None                                # plain copy for the lattice
    lat = lattice(new)
    m = new_r.n_uavs
    t0 = time.perf_counter()
    ub, fg = normaliser(lat, m)
    tag = {'scenario': idx, 'n_uavs': n, 'area_m': area, 'rc_frac': frac, 'rc_m': rc, 'change': kind,
           'update': upd, 'n_after': m, 'incumbent': 'connected greedy', 'incumbent_placed': inc_placed}
    rows = [{'bound': True, 'upper_bound': ub, 'greedy_lattice_score': fg, 'mass': lat.total,
             'bound_ms': (time.perf_counter() - t0) * 1000, **tag}]
    cache = precompute_scenario(new_r, downsample=1)
    rows.append({'method': 'incumbent before change', 'seed': 0, 'budget': 0, 'time_ms': 0.0,
                 **metrics(prev, new_r, ub, cache), **tag})

    def emit(method, goal, ms, seed=0, budget=0, assign=False, extra=None):
        goal = assign_goals(prev, goal) if assign else np.asarray(goal, float).reshape(-1, 3)
        _, _, sch_ok, layered, T, dsum, dmax = movement(prev, goal, new_r)
        rows.append({'method': method, 'seed': seed, 'budget': budget, 'time_ms': ms,
                     'sched_feasible': sch_ok, 'layered': layered, 'complete_s': T,
                     'dist_sum_m': dsum, 'dist_max_m': dmax, **metrics(goal, new_r, ub, cache),
                     **(extra or {}), **tag})

    emit('do nothing', prev, 0.0)
    t0 = time.perf_counter()
    emit('repair only', repair_incumbent(prev, new_r), (time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    g, gev, placed = connected_greedy(lat, m, rc, new.launch_position)
    emit('connected greedy re-placement', g, (time.perf_counter() - t0) * 1000, assign=True,
         extra={'evals': gev, 'n_placed': placed})
    for sd in range(seeds):
        s_ = 1000 * idx + sd
        for algo, name in (('de', 'DE WS-R'), ('cmaes', 'CMA-ES WS-R')):
            r = run_solve(new_r, algo, 'wsr', B_WSR, s_, selected('replan', algo, n), prev=prev)
            emit(name, r.positions, r.solve_time_ms, sd, B_WSR, extra={'evals': r.evals_used})
        r = run_solve(new_r, 'de', 'cold', B_INIT, s_, selected('initial', 'de', n))
        emit('DE scratch 4000', r.positions, r.solve_time_ms, sd, B_INIT, assign=True,
             extra={'evals': r.evals_used})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('block', choices=['initial', 'replan'])
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=15)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--ns', default='', help='restrict team sizes, e.g. 10 (smoke tests)')
    a = ap.parse_args()
    settings = [st for st in SETTINGS if not a.ns or str(st[0]) in a.ns.split(',')]
    idxs = range(IDX0, IDX0 + a.scenarios)
    cfg = {'settings': settings, 'scenarios': list(idxs), 'rc_frac': RC_FRAC, 'seeds': a.seeds,
           'lattice': {'step': STEP, 'nz': NZ}, 'selected': SELECTED, 'changes': CHANGES,
           'ls_rounds': LS_ROUNDS, 'ls_radius_m': LS_RADIUS, 'budget_init': B_INIT, 'budget_wsr': B_WSR,
           'relay_penalty': 'sum over MST edges of max(0, horizontal length - R_c), weight 100',
           'prereg': 'docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md'}
    if a.block == 'initial':
        rec = Recorder('r15_initial', cfg)
        tasks = [(i, n, L, f, w, a.seeds) for n, L in settings for i in idxs for f in RC_FRAC
                 for w in ['lattice'] + list(range(len(INIT_POP)))]
        fn = task_initial
    else:
        rec = Recorder('r15_replan', cfg)
        tasks = [(i, n, L, f, ci, a.seeds) for n, L in settings for i in idxs for f in RC_FRAC
                 for ci in range(len(CHANGES))]
        fn = task_replan
    tasks.sort(key=lambda t: -t[1])                 # largest teams first
    print(f'{a.block}: {len(tasks)} tasks', flush=True)
    run_parallel(fn, tasks, a.workers, rec, log_every=20)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
