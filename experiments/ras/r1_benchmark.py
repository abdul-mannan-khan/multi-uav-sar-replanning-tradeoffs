#!/usr/bin/env python3
"""
R1 - Budget-matched benchmark of the deployment optimisers (RAS manuscript).

Initial deployment: {DE, CMA-ES, PSO, GA} x {cold, coarse-to-fine} x budgets.
Replanning after a change to the incumbent deployment (the planner's own
DE-CF deployment at the largest budget): {DE, CMA-ES, PSO, GA} x
{cold, cf, ws, wsr} x budgets, for four change types (weather, new survivor
cluster, UAV loss, new no-fly zone). 'wsr' is the warm start with feasibility
repair (solvers.repair_incumbent). Long reference runs (DE and CMA-ES, cold,
REF_BUDGET evaluations) plus every other run define the best-known score per
(scenario, phase) used for normalisation. Positions of the incumbent and of the
replanning results are stored for the deconfliction study (R5).

Usage:
  python3 experiments/ras/r1_benchmark.py --workers 120
  python3 experiments/ras/r1_benchmark.py --quick     # smoke test
"""

import argparse
import time

import numpy as np

from common import Recorder, SETTINGS, make_scenario, run_parallel

from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.solvers import ALGOS, solve

INIT_BUDGETS = (500, 1000, 2000, 4000, 8000)
REPLAN_BUDGETS = (250, 500, 1000, 2000)
REF_BUDGET = 20000
PERTURBATIONS = ('weather', 'survivor', 'uav_loss', 'nfz')
INCUMBENT = ('de', 'cf', 4000)


def perturb(scen, incumbent, kind, rng):
    """Return (new_scenario, previous positions mapped to the new fleet, update)."""
    area = scen.grid_size[0] * scen.grid_resolution
    if kind == 'weather':
        cond = rng.choice([w for w in ('clear', 'windy', 'rainy', 'foggy') if w != scen.weather])
        upd = {'kind': 'weather', 'condition': str(cond)}
    elif kind == 'survivor':
        upd = {'kind': 'survivor', 'x': float(rng.uniform(0.1, 0.9) * area),
               'y': float(rng.uniform(0.1, 0.9) * area),
               'radius': float(rng.uniform(0.04, 0.08) * area), 'weight': 1.0}
    elif kind == 'uav_loss':
        upd = {'kind': 'uav_fault', 'uav': int(rng.integers(1, scen.n_uavs + 1)), 'action': 'lost'}
    else:   # nfz centred near a deployed UAV so the incumbent becomes infeasible
        k = int(rng.integers(scen.n_uavs))
        upd = {'kind': 'nfz', 'x': float(np.clip(incumbent[k, 0], 0, area)),
               'y': float(np.clip(incumbent[k, 1], 0, area)),
               'radius': float(rng.uniform(0.05, 0.1) * area)}
    new, active = apply_update(scen, upd)
    prev = incumbent if kind != 'uav_loss' else np.delete(incumbent, upd['uav'] - 1, axis=0)
    return new, prev, upd


def row(res, mode=None, positions=False, **kw):
    d = {'algo': res.algo, 'mode': mode or res.mode, 'budget': res.budget, 'score': res.score,
         'feasible': res.feasible, 'penalty': res.penalty, 'evals_used': res.evals_used,
         'time_ms': res.solve_time_ms, 'stage_evals': res.stage_evals}
    if positions:
        d['positions'] = np.round(res.positions, 2).tolist()
    d.update(kw)
    return d


def task(args):
    idx, n, area, budgets_i, budgets_r, ref_budget, perts, inc, algos, refs = args
    scen = make_scenario(idx, n, area)
    base = {'scenario': idx, 'n_uavs': n, 'area_m': area, 'terrain': scen.terrain_type,
            'weather': scen.weather, 'connectivity': bool(scen.connectivity_required)}
    rows = []
    for algo in algos:
        for mode in ('cold', 'cf'):
            for b in budgets_i:
                r = solve(scen, algo, mode, budget=b, seed=idx)
                rows.append(row(r, phase='initial', perturbation='none', **base))
    for algo in refs:
        r = solve(scen, algo, 'cold', budget=ref_budget, seed=idx + 7)
        rows.append(row(r, phase='initial', perturbation='none', reference=True, **base))
    # Incumbent: the planner's own deployment (DE-CF at the incumbent budget)
    inc_res = solve(scen, inc[0], inc[1], budget=inc[2], seed=idx)
    rows.append(row(inc_res, mode='incumbent', positions=True, phase='initial',
                    perturbation='none', **base))
    incumbent = inc_res.positions
    rng = np.random.default_rng(idx)
    for kind in perts:
        new, prev, upd = perturb(scen, incumbent, kind, rng)
        tag = dict(base, phase='replan', perturbation=kind, update=upd)
        rows.append({'phase': 'replan', 'perturbation': kind, 'mode': 'incumbent',
                     'algo': 'none', 'positions': np.round(prev, 2).tolist(),
                     'n_active': int(new.n_uavs), **base, 'update': upd})
        for algo in algos:
            for mode in ('cold', 'cf', 'ws', 'wsr'):
                for b in budgets_r:
                    r = solve(new, algo, mode if mode != 'wsr' else 'ws', budget=b,
                              prev_positions=prev, seed=idx, repair=(mode == 'wsr'))
                    rows.append(row(r, mode=mode, positions=(b == 500 and mode in ('ws', 'wsr')),
                                    **tag))
        for algo in refs:
            r = solve(new, algo, 'cold', budget=ref_budget, seed=idx + 7)
            rows.append(row(r, reference=True, **tag))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--settings', default='all', help="'all' or comma list of N, e.g. 3,5,10")
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--algos', default=','.join(ALGOS),
                    help='subset to (re-)run; the analysis lets a later file replace these algorithms')
    ap.add_argument('--no-ref', action='store_true', help='skip the long reference runs')
    a = ap.parse_args()
    algos = tuple(a.algos.split(','))
    refs = () if a.no_ref else ('de', 'cmaes')
    settings = SETTINGS if a.settings == 'all' else \
        [s for s in SETTINGS if s[0] in {int(x) for x in a.settings.split(',')}]
    n_scen = a.scenarios
    budgets_i, budgets_r, ref, perts, inc = INIT_BUDGETS, REPLAN_BUDGETS, REF_BUDGET, \
        PERTURBATIONS, INCUMBENT
    if a.quick:
        settings, n_scen = [(3, 1000.0)], 2
        budgets_i, budgets_r, ref, inc = (300, 500), (200, 500), 1000, ('de', 'cf', 500)
    cfg = {'settings': settings, 'scenarios': n_scen, 'init_budgets': budgets_i,
           'replan_budgets': budgets_r, 'ref_budget': ref, 'perturbations': perts,
           'incumbent': inc, 'algos': algos, 'refs': refs, 'accounting': 'count'}
    name = 'r1_benchmark' + ('' if set(algos) == set(ALGOS) else '_' + '_'.join(algos))
    rec = Recorder(name + ('_quick' if a.quick else ''), cfg)
    tasks = [(i, n, area, budgets_i, budgets_r, ref, perts, inc, algos, refs)
             for (n, area) in settings for i in range(n_scen)]
    tasks.sort(key=lambda t: -t[1])          # largest problems first: short pool tail
    t0 = time.time()
    run_parallel(task, tasks, a.workers, rec, log_every=5)
    rec.close()
    print(f'done in {time.time() - t0:.0f}s -> {rec.path}')


if __name__ == '__main__':
    main()
