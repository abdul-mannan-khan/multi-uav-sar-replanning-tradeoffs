#!/usr/bin/env python3
"""
R8 - Held-out confirmation of the two findings of the R3 ablation, on scenarios
never used before (base seed 2000; R1/R3 use 1000..1029, PPO training 10^7+).

  initial  DE and CMA-ES: cold, CF with coarse grid k=4 (paper default), and the
           two-stage variant on the fine grid (k=2, no fidelity change), share 0.3,
           budgets 1000 and 4000.
  replan   DE and CMA-ES WS-R at budget 500 with the default seeding (rho 0.6,
           sigma 0.03) and with the setting that the R3 ablation found best for DE
           (rho 1.0, sigma 0.01), four change types; DE cold as reference point.
  N in {10, 20, 50, 100}; 30 scenarios; normalisation by the best result of any run in
  this file plus long cold DE/CMA-ES references (20000 evaluations).

Usage: python3 experiments/ras/r8_heldout.py --workers 120
"""

import argparse
import time

import numpy as np

from common import AREA, Recorder, make_scenario, run_parallel
from r1_benchmark import INCUMBENT, perturb, row

from sar_coverage_planner.solvers import solve

BASE_SEED = 2000
NS = (10, 20, 50, 100)
INIT_BUDGETS = (1000, 4000)
REPLAN_BUDGET = 500
SEEDINGS = {'default': (0.6, 0.03), 'tuned': (1.0, 0.01)}
REF_BUDGET = 20000


def task(args):
    idx, n, ref = args
    scen = make_scenario(idx, n, AREA[n], base_seed=BASE_SEED)
    base = {'scenario': idx, 'n_uavs': n, 'area_m': AREA[n], 'base_seed': BASE_SEED}
    rows = []
    for algo in ('de', 'cmaes'):
        for b in INIT_BUDGETS:
            r = solve(scen, algo, 'cold', budget=b, seed=idx)
            rows.append(row(r, variant='cold', phase='initial', perturbation='none', **base))
            for ds in (4, 2):
                r = solve(scen, algo, 'cf', budget=b, seed=idx, coarse_ds=ds)
                rows.append(row(r, variant=f'cf_k{ds}', phase='initial', perturbation='none', **base))
        r = solve(scen, algo, 'cold', budget=ref, seed=idx + 7)
        rows.append(row(r, variant='reference', reference=True, phase='initial', perturbation='none', **base))
    inc = solve(scen, INCUMBENT[0], INCUMBENT[1], budget=INCUMBENT[2], seed=idx).positions
    rng = np.random.default_rng(idx)
    for kind in ('weather', 'survivor', 'uav_loss', 'nfz'):
        new, prev, upd = perturb(scen, inc, kind, rng)
        tag = dict(base, phase='replan', perturbation=kind)
        for algo in ('de', 'cmaes'):
            for name, (rho, sg) in SEEDINGS.items():
                r = solve(new, algo, 'ws', budget=REPLAN_BUDGET, prev_positions=prev, seed=idx,
                          repair=True, warm_fraction=rho, warm_sigma=sg)
                rows.append(row(r, mode='wsr', variant=name, **tag))
        r = solve(new, 'de', 'cold', budget=REPLAN_BUDGET, seed=idx)
        rows.append(row(r, variant='cold', **tag))
        for algo in ('de', 'cmaes'):
            r = solve(new, algo, 'cold', budget=ref, seed=idx + 7)
            rows.append(row(r, variant='reference', reference=True, **tag))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    ns, n_scen, ref = NS, a.scenarios, REF_BUDGET
    if a.quick:
        ns, n_scen, ref = (10,), 2, 1000
    rec = Recorder('r8_heldout' + ('_quick' if a.quick else ''),
                   {'base_seed': BASE_SEED, 'ns': ns, 'scenarios': n_scen, 'init_budgets': INIT_BUDGETS,
                    'replan_budget': REPLAN_BUDGET, 'seedings': SEEDINGS, 'ref_budget': ref,
                    'incumbent': INCUMBENT, 'accounting': 'count'})
    tasks = [(i, n, ref) for n in ns for i in range(n_scen)]
    tasks.sort(key=lambda t: -t[1])
    t0 = time.time()
    run_parallel(task, tasks, a.workers, rec, log_every=10)
    rec.close()
    print(f'done in {time.time() - t0:.0f}s -> {rec.path}')


if __name__ == '__main__':
    main()
