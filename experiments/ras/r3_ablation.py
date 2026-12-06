#!/usr/bin/env python3
"""
R3 - Ablations of the coarse-to-fine and warm-start mechanisms (DE).

cf   coarse budget share x coarse grid factor, at two budgets, N in {5, 20, 50}
ws   warm fraction x perturbation sigma at budget 500, four change types, N in {5, 20}

Usage:
  python3 experiments/ras/r3_ablation.py --workers 120
"""

import argparse
import time

import numpy as np

from common import AREA, Recorder, make_scenario, run_parallel
from r1_benchmark import INCUMBENT, perturb, row

from sar_coverage_planner.solvers import solve

CF_SHARES = (0.1, 0.2, 0.3, 0.5, 0.7)
CF_DS = (2, 4, 5, 10)            # 50x50 (no fidelity change), 25x25, 20x20, 10x10
CF_BUDGETS = (1000, 4000)
CF_N = (5, 20, 50)
WS_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
WS_SIGMAS = (0.01, 0.03, 0.1)
WS_BUDGET = 500
WS_N = (5, 20)
PERTS = ('weather', 'survivor', 'uav_loss', 'nfz')


def task_cf(args):
    idx, n, shares, dss, budgets = args
    scen = make_scenario(idx, n, AREA[n])
    base = {'scenario': idx, 'n_uavs': n, 'area_m': AREA[n], 'study': 'cf', 'phase': 'initial'}
    rows = []
    for b in budgets:
        r = solve(scen, 'de', 'cold', budget=b, seed=idx)
        rows.append(row(r, coarse_share=0.0, coarse_ds=2, **base))
        for share in shares:
            for ds in dss:
                r = solve(scen, 'de', 'cf', budget=b, seed=idx, coarse_share=share, coarse_ds=ds)
                rows.append(row(r, coarse_share=share, coarse_ds=ds, **base))
    return rows


def task_ws(args):
    idx, n, fracs, sigmas, budget = args
    scen = make_scenario(idx, n, AREA[n])
    inc = solve(scen, INCUMBENT[0], INCUMBENT[1], budget=INCUMBENT[2], seed=idx).positions
    rng = np.random.default_rng(idx)
    rows = []
    for kind in PERTS:
        new, prev, upd = perturb(scen, inc, kind, rng)
        base = {'scenario': idx, 'n_uavs': n, 'area_m': AREA[n], 'study': 'ws',
                'phase': 'replan', 'perturbation': kind}
        for f in fracs:
            for sg in sigmas:
                for repair in (False, True):
                    r = solve(new, 'de', 'ws', budget=budget, prev_positions=prev, seed=idx,
                              warm_fraction=f, warm_sigma=sg, repair=repair)
                    rows.append(row(r, mode='wsr' if repair else 'ws', warm_fraction=f,
                                    warm_sigma=sg, **base))
        r = solve(new, 'de', 'cold', budget=budget, seed=idx)
        rows.append(row(r, warm_fraction=0.0, warm_sigma=0.0, **base))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    shares, dss, cfb, cfn = CF_SHARES, CF_DS, CF_BUDGETS, CF_N
    fracs, sigmas, wsb, wsn, n_scen = WS_FRACTIONS, WS_SIGMAS, WS_BUDGET, WS_N, a.scenarios
    if a.quick:
        shares, dss, cfb, cfn, fracs, sigmas, wsb, wsn, n_scen = \
            (0.3,), (4,), (300,), (5,), (0.6,), (0.03,), 200, (5,), 2
    cfg = {'cf_shares': shares, 'cf_ds': dss, 'cf_budgets': cfb, 'cf_n': cfn,
           'ws_fractions': fracs, 'ws_sigmas': sigmas, 'ws_budget': wsb, 'ws_n': wsn,
           'scenarios': n_scen, 'incumbent': INCUMBENT, 'accounting': 'count'}
    rec = Recorder('r3_ablation' + ('_quick' if a.quick else ''), cfg)
    t0 = time.time()
    tasks = [(i, n, shares, dss, cfb) for n in cfn for i in range(n_scen)]
    tasks.sort(key=lambda t: -t[1])
    run_parallel(task_cf, tasks, a.workers, rec, log_every=10)
    tasks = [(i, n, fracs, sigmas, wsb) for n in wsn for i in range(n_scen)]
    tasks.sort(key=lambda t: -t[1])
    run_parallel(task_ws, tasks, a.workers, rec, log_every=10)
    rec.close()
    print(f'done in {time.time() - t0:.0f}s -> {rec.path}')


if __name__ == '__main__':
    main()
