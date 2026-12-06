#!/usr/bin/env python3
"""
R17: CFDE anytime traces, to restore the earlier finite-time quality bound (Corollary 1) and the gap-decay rate
(Remark, lambda) on current data. For every R9/R11 test scenario (30 per setting, N = 3..100) CFDE (DE, mode 'cf',
selected initial settings as used by R9) is run with trace=True; each row stores the anytime trace
(evaluations, seconds, best admissible score) and the stage boundary (stage_evals['coarse']). Only the second-stage
(search-grid) part of a trace is comparable with the normaliser; the analysis uses that part.

  python3 r17_cfde_traces.py --workers 180 [--scenarios 30]
"""
import argparse

from common import AREA, Recorder, make_scenario, run_parallel
from r9_revision import TEST_SEED, params_for
from r15_connected import selected          # reads r9_selected_before_r13.json (the settings R9 used)

from sar_coverage_planner.solvers import solve

SETTINGS = sorted(AREA.items())
RUNS = ((4000, 10), (16000, 5))          # (budget, seeds)


def task(args):
    idx, n, area, budget, sd = args
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    p = params_for('de', selected('initial', 'de', n), 3 * n)
    p['trace'] = True
    r = solve(scen, 'de', 'cf', budget=budget, seed=1000 * idx + sd, params=p)
    return [{'scenario': idx, 'n_uavs': n, 'area_m': area, 'budget': budget, 'seed': sd, 'score': r.score,
             'feasible': r.feasible, 'time_ms': r.solve_time_ms, 'evals_used': r.evals_used,
             'coarse_evals': int(r.stage_evals.get('coarse', 0)),
             'trace': [(int(e), round(t, 3), s) for e, t, s in r.trace]}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--scenarios', type=int, default=30)
    a = ap.parse_args()
    rec = Recorder('r17_cfde_traces', {'settings': SETTINGS, 'runs': RUNS, 'scenarios': a.scenarios,
                                       'selected': 'r9_selected_before_r13.json via r9_revision.selected',
                                       'test_seed': TEST_SEED,
                                       'purpose': 'restore T-ASE Corollary 1 / decay rate on current data'})
    tasks = [(i, n, L, b, sd) for n, L in SETTINGS for i in range(a.scenarios) for b, ns in RUNS for sd in range(ns)]
    tasks.sort(key=lambda t: -t[1] * t[3])        # longest first
    run_parallel(task, tasks, a.workers, rec)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
