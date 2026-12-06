#!/usr/bin/env python3
"""
R18 - IEEE Access resubmission experiments (Access-2026-50972, reviews of 29 Nov 2026).
Pre-registered in docs/preregistrations/ACCESS_R18_PREREGISTRATION.md before any run. Same test scenarios, change scripts,
incumbents, execution-in-the-loop and metrics as R13 (`task_replan`), so R13 and R18 rows pool.

  replan  movement-aware methods the reviewers asked for (R1-M2/M3, R3-M3), N in {5, 20, 100},
          30 test scenarios x 7 changes x 3 incumbents:
            * Lloyd / Voronoi coverage control (Cortes et al. 2004), survivor-density weighted, from the
              repaired incumbent: 1 step, 5 steps, converged (<= 100 steps, move < 1 m);
            * DE WS-R 4000 with a movement cost: maximise C(x) * (1 - lam/100 * D_km(x)), lam in
              {0, 1, 3, 10, 30} % of coverage per team-km (lam = 0 reproduces R13 'de-wsr 4000');
            * DE WS-R 4000 maximising coverage integrated over the 300 s window including straight
              transits at 12 m/s (R1-M3: "optimise the quantity you define in III-D");
            * reproduction checks: do nothing, repair only, greedy re-placement + LS, RCG 120, RCG 360.
  sens    sensitivity (R1-M7, R3-M8): N = 20, greedy+LS incumbent, 30 scenarios x 7 changes, under
          detection-model variants (P_base 0.6; attenuation x0.5 / x2; half-angle 20 / 40 deg; prior
          flattened 50 % towards uniform) and binding constraints (energy reach radius 0.6 x side;
          relay range 0.4 x side with connectivity required in every scenario).
  tune    DE (pop x F x CR) and L-SHADE (initial population x memory) for N in {20, 50, 100} at 4000 and
          20000 evaluations on the TUNING scenarios (R3-M6).
  test    the selected tune configurations on the 30 test scenarios, 5 seeds, plus greedy and greedy+LS.

Usage: python3 experiments/ras/r18_access_rev.py {replan|sens|tune|test} --workers 124 [--quick]
"""

import argparse
import copy
import json
import time

import numpy as np
from scipy.spatial import cKDTree

from common import AREA, Recorder, make_scenario, run_parallel
from r9_revision import TEST_SEED, TUNE_SEED, WINDOW, make_change, params_for, selected
from r11_revision import CHANGES, eff_cov, lattice
from r13_revision import LS_R, SPEED, execute, integrated, local_search

import sar_coverage_planner.baselines_ras as BR
import sar_coverage_planner.sensor_model as SM
from sar_coverage_planner.baselines_ras import _admissible_points, assign_goals
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import repair_incumbent, solve

LAMS = (0.0, 1.0, 3.0, 10.0, 30.0)
INT_STEP_S = 30.0
BASE = {'P_BASE': SM.P_BASE, 'ALPHA': SM.ALPHA_ATTENUATION, 'TAN': float(SM._TAN_HALF_ANGLE)}


# ================================================================ objectives
def movement_cost_obj(prev, scen, lam):
    """C(x) * (1 - lam/100 * D_km): lam % of coverage given up per km flown by the team."""
    prev = np.asarray(prev, float)

    def f(pos, cache):
        d_km = float(np.linalg.norm(pos - prev, axis=1).sum()) / 1000.0
        return compute_coverage_score(pos, scen, cache=cache) * max(0.0, 1.0 - lam / 100.0 * d_km)
    return f


def integrated_obj(prev, scen):
    """Effective coverage (UAVs inside declared zones count zero) averaged over WINDOW s while the
    team flies straight to the goal at SPEED, sampled every INT_STEP_S s."""
    prev = np.asarray(prev, float)
    ts = np.arange(0.0, WINDOW + 1e-9, INT_STEP_S)

    def f(pos, cache):
        d = np.maximum(np.linalg.norm(pos - prev, axis=1), 1e-9)
        return float(np.mean([eff_cov(prev + (pos - prev) * np.clip(t * SPEED / d, 0, 1)[:, None], scen, cache)
                              for t in ts]))
    return f


# ================================================================ Lloyd / Voronoi coverage control
def lloyd(lat, start, scen, max_iter, tol_m=1.0):
    """Density-weighted Lloyd iteration (Cortes et al. 2004) in the horizontal plane: each UAV moves
    to the survivor-weighted centroid of its Voronoi cell; altitudes are kept. The result is projected
    out of no-fly zones with the same repair as WS-R. Returns (goal, iterations)."""
    c = lat.c
    cells = np.column_stack([c.cell_x.ravel(), c.cell_y.ravel()])
    w = c.survivor_weighted.ravel()
    pos = np.array(start, float)
    k = 0
    for k in range(1, max_iter + 1):
        _, lab = cKDTree(pos[:, :2]).query(cells)
        m = np.bincount(lab, w, len(pos))
        cx = np.bincount(lab, w * cells[:, 0], len(pos))
        cy = np.bincount(lab, w * cells[:, 1], len(pos))
        has = m > 0
        new = pos[:, :2].copy()
        new[has] = np.column_stack([cx[has] / m[has], cy[has] / m[has]])
        step = np.linalg.norm(new - pos[:, :2], axis=1).max()
        pos[:, :2] = new
        if step < tol_m:
            break
    return repair_incumbent(pos, scen), k


# ================================================================ shared replanning harness
def _incumbent(scen, lat0, n, inc_name, idx):
    if inc_name == 'greedy':
        return lat0.greedy(n)[0]
    if inc_name == 'greedy+ls':
        return local_search(lat0, lat0.greedy(n)[0], rounds=3)[0]
    return solve(scen, 'de', 'cf', 4000, seed=idx, params=params_for('de', selected('initial', 'de', n), 3 * n)).positions


def _harness(new, prev, tag, rows):
    cache = precompute_scenario(new, downsample=1)
    lat = lattice(new)
    t0 = time.perf_counter()
    gre, gev = lat.greedy(new.n_uavs)
    g_ms = (time.perf_counter() - t0) * 1000
    ub, _ = lat.upper_bound(gre, new.n_uavs)
    rows.append({'bound': True, 'upper_bound': ub, 'mass': lat.total, **tag})

    def emit(method, goal, ms, ops, seed=0, extra=None, assign=True):
        goal = assign_goals(prev, goal) if assign else np.asarray(goal, float)
        ex_goal, ok, layered, T, dsum, dmax, trajs, delays = execute(prev, goal, new, cache, ms / 1000.0)
        rows.append({'method': method, 'seed': seed, 'time_ms': ms, 'fp_ops': ops,
                     'eff_plan': eff_cov(goal, new, cache), 'eff': eff_cov(ex_goal, new, cache),
                     'feasible': bool(check_constraints(ex_goal, new)[0]), 'sched_ok': ok, 'layered': layered,
                     'complete_s': T, 'dist_sum_m': dsum, 'dist_max_m': dmax,
                     'int_eff_300s': integrated(new, trajs, delays, cache), **(extra or {}), **tag})
    return lat, cache, gre, gev, g_ms, emit


def _common_methods(lat, prev, new, gre, gev, g_ms, emit, rcg=(120.0, 360.0)):
    emit('do nothing', prev, 0.0, 0, assign=False)
    t0 = time.perf_counter()
    rep = repair_incumbent(prev, new)
    rep_ms = (time.perf_counter() - t0) * 1000
    emit('repair only', rep, rep_ms, 0, assign=False)
    t0 = time.perf_counter()
    gls, _, lops = local_search(lat, assign_goals(prev, gre), rounds=1)
    emit('greedy re-placement + LS', gls, g_ms + (time.perf_counter() - t0) * 1000, gev + lops)
    for r_ in rcg:
        t0 = time.perf_counter()
        goal, ev, _ = lat.reach_greedy(prev, r_, local_rounds=1, ls_radius_m=LS_R)
        emit(f'RCG {int(r_)}', goal, (time.perf_counter() - t0) * 1000, ev + new.n_uavs ** 2, assign=False)
    for name, it in (('lloyd 1', 1), ('lloyd 5', 5), ('lloyd conv', 100)):
        t0 = time.perf_counter()
        goal, k = lloyd(lat, rep, new, it)
        emit(name, goal, rep_ms + (time.perf_counter() - t0) * 1000, k, extra={'iters': k}, assign=False)
    return rep


def _wsr(new, prev, n, s_, objective_fn=None, budget=4000):
    cfg = selected('replan', 'de', n)
    kw = {}
    if 'rho' in cfg:
        kw['warm_fraction'], kw['warm_sigma'] = cfg['rho'], cfg['sigma']
    cell = 10.0 if AREA[n] <= 1000 else 20.0
    return solve(new, 'de', 'ws', budget=budget, prev_positions=prev, seed=s_, repair=True,
                 params=params_for('de', cfg, 3 * n), search_cell_m=cell, objective_fn=objective_fn, **kw)


# ================================================================ replan
def task_replan(args):
    idx, n, seeds, inc_name = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    inc = _incumbent(scen, lattice(scen), n, inc_name, idx)
    rows = []
    for ci, kind in enumerate(CHANGES):
        rng = np.random.default_rng(10 * idx + ci + 1)          # identical to R13
        new, prev, upd, lost = make_change(scen, inc, kind, rng)
        tag = {'scenario': idx, 'n_uavs': n, 'incumbent': inc_name, 'change': kind}
        lat, cache, gre, gev, g_ms, emit = _harness(new, prev, tag, rows)
        _common_methods(lat, prev, new, gre, gev, g_ms, emit)
        for sd in range(seeds):
            s_ = 1000 * idx + sd                                 # identical to R13
            for lam in LAMS:
                r = _wsr(new, prev, n, s_, None if lam == 0 else movement_cost_obj(prev, new, lam))
                emit(f'de-wsr 4000 lam{lam:g}', r.positions, r.solve_time_ms, r.evals_used * n, sd,
                     extra={'lam': lam}, assign=False)
            r = _wsr(new, prev, n, s_, integrated_obj(prev, new))
            emit('de-wsr 4000 int', r.positions, r.solve_time_ms, r.evals_used * n, sd, assign=False)
    return rows


# ================================================================ sensitivity
SENS = ['base', 'p_base_0.6', 'alpha_x0.5', 'alpha_x2', 'half_20', 'half_40', 'prior_flat', 'battery_tight',
        'relay_tight']


def apply_variant(v):
    """Module constants are reset for every task: pool workers are reused across tasks."""
    SM.P_BASE = BR.P_BASE = BASE['P_BASE'] * (0.6 / 0.95 if v == 'p_base_0.6' else 1.0)
    SM.ALPHA_ATTENUATION = BASE['ALPHA'] * {'alpha_x0.5': 0.5, 'alpha_x2': 2.0}.get(v, 1.0)
    tan = {'half_20': np.tan(np.radians(20.0)), 'half_40': np.tan(np.radians(40.0))}.get(v, BASE['TAN'])
    SM._TAN_HALF_ANGLE = BR.TAN30 = float(tan)


def variant_scenario(scen, v):
    s = copy.deepcopy(scen)
    side = s.grid_size[0] * s.grid_resolution
    if v == 'prior_flat':
        m = np.asarray(s.survivor_map, float)
        s.survivor_map = 0.5 * m + 0.5 * m.mean()
    elif v == 'battery_tight':      # energy reserve reached at 0.6 x side from the launch point
        s.battery_wh = s.cruise_power_w * 2.0 * 0.6 * side / (max(s.transit_speed_ms, 1.0) * 3600.0) / 0.85
    elif v == 'relay_tight':
        s.connectivity_required, s.max_separation_m = True, 0.4 * side
    return s


def task_sens(args):
    idx, v, seeds = args
    n, inc_name = 20, 'greedy+ls'
    apply_variant(v)
    scen = variant_scenario(make_scenario(idx, n, AREA[n], base_seed=TEST_SEED), v)
    lat0 = lattice(scen)
    inc = _incumbent(scen, lat0, n, inc_name, idx)
    rows = [{'binding': True, 'variant': v, 'scenario': idx, 'n_uavs': n,
             'admissible_frac': float(_admissible_points(lat0.cand, scen).mean()),
             'unconstrained_greedy_feasible': bool(check_constraints(lat0.greedy(n, respect_constraints=False)[0],
                                                                     scen)[0])}]
    for ci, kind in enumerate(CHANGES):
        rng = np.random.default_rng(10 * idx + ci + 1)
        new, prev, upd, lost = make_change(scen, inc, kind, rng)
        tag = {'scenario': idx, 'n_uavs': n, 'incumbent': inc_name, 'change': kind, 'variant': v}
        lat, cache, gre, gev, g_ms, emit = _harness(new, prev, tag, rows)
        _common_methods(lat, prev, new, gre, gev, g_ms, emit)
        for sd in range(seeds):
            s_ = 1000 * idx + sd
            r = _wsr(new, prev, n, s_)
            emit('de-wsr 4000', r.positions, r.solve_time_ms, r.evals_used * n, sd, assign=False)
            r = solve(new, 'de', 'cold', budget=4000, seed=s_, params=params_for('de', selected('initial', 'de', n), 3 * n),
                      search_cell_m=20.0)
            emit('de restart 4000', r.positions, r.solve_time_ms, r.evals_used * n, sd)
    apply_variant('base')
    return rows


# ================================================================ tuning for large teams
DE_GRID = [{'pop': p, 'F': F, 'CR': CR} for p in (20, 50, 100) for F in ((0.5, 1.0), 0.5, 0.8)
           for CR in (0.3, 0.7, 0.9)]
LSHADE_GRID = [{'np_init_mult': m, 'h_mem': h} for m in (5.0, 10.0, 18.0) for h in (6, 20)]
TUNE_NS, TUNE_BUDGETS = (20, 50, 100), (4000, 20000)


def _run_cfg(scen, algo, cfg, budget, seed):
    params = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()}
    n = scen.n_uavs
    return solve(scen, algo, 'cold', budget=budget, seed=seed, params=params,
                 search_cell_m=10.0 if AREA[n] <= 1000 else 20.0)


def task_tune(args):
    idx, n, algo, ci, budget, seeds = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TUNE_SEED)
    cfg = (DE_GRID if algo == 'de' else LSHADE_GRID)[ci]
    rows = []
    for sd in range(seeds):
        r = _run_cfg(scen, algo, cfg, budget, 100 * idx + sd)
        rows.append({'scenario': idx, 'n_uavs': n, 'algo': algo, 'cfg_id': ci, 'budget': budget, 'seed': sd,
                     'cfg': {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
                     'score': r.score, 'feasible': r.feasible, 'time_ms': r.solve_time_ms})
    return rows


def select_tuned(path):
    """Best configuration per (algo, N, budget): highest mean score / per-scenario best, feasible only."""
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if not r.get('_meta')]
    best_sc = {}
    for r in rows:
        k = (r['n_uavs'], r['budget'], r['scenario'])
        if r['feasible']:
            best_sc[k] = max(best_sc.get(k, 0.0), r['score'])
    agg = {}
    for r in rows:
        k = (r['algo'], r['n_uavs'], r['budget'], r['cfg_id'])
        b = best_sc.get((r['n_uavs'], r['budget'], r['scenario']), 0.0)
        agg.setdefault(k, []).append(100 * r['score'] / b if (r['feasible'] and b > 0) else 0.0)
    sel = {}
    for (algo, n, b, ci), v in agg.items():
        key = f'{algo}|{n}|{b}'
        if key not in sel or np.mean(v) > sel[key]['mean']:
            sel[key] = {'cfg_id': ci, 'mean': float(np.mean(v)),
                        'cfg': (DE_GRID if algo == 'de' else LSHADE_GRID)[ci]}
    return sel


def task_test(args):
    idx, n, seeds, sel = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    lat = lattice(scen)
    rows = []
    t0 = time.perf_counter()
    g, _ = lat.greedy(n)
    rows.append({'scenario': idx, 'n_uavs': n, 'algo': 'greedy', 'budget': 0, 'seed': 0,
                 'score': float(compute_coverage_score(g, scen)), 'feasible': bool(check_constraints(g, scen)[0]),
                 'time_ms': (time.perf_counter() - t0) * 1000})
    t0 = time.perf_counter()
    gl = local_search(lat, g, rounds=3)[0]
    rows.append({'scenario': idx, 'n_uavs': n, 'algo': 'greedy+ls', 'budget': 0, 'seed': 0,
                 'score': float(compute_coverage_score(gl, scen)), 'feasible': bool(check_constraints(gl, scen)[0]),
                 'time_ms': (time.perf_counter() - t0) * 1000})
    for key, s in sel.items():
        algo, nn, b = key.split('|')
        if int(nn) != n:
            continue
        for sd in range(seeds):
            r = _run_cfg(scen, algo, s['cfg'], int(b), 1000 * idx + sd)
            rows.append({'scenario': idx, 'n_uavs': n, 'algo': algo, 'budget': int(b), 'seed': sd,
                         'cfg_id': s['cfg_id'], 'score': r.score, 'feasible': r.feasible, 'time_ms': r.solve_time_ms})
    return rows


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['replan', 'sens', 'tune', 'test'])
    ap.add_argument('--workers', type=int, default=124)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--tune-file', default=None)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    q = '_quick' if a.quick else ''
    sc = 1 if a.quick else a.scenarios
    if a.cmd == 'replan':
        seeds = 1 if a.quick else a.seeds
        ns = (5,) if a.quick else (5, 20, 100)
        incs = ('greedy',) if a.quick else ('greedy', 'greedy+ls', 'de')
        rec = Recorder('r18_replan' + q, {'lams_pct_per_km': list(LAMS), 'int_step_s': INT_STEP_S, 'seeds': seeds,
                                          'changes': list(CHANGES), 'note': 'R13 harness; prereg docs/preregistrations/ACCESS_R18_PREREGISTRATION.md'})
        tasks = [(i, n, seeds, inc) for n in ns for i in range(sc) for inc in incs]
        fn = task_replan
    elif a.cmd == 'sens':
        seeds = 1 if a.quick else 3
        vs = ('base', 'battery_tight') if a.quick else SENS
        rec = Recorder('r18_sens' + q, {'variants': list(vs), 'seeds': seeds, 'n': 20, 'incumbent': 'greedy+ls'})
        tasks = [(i, v, seeds) for v in vs for i in range(sc)]
        fn = task_sens
    elif a.cmd == 'tune':
        seeds = 1 if a.quick else 2
        nt = 1 if a.quick else 10
        ns = (20,) if a.quick else TUNE_NS
        bs = (4000,) if a.quick else TUNE_BUDGETS
        rec = Recorder('r18_tune' + q, {'de_grid': DE_GRID, 'lshade_grid': LSHADE_GRID, 'ns': list(ns),
                                        'budgets': list(bs), 'seeds': seeds, 'tune_scenarios': nt})
        grids = [('de', len(DE_GRID)), ('lshade', len(LSHADE_GRID))]
        if a.quick:
            grids = [('de', 1), ('lshade', 1)]
        tasks = [(i, n, algo, ci, b, seeds) for n in ns for b in bs for algo, k in grids for ci in range(k)
                 for i in range(nt)]
        fn = task_tune
    else:
        sel = select_tuned(a.tune_file)
        seeds = 1 if a.quick else a.seeds
        ns = (20,) if a.quick else TUNE_NS
        rec = Recorder('r18_test' + q, {'selected': sel, 'tune_file': a.tune_file, 'seeds': seeds})
        tasks = [(i, n, seeds, sel) for n in ns for i in range(sc)]
        fn = task_test
    tasks.sort(key=lambda t: -t[1] if isinstance(t[1], int) else 0)
    run_parallel(fn, tasks, a.workers, rec, log_every=20)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
