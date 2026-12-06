#!/usr/bin/env python3
"""
R11 - Revision experiments after the second blind review (RAS manuscript).

Changes relative to R9, each answering a panel point:
  * One fixed candidate lattice in every setting (every 2nd cell, 16 altitudes = 50 x 50 x 16), and
    ONE normaliser per scenario that does not depend on the methods compared: the Nemhauser bound
    evaluated at the greedy deployment (Section 4.4 of the manuscript).
  * Goal assignment: every replanner's goals are matched to the UAVs by minimum total 3-D
    distance (Hungarian) before movement is measured.
  * Reach-constrained greedy replanning (RCG): each UAV may only move within a reach radius
    (or stay); partition-matroid greedy + block-coordinate local search; certified by the
    per-UAV bound.
  * Effective coverage: a UAV inside a declared no-fly zone contributes nothing, both for the
    final deployment and while the team flies; admissibility is reported separately.
  * Weather is no longer a replanning change (it rescales the objective uniformly: a null test).
  * Anytime curves to 1e5 evaluations (evaluations and wall time), diagonal CMA-ES, IPOP with
    budget-aware restarts, repair decoding for the population methods.

  greedy    initial deployment: greedy, greedy + block-coordinate local search, greedy + DE-WS-R
            (1000, 4000; 10 seeds), fixed bound; all 8 test settings, 30 scenarios.
  anytime   N in {10 (1 km), 20, 50, 100 (2 km)}, 10 scenarios, 3 seeds, budget 1e5, traces.
  replan    N in {5, 20, 100}, 30 scenarios, incumbents greedy and DE-TS, 7 changes, 10 seeds.
  sequence  nine-event scripts, N in {10, 20, 50}, 30 scenarios, 5 seeds, greedy initial deployment.

Usage: python3 experiments/ras/r11_revision.py {greedy|anytime|replan|sequence} --workers 120
"""

import argparse
import time

import numpy as np

from common import AREA, Recorder, make_scenario, run_parallel
from r9_revision import (DT, TEST_SEED, WINDOW, make_change, movement, params_for, run_solve,
                         selected)

from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.baselines_ras import CoverageLattice, assign_goals
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import solve

STEP, NZ = 2, 16
REACH = (120.0, 360.0, float('inf'))            # 10 s, 30 s at 12 m/s; unbounded
LS_ROUNDS, LS_RADIUS = 1, 150.0
CHANGES = ('survivor_near', 'survivor_far', 'uav_loss_random', 'uav_loss_max', 'double_loss',
           'nfz_on_uav', 'nfz_random')


def lattice(scen):
    return CoverageLattice(scen, step=STEP, nz=NZ)


def eff_cov(pos, scen, cache=None):
    """Coverage of the UAVs outside every declared no-fly zone."""
    p = np.asarray(pos, float).reshape(-1, 3)
    keep = np.ones(len(p), bool)
    for cx, cy, r in scen.no_fly_zones:
        keep &= np.hypot(p[:, 0] - cx, p[:, 1] - cy) >= r
    return float(compute_coverage_score(p[keep], scen, cache=cache)) if keep.any() else 0.0


def integrated_eff(scen, trajs, delays, cache):
    vals = []
    for t in np.arange(0.0, WINDOW + 1e-9, 10.0):
        k = int(round(t / DT))
        pos = np.array([tr[int(np.clip(k - d, 0, len(tr) - 1))] for tr, d in zip(trajs, delays)])
        vals.append(eff_cov(pos, scen, cache))
    return float(np.mean(vals))


# ================================================================ greedy (initial deployment)
def task_greedy(args):
    idx, n, area, seeds, budgets = args
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    base = {'scenario': idx, 'n_uavs': n, 'area_m': area}
    lat = lattice(scen)
    t0 = time.perf_counter()
    g, gev = lat.greedy(n)
    gms = (time.perf_counter() - t0) * 1000
    ub, fg = lat.upper_bound(g, n)
    rows = [{'bound': True, 'upper_bound': ub, 'greedy_lattice_score': fg, 'mass': lat.total,
             'lattice': {'step': STEP, 'nz': NZ, 'n_cand': len(lat.cand)}, **base},
            {'algo': 'greedy', 'mode': 'lattice', 'seed': 0, 'score': compute_coverage_score(g, scen),
             'feasible': bool(check_constraints(g, scen)[0]), 'time_ms': gms, 'evals_used': gev, **base}]
    # greedy + block-coordinate local search from the greedy deployment
    t0 = time.perf_counter()
    gl, lev, st = _local_search_only(lat, g)
    rows.append({'algo': 'greedy+bca', 'mode': 'lattice', 'seed': 0, 'score': compute_coverage_score(gl, scen),
                 'feasible': bool(check_constraints(gl, scen)[0]),
                 'time_ms': gms + (time.perf_counter() - t0) * 1000, 'evals_used': gev + lev, **st, **base})
    cfg = selected('replan', 'de', n)
    for b in budgets:
        for sd in range(seeds):
            r = run_solve(scen, 'de', 'wsr', b, 1000 * idx + sd, cfg, prev=g)
            rows.append({'algo': 'greedy+dewsr', 'mode': 'wsr', 'budget': b, 'seed': sd, 'score': r.score,
                         'feasible': r.feasible, 'time_ms': gms + r.solve_time_ms, 'evals_used': r.evals_used,
                         **base})
    return rows


def _local_search_only(lat, g, rounds=3):
    """Block-coordinate local search from deployment g (each UAV: best lattice point within
    LS_RADIUS of its current point, others fixed), until no UAV improves or `rounds` passes."""
    from sar_coverage_planner.baselines_ras import _admissible_points, _pair_ok
    from scipy.spatial import cKDTree
    goal = np.array(g, float)
    ok = _admissible_points(lat.cand, lat.s)
    tree = cKDTree(lat.cand[:, :2])
    evals, moves = 0, 0
    for _ in range(rounds):
        improved = False
        for u in range(len(goal)):
            others = np.delete(goal, u, 0)
            d_o = lat.detection_map(others)
            best, best_q = lat.gain(goal[u], d_o), None
            for i in tree.query_ball_point(goal[u, :2], LS_RADIUS):
                if not ok[i]:
                    continue
                gq = lat.gain(lat.cand[i], d_o)
                evals += 1
                if gq > best + 1e-9 and _pair_ok(lat.cand[i], others, lat.s):
                    best, best_q = gq, lat.cand[i]
            if best_q is not None:
                goal[u] = best_q
                moves += 1
                improved = True
        if not improved:
            break
    return goal, evals, {'ls_moves': moves}


# ================================================================ anytime
ANY_METHODS = [('de', {}), ('cmaes', {}), ('sepcma', {}), ('ipop', {'run_iters': 400}),
               ('de', {'repair_decode': True}), ('cmaes', {'repair_decode': True})]


def task_anytime(args):
    idx, n, area, seed, budget, mi = args
    algo, extra = ANY_METHODS[mi]
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    src = 'cmaes' if algo == 'sepcma' else algo
    cfg = selected('initial', src, n) if src in ('de', 'cmaes', 'ipop') else {}
    p = params_for(src, cfg, 3 * n)
    if algo == 'sepcma':
        p.pop('pop', None)                              # default population for the diagonal variant
    p.update(extra)
    p['trace'] = True
    r = solve(scen, algo, 'cold', budget=budget, seed=1000 * idx + seed, params=p)
    return [{'scenario': idx, 'n_uavs': n, 'area_m': area, 'algo': algo, 'variant': mi,
             'repair_decode': bool(extra.get('repair_decode')), 'seed': seed, 'budget': budget,
             'score': r.score, 'feasible': r.feasible, 'time_ms': r.solve_time_ms, 'evals_used': r.evals_used,
             'trace': [(int(e), round(t, 3), s) for e, t, s in r.trace]}]


# ================================================================ replan
def _stoch(new, prev, algo, budget, seed, n):
    cfg = selected('replan', algo, n)
    return run_solve(new, algo, 'wsr', budget, seed, cfg, prev=prev)


def task_replan(args):
    idx, n, seeds, inc_name = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    if inc_name == 'greedy':
        inc, _ = lattice(scen).greedy(n)
    else:
        inc = solve(scen, 'de', 'cf', 4000, seed=idx, params=params_for('de', selected('initial', 'de', n), 3 * n)).positions
    rows = []
    for ci, kind in enumerate(CHANGES):
        rng = np.random.default_rng(10 * idx + ci + 1)
        new, prev, upd, lost = make_change(scen, inc, kind, rng)
        cache = precompute_scenario(new, downsample=1)
        lat = lattice(new)
        tag = {'scenario': idx, 'n_uavs': n, 'incumbent': inc_name, 'change': kind, 'update': upd}
        t0 = time.perf_counter()
        gre, gev = lat.greedy(new.n_uavs)
        g_ms = (time.perf_counter() - t0) * 1000
        ub, _ = lat.upper_bound(gre, new.n_uavs)
        rows.append({'bound': True, 'upper_bound': ub, 'mass': lat.total, **tag})

        def emit(method, goal, ms, seed=0, extra=None, assign=True):
            goal = assign_goals(prev, goal) if assign else goal
            trajs, delays, ok, layered, T, dsum, dmax = movement(prev, goal, new)
            rows.append({'method': method, 'seed': seed, 'time_ms': ms,
                         'score': float(compute_coverage_score(goal, new)), 'eff': eff_cov(goal, new, cache),
                         'feasible': bool(check_constraints(goal, new)[0]), 'sched_feasible': ok,
                         'layered': layered, 'complete_s': T, 'dist_sum_m': dsum, 'dist_max_m': dmax,
                         'int_eff_300s': integrated_eff(new, trajs, delays, cache), **(extra or {}), **tag})
            return goal

        emit('do nothing', prev, 0.0, assign=False)
        from sar_coverage_planner.solvers import repair_incumbent
        t0 = time.perf_counter()
        emit('repair only', repair_incumbent(prev, new), (time.perf_counter() - t0) * 1000, assign=False)
        emit('greedy re-placement', gre, g_ms, extra={'evals': gev})
        for r_ in REACH:
            t0 = time.perf_counter()
            goal, ev, st = lat.reach_greedy(prev, r_, local_rounds=LS_ROUNDS, ls_radius_m=LS_RADIUS)
            ms = (time.perf_counter() - t0) * 1000
            ext = {'evals': ev, **st, 'reach_m': r_}
            if np.isfinite(r_):
                rb, _ = lat.reach_bound(goal, prev, r_)
                ext['reach_bound'] = rb
                ext['lattice_score'] = lat.score(goal)
            emit(f'RCG {int(r_) if np.isfinite(r_) else "inf"}', goal, ms, extra=ext, assign=False)
        gre_a = assign_goals(prev, gre)
        for sd in range(seeds):
            s_ = 1000 * idx + sd
            for algo in ('de', 'cmaes', 'es11'):
                r = _stoch(new, prev, algo, 500, s_, n)
                emit(f'{algo}-wsr', r.positions, r.solve_time_ms, sd, assign=False)
            r = _stoch(new, gre_a, 'de', 500, s_, n)
            emit('greedy+de-wsr', r.positions, g_ms + r.solve_time_ms, sd)
            r = run_solve(new, 'de', 'cold', 4000, s_, selected('initial', 'de', n))
            emit('de restart 4000', r.positions, r.solve_time_ms, sd)
    return rows


# ================================================================ sequence
SEQ_METHODS = ['do nothing', 'de-wsr', 'cmaes-wsr', 'greedy re-placement', 'RCG 360', 'RCG inf']


def task_sequence(args):
    idx, n, seeds = args
    from sar_coverage_planner.agent.events import MessageGenerator
    scen0 = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED, min_separation_m=10.0)
    gen = MessageGenerator(scen0, seed=9000 + idx)
    rng = np.random.default_rng(idx)
    fams = list(rng.permutation(['coord', 'offset', 'sector', 'weather', 'weather', 'fault', 'nfz', 'nfz', 'coord']))
    times = np.sort(rng.uniform(60, 1500, len(fams)))
    events, weather, active = [], scen0.weather, list(range(1, n + 1))
    for t, f in zip(times, fams):
        m = gen.draw(float(t), f, current_weather=weather, active=active)
        if m.truth['kind'] == 'weather':
            weather = m.truth['condition']
        if m.truth['kind'] == 'uav_fault':
            active = [x for x in active if x != m.truth['uav']]
        events.append((float(t), m.truth))
    init, _ = lattice(scen0).greedy(n)
    rows = []
    for meth in SEQ_METHODS:
        stoch = meth.endswith('wsr')
        for sd in range(seeds if stoch else 1):
            scen, ids, pos = scen0, list(range(1, n + 1)), init.copy()
            total, t_last, log, solve_s = 0.0, 0.0, [], 0.0
            for t, upd in events + [(1800.0, None)]:
                total += eff_cov(pos, scen) * (t - t_last)
                t_last = t
                if upd is None:
                    break
                prev_ids = list(ids)
                scen, ids = apply_update(scen, upd, ids)
                prev = np.array([pos[prev_ids.index(u)] for u in ids])
                t0 = time.perf_counter()
                if meth == 'do nothing':
                    goal = prev
                elif stoch:
                    algo = meth.split('-')[0]
                    goal = _stoch(scen, prev, algo, 500, 1000 * idx + sd, n).positions
                elif meth == 'greedy re-placement':
                    goal = assign_goals(prev, lattice(scen).greedy(len(ids))[0])
                else:
                    r_ = float(meth.split()[1]) if meth.split()[1] != 'inf' else float('inf')
                    goal = lattice(scen).reach_greedy(prev, r_, local_rounds=LS_ROUNDS, ls_radius_m=LS_RADIUS)[0]
                solve_s += time.perf_counter() - t0
                if eff_cov(goal, scen) <= eff_cov(prev, scen) and check_constraints(prev, scen)[0]:
                    goal = prev                                             # keep the incumbent
                trajs, delays, ok, layered, T, dsum, dmax = movement(prev, goal, scen)
                if not ok:
                    goal, trajs, delays, T, dsum = prev, [np.array([p]) for p in prev], np.zeros(len(prev), int), 0.0, 0.0
                cache = precompute_scenario(scen, downsample=1)
                seg = min(T, 1800.0 - t)
                if seg > 0:
                    k = np.arange(0.0, seg + 1e-9, 5.0)
                    cov = [eff_cov(np.array([tr[int(np.clip(int(round(tt / DT)) - d, 0, len(tr) - 1))]
                                             for tr, d in zip(trajs, delays)]), scen, cache) for tt in k]
                    total += float(np.trapz(cov, k)) if len(k) > 1 else 0.0
                    t_last = t + seg
                pos = goal
                log.append({'t': t, 'kind': upd['kind'], 'transit_s': T, 'dist_sum_m': dsum, 'sched_ok': ok})
            rows.append({'scenario': idx, 'n_uavs': n, 'method': meth, 'seed': sd, 'mission_cov': total / 1800.0,
                         'mass': float(precompute_scenario(scen0).survivor_weighted.sum()), 'solve_s': solve_s,
                         'km': sum(e['dist_sum_m'] for e in log) / 1000.0, 'events': log})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['greedy', 'anytime', 'replan', 'sequence'])
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    q = '_quick' if a.quick else ''
    sc = 2 if a.quick else a.scenarios
    if a.cmd == 'greedy':
        settings = [(3, 1000.0), (5, 1000.0), (10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0),
                    (10, 2000.0), (20, 1000.0)]
        seeds = 1 if a.quick else a.seeds
        rec = Recorder('r11_greedy' + q, {'lattice': {'step': STEP, 'nz': NZ}, 'seeds': seeds, 'budgets': [1000, 4000],
                                          'ls_radius_m': LS_RADIUS})
        tasks = [(i, n, L, seeds, (1000, 4000)) for n, L in settings for i in range(sc)]
    elif a.cmd == 'anytime':
        budget = 5000 if a.quick else 100000
        settings = [(10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0)]
        seeds = 1 if a.quick else 3
        sc = 1 if a.quick else 10
        rec = Recorder('r11_anytime' + q, {'budget': budget, 'methods': ANY_METHODS, 'seeds': seeds})
        tasks = [(i, n, L, sd, budget, mi) for n, L in settings for i in range(sc) for sd in range(seeds)
                 for mi in range(len(ANY_METHODS))]
        tasks.sort(key=lambda t: -t[1])
    elif a.cmd == 'replan':
        seeds = 1 if a.quick else a.seeds
        ns = (5,) if a.quick else (5, 20, 100)
        rec = Recorder('r11_replan' + q, {'reach_m': [str(r) for r in REACH], 'ls_rounds': LS_ROUNDS,
                                          'ls_radius_m': LS_RADIUS, 'seeds': seeds, 'changes': CHANGES,
                                          'lattice': {'step': STEP, 'nz': NZ}})
        tasks = [(i, n, seeds, inc) for n in ns for i in range(sc) for inc in ('greedy', 'de')]
        tasks.sort(key=lambda t: -t[1])
    else:
        seeds = 1 if a.quick else 5
        ns = (10,) if a.quick else (10, 20, 50)
        rec = Recorder('r11_sequence' + q, {'seeds': seeds, 'methods': SEQ_METHODS})
        tasks = [(i, n, seeds) for n in ns for i in range(sc)]
        tasks.sort(key=lambda t: -t[1])
    fn = {'greedy': task_greedy, 'anytime': task_anytime, 'replan': task_replan, 'sequence': task_sequence}[a.cmd]
    run_parallel(fn, tasks, a.workers, rec, log_every=20)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
