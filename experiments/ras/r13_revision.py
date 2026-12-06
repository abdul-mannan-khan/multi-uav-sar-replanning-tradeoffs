#!/usr/bin/env python3
"""
R13 - Revision experiments after the third blind review (RAS manuscript).

  replan   single changes, N in {5, 20, 100}, 30 scenarios, 7 changes, incumbents greedy, greedy+LS, DE-TS.
           Ablation: greedy re-placement with/without LS; RCG with/without LS over a reach sweep
           {60, 120, 240, 360, 720, inf} m; RCG + Hungarian re-assignment; horizon-aware adaptive reach
           (RCG-A); warm starts (CMA-ES, DE; 500 and 4000 evaluations) and a DE restart. EXECUTION IN THE
           LOOP: a plan whose transitions cannot be scheduled (delays + altitude layers) is rejected and the
           incumbent is kept (as the mission loop does); the measured solve time is charged: the UAVs hold
           their positions while the plan is computed. Populations search the full grid on the 1 km area.
  mission  30-minute missions with Bayesian negative-information updates: the survivor map is multiplied
           by (1 - P_c)^(dt/tau) wherever the team looks (tau = 60 s per look); the nine-event scripts plus
           a receding-horizon replan every 120 s on the current posterior; methods: static, greedy
           re-placement (+LS), RCG 360 / inf / adaptive, CMA-ES WS-R. Metrics: detected fraction of the
           survivor mass P_D(t) and the expected time to detection truncated at 30 min.
  init     simulated annealing on the lattice (random start; time = DE-4000 and 10x) and population
           methods on the full 1 km grid (N in {3, 5, 10}, budgets 1000/4000, 10 seeds).
  milp     exact optimum of the lattice problem without pairwise constraints (reduced lattice: every 4th
           cell x 8 altitudes, 20 m cells) for N in {3, 5, 10}, 30 scenarios; greedy and greedy + LS on the
           same reduced problem.
  anytime  all population methods to 1e5 evaluations, 30 scenarios x 3 seeds, full grid on 1 km, traces.
  tune_de  DE F and CR grid on the tuning set (N in {5, 20, 100}, 4000 evaluations, 3 seeds).

Usage: python3 experiments/ras/r13_revision.py {replan|mission|init|milp|anytime|tune_de} --workers 124
"""

import argparse
import copy
import time

import numpy as np

from common import AREA, Recorder, make_scenario, run_parallel
from r9_revision import (DT, TEST_SEED, TUNE_SEED, WINDOW, make_change, movement, params_for, run_solve,
                         selected)
from r11_revision import CHANGES, eff_cov, lattice

from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.baselines_ras import CoverageLattice, assign_goals, lattice_milp, lattice_sa
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import repair_incumbent, solve

REACHES = (60.0, 120.0, 240.0, 360.0, 720.0, float('inf'))
SPEED = 12.0
LS_R = 150.0


def local_search(lat, g, rounds=1, anchor=None, reach=float('inf')):
    """Block-coordinate LS (as RCG's): each UAV moves to its best admissible lattice point within LS_R
    of its current goal (and within `reach` of `anchor` if given), others fixed. Returns
    (goal, marginal gains, footprint operations)."""
    from scipy.spatial import cKDTree
    from sar_coverage_planner.baselines_ras import _admissible_points, _pair_ok
    goal = np.array(g, float)
    ok = _admissible_points(lat.cand, lat.s)
    tree = cKDTree(lat.cand[:, :2])
    gains, ops = 0, 0
    for _ in range(rounds):
        improved = False
        for u in range(len(goal)):
            others = np.delete(goal, u, 0)
            d_o = lat.detection_map(others)
            ops += len(others)
            best, best_q = lat.gain(goal[u], d_o), None
            for i in tree.query_ball_point(goal[u, :2], LS_R):
                if not ok[i]:
                    continue
                if anchor is not None and np.isfinite(reach) and \
                        np.hypot(*(lat.cand[i, :2] - anchor[u, :2])) > reach:
                    continue
                gq = lat.gain(lat.cand[i], d_o)
                gains += 1
                if gq > best + 1e-9 and _pair_ok(lat.cand[i], others, lat.s):
                    best, best_q = gq, lat.cand[i]
            if best_q is not None:
                goal[u] = best_q
                improved = True
        if not improved:
            break
    return goal, gains, ops + gains


def predicted_integral(prev, goal, scen, horizon, cache):
    """Effective coverage integrated over `horizon` s for straight transits at SPEED (no
    deconfliction): the model RCG-A uses to choose its reach."""
    d = np.linalg.norm(goal - prev, axis=1)
    vals = []
    for t in np.arange(0.0, horizon + 1e-9, 10.0):
        f = np.clip(t * SPEED / np.maximum(d, 1e-9), 0, 1)[:, None]
        vals.append(eff_cov(prev + (goal - prev) * f, scen, cache))
    return float(np.mean(vals))


def rcg_adaptive(lat, prev, scen, horizon, cache, reaches=REACHES):
    """Horizon-aware reach selection (RCG-A): run RCG for every reach and keep the plan with the largest
    predicted effective coverage integrated over the horizon."""
    best = (-1.0, None, None, 0)
    tot = 0
    for r_ in reaches:
        g, ev, _ = lat.reach_greedy(prev, r_, local_rounds=1, ls_radius_m=LS_R)
        tot += ev
        v = predicted_integral(prev, g, scen, horizon, cache)
        if v > best[0]:
            best = (v, g, r_, ev)
    return best[1], tot, best[2]


def execute(prev, goal, scen, cache, solve_s):
    """Execution in the loop: schedule the transitions (delays + altitude-layer fallback); if that fails
    the plan is rejected and the UAVs keep the incumbent. The UAVs hold during the solve time."""
    trajs, delays, ok, layered, T, dsum, dmax = movement(prev, goal, scen)
    if not ok:
        return prev, False, layered, 0.0, 0.0, 0.0, [np.array([p]) for p in prev], np.zeros(len(prev), int)
    hold = int(round(solve_s / DT))
    return goal, True, layered, T + solve_s, dsum, dmax, trajs, np.asarray(delays) + hold


def integrated(scen, trajs, delays, cache):
    vals = []
    for t in np.arange(0.0, WINDOW + 1e-9, 10.0):
        k = int(round(t / DT))
        pos = np.array([tr[int(np.clip(k - d, 0, len(tr) - 1))] for tr, d in zip(trajs, delays)])
        vals.append(eff_cov(pos, scen, cache))
    return float(np.mean(vals))


# ================================================================ replan
def task_replan(args):
    idx, n, seeds, inc_name = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    lat0 = lattice(scen)
    if inc_name == 'greedy':
        inc, _ = lat0.greedy(n)
    elif inc_name == 'greedy+ls':
        inc = local_search(lat0, lat0.greedy(n)[0], rounds=3)[0]
    else:
        inc = solve(scen, 'de', 'cf', 4000, seed=idx, params=params_for('de', selected('initial', 'de', n), 3 * n)).positions
    cell = 10.0 if AREA[n] <= 1000 else 20.0
    rows = []
    for ci, kind in enumerate(CHANGES):
        rng = np.random.default_rng(10 * idx + ci + 1)
        new, prev, upd, lost = make_change(scen, inc, kind, rng)
        cache = precompute_scenario(new, downsample=1)
        lat = lattice(new)
        tag = {'scenario': idx, 'n_uavs': n, 'incumbent': inc_name, 'change': kind}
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

        emit('do nothing', prev, 0.0, 0, assign=False)
        t0 = time.perf_counter()
        rep = repair_incumbent(prev, new)
        emit('repair only', rep, (time.perf_counter() - t0) * 1000, 0, assign=False)
        emit('greedy re-placement', gre, g_ms, gev)
        t0 = time.perf_counter()
        gls, lg, lops = local_search(lat, assign_goals(prev, gre), rounds=1)
        emit('greedy re-placement + LS', gls, g_ms + (time.perf_counter() - t0) * 1000, gev + lops)
        for r_ in REACHES:
            for ls in (0, 1):
                t0 = time.perf_counter()
                goal, ev, st = lat.reach_greedy(prev, r_, local_rounds=ls, ls_radius_m=LS_R)
                ms = (time.perf_counter() - t0) * 1000
                name = f'RCG {int(r_) if np.isfinite(r_) else "inf"}' + ('' if ls else ' noLS')
                ext = {'reach_m': str(r_), 'ls': ls}
                if np.isfinite(r_) and ls:
                    rb, _ = lat.reach_bound(goal, prev, r_)
                    ext['reach_bound'] = rb
                    ext['lattice_score'] = lat.score(goal)
                emit(name, goal, ms, ev + (ls * new.n_uavs * new.n_uavs), extra=ext, assign=False)
                if not np.isfinite(r_) and ls:
                    emit('RCG inf + Hungarian', goal, ms, ev, extra=ext)
        t0 = time.perf_counter()
        ga, gaev, rsel = rcg_adaptive(lat, prev, new, WINDOW, cache)
        emit('RCG-A', ga, (time.perf_counter() - t0) * 1000, gaev, extra={'reach_sel': str(rsel)}, assign=False)
        for sd in range(seeds):
            s_ = 1000 * idx + sd
            for algo, b in (('cmaes', 500), ('de', 500), ('de', 4000)):
                cfg = selected('replan', algo, n)
                kw = {}
                if 'rho' in cfg:
                    kw['warm_fraction'], kw['warm_sigma'] = cfg['rho'], cfg['sigma']
                r = solve(new, algo, 'ws', budget=b, prev_positions=prev, seed=s_, repair=True,
                          params=params_for(algo, cfg, 3 * n), search_cell_m=cell, **kw)
                emit(f'{algo}-wsr {b}', r.positions, r.solve_time_ms, r.evals_used * new.n_uavs, sd, assign=False)
            r = solve(new, 'de', 'cold', budget=4000, seed=s_, params=params_for('de', selected('initial', 'de', n), 3 * n),
                      search_cell_m=cell)
            emit('de restart 4000', r.positions, r.solve_time_ms, r.evals_used * new.n_uavs, sd)
    return rows


# ================================================================ mission with belief updates
TAU, REPLAN_S, DT_M = 60.0, 120.0, 5.0
MISSION_METHODS = ['static', 'greedy re-placement', 'greedy re-placement + LS', 'RCG 360', 'RCG inf', 'RCG-A',
                   'cmaes-wsr']


def _posterior_scen(scen, post):
    s = copy.copy(scen)
    s.survivor_map = post
    return s


def task_mission(args):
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
    lat0 = lattice(scen0)
    init = local_search(lat0, lat0.greedy(n)[0], rounds=3)[0]
    rows = []
    for meth in MISSION_METHODS:
        for sd in range(seeds if meth == 'cmaes-wsr' else 1):
            scen, ids = scen0, list(range(1, n + 1))
            prior = scen0.survivor_map.astype(float).copy()
            post = prior.copy()
            total0 = float(prior.sum())
            pos = init.copy()
            plan = None                                   # (trajs, delays, t_start)
            ev_i, next_replan = 0, REPLAN_S
            pd_t, solve_s, km, rejected, replans = [], 0.0, 0.0, 0, 0
            for t in np.arange(0.0, 1800.0 + 1e-9, DT_M):
                # position along the current plan
                if plan is not None:
                    trajs, delays, ts = plan
                    k = int(round((t - ts) / DT))
                    pos = np.array([tr[int(np.clip(k - d, 0, len(tr) - 1))] for tr, d in zip(trajs, delays)])
                # negative information: update the posterior with the looks of this step
                cache = precompute_scenario(_posterior_scen(scen, post), downsample=1)
                _, det = compute_coverage_score(pos, _posterior_scen(scen, post), return_map=True, cache=cache)
                keep = np.ones(len(pos), bool)
                for cx, cy, r in scen.no_fly_zones:
                    keep &= np.hypot(pos[:, 0] - cx, pos[:, 1] - cy) >= r
                if not keep.all():
                    _, det = compute_coverage_score(pos[keep], _posterior_scen(scen, post), return_map=True, cache=cache) \
                        if keep.any() else (0.0, np.zeros_like(post))
                post = post * np.power(np.clip(1.0 - det, 0.0, 1.0), DT_M / TAU)
                pd_t.append((float(t), 1.0 - float(post.sum()) / total0))
                # events (world changes; survivor reports add prior mass to the posterior)
                trig = False
                while ev_i < len(events) and events[ev_i][0] <= t:
                    upd = events[ev_i][1]
                    prev_ids = list(ids)
                    before = scen.survivor_map
                    scen, ids = apply_update(scen, upd, ids)
                    post = post + np.maximum(scen.survivor_map - before, 0)          # new reports add mass
                    total0 += float(np.maximum(scen.survivor_map - before, 0).sum())
                    pos = np.array([pos[prev_ids.index(u)] for u in ids])
                    plan = None
                    ev_i += 1
                    trig = True
                if meth == 'static' or not (trig or t >= next_replan):
                    continue
                next_replan = t + REPLAN_S
                ps = _posterior_scen(scen, post)
                pcache = precompute_scenario(ps, downsample=1)
                lat = lattice(ps)
                t0 = time.perf_counter()
                if meth.startswith('greedy re-placement'):
                    goal = assign_goals(pos, lat.greedy(len(ids))[0])
                    if meth.endswith('LS'):
                        goal = local_search(lat, goal, rounds=1)[0]
                elif meth == 'RCG-A':
                    goal = rcg_adaptive(lat, pos, ps, REPLAN_S, pcache)[0]
                elif meth.startswith('RCG'):
                    r_ = float(meth.split()[1]) if meth.split()[1] != 'inf' else float('inf')
                    goal = lat.reach_greedy(pos, r_, local_rounds=1, ls_radius_m=LS_R)[0]
                else:
                    cfg = selected('replan', 'cmaes', n)
                    goal = solve(ps, 'cmaes', 'ws', budget=500, prev_positions=pos, seed=1000 * idx + sd + replans,
                                 repair=True, params=params_for('cmaes', cfg, 3 * n),
                                 search_cell_m=10.0 if AREA[n] <= 1000 else 20.0).positions
                el = time.perf_counter() - t0
                solve_s += el
                replans += 1
                if predicted_integral(pos, goal, ps, REPLAN_S, pcache) <= predicted_integral(pos, pos, ps, REPLAN_S, pcache) \
                        and check_constraints(pos, ps)[0]:
                    continue                                                     # keep the incumbent
                g2, ok, layered, T, dsum, dmax, trajs, delays = execute(pos, goal, ps, pcache, el)
                if not ok:
                    rejected += 1
                    continue
                km += dsum / 1000.0
                plan = (trajs, delays, float(t))
            pd = np.array(pd_t)
            etd = float(np.trapz(1.0 - pd[:, 1], pd[:, 0]))
            rows.append({'scenario': idx, 'n_uavs': n, 'method': meth, 'seed': sd, 'pd_final': float(pd[-1, 1]),
                         'pd_600': float(np.interp(600, pd[:, 0], pd[:, 1])), 'etd_s': etd, 'km': km,
                         'solve_s': solve_s, 'replans': replans, 'rejected': rejected,
                         'pd_curve': [(float(a), round(float(b), 5)) for a, b in pd[::12]]})
    return rows


# ================================================================ init (SA; populations on the full 1 km grid)
POP = [('de', 'cold'), ('de', 'cf'), ('cmaes', 'cold'), ('cmaes', 'cf'), ('ipop', 'cold'), ('bipop', 'cold'),
       ('lshade', 'cold'), ('psoc', 'cold'), ('ga', 'cold'), ('ga', 'cf')]
INIT_GRID_KEYS = ('de', 'cmaes', 'psoc', 'ga', 'ipop', 'bipop')


def task_init(args):
    idx, n, area, seeds, part = args
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    base = {'scenario': idx, 'n_uavs': n, 'area_m': area}
    rows = []
    if part == 'sa':
        lat = lattice(scen)
        t0 = time.perf_counter()
        g, gev = lat.greedy(n)
        g_s = time.perf_counter() - t0
        rows.append({'algo': 'greedy', 'score': compute_coverage_score(g, scen), 'time_s': g_s, 'fp_ops': gev, **base})
        t0 = time.perf_counter()
        gl, lg, lops = local_search(lat, g, rounds=3)
        rows.append({'algo': 'greedy+ls', 'score': compute_coverage_score(gl, scen), 'time_s': g_s + time.perf_counter() - t0,
                     'fp_ops': gev + lops, **base})
        r = solve(scen, 'de', 'cold', budget=4000, seed=idx, params=params_for('de', selected('initial', 'de', n), 3 * n))
        t_de = r.solve_time_ms / 1000.0
        for mult in (1, 10):
            for sd in range(seeds):
                rng = np.random.default_rng(1000 * idx + sd)
                pos, ops, moves = lattice_sa(lat, n, mult * t_de, rng)
                rows.append({'algo': f'sa x{mult}', 'seed': sd, 'score': compute_coverage_score(pos, scen),
                             'feasible': bool(check_constraints(pos, scen)[0]), 'time_s': mult * t_de,
                             'fp_ops': ops, 'moves': moves, **base})
        return rows
    for algo, mode in POP:                         # populations on the full grid (1 km only)
        cfg = selected('initial', algo, n) if algo in INIT_GRID_KEYS else {}
        for b in (1000, 4000):
            for sd in range(seeds):
                r = solve(scen, algo, mode, budget=b, seed=1000 * idx + sd, params=params_for(algo, cfg, 3 * n),
                          search_cell_m=10.0)
                rows.append({'algo': algo, 'mode': mode, 'budget': b, 'seed': sd, 'score': r.score,
                             'feasible': r.feasible, 'time_s': r.solve_time_ms / 1000, 'fp_ops': r.evals_used * n,
                             'search_cell_m': 10.0, **base})
    return rows


# ================================================================ milp
def task_milp(args):
    idx, n, tl = args
    scen = make_scenario(idx, n, 1000.0, base_seed=TEST_SEED)
    lat = CoverageLattice(scen, step=4, nz=8)
    lat.c = precompute_scenario(scen, downsample=2)
    lat.res = scen.grid_resolution * 2
    lat.total = float(lat.c.survivor_weighted.sum())
    t0 = time.perf_counter()
    g, gev = lat.greedy(n)
    gs = lat.score(g)
    tg = time.perf_counter() - t0
    gl, _, _ = local_search(lat, g, rounds=3)
    gls = lat.score(gl)
    g_free, _ = lat.greedy(n, respect_constraints=False)
    m = lattice_milp(lat, n, time_limit=tl)
    return [{'scenario': idx, 'n_uavs': n, 'greedy': gs, 'greedy_ls': gls, 'greedy_free': lat.score(g_free),
             'greedy_time_s': tg, 'nemhauser_ub': lat.upper_bound(g_free, n)[0], **m}]


# ================================================================ anytime (all methods)
ANY = [('de', {}), ('cmaes', {}), ('sepcma', {}), ('ipop', {'run_iters': 400}), ('bipop', {'run_iters': 400}),
       ('lshade', {}), ('psoc', {}), ('ga', {}), ('de', {'repair_decode': True}), ('cmaes', {'repair_decode': True})]


def task_anytime(args):
    idx, n, area, seed, budget, mi = args
    algo, extra = ANY[mi]
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    src = 'cmaes' if algo == 'sepcma' else algo
    cfg = selected('initial', src, n) if src in INIT_GRID_KEYS else {}
    p = params_for(src, cfg, 3 * n)
    if algo == 'sepcma':
        p.pop('pop', None)
    p.update(extra)
    p['trace'] = True
    r = solve(scen, algo, 'cold', budget=budget, seed=1000 * idx + seed, params=p,
              search_cell_m=10.0 if area <= 1000 else 20.0)
    return [{'scenario': idx, 'n_uavs': n, 'area_m': area, 'algo': algo, 'variant': mi,
             'repair_decode': bool(extra.get('repair_decode')), 'seed': seed, 'budget': budget,
             'score': r.score, 'feasible': r.feasible, 'time_ms': r.solve_time_ms, 'evals_used': r.evals_used,
             'fp_per_eval': n, 'trace': [(int(e), round(t, 3), s) for e, t, s in r.trace]}]


# ================================================================ DE re-run with tuned F/CR (all settings)
def task_de_init(args):
    idx, n, area, seeds = args
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    cfg = selected('initial', 'de', n)
    rows = []
    for mode in ('cold', 'cf'):
        for b in (1000, 4000):
            for sd in range(seeds):
                r = solve(scen, 'de', mode, budget=b, seed=1000 * idx + sd, params=params_for('de', cfg, 3 * n),
                          search_cell_m=10.0 if area <= 1000 else 20.0)
                rows.append({'algo': 'de', 'mode': mode, 'budget': b, 'seed': sd, 'score': r.score, 'feasible': r.feasible,
                             'time_ms': r.solve_time_ms, 'evals_used': r.evals_used, 'cfg': {k: list(v) if isinstance(v, tuple) else v
                                                                                              for k, v in cfg.items()},
                             'scenario': idx, 'n_uavs': n, 'area_m': area,
                             'search_cell_m': 10.0 if area <= 1000 else 20.0})
    return rows


# ================================================================ tune DE F/CR
DE_GRID = [{'pop': 20, 'F': F, 'CR': CR} for F in ((0.5, 1.0), 0.5, 0.8) for CR in (0.3, 0.7, 0.9)]


def task_tune_de(args):
    idx, n, seeds = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TUNE_SEED)
    rows = []
    for ci, cfg in enumerate(DE_GRID):
        for sd in range(seeds):
            r = run_solve(scen, 'de', 'cold', 4000, 100 * idx + sd, cfg)
            rows.append({'scenario': idx, 'n_uavs': n, 'cfg_id': ci, 'cfg': {k: list(v) if isinstance(v, tuple) else v
                                                                             for k, v in cfg.items()},
                         'seed': sd, 'score': r.score, 'feasible': r.feasible})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['replan', 'mission', 'init', 'milp', 'anytime', 'tune_de', 'de_init'])
    ap.add_argument('--workers', type=int, default=124)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--ns', default='')
    a = ap.parse_args()
    q = '_quick' if a.quick else ''
    sc = 2 if a.quick else a.scenarios
    if a.cmd == 'replan':
        seeds = 1 if a.quick else a.seeds
        ns = (5,) if a.quick else (5, 20, 100)
        rec = Recorder('r13_replan' + q, {'reaches': [str(r) for r in REACHES], 'seeds': seeds, 'changes': CHANGES,
                                          'ls_radius_m': LS_R, 'execution': 'rejected -> incumbent; solve time charged'})
        tasks = [(i, n, seeds, inc) for n in ns for i in range(sc) for inc in ('greedy', 'greedy+ls', 'de')]
    elif a.cmd == 'mission':
        seeds = 1 if a.quick else 3
        ns = (10,) if a.quick else (10, 20, 50)
        rec = Recorder('r13_mission' + q, {'tau_s': TAU, 'replan_s': REPLAN_S, 'dt_s': DT_M, 'seeds': seeds,
                                           'methods': MISSION_METHODS})
        tasks = [(i, n, seeds) for n in ns for i in range(sc)]
    elif a.cmd == 'init':
        seeds = 1 if a.quick else a.seeds
        settings = [(3, 1000.0), (5, 1000.0), (10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0)]
        rec = Recorder('r13_init' + q, {'seeds': seeds, 'sa_seeds': min(seeds, 3), 'pop': POP})
        tasks = [(i, n, L, min(seeds, 3), 'sa') for n, L in settings for i in range(sc)] + \
                [(i, n, L, seeds, 'pop') for n, L in settings if L <= 1000 for i in range(sc)]
    elif a.cmd == 'milp':
        ns = (3,) if a.quick else (3, 5, 10)
        tl = 60.0 if a.quick else 900.0
        rec = Recorder('r13_milp' + q, {'lattice': {'step': 4, 'nz': 8, 'cells_m': 20}, 'time_limit_s': tl})
        tasks = [(i, n, tl) for n in ns for i in range(sc)]
    elif a.cmd == 'anytime':
        budget = 5000 if a.quick else 100000
        settings = [(10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0)]
        seeds = 1 if a.quick else 3
        sc_ = 1 if a.quick else a.scenarios
        rec = Recorder('r13_anytime' + q, {'budget': budget, 'methods': ANY, 'seeds': seeds, 'scenarios': sc_})
        tasks = [(i, n, L, sd, budget, mi) for n, L in settings for i in range(sc_) for sd in range(seeds)
                 for mi in range(len(ANY))]
    elif a.cmd == 'de_init':
        seeds = 1 if a.quick else a.seeds
        settings = [(3, 1000.0), (5, 1000.0), (10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0),
                    (10, 2000.0), (20, 1000.0)]
        rec = Recorder('r13_de_init' + q, {'seeds': seeds, 'note': 'DE cold and two-stage with F/CR tuned on the tuning set'})
        tasks = [(i, n, L, seeds) for n, L in settings for i in range(sc)]
    else:
        seeds = 1 if a.quick else 3
        ns = (5,) if a.quick else (5, 20, 100)
        rec = Recorder('r13_tune_de' + q, {'grid': [{k: list(v) if isinstance(v, tuple) else v for k, v in c.items()}
                                                    for c in DE_GRID], 'seeds': seeds})
        tasks = [(i, n, seeds) for n in ns for i in range(10 if not a.quick else 1)]
    tasks.sort(key=lambda t: -t[1])
    fn = {'replan': task_replan, 'mission': task_mission, 'init': task_init, 'milp': task_milp,
          'anytime': task_anytime, 'tune_de': task_tune_de, 'de_init': task_de_init}[a.cmd]
    run_parallel(fn, tasks, a.workers, rec, log_every=20)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
