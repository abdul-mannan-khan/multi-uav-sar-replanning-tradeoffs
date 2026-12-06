#!/usr/bin/env python3
"""
R9 - Revision experiments after the first blind review (RAS manuscript).

  tune     Equal-effort parameter tuning of every optimiser on a separate TUNING set
           (base seed 3000, 10 scenarios per class, 3 seeds, N in {5, 20, 100}):
             initial (budget 4000, cold):  DE pop; CMA-ES sigma0 x pop; PSO(constriction) swarm;
                                            GA pop x mutation sigma; IPOP/BIPOP sigma0
             replanning (budget 500, WS-R after 'nfz_on_uav' and 'survivor_far'):
                                            DE (rho, sigma); CMA-ES sigma0; GA warm sigma;
                                            PSO swarm; (1+1)-ES sigma0
           -> results/ras/r9_tune_*.jsonl; the selection (best mean per algorithm and class) is
              written to results/ras/r9_selected.json and used by 'initial' and 'replan'.
  initial  TEST set (base seed 1000 = R1 scenarios), 10 seeds, budgets 1000 and 4000, tuned
           configurations; factorial N x area; greedy lattice baseline; Nemhauser upper bound
           per scenario; alpha sensitivity block.
  replan   TEST set, N in {5, 20, 100}, incumbents from each optimiser's own solution, 8 change
           types, 10 seeds, budget 500; controls (do nothing, repair only); movement metrics
           (transit distance, completion time with temporal deconfliction and an altitude-layer
           fallback, coverage integrated over 300 s after the change).
  sequence nine-event mission scripts applied cumulatively (N in {10, 20}, 30 scenarios,
           5 seeds): mission-integrated coverage including transits.

Usage: python3 experiments/ras/r9_revision.py {tune|initial|replan|sequence} --workers 120
"""

import argparse
import copy
import json
import os
import time

import numpy as np

from common import AREA, RESULTS, Recorder, make_scenario, run_parallel

from sar_coverage_planner import sensor_model as SM
from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.baselines_ras import CoverageLattice
from sar_coverage_planner.deconfliction import schedule_departures
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import default_pop, repair_incumbent, solve

TUNE_SEED, TEST_SEED = 3000, 1000
CLASSES = {5: 5, 3: 5, 10: 20, 20: 20, 50: 100, 100: 100}      # N -> tuning class
SPEED, DT, MIN_SEP, GAP, MAX_DELAY, WINDOW = 12.0, 1.0, 10.0, 5.0, 120.0, 300.0

INIT_GRID = {
    'de': [{'pop': p} for p in (20, 50, 100)],
    'cmaes': [{'sigma0': s, 'popmult': m} for s in (0.1, 0.2, 0.3) for m in (1, 2)],
    'psoc': [{'pop': p} for p in (20, 40, 80)],
    'ga': [{'pop': p, 'mutation_sigma': ms} for p in (20, 40, 80) for ms in (0.05, 0.1)],
    'ipop': [{'sigma0': s} for s in (0.1, 0.2, 0.3)],
    'bipop': [{'sigma0': s} for s in (0.1, 0.2, 0.3)],
    'lshade': [{}],
}
REPLAN_GRID = {
    'de': [{'rho': r, 'sigma': s} for r in (0.6, 1.0) for s in (0.01, 0.03)],
    'cmaes': [{'sigma0': s} for s in (0.01, 0.02, 0.05, 0.1)],
    'ga': [{'rho': r, 'sigma': s} for r in (0.6, 1.0) for s in (0.01, 0.03)],
    'psoc': [{'pop': p, 'rho': 1.0, 'sigma': 0.01} for p in (20, 40)],
    'es11': [{'sigma0': s} for s in (0.005, 0.01, 0.03)],
}


def params_for(algo, cfg, dim):
    """Solver params from a tuning configuration."""
    p = {k: v for k, v in cfg.items() if k in ('pop', 'sigma0', 'mutation_sigma', 'F', 'CR')}
    if 'popmult' in cfg:
        p['pop'] = int(cfg['popmult'] * default_pop('cmaes', dim))
    return p


def run_solve(scen, algo, mode, budget, seed, cfg, prev=None):
    dim = 3 * scen.n_uavs
    kw = {}
    if 'rho' in cfg:
        kw['warm_fraction'], kw['warm_sigma'] = cfg['rho'], cfg['sigma']
    return solve(scen, algo, mode if mode != 'wsr' else 'ws', budget=budget, prev_positions=prev,
                 seed=seed, repair=(mode == 'wsr'), params=params_for(algo, cfg, dim), **kw)


def rec(res, **kw):
    d = {'algo': res.algo, 'score': res.score, 'feasible': res.feasible, 'penalty': res.penalty,
         'evals_used': res.evals_used, 'time_ms': res.solve_time_ms, 'budget': res.budget}
    d.update(kw)
    return d


# ================================================================ changes
def make_change(scen, inc, kind, rng):
    """Returns (new scenario, previous positions for the new fleet, update, lost index or None)."""
    area = scen.grid_size[0] * scen.grid_resolution
    lost = None
    if kind == 'weather':
        cond = rng.choice([w for w in ('clear', 'windy', 'rainy', 'foggy') if w != scen.weather])
        upd = {'kind': 'weather', 'condition': str(cond)}
    elif kind in ('survivor_near', 'survivor_far'):
        foot = np.tan(np.radians(30)) * inc[:, 2]
        for _ in range(200):
            x, y = rng.uniform(0.1, 0.9, 2) * area
            d = np.min(np.hypot(inc[:, 0] - x, inc[:, 1] - y) - foot)
            if (kind == 'survivor_near' and d < 0) or (kind == 'survivor_far' and d > 0.15 * area):
                break
        upd = {'kind': 'survivor', 'x': float(x), 'y': float(y),
               'radius': float(rng.uniform(0.04, 0.08) * area), 'weight': 1.0}
    elif kind in ('uav_loss_random', 'uav_loss_max'):
        if kind == 'uav_loss_random':
            k = int(rng.integers(scen.n_uavs))
        else:                       # the UAV whose removal loses most coverage
            base = compute_coverage_score(inc, scen)
            k = int(np.argmax([base - compute_coverage_score(np.delete(inc, j, 0), scen)
                               for j in range(scen.n_uavs)]))
        upd = {'kind': 'uav_fault', 'uav': k + 1, 'action': 'lost'}
        lost = [k]
    elif kind == 'double_loss':
        ks = sorted(rng.choice(scen.n_uavs, 2, replace=False).tolist())
        new, _ = apply_update(scen, {'kind': 'uav_fault', 'uav': ks[1] + 1, 'action': 'lost'})
        new, _ = apply_update(new, {'kind': 'uav_fault', 'uav': ks[0] + 1, 'action': 'lost'})
        return new, np.delete(inc, ks, 0), {'kind': 'double_loss', 'uavs': [k + 1 for k in ks]}, ks
    elif kind == 'nfz_on_uav':
        k = int(rng.integers(scen.n_uavs))
        upd = {'kind': 'nfz', 'x': float(np.clip(inc[k, 0], 0, area)),
               'y': float(np.clip(inc[k, 1], 0, area)), 'radius': float(rng.uniform(0.05, 0.1) * area)}
    else:                           # nfz_random: anywhere in the area
        x, y = rng.uniform(0.1, 0.9, 2) * area
        upd = {'kind': 'nfz', 'x': float(x), 'y': float(y), 'radius': float(rng.uniform(0.05, 0.1) * area)}
    new, _ = apply_update(scen, upd)
    prev = inc if lost is None else np.delete(inc, lost, 0)
    return new, prev, upd, lost


CHANGES = ('weather', 'survivor_near', 'survivor_far', 'uav_loss_random', 'uav_loss_max',
           'double_loss', 'nfz_on_uav', 'nfz_random')


# ================================================================ movement metrics
def legs(start, goal, layer=None):
    """Straight-line (or altitude-layered) references sampled every DT at SPEED."""
    pts = [start, goal] if layer is None else \
        [start, np.array([start[0], start[1], layer]), np.array([goal[0], goal[1], layer]), goal]
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / SPEED / DT)))
        out.extend(a + (b - a) * (i / k) for i in range(1, k + 1))
    return np.array(out)


def movement(prev, goal, scen):
    """Schedule the transits; fall back to altitude layers if delays alone are infeasible."""
    trajs = [legs(p, q) for p, q in zip(prev, goal)]
    sch = schedule_departures(trajs, DT, min_sep=MIN_SEP, crossing_gap=GAP, max_delay_s=MAX_DELAY)
    layered = False
    if not sch.feasible:
        lo, hi = SM.altitude_bounds(scen)
        n_layers = max(1, int((hi - lo) // (MIN_SEP + 2)))
        order = np.argsort(-np.linalg.norm(goal[:, :2] - prev[:, :2], axis=1))
        lay = np.empty(len(prev))
        for r_, i in enumerate(order):
            lay[i] = lo + (MIN_SEP + 2) * (r_ % n_layers)
        trajs = [legs(p, q, layer=l) for p, q, l in zip(prev, goal, lay)]
        sch = schedule_departures(trajs, DT, min_sep=MIN_SEP, crossing_gap=GAP, max_delay_s=MAX_DELAY)
        layered = True
    delays = np.round(sch.delays_s / DT).astype(int)
    T = max(d + len(t) - 1 for d, t in zip(delays, trajs)) * DT
    dist = np.linalg.norm(goal - prev, axis=1)
    return trajs, delays, bool(sch.feasible), layered, float(T), float(dist.sum()), float(dist.max())


def integrated_coverage(scen, trajs, delays, cache):
    """Mean coverage of scenario `scen` over WINDOW s while the UAVs fly (hold at start until
    their delay, hold at goal after arrival), sampled every 10 s."""
    vals = []
    for t in np.arange(0.0, WINDOW + 1e-9, 10.0):
        k = int(round(t / DT))
        pos = np.array([tr[int(np.clip(k - d, 0, len(tr) - 1))] for tr, d in zip(trajs, delays)])
        vals.append(compute_coverage_score(pos, scen, cache=cache))
    return float(np.mean(vals))


# ================================================================ tune
def task_tune(args):
    idx, n, seeds, block, algo = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TUNE_SEED)
    rows = []
    if block == 'init':
        for ci, cfg in enumerate(INIT_GRID[algo]):
            for sd in range(seeds):
                r = run_solve(scen, algo, 'cold', 4000, 100 * idx + sd, cfg)
                rows.append(rec(r, block='tune_init', scenario=idx, n_uavs=n, cfg_id=ci, cfg=cfg, seed=sd))
        return rows
    inc = solve(scen, 'de', 'cf', budget=4000, seed=idx).positions
    for kind in ('nfz_on_uav', 'survivor_far'):
        rng = np.random.default_rng(idx + (0 if kind == 'nfz_on_uav' else 1))
        new, prev, upd, _ = make_change(scen, inc, kind, rng)
        for ci, cfg in enumerate(REPLAN_GRID[algo]):
            for sd in range(seeds):
                r = run_solve(new, algo, 'wsr', 500, 100 * idx + sd, cfg, prev=prev)
                rows.append(rec(r, block='tune_replan', scenario=idx, n_uavs=n, change=kind,
                                cfg_id=ci, cfg=cfg, seed=sd))
    return rows


def select(path):
    rows = [json.loads(l) for l in open(path)][1:]
    sel = {'initial': {}, 'replan': {}}
    for block, key in (('tune_init', 'initial'), ('tune_replan', 'replan')):
        R = [r for r in rows if r['block'] == block]
        grp = {}
        for r in R:
            g = (r['n_uavs'], r['scenario'], r.get('change'))
            grp.setdefault(g, 0.0)
            if r['feasible']:
                grp[g] = max(grp[g], r['score'])
        for n in sorted({r['n_uavs'] for r in R}):
            for algo in sorted({r['algo'] for r in R}):
                s = {}
                for r in R:
                    if r['n_uavs'] == n and r['algo'] == algo:
                        b = grp[(n, r['scenario'], r.get('change'))]
                        s.setdefault(r['cfg_id'], []).append(100 * r['score'] / b if r['feasible'] and b > 0 else 0)
                best = max(s, key=lambda c: np.mean(s[c]))
                cfg = next(r['cfg'] for r in R if r['algo'] == algo and r['cfg_id'] == best)
                sel[key].setdefault(str(n), {})[algo] = {'cfg': cfg, 'cfg_id': best,
                                                        'means': {str(c): float(np.mean(v)) for c, v in s.items()}}
    return sel


def selected(kind, algo, n):
    sel = json.load(open(RESULTS / 'r9_selected.json'))
    return sel[kind][str(CLASSES[n])][algo]['cfg']


# ================================================================ initial
INIT_METHODS = [('de', 'cold'), ('de', 'cf'), ('de', 'rs'), ('cmaes', 'cold'), ('cmaes', 'cf'),
                ('ipop', 'cold'), ('bipop', 'cold'), ('lshade', 'cold'), ('psoc', 'cold'),
                ('ga', 'cold'), ('ga', 'cf')]


def task_initial(args):
    idx, n, area, seeds, budgets, alpha = args
    SM.ALPHA_ATTENUATION = alpha
    scen = make_scenario(idx, n, area, base_seed=TEST_SEED)
    base = {'scenario': idx, 'n_uavs': n, 'area_m': area, 'alpha': alpha,
            'connectivity': bool(scen.connectivity_required)}
    rows, best_pos, best = [], None, -1.0
    lat = CoverageLattice(scen, step=2 if n <= 20 else 4, nz=16)
    t0 = time.perf_counter()
    g, gev = lat.greedy(n)
    gms = (time.perf_counter() - t0) * 1000
    feas = bool(check_constraints(g, scen)[0])
    sc = compute_coverage_score(g, scen)
    rows.append({'algo': 'greedy', 'mode': 'lattice', 'budget': 0, 'seed': 0, 'score': sc, 'feasible': feas,
                 'time_ms': gms, 'evals_used': gev, **base})
    if feas and sc > best:
        best, best_pos = sc, g
    methods = INIT_METHODS if alpha == SM_DEFAULT_ALPHA else [('de', 'cf'), ('cmaes', 'cf'), ('ga', 'cold')]
    for b in budgets:
        for algo, mode in methods:
            cfg = selected('initial', algo, n) if algo in INIT_GRID else {}
            for sd in range(seeds):
                r = run_solve(scen, algo, mode, b, 1000 * idx + sd, cfg)
                rows.append(rec(r, mode=mode, seed=sd, cfg=cfg, **base))
                if r.feasible and r.score > best:
                    best, best_pos = r.score, r.positions
        if alpha == SM_DEFAULT_ALPHA:     # greedy + repaired warm-start DE refinement with budget b
            cfg = selected('replan', 'de', n)
            for sd in range(seeds):
                r = run_solve(scen, 'de', 'wsr', b, 1000 * idx + sd, cfg, prev=g)
                rows.append(rec(r, mode='greedy+wsr', seed=sd, cfg=cfg, **base))
                if r.feasible and r.score > best:
                    best, best_pos = r.score, r.positions
    ub, fb = lat.upper_bound(best_pos, n)
    rows.append({'bound': True, 'upper_bound': ub, 'best_known': best, 'mass': lat.total,
                 'lattice': {'step': 2 if n <= 20 else 4, 'nz': 16}, **base})
    return rows


SM_DEFAULT_ALPHA = SM.ALPHA_ATTENUATION


# ================================================================ replan
REPLAN_METHODS = [('none', 'nothing'), ('none', 'repair'), ('de', 'cold'), ('de', 'cf'),
                  ('de', 'ws'), ('de', 'wsr'), ('cmaes', 'wsr'), ('ga', 'wsr'), ('psoc', 'wsr'),
                  ('es11', 'wsr')]


MOVE_SEEDS = 3


def task_replan(args):
    idx, n, seeds, budget, inc_only = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    base = {'scenario': idx, 'n_uavs': n}
    rows = []
    mode_of = {'de': 'cf', 'cmaes': 'cf', 'ga': 'cold'}
    incs = {inc_only: solve(scen, inc_only, mode_of[inc_only], 4000, seed=idx,
                            params=params_for(inc_only, selected('initial', inc_only, n), 3 * n)).positions}
    for inc_name, inc in incs.items():
        if inc_name != inc_only:
            continue
        for ci, kind in enumerate(CHANGES):
            rng = np.random.default_rng(10 * idx + ci)
            new, prev, upd, lost = make_change(scen, inc, kind, rng)
            cache = precompute_scenario(new, downsample=1)
            tag = dict(base, incumbent=inc_name, change=kind, update=upd)
            best, best_pos = -1.0, None
            for algo, mode in REPLAN_METHODS:
                n_seeds = 1 if algo == 'none' else seeds
                for sd in range(n_seeds):
                    t0 = time.perf_counter()
                    if mode == 'nothing':
                        goal = prev.copy()
                    elif mode == 'repair':
                        goal = repair_incumbent(prev, new)
                    if algo == 'none':
                        feas = bool(check_constraints(goal, new)[0])
                        sc = compute_coverage_score(goal, new)
                        ms = (time.perf_counter() - t0) * 1000
                        r_ = {'algo': 'none', 'mode': mode, 'score': sc, 'feasible': feas, 'time_ms': ms,
                              'evals_used': 0, 'budget': 0}
                    else:
                        cfg = selected('replan', algo, n) if mode in ('ws', 'wsr') and algo in REPLAN_GRID else \
                            (selected('initial', algo, n) if algo in INIT_GRID else {})
                        r = run_solve(new, algo, mode, budget, 1000 * idx + sd, cfg, prev=prev)
                        goal, feas, sc = r.positions, r.feasible, r.score
                        r_ = rec(r, mode=mode, cfg=cfg)
                    mv = {}
                    if sd < MOVE_SEEDS:
                        trajs, delays, sch_ok, layered, T, dsum, dmax = movement(prev, goal, new)
                        mv = {'sched_feasible': sch_ok, 'layered': layered, 'complete_s': T,
                              'dist_sum_m': dsum, 'dist_max_m': dmax,
                              'int_cov_300s': integrated_coverage(new, trajs, delays, cache)}
                    rows.append({**r_, **tag, 'seed': sd, **mv})
                    if feas and sc > best:
                        best, best_pos = sc, goal
            lat = CoverageLattice(new, step=2 if n <= 20 else 4, nz=16)
            ub, _ = lat.upper_bound(best_pos if best_pos is not None else prev, new.n_uavs)
            rows.append({'bound': True, 'upper_bound': ub, 'best_known': best, 'mass': lat.total, **tag})
    return rows


# ================================================================ sequence
SEQ_METHODS = [('none', 'nothing'), ('de', 'wsr'), ('cmaes', 'wsr'), ('de', 'cf'), ('greedy', 'lattice')]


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
    rows = []
    for algo, mode in SEQ_METHODS:
        for sd in range(1 if algo in ('none', 'greedy') else seeds):
            scen = scen0
            ids = list(range(1, n + 1))
            cfg0 = selected('initial', 'de', n)
            pos = solve(scen, 'de', 'cf', 4000, seed=idx, params=params_for('de', cfg0, 3 * n)).positions
            total, t_last, log = 0.0, 0.0, []
            for t, upd in events + [(1800.0, None)]:
                total += compute_coverage_score(pos, scen) * (t - t_last)      # hold until event
                t_last = t
                if upd is None:
                    break
                prev_ids = list(ids)
                scen, ids = apply_update(scen, upd, ids)
                prev = np.array([pos[prev_ids.index(u)] for u in ids])
                if algo == 'none':
                    goal = prev
                elif algo == 'greedy':
                    goal, _ = CoverageLattice(scen, step=2 if n <= 20 else 4, nz=16).greedy(len(ids))
                else:
                    cfg = selected('replan', algo, n) if mode == 'wsr' else selected('initial', algo, n)
                    r = run_solve(scen, algo, mode, 500 if mode == 'wsr' else 2500, 1000 * idx + sd, cfg, prev=prev)
                    goal = r.positions
                    if compute_coverage_score(goal, scen) <= compute_coverage_score(prev, scen) and \
                            check_constraints(prev, scen)[0]:
                        goal = prev                                             # keep incumbent
                trajs, delays, ok, layered, T, dsum, dmax = movement(prev, goal, scen)
                if not ok:
                    goal, trajs, delays, T = prev, [np.array([p]) for p in prev], np.zeros(len(prev), int), 0.0
                cache = precompute_scenario(scen, downsample=1)
                seg = min(T, 1800.0 - t)
                if seg > 0:          # coverage while flying the transit
                    k = np.arange(0.0, seg + 1e-9, 5.0)
                    cov = [compute_coverage_score(np.array([tr[int(np.clip(int(round(tt / DT)) - d, 0, len(tr) - 1))]
                                                             for tr, d in zip(trajs, delays)]), scen, cache=cache)
                           for tt in k]
                    total += float(np.trapz(cov, k)) if len(k) > 1 else 0.0
                    t_last = t + seg
                pos = goal
                log.append({'t': t, 'kind': upd['kind'], 'transit_s': T, 'dist_sum_m': dsum, 'sched_ok': ok})
            rows.append({'scenario': idx, 'n_uavs': n, 'algo': algo, 'mode': mode, 'seed': sd,
                         'mission_cov': total / 1800.0, 'mass': float(precompute_scenario(scen0).survivor_weighted.sum()),
                         'events': log})
    return rows


# ================================================================ ablation (two-stage variants)
# first-stage grid relative to the search grid: 'c' = twice the search cell, 's' = the search grid itself
ABL_VARIANTS = [('cold', 'cold', {}), ('cfc', 'cf', {'mult': 2}), ('cfs', 'cf', {'mult': 1}), ('rs', 'rs', {}),
                ('cfc_cells', 'cf', {'mult': 2, 'accounting': 'cells'})]


def task_ablation(args):
    from sar_coverage_planner.solvers import fine_ds
    idx, n, seeds, budgets = args
    scen = make_scenario(idx, n, AREA[n], base_seed=TEST_SEED)
    fds = fine_ds(scen)
    rows = []
    for algo in ('de', 'cmaes'):
        cfg = selected('initial', algo, n)
        for b in budgets:
            for var, mode, kw in ABL_VARIANTS:
                extra = {}
                if 'mult' in kw:
                    extra['coarse_ds'] = kw['mult'] * fds
                if 'accounting' in kw:
                    extra['accounting'] = kw['accounting']
                for sd in range(seeds):
                    r = solve(scen, algo, mode, budget=b, seed=1000 * idx + sd,
                              params=params_for(algo, cfg, 3 * n), **extra)
                    rows.append(rec(r, mode=mode, variant=var, scenario=idx, n_uavs=n, area_m=AREA[n], seed=sd,
                                    fine_ds=fds))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tune', 'select', 'initial', 'replan', 'sequence', 'ablation'])
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--tune-file', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--areas', default='', help="initial: only settings with these areas, e.g. 2000")
    ap.add_argument('--no-alpha', action='store_true', help='initial: skip the alpha sensitivity block')
    a = ap.parse_args()
    q = '_quick' if a.quick else ''
    if a.cmd == 'tune':
        ns, sc, seeds = ((5,), 2, 1) if a.quick else ((5, 20, 100), 10, 3)
        rec_ = Recorder('r9_tune' + q, {'tune_seed': TUNE_SEED, 'ns': ns, 'scenarios': sc, 'seeds': seeds,
                                        'init_grid': INIT_GRID, 'replan_grid': REPLAN_GRID})
        algos_i = ('de',) if a.quick else tuple(INIT_GRID)
        algos_r = ('de',) if a.quick else tuple(REPLAN_GRID)
        tasks = [(i, n, seeds, 'init', al) for n in ns for i in range(sc) for al in algos_i] + \
                [(i, n, seeds, 'replan', al) for n in ns for i in range(sc) for al in algos_r]
        tasks.sort(key=lambda t: -t[1])
        run_parallel(task_tune, tasks, a.workers, rec_, log_every=20)
        rec_.close()
        sel = select(rec_.path)
        json.dump({'source': os.path.basename(rec_.path), **sel}, open(RESULTS / 'r9_selected.json', 'w'), indent=1)
        print('selected ->', RESULTS / 'r9_selected.json')
    elif a.cmd == 'select':
        sel = select(a.tune_file)
        json.dump({'source': os.path.basename(a.tune_file), **sel}, open(RESULTS / 'r9_selected.json', 'w'), indent=1)
    elif a.cmd == 'initial':
        settings = [(3, 1000.0), (5, 1000.0), (10, 1000.0), (20, 2000.0), (50, 2000.0), (100, 2000.0),
                    (10, 2000.0), (20, 1000.0)]
        sc, seeds, budgets = a.scenarios, a.seeds, (1000, 4000)
        alphas = [SM_DEFAULT_ALPHA]
        tag = ''
        if a.areas:
            keep = {float(x) for x in a.areas.split(',')}
            settings = [st for st in settings if st[1] in keep]
            tag = '_L' + '_'.join(a.areas.split(','))
        if a.quick:
            settings, sc, seeds, budgets = [(5, 1000.0)], 2, 2, (300,)
        rec_ = Recorder('r9_initial' + tag + q, {'test_seed': TEST_SEED, 'settings': settings, 'scenarios': sc,
                                           'seeds': seeds, 'budgets': budgets, 'methods': INIT_METHODS,
                                           'alpha_sensitivity': [0.01, 0.02], 'selected': 'r9_selected.json'})
        tasks = [(i, n, area, seeds, budgets, SM_DEFAULT_ALPHA) for (n, area) in settings for i in range(sc)]
        if not a.quick and not a.no_alpha:
            tasks += [(i, 10, 1000.0, 5, (4000,), al) for al in (0.01, 0.02) for i in range(sc)]
        tasks.sort(key=lambda t: -t[1])
        run_parallel(task_initial, tasks, a.workers, rec_, log_every=10)
        rec_.close()
    elif a.cmd == 'replan':
        ns, sc, seeds = ((5,), 2, 2) if a.quick else ((5, 20, 100), a.scenarios, a.seeds)
        rec_ = Recorder('r9_replan' + q, {'test_seed': TEST_SEED, 'ns': ns, 'scenarios': sc, 'seeds': seeds,
                                          'budget': 500, 'changes': CHANGES, 'methods': REPLAN_METHODS,
                                          'speed': SPEED, 'min_sep': MIN_SEP, 'gap': GAP, 'max_delay': MAX_DELAY,
                                          'window_s': WINDOW, 'move_seeds': MOVE_SEEDS,
                                          'selected': 'r9_selected.json'})
        tasks = sorted([(i, n, seeds, 500, inc) for n in ns for i in range(sc)
                        for inc in (('de',) if a.quick else ('de', 'cmaes', 'ga'))], key=lambda t: -t[1])
        run_parallel(task_replan, tasks, a.workers, rec_, log_every=10)
        rec_.close()
    elif a.cmd == 'ablation':
        ns, sc, seeds, budgets = ((10,), 2, 2, (300,)) if a.quick else ((10, 20, 50, 100), a.scenarios, a.seeds, (1000, 4000))
        rec_ = Recorder('r9_ablation' + q, {'test_seed': TEST_SEED, 'ns': ns, 'scenarios': sc, 'seeds': seeds,
                                            'budgets': budgets, 'variants': [v for v, _, _ in ABL_VARIANTS],
                                            'selected': 'r9_selected.json'})
        tasks = sorted([(i, n, seeds, budgets) for n in ns for i in range(sc)], key=lambda t: -t[1])
        run_parallel(task_ablation, tasks, a.workers, rec_, log_every=10)
        rec_.close()
    else:
        ns, sc, seeds = ((10,), 2, 1) if a.quick else ((10, 20), a.scenarios, 5)
        rec_ = Recorder('r9_sequence' + q, {'test_seed': TEST_SEED, 'ns': ns, 'scenarios': sc, 'seeds': seeds,
                                            'methods': SEQ_METHODS, 'horizon_s': 1800, 'selected': 'r9_selected.json'})
        tasks = sorted([(i, n, seeds) for n in ns for i in range(sc)], key=lambda t: -t[1])
        run_parallel(task_sequence, tasks, a.workers, rec_, log_every=5)
        rec_.close()
    print('done')


if __name__ == '__main__':
    main()
