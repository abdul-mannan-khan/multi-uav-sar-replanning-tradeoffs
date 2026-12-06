"""
R19 - Sparse warm-start replanning (SWS-R). Separate study (author's decision, 1 Dec 2026): NOT part of the
Access-2026-50972 resubmission.
Pre-registered in docs/preregistrations/R19_SWSR_PREREGISTRATION.md (committed before any R19 task runs).

  replan   one change, executed (R13/R18 harness): all baselines + DE WS-R 4000 + SWS-R (lambda sweep, polish
           ablation). --base-seed 5000 (fresh scenarios, primary) or 1000 (the R13/R18 scenarios, secondary; change
           streams identical to R13 there, so the reproduction check applies).
  mission  30-min belief-update missions (R13 protocol) with SWS-R added; fresh scenarios (base seed 5000) and the
           R13 scenarios (1000).
  dev      development check on the TUNING scenarios (TUNE_SEED = 3000) only; never on test scenarios.

Usage: python3 experiments/ras/r19_sws.py {replan|mission|dev} [--base-seed 5000] --workers 120
"""
import argparse
import time

import numpy as np

from common import AREA, Recorder, make_scenario, run_parallel
from r9_revision import TEST_SEED, TUNE_SEED, make_change, params_for, selected
from r11_revision import CHANGES, lattice
from r13_revision import (DT, DT_M, LS_R, REPLAN_S, TAU, _posterior_scen, execute, local_search,
                          predicted_integral, rcg_adaptive)
from r18_access_rev import _common_methods, _harness, _incumbent, _wsr

from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.baselines_ras import assign_goals
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score, precompute_scenario
from sar_coverage_planner.solvers import repair_incumbent, solve
from sar_coverage_planner.sparse_ws import sparse_warm_start

FRESH_SEED = 5000
SWS_LAMS = (0.0, 1.0, 3.0, 10.0, 30.0)
POLISH = 500
RCG_SWEEP = (60.0, 120.0, 360.0, 720.0)


def _change_rng(base_seed, idx, ci):
    # R13 stream on the R13 scenarios (reproduction); an independent stream on fresh scenarios
    return np.random.default_rng(10 * idx + ci + 1) if base_seed == TEST_SEED else np.random.default_rng([base_seed, idx, ci])


def task_replan(args):
    idx, n, seeds, inc_name, base_seed, methods = args[:6]
    only = args[6] if len(args) > 6 else None           # one change type per task (shorter tasks, same streams)
    scen = make_scenario(idx, n, AREA[n], base_seed=base_seed)
    inc = _incumbent(scen, lattice(scen), n, inc_name, idx)
    rows = []
    for ci, kind in enumerate(CHANGES):
        if only is not None and ci != only:
            continue
        new, prev, upd, lost = make_change(scen, inc, kind, _change_rng(base_seed, idx, ci))
        tag = {'scenario': idx, 'n_uavs': n, 'incumbent': inc_name, 'change': kind, 'base_seed': base_seed}
        lat, cache, gre, gev, g_ms, emit = _harness(new, prev, tag, rows)
        if methods == 'all':
            _common_methods(lat, prev, new, gre, gev, g_ms, emit, rcg=RCG_SWEEP)
            emit('greedy re-placement', gre, g_ms, gev)
        else:                                                    # dev: the fast reference methods only
            emit('repair only', repair_incumbent(prev, new), 0.0, 0, assign=False)
            gls, _, lops = local_search(lat, assign_goals(prev, gre), rounds=1)
            emit('greedy re-placement + LS', gls, g_ms, gev + lops)
            goal, ev, _ = lat.reach_greedy(prev, 120.0, local_rounds=1, ls_radius_m=LS_R)
            emit('RCG 120', goal, 0.0, ev, assign=False)
        for lam in SWS_LAMS:
            t0 = time.perf_counter()
            goal, st = sparse_warm_start(lat, prev, new, lam_pct=lam)
            emit(f'sws-r lam{lam:g}', goal, (time.perf_counter() - t0) * 1000, st['evals'],
                 extra={'lam': lam, 'moves': st['moves'], 'moved_uavs': st['moved_uavs'], 'forced': st['forced'],
                        'track_rejects': st['track_rejects']}, assign=False)
        if methods == 'all':                                     # ablation: transit rule off (primary lambda)
            t0 = time.perf_counter()
            goal, st = sparse_warm_start(lat, prev, new, lam_pct=1.0, transit_clear_m=0.0)
            emit('sws-r lam1 notrack', goal, (time.perf_counter() - t0) * 1000, st['evals'],
                 extra={'lam': 1.0, 'moves': st['moves'], 'moved_uavs': st['moved_uavs'], 'forced': st['forced']},
                 assign=False)
        for sd in range(seeds):
            s_ = 1000 * idx + sd
            t0 = time.perf_counter()
            goal, st = sparse_warm_start(lat, prev, new, lam_pct=0.0, polish_evals=POLISH, seed=s_)
            emit('sws-r lam0 polish', goal, (time.perf_counter() - t0) * 1000, st['evals'], sd,
                 extra={'moves': st['moves'], 'moved_uavs': st['moved_uavs'], 'polished': st['polished']},
                 assign=False)
            if methods == 'all':
                r = _wsr(new, prev, n, s_)
                emit('de-wsr 4000', r.positions, r.solve_time_ms, r.evals_used * n, sd, assign=False)
    return rows


# ================================================================ missions (R13 protocol, SWS-R added)
MISSION_METHODS = ['static', 'greedy re-placement', 'greedy re-placement + LS', 'RCG 360', 'RCG-A', 'cmaes-wsr',
                   'sws-r lam0', 'sws-r lam1']


def task_mission(args):
    idx, n, seeds, base_seed = args
    from sar_coverage_planner.agent.events import MessageGenerator
    scen0 = make_scenario(idx, n, AREA[n], base_seed=base_seed, min_separation_m=10.0)
    gen = MessageGenerator(scen0, seed=9000 + idx + (0 if base_seed == TEST_SEED else base_seed))
    rng = np.random.default_rng(idx if base_seed == TEST_SEED else [base_seed, idx])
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
            post = scen0.survivor_map.astype(float).copy()
            total0 = float(post.sum())
            pos = init.copy()
            plan = None
            ev_i, next_replan = 0, REPLAN_S
            pd_t, solve_s, km, rejected, replans, moved = [], 0.0, 0.0, 0, 0, 0
            for t in np.arange(0.0, 1800.0 + 1e-9, DT_M):
                if plan is not None:
                    trajs, delays, ts = plan
                    k = int(round((t - ts) / DT))
                    pos = np.array([tr[int(np.clip(k - d, 0, len(tr) - 1))] for tr, d in zip(trajs, delays)])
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
                trig = False
                while ev_i < len(events) and events[ev_i][0] <= t:
                    upd = events[ev_i][1]
                    prev_ids = list(ids)
                    before = scen.survivor_map
                    scen, ids = apply_update(scen, upd, ids)
                    post = post + np.maximum(scen.survivor_map - before, 0)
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
                    goal = lat.reach_greedy(pos, float(meth.split()[1]), local_rounds=1, ls_radius_m=LS_R)[0]
                elif meth.startswith('sws-r'):
                    goal, st = sparse_warm_start(lat, pos, ps, lam_pct=float(meth.split('lam')[1]))
                    moved += st['moved_uavs']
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
                    continue
                g2, ok, layered, T, dsum, dmax, trajs, delays = execute(pos, goal, ps, pcache, el)
                if not ok:
                    rejected += 1
                    continue
                km += dsum / 1000.0
                plan = (trajs, delays, float(t))
            pd = np.array(pd_t)
            etd = float((getattr(np, "trapezoid", None) or np.trapz)(1.0 - pd[:, 1], pd[:, 0]))
            rows.append({'scenario': idx, 'n_uavs': n, 'method': meth, 'seed': sd, 'base_seed': base_seed,
                         'pd_final': float(pd[-1, 1]), 'pd_600': float(np.interp(600, pd[:, 0], pd[:, 1])),
                         'etd_s': etd, 'km': km, 'solve_s': solve_s, 'replans': replans, 'rejected': rejected,
                         'moved_uavs': moved, 'pd_curve': [(float(a), round(float(b), 5)) for a, b in pd[::12]]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['replan', 'mission', 'dev'])
    ap.add_argument('--workers', type=int, default=120)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--base-seed', type=int, default=FRESH_SEED)
    ap.add_argument('--ns', default='5,20,100')
    ap.add_argument('--skip-from', default=None, help='earlier result file: skip the tasks it already holds')
    a = ap.parse_args()
    ns = tuple(int(x) for x in a.ns.split(','))
    if a.cmd == 'dev':                                   # tuning scenarios only
        rec = Recorder('r19_dev', {'base_seed': TUNE_SEED, 'ns': list(ns), 'note': 'development on tuning scenarios'})
        tasks = [(i, n, 1, 'greedy+ls', TUNE_SEED, 'fast') for n in ns for i in range(a.scenarios)]
        fn = task_replan
    elif a.cmd == 'replan':
        assert a.base_seed in (FRESH_SEED, TEST_SEED)
        rec = Recorder(f'r19_replan_s{a.base_seed}', {'base_seed': a.base_seed, 'sws_lams': list(SWS_LAMS),
                                                      'polish': POLISH, 'rcg': list(RCG_SWEEP), 'seeds': a.seeds,
                                                      'changes': list(CHANGES),
                                                      'note': 'prereg docs/preregistrations/R19_SWSR_PREREGISTRATION.md'})
        done = set()
        if a.skip_from:                                  # resume: a task writes its rows only when it has finished
            import json
            for line in open(a.skip_from):               # complete = its last row (DE WS-R, last seed) is there
                try:
                    d = json.loads(line)
                except ValueError:                       # a line cut off when the earlier run was stopped
                    continue
                if d.get('method') == 'de-wsr 4000' and d.get('seed') == a.seeds - 1:
                    done.add((d['scenario'], d['n_uavs'], d['incumbent'], d['change']))
        tasks = [(i, n, a.seeds, inc, a.base_seed, 'all', ci) for n in ns for i in range(a.scenarios)
                 for inc in ('greedy', 'greedy+ls', 'de') for ci, kind in enumerate(CHANGES)
                 if (i, n, inc, kind) not in done]
        print(f'{len(tasks)} tasks ({len(done)} skipped from {a.skip_from})', flush=True)
        fn = task_replan
    else:
        assert a.base_seed in (FRESH_SEED, TEST_SEED)
        mns = tuple(int(x) for x in a.ns.split(',')) if a.ns != '5,20,100' else (10, 20, 50)
        rec = Recorder(f'r19_mission_s{a.base_seed}', {'base_seed': a.base_seed, 'methods': MISSION_METHODS,
                                                       'tau': TAU, 'replan_s': REPLAN_S, 'seeds': a.seeds})
        tasks = [(i, n, a.seeds, a.base_seed) for n in mns for i in range(a.scenarios)]
        fn = task_mission
    tasks.sort(key=lambda t: -t[1])
    run_parallel(fn, tasks, a.workers, rec, log_every=20)
    rec.close()


if __name__ == '__main__':
    main()
