#!/usr/bin/env python3
"""
Build replay files for px4_bridge.py (run on the simulation host, not locally).

  synthetic  small scripted mission: planner solve at t=0, a new survivor
             cluster at --t2 (cold re-solve), a UAV fault at --t3 (cold re-solve
             with one UAV fewer); re-plan rounds deconflicted with
             schedule_departures (the initial round departs together, as in E3).
  e3-oracle  one E3 mission (make_scenario(idx, 8, 2000, 5000), message
             stream drawn exactly as e3_mission.py make-missions but with
             template text) flown by MissionRunner with the oracle agent
             (ground-truth updates, RulePolicy), ideal or nominal link.
  e3-sitl    one E3/E6 mission on the probed AirSim terrain of --env (terrain-
             consistent scenario, SEP_PLAN 20 m) run through MissionRunner with
             the oracle or the cross-check agent (--agent xcheck: qwen3:8b via
             Ollama + rule channel) on the messages of the missions file.
  from-e3    extract dispatches/timeline of one row of an E3 results JSONL.

Usage:
  make_replay.py synthetic --idx 0 --n 4 --area 1000 --out syn4.json
  make_replay.py e3-oracle --mission 0 --out e3_m0_oracle.json
  make_replay.py from-e3 RESULTS.jsonl --mission 0 --agent xcheck --out e3_m0.json
"""

import argparse
import json
import os

import numpy as np

import px4_common  # noqa: F401  (sets sys.path)
from common import make_scenario
from sar_coverage_planner.agent.updates import apply_update
from sar_coverage_planner.deconfliction import schedule_departures
from sar_coverage_planner.solvers import solve


def _np(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def synthetic(a):
    scen = make_scenario(a.idx, a.n, a.area, base_seed=a.base_seed)
    ids = list(range(1, a.n + 1))
    disp, timeline, truth = [], [{'t': 0.0, 'active': list(ids)}], []
    rng = np.random.default_rng(a.idx)

    v = scen.transit_speed_ms
    launch = np.array([*scen.launch_position, scen.alt_min])
    legs = {}                                   # uid -> (a, b, t0, t1), MissionRunner model

    def at(uid, t):
        pa, pb, t0, t1 = legs[uid]
        f = np.clip((t - t0) / max(t1 - t0, 1e-9), 0.0, 1.0)
        return pa + (pb - pa) * f

    def dispatch(t, plan, ids):
        """Re-plan rounds get departure delays from schedule_departures on the
        straight planned legs (min_sep 10 m, crossing gap 5 s), as the E3
        verifier does; the initial round departs together (as in MissionRunner)."""
        starts = [launch if t == 0 else at(uid, t) for uid in ids]
        delays = np.zeros(len(ids))
        if t > 0 and a.deconflict:
            dtr = 0.5
            trajs = []
            for p0, p1 in zip(starts, plan):
                k = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / v / dtr)))
                trajs.append(p0 + np.linspace(0, 1, k + 1)[:, None] * (p1 - p0))
            delays = schedule_departures(trajs, dtr, min_sep=10.0, crossing_gap=5.0).delays_s
        for k, uid in enumerate(ids):
            dep = t + float(delays[k])
            legs[uid] = (starts[k], plan[k], dep, dep + np.linalg.norm(plan[k] - starts[k]) / v)
            disp.append({'t': t, 'uav': uid, 'goal': plan[k].tolist(), 'depart': dep,
                         'source': 'initial' if t == 0 else 'gcs'})

    res = solve(scen, algo='de', mode='cf', budget=a.budget, seed=1)
    dispatch(0.0, res.positions, ids)
    scores = [float(res.score)]
    # t2: new survivor cluster far from the current deployment centroid
    L = a.area
    upd = {'kind': 'survivor', 'x': float(rng.uniform(0.6, 0.9) * L),
           'y': float(rng.uniform(0.6, 0.9) * L), 'radius': 0.1 * L, 'weight': 0.9}
    scen, ids = apply_update(scen, upd, ids)
    truth.append({'t': a.t2, 'truth': upd})
    res = solve(scen, algo='de', mode='cf', budget=a.budget, seed=2)
    dispatch(a.t2 + 1.0, res.positions, ids)
    scores.append(float(res.score))
    # t3: last UAV fails; remaining UAVs re-solve
    upd = {'kind': 'uav_fault', 'uav': ids[-1], 'action': 'rtl'}
    scen, ids = apply_update(scen, upd, ids)
    truth.append({'t': a.t3, 'truth': upd})
    timeline.append({'t': a.t3, 'active': list(ids)})
    res = solve(scen, algo='de', mode='cf', budget=a.budget, seed=3)
    dispatch(a.t3 + 1.0, res.positions, ids)
    scores.append(float(res.score))
    return {'kind': 'synthetic',
            'scenario': {'idx': a.idx, 'n_uavs': a.n, 'area_m': a.area,
                         'base_seed': a.base_seed},
            'dispatches': disp, 'timeline': timeline, 'truth_updates': truth,
            'horizon_s': a.horizon, 'planner_scores': scores}


def e3_oracle(a):
    from sar_coverage_planner.agent.events import FieldMessage, MessageGenerator
    from sar_coverage_planner.agent.mission import MissionConfig, MissionRunner, RulePolicy
    from sar_coverage_planner.comms import NetworkModel, RadioParams
    from e3_mission import FAMILY_PLAN, N_UAVS, AREA
    idx = a.mission
    scen = make_scenario(idx, N_UAVS, AREA, base_seed=5000)
    gen = MessageGenerator(scen, seed=9000 + idx)
    rng = np.random.default_rng(idx)
    times = np.sort(rng.uniform(60.0, 1740.0, len(FAMILY_PLAN)))
    fams = list(rng.permutation(FAMILY_PLAN))
    weather, active, msgs = scen.weather, list(range(1, N_UAVS + 1)), []
    for t, fam in zip(times, fams):
        m = gen.draw(float(t), fam, current_weather=weather, active=active)
        if m.truth['kind'] == 'weather':
            weather = m.truth['condition']
        if m.truth['kind'] == 'uav_fault':
            active = [x for x in active if x != m.truth['uav']]
        msgs.append(FieldMessage(m.t, m.text, m.truth, fam, m.meta))
    net = None if a.link == 'ideal' else NetworkModel.from_scenario(scen, radio=RadioParams())
    mc = MissionConfig(horizon_s=a.horizon, seed=idx, lost_link=a.lost_link)
    out = MissionRunner(scen, msgs, None, RulePolicy(), network=net, config=mc).run()
    truth = [{'t': m.t, 'truth': m.truth} for m in msgs
             if m.truth['kind'] != 'none' and m.t <= a.horizon]
    return {'kind': 'e3-oracle', 'agent': 'oracle', 'link': a.link, 'lost_link': a.lost_link,
            'scenario': {'idx': idx, 'n_uavs': N_UAVS, 'area_m': AREA, 'base_seed': 5000},
            'dispatches': out['dispatches'], 'timeline': out['timeline'],
            'truth_updates': truth, 'horizon_s': a.horizon, 'J_model': out['J']}


def e3_sitl(a):
    """One E3/E6 mission on the AirSim terrain: make_scenario(idx, n, 2000, 5000,
    min_separation_m=20) with elevation_map = probed AirSim terrain of the window
    the bridge flies (px4_common.with_airsim_terrain), the mission's messages from
    the missions file (idx = the mission's 'mission' field, n = its 'n_uavs'), run
    through MissionRunner with the E3 configuration and --agent:
      oracle  interpreter None (ground-truth updates), RulePolicy(cmaes, ga)
      xcheck  CrossCheckedInterpreter(LLMInterpreter(scen, --ollama, --model,
              extra_body=--extra), RuleInterpreter(scen), pos_tol_m=0.03*2000),
              RulePolicy(cmaes, ga)  (the proposed agent, as e3_mission.build)
    MissionConfig(horizon_s, seed=idx, lost_link='repair', initial_algo='ga'),
    network = NetworkModel.from_scenario(scen)."""
    import time
    from sar_coverage_planner.agent.events import FieldMessage
    from sar_coverage_planner.agent.interpreters import LLMInterpreter, RuleInterpreter
    from sar_coverage_planner.agent.mission import MissionConfig, MissionRunner, RulePolicy
    from sar_coverage_planner.agent.safety import CrossCheckedInterpreter
    from sar_coverage_planner.comms import NetworkModel
    from px4_common import scenario_from_replay
    mission = None
    with open(a.missions) as f:
        for line in f:
            row = json.loads(line)
            if not row.get('_meta') and row.get('mission') == a.mission:
                mission = row
                break
    if mission is None:
        raise SystemExit(f'mission {a.mission} not in {a.missions}')
    n = int(mission.get('n_uavs', 8))
    sc = {'idx': a.mission, 'n_uavs': n, 'area_m': 2000.0, 'base_seed': a.base_seed,
          'min_separation_m': a.sep_plan, 'terrain_env': a.env}
    scen = scenario_from_replay({'scenario': sc})
    msgs = [FieldMessage(m['t'], m['text'], m['truth'], m['family'], m.get('meta', {}))
            for m in mission['messages']]
    extra = json.loads(a.extra) if a.extra else None
    if a.agent == 'oracle':
        interp = None
    else:
        llm = LLMInterpreter(scen, a.ollama, a.model, extra_body=extra)
        interp = CrossCheckedInterpreter(llm, RuleInterpreter(scen), pos_tol_m=0.03 * 2000.0)
    mc = MissionConfig(horizon_s=a.horizon, seed=a.mission, lost_link='repair',
                       initial_algo=a.initial_algo, initial_mode=a.initial_mode,
                       initial_budget=a.initial_budget, track_margin_m=a.track_margin,
                       layer_fallback=a.layer_fallback, require_verified_initial=a.require_verified_initial,
                       pad_spacing_m=a.pad_spacing, fault_keepout=a.fault_keepout,
                       immediate_exit=a.immediate_exit, footprint_keepout=a.footprint_keepout,
                       survivor_priority=a.survivor_priority)
    class Recording(MissionRunner):
        """MissionRunner that records the agent's belief no-fly zones after every
        handled message (for the SITL NFZ attribution: known vs unknown zones)."""
        def _handle(self, msg, oracle=False):
            rec = super()._handle(msg, oracle=oracle)
            z = [list(map(float, q)) for q in self.belief.no_fly_zones]
            if not belief_nfz or belief_nfz[-1]['zones'] != z:
                belief_nfz.append({'t': float(msg.t), 'zones': z})
            return rec

    belief_nfz = [{'t': 0.0, 'zones': [list(map(float, q)) for q in scen.no_fly_zones]}]
    t0 = time.time()
    warm = {'warm_fraction': a.ws_rho, 'warm_sigma': a.ws_sigma} if a.ws_rho is not None else None
    policy = RulePolicy(ws_algo=a.ws_algo, cf_algo=a.cf_algo, ws_budget=a.ws_budget,
                        cf_budget=a.cf_budget, ws_repair=a.ws_repair, ws_warm=warm,
                        ws_params={'reach_m': a.reach_m} if a.reach_m is not None else None)
    runner = Recording(scen, msgs, interp, policy,
                       network=None if a.no_network else NetworkModel.from_scenario(scen),
                       config=mc)
    out = runner.run()
    wall = time.time() - t0
    recs = out['records']
    verdicts = [r['verdict'] for r in recs if r.get('verdict')]
    rejected = [{'t': r['t'], 'family': r.get('family'), 'reasons': r['verdict'].get('reasons')}
                for r in recs if r.get('verdict') and not r['verdict'].get('accepted', True)]
    truth = [{'t': m['t'], 'truth': m['truth']} for m in mission['messages']
             if m['truth']['kind'] != 'none' and m['t'] <= a.horizon]
    events = [{k: r.get(k) for k in ('t', 'sent_t', 'family', 'truth', 'interp',
                                      'interp_source', 'interp_error', 'verdict', 'delivered',
                                      'true_violation', 'reason_s', 'solve_s')} for r in recs]
    return {'kind': 'sitl-mission', 'agent': a.agent, 'link': 'nominal', 'lost_link': 'repair',
            'model': a.model if a.agent != 'oracle' else None,
            'extra_body': extra if a.agent != 'oracle' else None,
            'network': None if a.no_network else 'NetworkModel.from_scenario',
            'policy': f"RulePolicy(ws_algo={a.ws_algo!r}, cf_algo={a.cf_algo!r}, ws_repair={a.ws_repair}, ws_rho={a.ws_rho}, ws_sigma={a.ws_sigma}, reach_m={a.reach_m}, "
                      f"ws_budget={a.ws_budget}, cf_budget={a.cf_budget}), "
                      f"initial_algo={a.initial_algo!r}, initial_mode={a.initial_mode!r}, "
                      f"initial_budget={a.initial_budget}",
            'missions_file': os.path.basename(a.missions),
            'scenario': sc, 'elevation_range_m': list(scen.elevation_range),
            'dispatches': out['dispatches'], 'timeline': out['timeline'],
            'truth_updates': truth, 'horizon_s': a.horizon, 'J_model': out['J'],
            'nfz_violation_fraction': out.get('nfz_violation_fraction'),
            'sep_violation_fraction': out.get('sep_violation_fraction'),
            'min_separation_model_m': out.get('min_separation_m'),
            'disconnected_fraction': out.get('disconnected_fraction'),
            'link_events': len(out['link_events']),
            'operator_queries_loop': out.get('operator_queries', 0),
            'operator_answers': out.get('operator_answers', 0),
            'operator_queries_interp': getattr(interp, 'operator_queries', None),
            'xcheck_agreement': getattr(interp, 'agreement_rate', None),
            'true_violations': int(sum((r.get('true_violation') or 0) > 0 for r in recs)),
            'verifier': {'checked': len(verdicts), 'rejected': len(rejected),
                         'rejections': rejected},
            'events': events,
            'belief_nfz_timeline': belief_nfz,
            'immediate_exits': getattr(runner, 'exits', []),
            'initial_verdict': getattr(runner, 'initial_verdict', None),
            'code_commit': __import__('common').git_commit(),
            'final_belief_nfz': [list(map(float, q)) for q in runner.belief.no_fly_zones],
            'dispatches_have_waypoints': all('waypoints' in d for d in out['dispatches']),
            'mission_loop_wall_s': round(wall, 1)}


def from_e3(a):
    with open(a.results) as f:
        for line in f:
            row = json.loads(line)
            if row.get('_meta') or row.get('mission') != a.mission:
                continue
            if a.agent and row.get('agent') != a.agent:
                continue
            if a.link and row.get('link') != a.link:
                continue
            return {'kind': 'e3-row', 'config': {k: row.get(k) for k in
                                                 ('agent', 'link', 'lost_link', 'comm_aware')},
                    'scenario': {'idx': a.mission, 'n_uavs': 8, 'area_m': 2000.0,
                                 'base_seed': 5000},
                    'dispatches': row['dispatches'], 'timeline': row['timeline'],
                    'horizon_s': 1800.0, 'J_model': row.get('J')}
    raise SystemExit('no matching row')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('synthetic')
    s.add_argument('--idx', type=int, default=0)
    s.add_argument('--n', type=int, default=4)
    s.add_argument('--area', type=float, default=1000.0)
    s.add_argument('--base-seed', type=int, default=5000)
    s.add_argument('--budget', type=int, default=2000)
    s.add_argument('--t2', type=float, default=100.0)
    s.add_argument('--t3', type=float, default=190.0)
    s.add_argument('--no-deconflict', dest='deconflict', action='store_false')
    s.add_argument('--horizon', type=float, default=300.0)
    e = sub.add_parser('e3-oracle')
    e.add_argument('--mission', type=int, default=0)
    e.add_argument('--link', choices=['ideal', 'nominal'], default='ideal')
    e.add_argument('--lost-link', default='repair')
    e.add_argument('--horizon', type=float, default=1800.0)
    q = sub.add_parser('e3-sitl')
    q.add_argument('--mission', type=int, default=0)
    q.add_argument('--env', required=True, choices=['landscape', 'nh'])
    q.add_argument('--missions', required=True, help='E3 missions JSONL (e3_mission.py make-missions)')
    q.add_argument('--sep-plan', type=float, default=20.0, help='E3 SEP_PLAN')
    q.add_argument('--horizon', type=float, default=1800.0)
    q.add_argument('--agent', choices=['oracle', 'xcheck'], default='oracle')
    q.add_argument('--model', default='qwen3:8b')
    q.add_argument('--ollama', default='http://127.0.0.1:11434/v1')
    q.add_argument('--extra', default='{"reasoning_effort": "none"}')
    # Planner configuration (defaults = the E3 agent; the RAS campaign uses DE
    # everywhere: --ws-algo de --cf-algo de --initial-algo de --base-seed 6000).
    q.add_argument('--ws-algo', default='cmaes')
    q.add_argument('--cf-algo', default='ga')
    q.add_argument('--ws-budget', type=int, default=600)
    q.add_argument('--cf-budget', type=int, default=2500)
    q.add_argument('--initial-algo', default='ga')
    q.add_argument('--initial-mode', default='cf')
    q.add_argument('--initial-budget', type=int, default=2500)
    q.add_argument('--base-seed', type=int, default=5000)
    q.add_argument('--ws-repair', action='store_true', help='warm start with feasibility repair')
    q.add_argument('--ws-rho', type=float, default=None, help='warm fraction (default: solver)')
    q.add_argument('--ws-sigma', type=float, default=None, help='warm perturbation (default: solver)')
    q.add_argument('--reach-m', type=float, default=None, help="ws-algo 'rcg': reach radius (m)")
    q.add_argument('--track-margin', type=float, default=None,
                   help='verifier tracking margin (m) added to --sep-plan (default: verifier default 7.5)')
    q.add_argument('--layer-fallback', action='store_true', help='verifier altitude-layer fallback')
    q.add_argument('--require-verified-initial', action='store_true',
                   help='fail instead of dispatching an unverified initial deployment')
    q.add_argument('--pad-spacing', type=float, default=None, help='launch-pad spacing (m); must match make_settings')
    q.add_argument('--fault-keepout', action='store_true',
                   help='keep-out zone (planning separation radius) around a faulted UAV until the end')
    q.add_argument('--footprint-keepout', action='store_true',
                   help='plan on no-fly zones widened by the largest camera footprint radius (demonstration option)')
    q.add_argument('--survivor-priority', type=float, default=1.0,
                   help='>1: a survivor report adds a priority zone of this weight (demonstration option)')
    q.add_argument('--immediate-exit', action='store_true',
                   help='UAVs inside a newly known no-fly zone take a verified shortest exit before the replan')
    q.add_argument('--no-network', action='store_true',
                   help='no radio model: no route-to-GCS penalty/check, no lost-link handling')
    r = sub.add_parser('from-e3')
    r.add_argument('results')
    r.add_argument('--mission', type=int, default=0)
    r.add_argument('--agent')
    r.add_argument('--link')
    for p in (s, e, q, r):
        p.add_argument('--out', required=True)
    a = ap.parse_args()
    rep = {'synthetic': synthetic, 'e3-oracle': e3_oracle, 'e3-sitl': e3_sitl,
           'from-e3': from_e3}[a.cmd](a)
    with open(a.out, 'w') as f:
        json.dump(rep, f, default=_np, indent=1)
    print(f"{a.out}: {len(rep['dispatches'])} dispatches, timeline {rep['timeline']}, "
          f"horizon {rep['horizon_s']} s")


if __name__ == '__main__':
    main()
