#!/usr/bin/env python3
"""
R6 - Scripted mission event streams for the SITL campaign (RAS manuscript).

Each mission is one R1-style scenario (make_scenario(idx, 8, 2000, base_seed=6000,
min_separation_m=20)) with a stream of field events drawn by
agent.events.MessageGenerator: survivor reports (coordinates, offset, sector),
weather changes, one UAV fault and no-fly-zone notices. The planner in the SITL
replay receives the ground-truth structured update of every event (no language
interpretation; that is the subject of a separate study) and re-plans with
warm-started DE or coarse-to-fine DE (agent.mission.RulePolicy), through the
verifier. Missions use a base seed distinct from an earlier campaign (5000).

Usage: python3 experiments/ras/r6_missions.py --n 3
"""

import argparse

import numpy as np

from common import Recorder, make_scenario

from sar_coverage_planner.agent.events import MessageGenerator

N_UAVS, AREA, SEP_PLAN, BASE_SEED = 8, 2000.0, 20.0, 6000
FAMILY_PLAN = ['coord', 'offset', 'sector', 'weather', 'weather', 'fault', 'nfz', 'nfz', 'coord']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--offset', type=int, default=0)
    a = ap.parse_args()
    rec = Recorder('r6_missions', {'n_missions': a.n, 'offset': a.offset, 'n_uavs': N_UAVS,
                                   'area_m': AREA, 'base_seed': BASE_SEED, 'sep_plan': SEP_PLAN,
                                   'family_plan': FAMILY_PLAN})
    for idx in range(a.offset, a.offset + a.n):
        scen = make_scenario(idx, N_UAVS, AREA, base_seed=BASE_SEED, min_separation_m=SEP_PLAN)
        gen = MessageGenerator(scen, seed=9000 + idx)
        rng = np.random.default_rng(idx)
        times = np.sort(rng.uniform(60.0, 1500.0, len(FAMILY_PLAN)))
        fams = list(rng.permutation(FAMILY_PLAN))
        weather, active, msgs = scen.weather, list(range(1, N_UAVS + 1)), []
        for t, fam in zip(times, fams):
            m = gen.draw(float(t), fam, current_weather=weather, active=active)
            if m.truth['kind'] == 'weather':
                weather = m.truth['condition']
            if m.truth['kind'] == 'uav_fault':
                active = [x for x in active if x != m.truth['uav']]
            msgs.append({'t': m.t, 'text': m.text, 'truth': m.truth, 'family': fam,
                         'variant': 'template', 'meta': m.meta})
        rec.write({'mission': idx, 'n_uavs': N_UAVS, 'messages': msgs,
                   'terrain': scen.terrain_type, 'weather0': scen.weather})
    rec.close()
    print('missions ->', rec.path)


if __name__ == '__main__':
    main()
