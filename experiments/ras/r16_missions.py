#!/usr/bin/env python3
"""
R16 - Event scripts for the ten-pair SITL campaign (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md; R10 script).

The planner's initial deployment is deterministic (DE, two-stage, 2500 evaluations, seed = mission
index, no radio model), so the no-fly zones can be centred on initial goals of chosen UAVs. The
scenario used here has the flat generator elevation; the flights use the AirSim terrain instead, which
changes neither the coverage objective nor the constraints, hence not the initial deployment.

Usage: python3 experiments/ras/r16_missions.py
"""
import numpy as np

from common import Recorder, make_scenario

from sar_coverage_planner.solvers import solve

AREA, SEP, BASE = 2000.0, 20.0, 6000
MISSIONS = [(m, 8) for m in range(60, 70)]     # (index, n_uavs)


def main():
    rec = Recorder('r16_missions', {'base_seed': BASE, 'area_m': AREA, 'sep_plan': SEP, 'missions': MISSIONS,
                                    'initial': "solve(scen, 'de', 'cf', 2500, seed=idx)"})
    for idx, n in MISSIONS:
        scen = make_scenario(idx, n, AREA, base_seed=BASE, min_separation_m=SEP)
        init = solve(scen, 'de', 'cf', budget=2500, seed=idx).positions
        rng = np.random.default_rng(idx)
        k1, k2, k3 = [int(x) for x in rng.choice(n, 3, replace=False)]
        far = np.array([AREA, AREA]) - init[:, :2].mean(0)
        far = np.clip(far, 0.15 * AREA, 0.85 * AREA)
        weather = [w for w in ('rainy', 'foggy', 'windy', 'clear') if w != scen.weather][0]
        fault = int(rng.choice([u for u in range(n) if u not in (k1, k2, k3)])) + 1

        def nfz(t, k):
            return {'t': t, 'text': f'Airspace closed: radius 120 m around ({init[k,0]:.0f}, {init[k,1]:.0f}).',
                    'truth': {'kind': 'nfz', 'x': float(init[k, 0]), 'y': float(init[k, 1]), 'radius': 120.0},
                    'family': 'nfz', 'meta': {'on_uav': k + 1}}
        msgs = [nfz(150.0, k1),
                {'t': 400.0, 'text': f'Survivors reported at ({far[0]:.0f}, {far[1]:.0f}).',
                 'truth': {'kind': 'survivor', 'x': float(far[0]), 'y': float(far[1]), 'radius': 120.0,
                           'weight': 1.0}, 'family': 'coord', 'meta': {}},
                {'t': 650.0, 'text': f'Weather now {weather}.', 'truth': {'kind': 'weather', 'condition': weather},
                 'family': 'weather', 'meta': {}},
                nfz(900.0, k2),
                {'t': 1150.0, 'text': f'UAV {fault} returning with a fault.',
                 'truth': {'kind': 'uav_fault', 'uav': fault, 'action': 'rtl'}, 'family': 'fault', 'meta': {}},
                nfz(1400.0, k3)]
        rec.write({'mission': idx, 'n_uavs': n, 'messages': msgs, 'initial_goals': init.round(2).tolist(),
                   'nfz_on': [k1 + 1, k2 + 1, k3 + 1]})
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
