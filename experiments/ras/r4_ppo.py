#!/usr/bin/env python3
"""
R4 - Trained PPO baseline re-evaluated on the R1 scenarios.

The policies were trained by experiments/shared/e4_ppo.py (sequential placement
environment, same scenario distribution and coverage model, 3M or 6M steps) and
not part of this repository. Scenarios are identical to R1
(common.make_scenario, base seed 1000), so scores are directly comparable with the
optimiser rows of the R1 file.

Usage:
  python3 experiments/ras/r4_ppo.py --models models/ppo_N5_s1.zip models/ppo_N10_s1.zip ...
"""

import argparse
import os
import re
import sys
import time

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared'))  # after experiments/ras

import numpy as np                                   # noqa: E402

from common import AREA, Recorder, make_scenario     # noqa: E402
from e4_ppo import PlacementEnv                      # noqa: E402

from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', required=True)
    ap.add_argument('--scenarios', type=int, default=30)
    ap.add_argument('--train-logs', nargs='*', default=[],
                    help='e4_ppo_train_*.jsonl files (training time is copied into the header)')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    import json
    train = {}
    for p in a.train_logs:
        for line in open(p):
            r = json.loads(line)
            if r.get('model'):
                train[os.path.basename(r['model'])] = {'train_s': r['train_s'], 'steps': r['steps']}
    rec = Recorder('r4_ppo', {'models': [os.path.basename(m) for m in a.models],
                              'scenarios': a.scenarios, 'training': train})
    for mp in a.models:
        name = os.path.basename(mp)
        n = int(re.search(r'N(\d+)', name).group(1))
        seed = re.search(r'_s(\d+)', name)
        seed = int(seed.group(1)) if seed else 0
        model = PPO.load(mp, device='cpu')
        area = AREA[n]
        env = PlacementEnv(n, area)
        for idx in range(a.scenarios):
            scen = make_scenario(idx, n, area)
            env.set_scenario(scen)
            obs, _ = env.reset(seed=idx)
            t0 = time.perf_counter()
            done = False
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, _ = env.step(act)
            ms = (time.perf_counter() - t0) * 1000
            feasible, pen = check_constraints(env.pos, scen)
            rec.write({'scenario': idx, 'n_uavs': n, 'area_m': area, 'phase': 'initial',
                       'perturbation': 'none', 'algo': 'ppo', 'mode': 'policy', 'budget': 0,
                       'model': name, 'train_seed': seed,
                       'score': float(compute_coverage_score(env.pos, scen)),
                       'feasible': bool(feasible), 'penalty': float(pen), 'time_ms': ms,
                       'evals_used': n, 'train': train.get(name)})
        print('done', name, flush=True)
    rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
