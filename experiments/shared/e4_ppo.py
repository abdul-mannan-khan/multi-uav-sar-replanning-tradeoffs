#!/usr/bin/env python3
"""
E4 - Trained deep-RL baseline (PPO) for initial deployment.

Environment: sequential placement on the same scenario distribution and coverage
model as the optimiser tools. One episode = one scenario; step k places UAV k at
an absolute (x, y, z) given by the action in [-1, 1]^3, projected onto the
single-UAV admissible set (outside no-fly zones, within energy range). Reward =
marginal coverage gain in percentage points of the scenario's survivor mass,
minus a small penalty for separation violations; the final deployment is scored
exactly like E1 (infeasible = 0).

Observation: 16x16 maps (survivor x priority x NFZ weight, current detection),
detection-model factor, launch site, and the placement index.

  train   python3 experiments/shared/e4_ppo.py train --n-uavs 5 --steps 3000000
  eval    python3 experiments/shared/e4_ppo.py eval --n-uavs 5 --model results/shared/ppo_N5.zip
          (E1 scenarios: same seeds/settings, 30 scenarios)
"""

import argparse
import time

import numpy as np

from common import RESULTS, Recorder, make_scenario, TERRAINS, WEATHERS

import gymnasium as gym
from gymnasium import spaces

from sar_coverage_planner.scenario import generate_area_scenario
from sar_coverage_planner.sensor_model import (
    P_BASE, TIME_MULTIPLIER, WEATHER_VISIBILITY, check_constraints, compute_coverage_score,
    precompute_scenario, search_bounds,
)

OBS = 16
AREA = {5: 1000.0, 10: 1000.0, 20: 2000.0, 50: 2000.0}   # matches E1 settings


class PlacementEnv(gym.Env):
    def __init__(self, n_uavs: int, area_m: float, seed_offset: int = 10_000_000):
        super().__init__()
        self.n, self.area = n_uavs, area_m
        self.seed_offset = seed_offset          # training seeds never overlap E1 (1000+)
        self.observation_space = spaces.Box(-1.0, 1.0, (2 * OBS * OBS + 4,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.rng = np.random.default_rng(0)
        self.scen = None

    def set_scenario(self, scen):
        self.fixed = scen

    def _new_scenario(self):
        if getattr(self, 'fixed', None) is not None:
            return self.fixed
        i = int(self.rng.integers(1 << 30))
        return generate_area_scenario(i, area_m=self.area, n_uavs=self.n,
                                      terrain_type=TERRAINS[i % 4], weather=WEATHERS[i % 4],
                                      seed=self.seed_offset + i % 1_000_000,
                                      alt_range=(50.0, 200.0), min_separation_m=10.0)

    def _obs(self):
        c = self.cache
        k = c.grid_h // OBS
        w = c.survivor_weighted[:OBS * k, :OBS * k].reshape(OBS, k, OBS, k).mean(axis=(1, 3))
        w = w / (w.max() + 1e-9)
        _, det = compute_coverage_score(self.pos[:self.k], self.scen, cache=c, return_map=True) \
            if self.k else (0.0, np.zeros((c.grid_h, c.grid_w)))
        d = det[:OBS * k, :OBS * k].reshape(OBS, k, OBS, k).mean(axis=(1, 3))
        env = P_BASE * WEATHER_VISIBILITY[self.scen.weather] * TIME_MULTIPLIER[self.scen.time_of_day]
        lx, ly = self.scen.launch_position
        extra = [2 * env - 1, 2 * lx / self.area - 1, 2 * ly / self.area - 1, 2 * self.k / self.n - 1]
        return np.concatenate([2 * w.ravel() - 1, 2 * d.ravel() - 1, extra]).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.scen = self._new_scenario()
        self.cache = precompute_scenario(self.scen, downsample=2)
        b = search_bounds(self.scen)
        self.lb = np.array([x[0] for x in b[:3]])
        self.ub = np.array([x[1] for x in b[:3]])
        self.total = float(self.cache.survivor_weighted.sum()) + 1e-9
        self.pos = np.zeros((self.n, 3))
        self.k, self.score = 0, 0.0
        return self._obs(), {}

    def _project(self, q):
        """Map an action to the nearest admissible single-UAV position: out of
        no-fly zones (radially, 1 m past the edge) and within energy range of the
        launch site. Inter-UAV separation is left to the reward."""
        q = np.clip(q, self.lb, self.ub)
        for cx, cy, r in self.scen.no_fly_zones:
            d = np.hypot(q[0] - cx, q[1] - cy)
            if d < r:
                u = (q[:2] - [cx, cy]) / d if d > 1e-6 else np.array([1.0, 0.0])
                q[:2] = np.array([cx, cy]) + u * (r + 1.0)
        s = self.scen
        lx, ly = s.launch_position
        reach = 0.85 * s.battery_wh * 3600.0 * max(s.transit_speed_ms, 1.0) / (2 * s.cruise_power_w)
        v = q - np.array([lx, ly, 0.0])
        dist = float(np.linalg.norm(v))
        if dist > reach:
            q = np.array([lx, ly, 0.0]) + v * (reach / dist) * 0.999
        return np.clip(q, self.lb, self.ub)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.pos[self.k] = self._project(self.lb + (a + 1) / 2 * (self.ub - self.lb))
        self.k += 1
        new = compute_coverage_score(self.pos[:self.k], self.scen, cache=self.cache)
        pen = check_constraints(self.pos[:self.k], _sub(self.scen, self.k))[1]
        # Reward in percentage points of survivor mass covered; small separation penalty.
        reward = 100.0 * (new - self.score) / self.total - 0.01 * min(pen, 100.0)
        self.score = new
        done = self.k == self.n
        return self._obs(), float(reward), done, False, {}


def _sub(scen, k):
    import copy
    s = copy.copy(scen)
    s.n_uavs = k
    return s


def train(a):
    import torch
    torch.set_num_threads(1)                 # one thread per process; envs run in parallel
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    area = AREA[a.n_uavs]
    env = make_vec_env(lambda: PlacementEnv(a.n_uavs, area), n_envs=a.envs, seed=a.seed,
                       vec_env_cls=SubprocVecEnv)
    model = PPO('MlpPolicy', env, n_steps=256,
                batch_size=512, learning_rate=3e-4, gamma=1.0, gae_lambda=0.95, ent_coef=0.0,
                policy_kwargs={'net_arch': [256, 256]}, seed=a.seed, verbose=0, device='cpu')
    t0 = time.time()
    model.learn(total_timesteps=a.steps)
    path = RESULTS / f'ppo_N{a.n_uavs}{"_" + a.tag if a.tag else ""}.zip'
    RESULTS.mkdir(parents=True, exist_ok=True)
    model.save(path)
    rec = Recorder(f'e4_ppo_train_N{a.n_uavs}{"_" + a.tag if a.tag else ""}', vars(a))
    rec.write({'model': str(path), 'train_s': time.time() - t0, 'steps': a.steps})
    rec.close()
    print(f'trained in {time.time() - t0:.0f}s -> {path}')


def evaluate(a):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    model = PPO.load(a.model, device='cpu')
    area = AREA[a.n_uavs]
    rec = Recorder(f'e4_ppo_eval_N{a.n_uavs}{"_" + a.tag if a.tag else ""}', vars(a))
    env = PlacementEnv(a.n_uavs, area)
    for idx in range(a.scenarios):
        scen = make_scenario(idx, a.n_uavs, area)          # identical to E1
        env.set_scenario(scen)
        obs, _ = env.reset(seed=idx)
        t0 = time.perf_counter()
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(act)
        ms = (time.perf_counter() - t0) * 1000
        feasible, pen = check_constraints(env.pos, scen)
        rec.write({'scenario': idx, 'n_uavs': a.n_uavs, 'area_m': area, 'phase': 'initial',
                   'perturbation': 'none', 'algo': 'ppo', 'mode': 'policy', 'budget': 0,
                   'score': float(compute_coverage_score(env.pos, scen)),
                   'feasible': bool(feasible), 'penalty': float(pen), 'time_ms': ms,
                   'evals_used': a.n_uavs})
    rec.close()
    print('eval ->', rec.path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--n-uavs', type=int, default=5)
    t.add_argument('--steps', type=int, default=3_000_000)
    t.add_argument('--envs', type=int, default=32)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--tag', default='')
    e = sub.add_parser('eval')
    e.add_argument('--n-uavs', type=int, default=5)
    e.add_argument('--model', required=True)
    e.add_argument('--scenarios', type=int, default=30)
    e.add_argument('--tag', default='')
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else evaluate(a)


if __name__ == '__main__':
    main()
