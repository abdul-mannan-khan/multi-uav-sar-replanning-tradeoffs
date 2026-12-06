#!/usr/bin/env python3
"""
R21 - PPO placement policy with an admissibility mask (Reviewer 1, Major 9).

Preregistration: docs/preregistrations/R21_MASKED_PPO_PREREGISTRATION.md. Same sequential placement task, observation,
reward and network as the unmasked policies of R4 (experiments/shared/e4_ppo.py). The action is a hover point on a
G x G x NZA lattice; points that would violate a constraint with the UAVs already placed are masked out
(invalid-action masking, MaskablePPO of sb3-contrib).

  train   python3 experiments/ras/r21_ppo_masked.py train --n-uavs 10 --seed 1
  test    python3 experiments/ras/r21_ppo_masked.py test
"""

import argparse
import json
import os
import sys
import time

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'shared'))  # after experiments/ras

import numpy as np                                                    # noqa: E402
from gymnasium import spaces                                          # noqa: E402

from common import AREA, RESULTS, Recorder, TERRAINS, WEATHERS, make_scenario      # noqa: E402
from e4_ppo import PlacementEnv, _sub                                 # noqa: E402

from sar_coverage_planner.scenario import generate_area_scenario      # noqa: E402
from sar_coverage_planner.sensor_model import (                       # noqa: E402
    check_constraints, compute_coverage_score, precompute_scenario)

# ---- preregistered constants
G, NZA = 20, 4                    # action lattice: 20 x 20 hover points, 4 altitude levels
TEAMS = (5, 10, 20)
SEEDS = (1, 2, 3, 4, 5)
EVAL_EVERY = 500_000              # validation every 500k environment steps
MIN_STEPS, MAX_STEPS = 3_000_000, 10_000_000
WINDOW = 2_000_000                # stopping window
EPS = 0.25                        # percentage points of survivor mass
N_VAL, VAL_SEED = 30, 20_000_000  # validation scenarios (training 10,000,000+, test 1000+)
N_TEST = 30
WORK = RESULTS / 'r21_work'


class MaskedPlacementEnv(PlacementEnv):
    """Sequential placement on a lattice with invalid-action masking."""

    def __init__(self, n_uavs, area_m, seed_offset=10_000_000):
        super().__init__(n_uavs, area_m, seed_offset)
        self.action_space = spaces.Discrete(G * G * NZA)

    def _new_scenario(self):
        if getattr(self, 'fixed', None) is not None:
            return self.fixed
        i = int(self.rng.integers(1 << 30))
        return generate_area_scenario(i, area_m=self.area, n_uavs=self.n,
                                      terrain_type=TERRAINS[i % 4], weather=WEATHERS[(i // 4) % 4],
                                      seed=self.seed_offset + i % 1_000_000,
                                      alt_range=(50.0, 200.0), min_separation_m=10.0)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        s = self.scen
        xs = self.lb[0] + (np.arange(G) + 0.5) / G * (self.ub[0] - self.lb[0])
        ys = self.lb[1] + (np.arange(G) + 0.5) / G * (self.ub[1] - self.lb[1])
        zs = np.linspace(self.lb[2], self.ub[2], NZA)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        self.cand = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        ok = np.ones(len(self.cand), bool)
        for cx, cy, r in s.no_fly_zones:                               # outside every no-fly zone
            ok &= np.hypot(self.cand[:, 0] - cx, self.cand[:, 1] - cy) > r + 1e-6
        lx, ly = s.launch_position                                     # 15 % battery reserve after the round trip
        d = np.sqrt((self.cand[:, 0] - lx) ** 2 + (self.cand[:, 1] - ly) ** 2 + self.cand[:, 2] ** 2)
        wh = s.cruise_power_w * 2.0 * d / (max(s.transit_speed_ms, 1.0) * 3600.0)
        ok &= s.battery_wh - wh >= 0.15 * s.battery_wh + 1e-9
        self.static = ok
        return obs, info

    def action_masks(self):
        m = self.static.copy()
        if self.k:
            p = self.pos[:self.k]
            d3 = np.linalg.norm(self.cand[:, None, :] - p[None, :, :], axis=-1)
            m &= (d3 >= getattr(self.scen, 'min_separation_m', 0.0) + 1e-6).all(axis=1)
            if getattr(self.scen, 'connectivity_required', False):
                d2 = np.hypot(self.cand[:, None, 0] - p[None, :, 0], self.cand[:, None, 1] - p[None, :, 1])
                m &= (d2 <= self.scen.max_separation_m - 1e-6).all(axis=1)
        if not m.any():
            m[:] = True                                                # nothing admissible: the final check scores it
        return m

    def step(self, action):
        self.pos[self.k] = self.cand[int(action)]
        self.k += 1
        new = compute_coverage_score(self.pos[:self.k], self.scen, cache=self.cache)
        pen = check_constraints(self.pos[:self.k], _sub(self.scen, self.k))[1]
        reward = 100.0 * (new - self.score) / self.total - 0.01 * min(pen, 100.0)
        self.score = new
        return self._obs(), float(reward), self.k == self.n, False, {}


def val_scenario(idx, n):
    return make_scenario(idx, n, AREA[n], base_seed=VAL_SEED)


def rollout(model, env, scen, seed):
    """One deterministic episode. Returns positions, summed reward and the critic's value at the first state."""
    import torch
    env.set_scenario(scen)
    obs, _ = env.reset(seed=seed)
    with torch.no_grad():
        v0 = float(model.policy.predict_values(model.policy.obs_to_tensor(obs)[0]).item())
    done, ret = False, 0.0
    while not done:
        act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, r, done, _, _ = env.step(int(act))
        ret += r
    return env.pos.copy(), ret, v0


def score_pct(pos, scen, total):
    feasible, pen = check_constraints(pos, scen)
    sc = float(compute_coverage_score(pos, scen))
    return (100.0 * sc / total if feasible else 0.0), bool(feasible), float(pen), sc


# ---------------------------------------------------------------- stopping rule (preregistered)
def curve_path(n, seed):
    return WORK / f'curve_N{n}_s{seed}.jsonl'


def read_curve(n, seed):
    p = curve_path(n, seed)
    if not p.exists():
        return []
    return [json.loads(x)['val'] for x in open(p) if x.strip()]


def rule_met(curves, k):
    """True if, at evaluation k (0-based), every seed's best validation value gained less than EPS over WINDOW."""
    if (k + 1) * EVAL_EVERY < MIN_STEPS:
        return False
    w = WINDOW // EVAL_EVERY
    return all(max(c[:k + 1]) - max(c[:k + 1 - w]) < EPS for c in curves)


def stop_marker(n):
    return WORK / f'stop_N{n}.json'


def read_stop(n):
    p = stop_marker(n)
    return json.loads(p.read_text())['k'] if p.exists() else None


def write_stop(n, k, reason):
    p = stop_marker(n)
    if not p.exists():
        tmp = p.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps({'n_uavs': n, 'k': k, 'steps': (k + 1) * EVAL_EVERY, 'reason': reason}))
        try:
            os.link(tmp, p)                                            # atomic, first writer wins
        except FileExistsError:
            pass
        tmp.unlink()


def train(a):
    import torch
    torch.set_num_threads(int(os.environ.get('R21_TORCH_THREADS', '1')))   # threads of the network update only
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    n, seed, area = a.n_uavs, a.seed, AREA[a.n_uavs]
    WORK.mkdir(parents=True, exist_ok=True)
    eval_every = a.eval_every or EVAL_EVERY
    max_steps = a.max_steps or MAX_STEPS
    vals = [val_scenario(i, n) for i in range(a.n_val)]
    totals = [float(precompute_scenario(s, downsample=1).survivor_weighted.sum()) + 1e-9 for s in vals]
    venv = MaskedPlacementEnv(n, area)
    t0 = time.time()

    class Curve(BaseCallback):
        def __init__(self):
            super().__init__()
            self.k = 0

        def _on_step(self):
            if self.num_timesteps < (self.k + 1) * eval_every:
                return True
            k = self.k
            res = [score_pct(rollout(self.model, venv, s, i)[0], s, t) for i, (s, t) in enumerate(zip(vals, totals))]
            row = {'n_uavs': n, 'seed': seed, 'k': k, 'steps': int(self.num_timesteps),
                   'val': float(np.mean([r[0] for r in res])), 'val_feasible': float(np.mean([r[1] for r in res])),
                   'elapsed_s': time.time() - t0}
            with open(curve_path(n, seed), 'a') as f:
                f.write(json.dumps(row) + '\n')
            self.model.save(WORK / f'ckpt_N{n}_s{seed}_k{k}.zip')
            print(json.dumps(row), flush=True)
            self.k += 1
            if a.smoke:
                return self.num_timesteps < max_steps
            s = read_stop(n)
            if s is not None and s <= k:
                return False
            if (k + 1) * eval_every >= MIN_STEPS:
                t_wait = time.time()
                while time.time() - t_wait < 1800:                     # wait for the other seeds to reach k
                    curves = [read_curve(n, s_) for s_ in SEEDS]
                    if all(len(c) > k for c in curves):
                        if rule_met(curves, k):
                            write_stop(n, k, 'rule')
                            return False
                        break
                    if read_stop(n) is not None:
                        return False
                    time.sleep(15)
            if (k + 1) * eval_every >= max_steps:
                write_stop(n, k, 'max_budget')
                return False
            return True

    env = make_vec_env(lambda: MaskedPlacementEnv(n, area), n_envs=a.envs, seed=seed, vec_env_cls=SubprocVecEnv)
    model = MaskablePPO('MlpPolicy', env, n_steps=8192 // a.envs, batch_size=512, learning_rate=3e-4, gamma=1.0,
                        gae_lambda=0.95, ent_coef=0.01, policy_kwargs={'net_arch': [256, 256]}, seed=seed,
                        verbose=0, device='cpu')
    model.learn(total_timesteps=max_steps + eval_every, callback=Curve())
    print(f'done N={n} seed={seed} in {time.time() - t0:.0f}s', flush=True)


def test(a):
    import torch
    torch.set_num_threads(1)
    from sb3_contrib import MaskablePPO
    rec = Recorder('r21_ppo_masked', {
        'lattice': [G, G, NZA], 'teams': TEAMS, 'seeds': SEEDS, 'eval_every': EVAL_EVERY, 'min_steps': MIN_STEPS,
        'max_steps': MAX_STEPS, 'window': WINDOW, 'eps': EPS, 'n_val': N_VAL, 'val_seed': VAL_SEED,
        'n_test': N_TEST, 'algo': 'MaskablePPO', 'ent_coef': 0.01})
    for n in TEAMS:
        stop = json.loads(stop_marker(n).read_text())
        rec.write({'kind': 'stop', **stop})
        for seed in SEEDS:
            for line in open(curve_path(n, seed)):
                rec.write({'kind': 'curve', **json.loads(line)})
        env = MaskedPlacementEnv(n, AREA[n])
        for seed in SEEDS:
            model = MaskablePPO.load(WORK / f'ckpt_N{n}_s{seed}_k{stop["k"]}.zip', device='cpu')
            for idx in range(N_TEST):
                scen = make_scenario(idx, n, AREA[n])                  # the test scenarios of R1, R4 and R9
                t0 = time.perf_counter()
                pos, ret, v0 = rollout(model, env, scen, idx)
                ms = (time.perf_counter() - t0) * 1000
                feasible, pen = check_constraints(pos, scen)
                rec.write({'kind': 'test', 'scenario': idx, 'n_uavs': n, 'area_m': AREA[n], 'phase': 'initial',
                           'perturbation': 'none', 'algo': 'ppo_masked', 'mode': 'policy', 'budget': 0,
                           'model': f'ppo_masked_N{n}_s{seed}', 'train_seed': seed,
                           'score': float(compute_coverage_score(pos, scen)), 'feasible': bool(feasible),
                           'penalty': float(pen), 'time_ms': ms, 'evals_used': n, 'value0': v0, 'return': ret,
                           'train_steps': stop['steps']})
            print('tested', n, seed, flush=True)
    rec.close()
    print('->', rec.path)


def selfcheck(a):
    """The mask agrees with check_constraints: every unmasked action keeps the partial deployment admissible."""
    rng = np.random.default_rng(0)
    for n in TEAMS:
        env = MaskedPlacementEnv(n, AREA[n])
        for idx in range(6):
            scen = make_scenario(idx, n, AREA[n])
            assert getattr(scen, 'relay_range_m', None) is None
            env.set_scenario(scen)
            env.reset(seed=idx)
            done = False
            while not done:
                m = env.action_masks()
                bad = [j for j in np.flatnonzero(m)[::37]
                       if check_constraints(np.vstack([env.pos[:env.k], env.cand[j]]), _sub(scen, env.k + 1))[1] > 0]
                assert not bad, (n, idx, env.k, bad[:3])
                _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(m))))
            assert check_constraints(env.pos, scen)[0]
        print('mask ok N =', n, 'admissible actions at start:', int(env.static.sum()), 'of', len(env.cand))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--n-uavs', type=int, required=True)
    t.add_argument('--seed', type=int, required=True)
    t.add_argument('--envs', type=int, default=8)
    t.add_argument('--smoke', action='store_true')
    t.add_argument('--eval-every', type=int, default=0)
    t.add_argument('--max-steps', type=int, default=0)
    t.add_argument('--n-val', type=int, default=N_VAL)
    sub.add_parser('test')
    sub.add_parser('selfcheck')
    a = ap.parse_args()
    {'train': train, 'test': test, 'selfcheck': selfcheck}[a.cmd](a)


if __name__ == '__main__':
    main()
