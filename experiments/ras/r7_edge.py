#!/usr/bin/env python3
"""
R7 - Planner latency and energy on an embedded computer (Jetson Orin Nano Super).

Runs the planner configurations used in the paper, one solve at a time on one
core, while the board's own power monitor (tegrastats, VDD_IN = total module
input power) is sampled every 100 ms. Energy per solve = integral of VDD_IN over
the solve; the idle baseline is measured before the runs and reported, so
above-idle energy can be derived.

The board is shared: the script does not change the power mode or clocks, does
not install anything, runs only its own tegrastats process (stopped by PID), and
waits whenever the 1-min load average of the board exceeds --max-load before a
solve (the load before every solve is recorded).

Configurations (N in {5, 10, 20, 50}; scenarios 0..S-1 of the benchmark):
  DE-CF 2500 and 4000 (initial deployment; 2500 = SITL planner)
  DE-WS-R 250 and 600 after a new no-fly zone (600 = SITL planner)
  CMA-ES-WS-R 500 after a new no-fly zone
Usage (on the board):
  PYTHONPATH=pylib:. python3 experiments/ras/r7_edge.py --scenarios 5
"""

import argparse
import os
import platform
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AREA, Recorder, make_scenario  # noqa: E402
from r1_benchmark import perturb  # noqa: E402

from sar_coverage_planner.baselines_ras import CoverageLattice, assign_goals  # noqa: E402
from sar_coverage_planner.solvers import repair_incumbent, solve  # noqa: E402
import json  # noqa: E402
from r9_revision import params_for, run_solve, selected  # noqa: E402

CONFIGS = [('greedy', 'lattice', 0, 'initial'), ('de', 'cf', 1000, 'initial'), ('de', 'cf', 4000, 'initial'),
           ('de', 'wsr', 500, 'nfz'), ('cmaes', 'wsr', 500, 'nfz'), ('es11', 'wsr', 500, 'nfz'),
           ('none', 'repair', 0, 'nfz'), ('rcg', 'reach', 360, 'nfz'), ('greedy', 'replace', 0, 'nfz')]


class Power:
    """tegrastats sampler: (wall time, VDD_IN W) pairs from our own process."""

    def __init__(self, interval_ms=100):
        self.p = subprocess.Popen(['tegrastats', '--interval', str(interval_ms)],
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.samples = []
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()

    def _read(self):
        for line in self.p.stdout:
            t = time.time()
            i = line.find('VDD_IN ')
            if i >= 0:
                mw = float(line[i + 7:].split('mW')[0])
                self.samples.append((t, mw / 1000.0))

    def energy(self, t0, t1):
        """Integral of VDD_IN over [t0, t1] (J) and mean power (W), zero-order hold."""
        s = [(t, w) for t, w in self.samples if t0 - 0.2 <= t <= t1 + 0.2]
        if not s:
            return float('nan'), float('nan')
        ts = np.array([x[0] for x in s])
        ws = np.array([x[1] for x in s])
        grid = np.linspace(t0, t1, max(2, int((t1 - t0) / 0.01)))
        idx = np.clip(np.searchsorted(ts, grid) - 1, 0, len(ts) - 1)
        p = ws[idx]
        return float(np.trapz(p, grid)), float(p.mean())

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()


def wait_quiet(max_load):
    waited = 0.0
    while os.getloadavg()[0] > max_load:
        time.sleep(10)
        waited += 10
    return waited, os.getloadavg()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', type=int, default=5)
    ap.add_argument('--ns', default='5,10,20,50')
    ap.add_argument('--configs', default='', help='comma-separated indices into CONFIGS (default all)')
    ap.add_argument('--max-load', type=float, default=1.5)
    ap.add_argument('--idle-s', type=float, default=30.0)
    a = ap.parse_args()
    try:
        mode = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True).stdout.strip()
    except Exception:
        mode = ''
    pw = Power()
    time.sleep(2)
    t0 = time.time()
    time.sleep(a.idle_s)
    idle_j, idle_w = pw.energy(t0 + 1, time.time())
    ns = [int(x) for x in a.ns.split(',')]
    rec = Recorder('r7_edge', {'device': 'Jetson Orin Nano Super', 'power_mode': mode.replace('\n', ' '),
                               'machine': platform.machine(), 'python': sys.version.split()[0],
                               'numpy': np.__version__, 'repeats': a.scenarios, 'ns': ns,
                               'configs': CONFIGS, 'idle_w': idle_w, 'threads': 1,
                               'max_load': a.max_load})
    try:
        for n in ns:
            for idx in range(a.scenarios):
                scen = make_scenario(idx, n, AREA[n])
                inc = None
                sel = [CONFIGS[int(k)] for k in a.configs.split(',')] if a.configs else CONFIGS
                for algo, mode_, b, phase in sel:
                    if phase == 'initial':
                        target, prev = scen, None
                    else:
                        if inc is None:
                            inc = solve(scen, 'de', 'cf', budget=4000, seed=idx,
                                        params=params_for('de', selected('initial', 'de', n), 3 * n)).positions
                        rng = np.random.default_rng(idx)
                        for kind in ('weather', 'survivor', 'uav_loss'):   # same draws as R1
                            perturb(scen, inc, kind, rng)
                        target, prev, upd = perturb(scen, inc, 'nfz', rng)
                    waited, load = wait_quiet(a.max_load)
                    ts = time.time()
                    if algo == 'greedy' and mode_ == 'lattice':
                        pos, _ = CoverageLattice(target, step=2, nz=16).greedy(n)
                        score, feas = None, None
                    elif algo == 'greedy':                 # greedy re-placement after the change
                        pos, _ = CoverageLattice(target, step=2, nz=16).greedy(target.n_uavs)
                        pos = assign_goals(prev, pos)
                        score, feas = None, None
                    elif algo == 'rcg':
                        pos, _, _ = CoverageLattice(target, step=2, nz=16).reach_greedy(
                            prev, float(b), local_rounds=1, ls_radius_m=150.0)
                        score, feas = None, None
                    elif algo == 'none':
                        pos = repair_incumbent(prev, target)
                        score, feas = None, None
                    else:
                        kind = 'replan' if mode_ == 'wsr' else 'initial'
                        cfg = selected(kind, algo, n) if (kind == 'replan' or algo != 'es11') else {}
                        r = run_solve(target, algo, mode_ if mode_ != 'cf' else 'cf', b, idx, cfg, prev=prev)
                        score, feas = r.score, r.feasible
                    te = time.time()
                    time.sleep(0.3)                        # let the last power samples arrive
                    e, w = pw.energy(ts, te)
                    rec.write({'n_uavs': n, 'scenario': idx, 'algo': algo, 'mode': mode_,
                               'budget': b, 'phase': phase, 'time_s': te - ts,
                               'energy_j': e, 'power_w': w,
                               'energy_above_idle_j': e - idle_w * (te - ts),
                               'score': score, 'feasible': feas,
                               'load_before': load, 'waited_s': waited})
                print(f'N={n} scenario {idx} done', flush=True)
    finally:
        pw.stop()
        rec.close()
    print('->', rec.path)


if __name__ == '__main__':
    main()
