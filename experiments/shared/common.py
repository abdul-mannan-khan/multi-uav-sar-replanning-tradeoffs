"""Shared helpers for the experiments: provenance, scenarios, parallel runs."""

import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sar_coverage_planner.scenario import generate_area_scenario  # noqa: E402

RESULTS = ROOT / 'results' / 'shared'
TERRAINS = ('flat', 'hilly', 'mountainous', 'urban')
WEATHERS = ('clear', 'windy', 'rainy', 'foggy')


def git_commit() -> str:
    env = os.environ.get('SAR_GIT_COMMIT')
    if env:
        return env
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        pass
    f = ROOT / 'CODE_COMMIT'              # written by the deploy script
    return f.read_text().strip() if f.exists() else 'unknown'


def make_scenario(idx: int, n_uavs: int, area_m: float, base_seed: int = 1000,
                  min_separation_m: float = 10.0):
    """Deterministic area scenario; terrain and weather cycle with the index."""
    return generate_area_scenario(
        idx, area_m=area_m, n_uavs=n_uavs, terrain_type=TERRAINS[idx % 4],
        weather=WEATHERS[(idx // 4) % 4], seed=base_seed + idx,
        alt_range=(50.0, 200.0), min_separation_m=min_separation_m)


class Recorder:
    """JSONL writer with a provenance header line."""

    def __init__(self, name: str, config: dict):
        RESULTS.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.path = RESULTS / f'{name}_{stamp}.jsonl'
        self.f = open(self.path, 'w')
        header = {'_meta': True, 'experiment': name, 'git_commit': git_commit(),
                  'started': stamp, 'host': platform.node(), 'cpu_count': os.cpu_count(),
                  'python': sys.version.split()[0], 'config': config}
        self.write(header)

    def write(self, row: dict):
        self.f.write(json.dumps(row) + '\n')
        self.f.flush()

    def close(self):
        self.f.close()


def run_parallel(fn, tasks, workers: int, rec: Recorder, log_every: int = 200):
    t0 = time.time()
    with Pool(workers, maxtasksperchild=50) as pool:
        for k, rows in enumerate(pool.imap_unordered(fn, tasks, chunksize=1), 1):
            for row in rows:
                rec.write(row)
            if k % log_every == 0 or k == len(tasks):
                print(f'[{time.time() - t0:7.0f}s] {k}/{len(tasks)} tasks', flush=True)
