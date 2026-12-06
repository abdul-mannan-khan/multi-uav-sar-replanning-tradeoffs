#!/usr/bin/env python3
"""
Extra flight metrics fixed in docs/preregistrations/SITL_R12_PREREGISTRATION.md, from a bridge log and its replay:
  * nearest-neighbour 3-D distance between airborne UAVs (AGL > 2 m) in the mission phase:
    1st, 5th and 50th percentiles over (sample, vehicle);
  * share of active-vehicle samples whose tracking error |ground truth - reference| exceeds the margin;
  * executed over planned coverage restricted to transit windows (samples at which any UAV's
    planned position moves), and over the whole mission.

Usage: r12_extra.py LOG.jsonl --replay REPLAY.json --margin 16 --out OUT.json
"""
import argparse
import json

import numpy as np

from evaluate_replay import (coverage_series, executed_positions, planned_positions, read_log,
                             scenario_timeline)
from px4_common import load_replay, scenario_from_replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log')
    ap.add_argument('--replay', required=True)
    ap.add_argument('--margin', type=float, default=16.0)
    ap.add_argument('--dt', type=float, default=5.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    meta, samples, events, disp, end = read_log(a.log)
    rep = load_replay(a.replay)
    scen = scenario_from_replay(rep)
    n = len(meta['names'])
    mis = [s for s in samples if s['phase'] == 'mission']
    nn, trk = [], []
    for s in mis:
        gt = np.array([v['gt'] for v in s['v']])
        agl = np.array([v['gta'][2] for v in s['v']])
        air = np.flatnonzero(agl > 2.0)
        if len(air) >= 2:
            dd = np.linalg.norm(gt[air, None] - gt[None, air], axis=-1)
            np.fill_diagonal(dd, np.inf)
            nn += dd.min(axis=1).tolist()
        for v in s['v']:
            if v['st'] == 'active' and v['ref'] is not None:
                trk.append(float(np.linalg.norm(np.asarray(v['gt']) - np.asarray(v['ref']))))
    nn, trk = np.array(nn), np.array(trk)
    H = min(float(meta['horizon_s']), mis[-1]['t_mis'])
    ts = np.arange(0.0, H + 1e-9, a.dt)
    stl = scenario_timeline(rep, scen)
    cov_p, _ = coverage_series(planned_positions(rep, scen, ts), rep, stl, ts)
    cov_e, _ = coverage_series(executed_positions(mis, ts, n), rep, stl, ts)
    cov_p, cov_e = np.asarray(cov_p), np.asarray(cov_e)
    # transit windows: samples at which any planned position moves (> 0.5 m/s)
    plan = planned_positions(rep, scen, ts)
    P = np.stack([np.asarray(plan[u]) for u in sorted(plan)], 0)          # (uav, T, 3)
    v = np.linalg.norm(np.diff(P, axis=1), axis=-1).max(axis=0) / a.dt
    mask = np.r_[v > 0.5, False] | np.r_[False, v > 0.5]
    winds = []
    with open(a.log) as f:
        for line in f:
            if '"type": "wind"' in line:
                winds.append(json.loads(line)['wind_ned'])
    W = np.array(winds) if winds else np.zeros((0, 3))
    wind = {'n': int(len(W)), 'mean_ned': W.mean(0).tolist() if len(W) else None,
            'std_ned': W.std(0).tolist() if len(W) else None,
            'max_horizontal_speed': float(np.hypot(W[:, 0], W[:, 1]).max()) if len(W) else None,
            'steady_ned': [meta['settings'].get('Wind', {}).get(k, 0.0) for k in ('X', 'Y', 'Z')]}
    out = {
        'nn_airborne_m': {'p1': float(np.percentile(nn, 1)), 'p5': float(np.percentile(nn, 5)),
                          'p50': float(np.percentile(nn, 50)), 'min': float(nn.min()), 'n': int(len(nn))},
        'tracking': {'margin_m': a.margin, 'share_above_margin': float(np.mean(trk > a.margin)),
                     'max_m': float(trk.max()), 'p99_m': float(np.percentile(trk, 99)), 'n': int(len(trk))},
        'coverage_ratio_transit': float(cov_e[mask].sum() / cov_p[mask].sum()) if mask.any() else None,
        'coverage_ratio_mission': float(cov_e.sum() / cov_p.sum()),
        'transit_share_of_mission': float(mask.mean()),
        'wind': wind,
    }
    json.dump(out, open(a.out, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
