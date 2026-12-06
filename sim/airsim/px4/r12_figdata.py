#!/usr/bin/env python3
"""
Figure data for the R12 campaign (paper/ras fig_r12): from bridge logs and replays,
  * per flight: minimum 3-D distance between airborne UAVs (AGL > 2 m) per mission second;
  * for one flight: executed area-frame xy of every UAV every 5 s, the no-fly-zone timeline
    and the dispatched goals.
Usage: r12_figdata.py --flights TAG=LOG:REPLAY ... --track TAG --out OUT.json
"""
import argparse
import json

import numpy as np

from evaluate_replay import read_log
from px4_common import load_replay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--flights', nargs='+', required=True)
    ap.add_argument('--track', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = {'min_sep': {}, 'track': None}
    for spec in a.flights:
        tag, paths = spec.split('=')
        log, rep_path = paths.split(':')
        meta, samples, _, _, _ = read_log(log)
        mis = [s for s in samples if s['phase'] == 'mission']
        ser, last = [], -1.0
        for s in mis:
            if s['t_mis'] - last < 1.0:
                continue
            last = s['t_mis']
            gt = np.array([v['gt'] for v in s['v']])
            agl = np.array([v['gta'][2] for v in s['v']])
            air = np.flatnonzero(agl > 2.0)
            if len(air) < 2:
                continue
            dd = np.linalg.norm(gt[air, None] - gt[None, air], axis=-1)
            np.fill_diagonal(dd, np.inf)
            ser.append((round(s['t_mis'], 1), round(float(dd.min()), 2)))
        out['min_sep'][tag] = ser
        if tag == a.track:
            rep = load_replay(rep_path)
            xy, last = [], -1e9
            for s in mis:
                if s['t_mis'] - last < 5.0:
                    continue
                last = s['t_mis']
                xy.append([round(s['t_mis'], 1)] + [[round(v['gta'][0], 1), round(v['gta'][1], 1)] for v in s['v']])
            out['track'] = {'tag': tag, 'xy': xy, 'area_m': rep['scenario']['area_m'],
                            'nfz': rep.get('belief_nfz_timeline'),
                            'goals': [[round(d['t'], 1), d['uav'], d['goal'][:2]] for d in rep['dispatches']]}
    json.dump(out, open(a.out, 'w'))
    print('->', a.out, {k: len(v) for k, v in out['min_sep'].items()})


if __name__ == '__main__':
    main()
