#!/usr/bin/env python3
"""Compare demo replays (e.g. CFDE 2500 vs 16 000 initial evaluations): coverage of the initial deployment on the
planning belief (zones widened as flown), total pairwise footprint overlap, and the survivor response at 400 s."""
import json
import sys

import numpy as np

import px4_common  # noqa: F401
from px4_common import scenario_from_replay
from sar_coverage_planner.sensor_model import compute_coverage_score

TAN = np.tan(np.radians(30))


def overlap_area(p):
    tot = 0.0
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            r1, r2 = p[i, 2] * TAN, p[j, 2] * TAN
            d = np.hypot(*(p[i, :2] - p[j, :2]))
            if d < r1 + r2:
                if d <= abs(r1 - r2):
                    tot += np.pi * min(r1, r2) ** 2
                else:
                    a1 = r1 ** 2 * np.arccos((d ** 2 + r1 ** 2 - r2 ** 2) / (2 * d * r1))
                    a2 = r2 ** 2 * np.arccos((d ** 2 + r2 ** 2 - r1 ** 2) / (2 * d * r2))
                    a3 = 0.5 * np.sqrt(max((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2), 0))
                    tot += a1 + a2 - a3
    return tot


for path in sys.argv[1:]:
    r = json.load(open(path))
    scen = scenario_from_replay(r)
    init = {}
    for d in r['dispatches']:
        if d['source'] == 'initial' or d['t'] < 1:
            init[d['uav']] = d['goal']
    p = np.array([init[k] for k in sorted(init)], float)
    cov = compute_coverage_score(p, scen)
    ev = [(round(e['t']), (e.get('verdict') or {}).get('accepted')) for e in r['events']]
    print(path.split('/')[-1], 'initial coverage %.2f' % cov, 'footprint overlap %.0f m2' % overlap_area(p),
          'J_model %.0f' % r.get('J_model', float('nan')), ev)
