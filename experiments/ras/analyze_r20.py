"""
R20 - hardware comparison of replanners on the Pixhawk 6C (PX4 HITL with AirSim).
Preregistration and amendment: docs/preregistrations/R20_HIL_PREREGISTRATION.md. Outcomes are descriptive (one mission state).

Per method: UAVs moved, model coverage of the plan (share of the upper bound), planned distance, distance flown by the
vehicle between departure and arrival, flight time (departure to within 1 m of the goal), tracking error in transit
(median, 95th percentile, maximum) and solve time on the Jetson. Called from analyze.py.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / 'results' / 'ras' / 'r20_hil'
STATES = {'r20': ('plans', 'flights'),        # first state: the mission's own positions (poorly placed team)
          'r20b': ('plans_b', 'flights_b')}    # second state: Greedy + LS deployment, no-fly zone over a UAV
METHODS = [('sws-r', 'swsr', 'SWS-R (proposed)'), ('de-wsr', 'dewsr', 'DE WS-R'),
           ('greedy+ls', 'greedy', 'Greedy re-placement')]
MARGIN_M, ARRIVE_M = 7.5, 1.0
FL = 'flights'


def _flight(name):
    return DIR / FL / name / 'flight.jsonl'


def _plans(st):
    return DIR / STATES[st][0] / 'r20_plans.json'


def _ok(st):
    global FL
    FL = STATES[st][1]
    return _plans(st).exists() and all(_flight(m).exists() for m in ('exit', 'sws-r', 'de-wsr', 'greedy+ls'))


def available():
    return _ok('r20')


def _legs(name):
    legs = defaultdict(list)
    for line in open(_flight(name)):
        r = json.loads(line)
        legs[r['uav']].append(r)
    return legs


def _leg_stats(rows):
    t = np.array([r['t_mis'] for r in rows])
    pos = np.array([r['pos'] for r in rows])
    err = np.array([r['err'] for r in rows])
    dep, end = rows[0]['depart'], rows[0]['ref_end']
    goal = np.array(rows[-1]['ref'])
    after = t >= dep
    near = after & (np.linalg.norm(pos - goal, axis=1) <= ARRIVE_M)
    arrived = bool(near.any())
    t_arr = float(t[near][0]) if arrived else float(t[-1])
    fl = after & (t <= t_arr)
    flown = float(np.linalg.norm(np.diff(pos[fl], axis=0), axis=1).sum())
    return {'transit_err': err[(t >= dep) & (t <= end)], 'flown_m': flown, 'time_s': t_arr - dep, 'arrived': arrived}


def _method(name):
    legs = _legs(name)
    st = [_leg_stats(legs[u]) for u in sorted(legs)]
    e = np.concatenate([s['transit_err'] for s in st])
    return {'legs': len(st), 'arrived': sum(s['arrived'] for s in st), 'flown_m': sum(s['flown_m'] for s in st),
            'time_s': sum(s['time_s'] for s in st), 'time_max_s': max(s['time_s'] for s in st),
            'med': float(np.median(e)), 'p95': float(np.percentile(e, 95)), 'max': float(e.max())}


def hil(out):
    for st in STATES:
        if _ok(st):
            _state(out, st)


def _state(out, st):
    plans = json.load(open(_plans(st)))
    ub = plans['upper_bound']
    src = [str(_plans(st).relative_to(ROOT))]
    out.macro(f'{st}:start:pct', 100 * plans['cov_start'] / ub, src)
    out.macro(f'{st}:margin', MARGIN_M, src)
    ex = _method('exit')
    sx = src + [str(_flight('exit').relative_to(ROOT))]
    out.macro(f'{st}:exit:legs', str(ex['legs']), sx)
    out.macro(f'{st}:exit:max', ex['max'], sx, '{:.1f}')
    lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
             r'Replanner & UAVs & Coverage & Planned & Flown & Transit & \multicolumn{2}{c}{Transit error (m)}\\',
             r' & moved & (\% bound) & (km) & (km) & (s) & median & max\\', r'\midrule']
    all_src, worst, legs_total, arrived = list(src), ex['max'], ex['legs'], ex['arrived']
    all_src.append(sx[-1])
    for name, key, label in METHODS:
        p, f = plans['methods'][name], _method(name)
        s = src + [str(_flight(name).relative_to(ROOT))]
        all_src.append(s[-1])
        worst, legs_total, arrived = max(worst, f['max']), legs_total + f['legs'], arrived + f['arrived']
        out.macro(f'{st}:{key}:moved', str(f['legs']), s)
        out.macro(f'{st}:{key}:arrived', str(f['arrived']), s)
        out.macro(f'{st}:{key}:pct', 100 * p['cov'] / ub, s)
        out.macro(f'{st}:{key}:plan:km', p['dist_sum_m'] / 1000, s, '{:.2f}')
        out.macro(f'{st}:{key}:flown:km', f['flown_m'] / 1000, s, '{:.2f}')
        out.macro(f'{st}:{key}:flown:m', f['flown_m'], s, '{:.0f}')
        out.macro(f'{st}:{key}:transit:s', p['transit_s'], s, '{:.0f}')
        out.macro(f'{st}:{key}:time:min', f['time_s'] / 60, s)
        out.macro(f'{st}:{key}:err:med', f['med'], s, '{:.2f}')
        out.macro(f'{st}:{key}:err:p95', f['p95'], s, '{:.2f}')
        out.macro(f'{st}:{key}:err:max', f['max'], s, '{:.2f}')
        out.macro(f'{st}:{key}:solve:s', p['solve_ms'] / 1000, s)
        lines.append(f"{label} & {f['legs']} & {100 * p['cov'] / ub:.1f} & {p['dist_sum_m'] / 1000:.2f} & "
                     f"{f['flown_m'] / 1000:.2f} & {p['transit_s']:.0f} & {f['med']:.2f} & {f['max']:.2f}\\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    out.macro(f'{st}:legs', str(legs_total), all_src)
    out.macro(f'{st}:arrived', str(arrived), all_src)
    out.macro(f'{st}:err:max', worst, all_src, '{:.1f}')
    out.table(f'tab_{st}', '\n'.join(lines), all_src,
              'R20: replanner plans flown on the Pixhawk 6C in PX4 HITL with AirSim, one flight per replanner ('
              + ('first state, mission positions' if st == 'r20' else 'second state, Greedy + LS deployment') + ')')


if __name__ == '__main__':
    class _P:
        def macro(self, k, v, s, fmt='{:.1f}'):
            print(k, v if isinstance(v, str) else fmt.format(v))

        def table(self, n, tex, s, d):
            print(tex)
    hil(_P()) if available() else print('R20 flights incomplete')
