"""HIL windows on the Pixhawk 6C (PX4 1.15.1 simulation-in-hardware), flown by sim/hil/hil_fly.py from the Jetson.

Each log line holds the mission time t_mis, the NED reference and the logged NED position. A commanded move is a
departure of the reference (its speed rises above 0.5 m/s after it was still); stops shorter than MERGE_GAP (the
reference halts at each intermediate waypoint of a dispatched leg) are part of the same move. Per move:
  start latency   departure -> first sample more than 1 m from the position held at departure
  arrival delay   reference reaches its goal (still again) -> first sample within 1 m of the goal
  overshoot       largest |pos - goal| after that first 1 m entry, until the next move or the end of the window
  settling time   reference reaches its goal -> error below 0.5 m from then until the next move / window end
  transit error   |pos - ref| while the reference moves: median, 95th percentile, maximum
Per window, hover error = |pos - ref| while the reference is still, excluding the first 5 s of the window and the
10 s after each arrival of the reference (transients): median and 95th percentile.

Draft mode (python3 experiments/ras/analyze_hil.py) writes to paper/access/drafts/hil/ only; after the re-fly the
manuscript uses `hil(out, windows)` from analyze.py like every other experiment.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'sim' / 'hil' / 'runs'
V_MOVE, NEAR, SETTLE, SKIP0, SKIP_ARR, MERGE_GAP = 0.5, 1.0, 0.5, 5.0, 10.0, 2.0
EVENT = {'survivor': 'Survivor response', 'exit': 'No-fly-zone exit', 'replan': 'WS-R replan'}


def load(path):
    rows = [json.loads(line) for line in open(path)]
    t = np.array([r['t_mis'] for r in rows])
    ref = np.array([r['ref'] for r in rows])
    pos = np.array([r['pos'] for r in rows])
    ff = any(r.get('ff') for r in rows)
    return t, ref, pos, ff


def moves(t, ref, pos):
    """One dict per commanded move of the reference."""
    dt = np.diff(t)
    rv = np.r_[0.0, np.linalg.norm(np.diff(ref, axis=0), axis=1) / dt]
    moving = rv > V_MOVE
    err = np.linalg.norm(pos - ref, axis=1)
    out = []
    segs = []                                                        # (departure, arrival) index per segment
    for i in np.flatnonzero(moving[1:] & ~moving[:-1]) + 1:
        still = np.flatnonzero(~moving[i:])
        k = i + still[0] if len(still) else len(t) - 1              # reference reaches its (waypoint) goal
        if segs and t[i] - t[segs[-1][1]] < MERGE_GAP:               # waypoint stop within one dispatched leg
            segs[-1] = (segs[-1][0], k)
        else:
            segs.append((i, k))
    deps = [i for i, _ in segs]
    for n_, (i, k) in enumerate(segs):
        end = deps[n_ + 1] if n_ + 1 < len(deps) else len(t)         # next move or window end
        away = np.flatnonzero(np.linalg.norm(pos[i:] - pos[i - 1], axis=1) > NEAR)
        dg = np.linalg.norm(pos[k:end] - ref[k], axis=1)
        near = np.flatnonzero(dg < NEAR)
        big = np.flatnonzero(dg >= SETTLE)
        settle = float(t[k + big[-1] + 1] - t[k]) if len(big) and k + big[-1] + 1 < end else \
            (0.0 if not len(big) else None)
        out.append({'overshoot_m': float(dg[near[0]:].max()) if len(near) else None, 'settle_s': settle,
                    't_depart': float(t[i]), 't_ref_arrive': float(t[k]),
                    'leg_m': float(np.linalg.norm(np.diff(ref[i - 1:k + 1], axis=0), axis=1).sum()),
                    'start_latency_s': float(t[i + away[0]] - t[i]) if len(away) else None,
                    'arrival_delay_s': float(t[k + near[0]] - t[k]) if len(near) else None,
                    'transit_err': err[i:k]})
    return out, moving, err


def window(path):
    t, ref, pos, ff = load(path)
    mv, moving, err = moves(t, ref, pos)
    hover = ~moving & (t >= t[0] + SKIP0)
    for m in mv:
        hover &= ~((t >= m['t_depart']) & (t < m['t_ref_arrive'] + SKIP_ARR))
    return {'moves': mv, 'hover_err': err[hover], 'ff': ff, 'duration_s': float(t[-1] - t[0]),
            'rate_hz': float(1 / np.median(np.diff(t)))}


def stats(x):
    x = np.asarray(x, float)
    return float(np.median(x)), float(np.percentile(x, 95)), float(x.max())


def hil(out, windows):
    """windows: list of (label, [event kinds of its moves in order], log path)."""
    src = [os.path.relpath(p, ROOT) for _, _, p in windows]
    lines = [r'\begin{tabular}{lccccccc}', r'\toprule',
             r'Event & Leg & Start & Arrival & Settling & Overshoot & \multicolumn{2}{c}{Transit error (m)}\\',
             r'\cmidrule(lr){7-8}', r' & (m) & (s) & (s) & (s) & (m) & median & max\\', r'\midrule']
    allt, allh, lat, arr, sett, ovs = [], [], [], [], [], []
    for label, kinds, path in windows:
        w = window(path)
        if len(w['moves']) != len(kinds):
            raise SystemExit(f'{path}: {len(w["moves"])} moves found, {len(kinds)} expected')
        allh.append(w['hover_err'])
        for kind, m in zip(kinds, w['moves']):
            med, _, mx = stats(m['transit_err'])
            allt.append(m['transit_err'])
            lat.append(m['start_latency_s'])
            arr.append(m['arrival_delay_s'])
            sett.append(m['settle_s'])
            ovs.append(m['overshoot_m'])
            lines.append(f"{EVENT[kind]} ({label}) & {m['leg_m']:.0f} & {m['start_latency_s']:.1f} & "
                         f"{m['arrival_delay_s']:.1f} & {m['settle_s']:.1f} & {m['overshoot_m']:.1f} & "
                         f"{med:.1f} & {mx:.1f}" + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_hil', '\n'.join(lines), src, 'HIL windows on the Pixhawk 6C (PX4 SIH), per commanded move')
    t_med, t_p95, t_max = stats(np.concatenate(allt))
    h_med, h_p95, _ = stats(np.concatenate(allh))
    out.macro('hil:n_windows', str(len(windows)), src)
    out.macro('hil:n_moves', str(len(lat)), src)
    out.macro('hil:transit:med', t_med, src)
    out.macro('hil:transit:p95', t_p95, src)
    out.macro('hil:transit:max', t_max, src)
    out.macro('hil:hover:med', h_med, src, fmt='{:.2f}')
    out.macro('hil:hover:p95', h_p95, src)
    out.macro('hil:latency:min', min(lat), src)
    out.macro('hil:latency:max', max(lat), src)
    out.macro('hil:arrival:min', min(arr), src)
    out.macro('hil:arrival:max', max(arr), src)
    out.macro('hil:settle:max', max(sett), src)
    out.macro('hil:overshoot:max', max(ovs), src)
    out.macro('hil:ff', 'with' if all(window(p)['ff'] for _, _, p in windows) else 'without', src)


# the two windows of the 2026-09-30 flights (position-only setpoints); the re-fly adds new logs with the same layout
WINDOWS_0930 = [('UAV 15', ['survivor'], str(RUNS / 'hil_u15_survivor.jsonl')),
                ('UAV 4', ['exit', 'replan'], str(RUNS / 'hil_u4_exit.jsonl'))]
# the re-fly of 2026-10-05 (verified transit_path reference, velocity feed-forward, queue drained): used in the paper
WINDOWS = [('UAV 15', ['survivor'], str(RUNS / 'hil2_u15_survivor.jsonl')),
           ('UAV 4', ['exit', 'replan'], str(RUNS / 'hil2_u4_exit.jsonl'))]


class DraftOut:
    """Same interface as analyze.Out, but writes only to paper/access/drafts/hil/."""

    def __init__(self, d):
        self.d = Path(d)
        self.d.mkdir(parents=True, exist_ok=True)
        self.macros, self.prov = {}, []

    def macro(self, key, value, source, fmt='{:.1f}'):
        self.macros[key] = fmt.format(value) if not isinstance(value, str) else value

    def table(self, name, tex, sources, desc):
        (self.d / f'{name}.tex').write_text(tex + '\n')
        self.prov.append((name, desc, sources))

    def write(self):
        lines = ['% Draft HIL values (experiments/ras/analyze_hil.py) -- not used by the manuscript.']
        lines += [f'\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}' for k, v in sorted(self.macros.items())]
        (self.d / 'hil_macros.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else '1005'
    o = DraftOut(ROOT / 'paper' / 'access' / 'drafts' / 'hil' / tag)
    hil(o, WINDOWS_0930 if tag == '0930' else WINDOWS)
    o.write()
    for k, v in sorted(o.macros.items()):
        print(f'{k:22s} {v}')
    print((o.d / 'tab_hil.tex').read_text())
