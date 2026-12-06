#!/usr/bin/env python3
"""
Paper figure: AirSim snapshots of the IEEE Access demo flight (R10 mission 13 replay, 16 UAVs, CFDE initial
deployment, DE WS-R replans). Top row: overview camera frames, contrast-enhanced, cropped to the fleet, with
every UAV marked at its projected ground-truth position. Bottom row: top-down maps from recorded data
(survivor prior, declared no-fly zones, survivor report, camera footprints, UAV positions; a lost UAV is
drawn as a cross). Post-processing only.

  make_fig_snapshots.py DIR REPLAY.json OUT.pdf --frames frame_00078 frame_00198 ...
  (DIR holds the frames with their .json sidecars and the thinned bridge log ov_samples.jsonl)
"""
import argparse
import json
import os

import cv2
import matplotlib
import numpy as np

import px4_common  # noqa: F401
from px4_common import scenario_from_replay
from make_video import load_positions
from demo_compose import enhance, project, TAN30

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

TITLES = {'uav_fault': 'UAV {uav} lost', 'nfz': 'no-fly zone declared', 'survivor': 'survivor report',
          'weather': 'weather change'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('replay')
    ap.add_argument('out')
    ap.add_argument('--frames', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--events', nargs='+', help='per-panel second title line (overrides the latest event)')
    a = ap.parse_args()
    rep = json.load(open(a.replay))
    scen = scenario_from_replay(rep)
    L = float(scen.grid_size[0] * scen.grid_resolution)
    ups = sorted(rep.get('truth_updates', []), key=lambda u: u['t'])
    pos = load_positions(os.path.join(a.dir, 'ov_samples.jsonl'))
    tp = np.array([p[0] for p in pos])
    n = len(a.frames)
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif'})
    fig, axes = plt.subplots(2, n, figsize=(7.16, 3.75), gridspec_kw={'height_ratios': [0.75, 1.0]})
    for j, fr in enumerate(a.frames):
        side = json.load(open(os.path.join(a.dir, fr + '.json')))
        t = side['t_mis']
        k = int(np.clip(np.searchsorted(tp, t), 0, len(pos) - 1))
        _, P, act = pos[k]
        img = enhance(cv2.imread(os.path.join(a.dir, fr + '.png')))
        uv = [q for q, ok in zip(project(side), act) if q is not None and ok]
        us, vs = np.array([q[0] for q in uv]), np.array([q[1] for q in uv])
        H, W = img.shape[:2]
        cx, cy = float(np.median(us)), float(np.median(vs))
        w = min(W, max(640.0, 1.35 * float(np.ptp(us)) + 160))
        h = w * 0.75
        if h > H:
            h, w = float(H), H / 0.75
        x0 = int(np.clip(cx - w / 2, 0, W - w))
        y0 = int(np.clip(cy - h / 2, 0, H - h))
        crop = cv2.cvtColor(img[y0:y0 + int(h), x0:x0 + int(w)], cv2.COLOR_BGR2RGB)
        ax = axes[0, j]
        ax.imshow(crop)
        for q, ok in zip(project(side), act):
            if q is None or not ok:
                continue
            ax.plot(q[0] - x0, q[1] - y0, 'o', ms=5.5, mfc='none', mec=(0.1, 0.45, 0.95), mew=1.1)
        ax.set_xlim(0, crop.shape[1])
        ax.set_ylim(crop.shape[0], 0)
        ax.axis('off')
        past = [u for u in ups if u['t'] <= t]
        if past:
            tr = past[-1]['truth']
            ev = TITLES[tr['kind']].format(**tr) + f" at {past[-1]['t']:.0f} s"
        else:
            ev = 'initial deployment'
        lab = a.labels[j] if a.labels else f'({chr(97 + j)})'
        if a.events:
            ev = a.events[j]
        ax.set_title(f'{lab} t = {t:.0f} s\n{ev}', fontsize=6.8, loc='left', linespacing=1.1)
        ax = axes[1, j]
        ax.imshow(scen.survivor_map, origin='lower', extent=[0, L, 0, L], cmap='YlGn', alpha=0.9)
        for u in past:
            tr = u['truth']
            if tr['kind'] == 'nfz':
                ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fc=(0.85, 0.1, 0.1, 0.2), hatch='////',
                                    ec=(0.75, 0.05, 0.05), lw=0.9))
            elif tr['kind'] == 'survivor':
                ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fill=False, ls='--', ec=(0.9, 0.45, 0), lw=1.0))
        for i in range(len(P)):
            x, y, z = P[i]
            if not act[i]:
                ax.plot(x, y, 'x', ms=5, color='0.25', mew=1.2)
                continue
            ax.add_patch(Circle((x, y), max(z, 0) * TAN30, fc=(0.1, 0.35, 0.8, 0.07), ec=(0.1, 0.35, 0.8, 0.45),
                                lw=0.5, ls=(0, (2, 1.5))))
            ax.plot(x, y, '^', ms=3.6, color=(0.02, 0.12, 0.4), mec='white', mew=0.3, zorder=5)
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_aspect('equal')
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_xticklabels(['0', '0.5', '1', '1.5'])
        ax.set_yticks([0, 500, 1000, 1500, 2000])
        ax.set_yticklabels(['0', '0.5', '1', '1.5', '2'])
        ax.tick_params(labelsize=6, length=2)
        ax.set_xlabel('east (km)', fontsize=6.5, labelpad=1)
        if j == 0:
            ax.set_ylabel('north (km)', fontsize=6.5, labelpad=1)
        else:
            ax.set_yticklabels([])
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], marker='^', ls='none', color=(0.02, 0.12, 0.4), ms=6, label='UAV hover point'),
               Patch(facecolor=(0.1, 0.35, 0.8, 0.07), edgecolor=(0.1, 0.35, 0.8, 0.45), ls='--',
                     label='camera footprint'),
               Patch(facecolor=(0.85, 0.1, 0.1, 0.2), edgecolor=(0.75, 0.05, 0.05), hatch='////', label='no-fly zone'),
               Patch(facecolor='none', edgecolor=(0.9, 0.45, 0), ls='--', label='survivor report'),
               Line2D([], [], marker='x', ls='none', color='0.25', ms=6, mew=1.2, label='lost UAV')]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.5, columnspacing=1.2)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.91, bottom=0.14, wspace=0.07, hspace=0.08)
    fig.savefig(a.out)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=160)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
