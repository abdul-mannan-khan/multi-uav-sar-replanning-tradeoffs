#!/usr/bin/env python3
"""
Supplementary video of a PX4 SITL + AirSim flight.

Left: chase-camera frames captured by capture_frame.py --period P --chase K
(chase_XXXXX.png + .json sidecars); a percentile contrast stretch is applied for
display only (the snow-covered scene is otherwise nearly white).
Right: top-down map of the operational area drawn from recorded data only: the
scenario's survivor map (grey), no-fly zones (hatched; they appear at the time the
replay's truth update declares them), survivor reports (dashed circles), and every
UAV's AirSim ground-truth position (area frame, from the px4_bridge log) with its
camera footprint (radius = height above ground x tan 30 deg); the chased UAV is marked.
A caption bar shows the mission time and the latest event. Encoded with ffmpeg (H.264).

Usage (on the simulation host):
  make_video.py FRAMES_DIR BRIDGE_LOG.jsonl REPLAY.json OUT.mp4 [--fps 10]
"""
import argparse
import glob
import io
import json
import os
import subprocess

import cv2
import numpy as np

import px4_common  # noqa: F401  (sets sys.path)
from px4_common import scenario_from_replay

TAN30 = np.tan(np.radians(30.0))


def describe(u):
    k = u['kind']
    if k == 'weather':
        return f"weather changes to {u['condition']}"
    if k == 'survivor':
        return f"survivor report at ({u['x']:.0f}, {u['y']:.0f}) m"
    if k == 'uav_fault':
        return f"UAV {u['uav']} lost"
    if k == 'nfz':
        return f"new no-fly zone, radius {u['radius']:.0f} m"
    return k


def load_positions(log):
    """t_mis -> (n, 3) area-frame ground truth (x, y, AGL) and active flags, 1 Hz."""
    out, last = [], -1e9
    for line in open(log):
        if not line.startswith('{"type": "sample"'):
            continue
        o = json.loads(line)
        if o.get('phase') != 'mission' or o['t_mis'] - last < 0.5:
            continue
        last = o['t_mis']
        out.append((o['t_mis'], np.array([v['gta'] for v in o['v']], float),
                    np.array([v['st'] == 'active' for v in o['v']])))
    return out


def stretch(img):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    return np.clip((img.astype(float) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames')
    ap.add_argument('log')
    ap.add_argument('replay')
    ap.add_argument('out')
    ap.add_argument('--fps', type=int, default=10)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    rep = json.load(open(a.replay))
    scen = scenario_from_replay(rep)
    L = float(scen.grid_size[0] * scen.grid_resolution)
    ups = sorted(rep.get('truth_updates', []), key=lambda u: u['t'])
    pos = load_positions(a.log)
    tp = np.array([p[0] for p in pos])
    files = sorted(glob.glob(os.path.join(a.frames, 'chase_*.png')))
    first = cv2.imread(files[0])
    h, w = first.shape[:2]
    W, H, bar = w + h, h, 70                      # right panel is h x h
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{W}x{H + bar}', '-r', str(a.fps), '-i', '-', '-c:v', 'libx264',
                           '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', a.out],
                          stdin=subprocess.PIPE)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fig = plt.figure(figsize=(h / 100, h / 100), dpi=100)
    for f in files:
        side = json.load(open(f.replace('.png', '.json')))
        t = side['t_mis']
        k = side['chase_uav'] - 1
        left = stretch(cv2.imread(f))
        cv2.putText(left, f'chase camera behind UAV {k + 1}', (15, 35), font, 0.8, (0, 0, 0), 4)
        cv2.putText(left, f'chase camera behind UAV {k + 1}', (15, 35), font, 0.8, (255, 255, 255), 2)
        # right panel
        fig.clf()
        ax = fig.add_axes([0.08, 0.07, 0.9, 0.9])
        ax.imshow(scen.survivor_map, origin='lower', extent=[0, L, 0, L], cmap='Greys', alpha=0.55)
        for cx, cy, r in scen.no_fly_zones:
            ax.add_patch(Circle((cx, cy), r, fill=False, hatch='///', ec='0.2', lw=0.8))
        for u in ups:
            if u['t'] > t:
                break
            tr = u['truth']
            if tr['kind'] == 'nfz':
                ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fill=False, hatch='xx', ec='k', lw=1.2))
            elif tr['kind'] == 'survivor':
                ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fill=False, ls='--', ec='k', lw=1.0))
        j = int(np.clip(np.searchsorted(tp, t), 0, len(pos) - 1))
        _, P, act = pos[j]
        for n in range(len(P)):
            if not act[n]:
                continue
            x, y, z = P[n]
            ax.add_patch(Circle((x, y), max(z, 0) * TAN30, fill=False, ec='0.35', lw=0.6))
            ax.plot(x, y, marker='o', ms=6 if n == k else 4, color='k', mfc='w' if n == k else 'k')
            ax.text(x + 25, y + 25, str(n + 1), fontsize=8)
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_aspect('equal')
        ax.set_xlabel('x east (m)', fontsize=8)
        ax.set_ylabel('y north (m)', fontsize=8)
        ax.tick_params(labelsize=7)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100)
        right = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        right = cv2.resize(right, (h, h))
        canvas = np.zeros((H + bar, W, 3), np.uint8)
        canvas[:h, :w] = left
        canvas[:h, w:] = right
        past = [u for u in ups if u['t'] <= t]
        line1 = (f'PX4 SITL + AirSim LandscapeMountains | 8 PX4 autopilots | planner: two-stage DE (initial), '
                 f'repaired warm-start DE (replans) | mission time {t:5.0f} s')
        line2 = (f"last event at {past[-1]['t']:.0f} s: {describe(past[-1]['truth'])}" if past
                 else 'initial deployment')
        cv2.putText(canvas, line1, (15, h + 28), font, 0.62, (255, 255, 255), 1)
        cv2.putText(canvas, line2 + '   (left: display contrast stretch; right: recorded ground truth)',
                    (15, h + 58), font, 0.62, (200, 200, 200), 1)
        ff.stdin.write(canvas.tobytes())
    ff.stdin.close()
    ff.wait()
    print('wrote', a.out, len(files), 'frames')


if __name__ == '__main__':
    main()
