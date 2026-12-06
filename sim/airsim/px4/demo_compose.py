#!/usr/bin/env python3
"""
Composite frames for the IEEE Access demo (overview flight of demo_access.sh).

Left: AirSim overview frame, contrast-enhanced (CLAHE on luminance; the snow scene is otherwise nearly
white), with every UAV marked at its projected ground-truth position (pinhole model from the camera
pose stored in the frame sidecar). Right: top-down map from recorded data only: survivor prior
(colour map), declared no-fly zones (red, hatched, from their declaration time), survivor reports
(dashed), camera footprints (radius = height above ground x tan 30 deg) and UAV positions from the
px4_bridge log. Bottom: caption bar with mission time and the latest event.

  demo_compose.py FRAMES LOG.jsonl REPLAY.json --video OUT.mp4 [--fps 12]
  demo_compose.py FRAMES LOG.jsonl REPLAY.json --snap T1 T2 ... --outdir DIR
"""
import argparse
import glob
import io
import json
import math
import os
import subprocess

import cv2
import matplotlib
import numpy as np

import px4_common  # noqa: F401  (sets sys.path)
from px4_common import scenario_from_replay
from make_video import describe, load_positions

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

TAN30 = np.tan(np.radians(30.0))
BLUE = (200, 110, 20)      # BGR
ORANGE = (0, 140, 255)


def enhance(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lo, hi = np.percentile(l, 1), np.percentile(l, 99.7)
    l = np.clip((l.astype(float) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def project(side):
    """Pixel coordinates of every UAV (None if behind the camera)."""
    W, H, fov = side['width'], side['height'], math.radians(side['fov_deg'])
    f = (W / 2) / math.tan(fov / 2)
    p, y = side['pitch_rad'], side['yaw_rad']
    ex = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    ey = np.array([-math.sin(y), math.cos(y), 0.0])
    ez = np.array([math.sin(p) * math.cos(y), math.sin(p) * math.sin(y), math.cos(p)])
    cam = np.array(side['camera_ned'])
    out = []
    for q in np.array(side['uav_world_ned']):
        d = q - cam
        x = d @ ex
        out.append(None if x <= 1 else (W / 2 + f * (d @ ey) / x, H / 2 + f * (d @ ez) / x))
    return out


def left_panel(png, active):
    side = json.load(open(png.replace('.png', '.json')))
    img = enhance(cv2.imread(png))
    for n, uv in enumerate(project(side)):
        if uv is None or not active[n]:
            continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        if not (0 <= u < img.shape[1] and 0 <= v < img.shape[0]):
            continue
        cv2.circle(img, (u, v), 11, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.circle(img, (u, v), 11, BLUE, 2, cv2.LINE_AA)
        cv2.putText(img, str(n + 1), (u + 13, v - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(img, str(n + 1), (u + 13, v - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLUE, 2, cv2.LINE_AA)
    return img, side['t_mis']


def right_panel(fig, scen, L, ups, P, act, t, size):
    fig.clf()
    ax = fig.add_axes([0.1, 0.08, 0.86, 0.88])
    ax.imshow(scen.survivor_map, origin='lower', extent=[0, L, 0, L], cmap='YlGn', alpha=0.85)
    for u in ups:
        if u['t'] > t:
            break
        tr = u['truth']
        if tr['kind'] == 'nfz':
            ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fc=(0.85, 0.1, 0.1, 0.18), hatch='///',
                                ec=(0.75, 0.05, 0.05), lw=1.4))
        elif tr['kind'] == 'survivor':
            ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fill=False, ls='--', ec=(0.9, 0.45, 0), lw=1.6))
    for n in range(len(P)):
        x, y, z = P[n]
        if not act[n]:
            ax.plot(x, y, marker='x', ms=7, color='0.4')
            continue
        ax.add_patch(Circle((x, y), max(z, 0) * TAN30, fc=(0.1, 0.35, 0.8, 0.10), ec=(0.1, 0.35, 0.8), lw=0.7))
        ax.plot(x, y, marker='o', ms=4.5, color=(0.1, 0.35, 0.8))
        ax.text(x + 22, y + 22, str(n + 1), fontsize=7.5, color=(0.05, 0.2, 0.55))
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect('equal')
    ax.set_xlabel('east (m)', fontsize=8)
    ax.set_ylabel('north (m)', fontsize=8)
    ax.tick_params(labelsize=7)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    return cv2.resize(cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR), (size, size))


def compose(png, fig, scen, L, ups, pos, tp, n_uav, bar=64):
    j0 = 0
    side_t = json.load(open(png.replace('.png', '.json')))['t_mis']
    j0 = int(np.clip(np.searchsorted(tp, side_t), 0, len(pos) - 1))
    _, P, act = pos[j0]
    left, t = left_panel(png, act)
    h, w = left.shape[:2]
    right = right_panel(fig, scen, L, ups, P, act, t, h)
    canvas = np.full((h + bar, w + h, 3), 255, np.uint8)
    canvas[:h, :w] = left
    canvas[:h, w:] = right
    canvas[h:] = (40, 30, 25)
    past = [u for u in ups if u['t'] <= t]
    ev = describe(past[-1]['truth']) if past else 'initial deployment'
    ev_t = f" at {past[-1]['t']:.0f} s" if past else ''
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, f'PX4 SITL + AirSim  |  {n_uav} UAVs  |  CFDE initial deployment, DE WS-R replanning',
                (18, h + 26), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f'mission time {t:5.0f} s   |   latest event: {ev}{ev_t}', (18, h + 53), font, 0.7,
                (120, 200, 255), 1, cv2.LINE_AA)
    return canvas, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('frames')
    ap.add_argument('log')
    ap.add_argument('replay')
    ap.add_argument('--video')
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--snap', type=float, nargs='+')
    ap.add_argument('--outdir', default='.')
    a = ap.parse_args()
    rep = json.load(open(a.replay))
    scen = scenario_from_replay(rep)
    L = float(scen.grid_size[0] * scen.grid_resolution)
    ups = sorted(rep.get('truth_updates', []), key=lambda u: u['t'])
    pos = load_positions(a.log)
    tp = np.array([p[0] for p in pos])
    files = sorted(glob.glob(os.path.join(a.frames, 'frame_*.png')))
    times = np.array([json.load(open(f.replace('.png', '.json')))['t_mis'] for f in files])
    n_uav = len(pos[0][1])
    h = cv2.imread(files[0]).shape[0]
    fig = plt.figure(figsize=(h / 100, h / 100), dpi=100)
    if a.snap:
        os.makedirs(a.outdir, exist_ok=True)
        for ts in a.snap:
            f = files[int(np.argmin(abs(times - ts)))]
            img, t = compose(f, fig, scen, L, ups, pos, tp, n_uav)
            cv2.imwrite(os.path.join(a.outdir, f'snap_t{int(t):04d}.png'), img)
            print('snap', t)
    if a.video:
        img, _ = compose(files[0], fig, scen, L, ups, pos, tp, n_uav)
        H, W = img.shape[:2]
        ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                               '-s', f'{W}x{H}', '-r', str(a.fps), '-i', '-', '-vf', 'scale=1920:-2',
                               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', a.video],
                              stdin=subprocess.PIPE)
        for f in files:
            img, _ = compose(f, fig, scen, L, ups, pos, tp, n_uav)
            ff.stdin.write(img.tobytes())
        ff.stdin.close()
        ff.wait()
        print('video', a.video, len(files), 'frames')


if __name__ == '__main__':
    main()
