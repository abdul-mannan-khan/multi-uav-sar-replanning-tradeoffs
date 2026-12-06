#!/usr/bin/env python3
"""HIL segment for the supplementary demo video, in the layout of sim/airsim/px4/make_demo_v2.py.

  make_hil_demo_segment.py LOG.jsonl BENCH.png OUT_DIR FPS

Left: the labelled bench photo (Fig. 4a). Right: the logged reference and vehicle position of the HIL window
(top-down, local NED converted to east/north) and the tracking error against the 7.5 m deconfliction margin.
One frame per sample group; OUT_DIR/f0000.png ... Nothing is simulated here: every curve is the log.
"""
import io
import json
import os
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

W, H = 1920, 1080
DARK = (43, 31, 26)
FONT = cv2.FONT_HERSHEY_DUPLEX
MARGIN = 7.5          # deconfliction tracking margin (m), paper Section IV
STEP = 0.3            # mission seconds per frame; playback speed = STEP * FPS (FPS given on the command line)


def text(img, s, org, scale, color, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def main():
    log, bench, out = sys.argv[1:4]
    speed = STEP * float(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(line) for line in open(log)]
    t = np.array([r['t_mis'] for r in rows])
    ref = np.array([r['ref'] for r in rows])
    pos = np.array([r['pos'] for r in rows])
    err = np.linalg.norm(pos - ref, axis=1)
    o = ref[0]
    re, rn = ref[:, 1] - o[1], ref[:, 0] - o[0]
    pe, pn = pos[:, 1] - o[1], pos[:, 0] - o[0]
    pad = 8
    ex = (min(re.min(), pe.min()) - pad, max(re.max(), pe.max()) + pad)
    nx = (min(rn.min(), pn.min()) - pad, max(rn.max(), pn.max()) + pad)

    photo = cv2.imread(bench)
    ph = 770
    photo = cv2.resize(photo, (int(photo.shape[1] * ph / photo.shape[0]), ph), interpolation=cv2.INTER_AREA)
    fig = plt.figure(figsize=(6.9, 6.9), dpi=100)
    times = np.arange(t[0], t[-1] + 1e-9, STEP)
    for k, tk in enumerate(times):
        i = int(np.searchsorted(t, tk, side='right'))
        fig.clf()
        ax = fig.add_axes([0.13, 0.42, 0.82, 0.53])
        ax.plot(re, rn, color='0.8', lw=1, zorder=1)
        ax.plot(re[:i], rn[:i], '-', color=(0.1, 0.35, 0.8), lw=9, alpha=0.3, solid_capstyle='round',
                label='verified transit reference')
        ax.plot(pe[:i], pn[:i], '-', color=(0.9, 0.45, 0), lw=2, label='Pixhawk 6C vehicle (logged)')
        if i:
            ax.plot(re[i - 1], rn[i - 1], 'o', color=(0.1, 0.35, 0.8), ms=7)
            ax.plot(pe[i - 1], pn[i - 1], 'o', color=(0.9, 0.45, 0), ms=7)
        ax.set_xlim(*ex); ax.set_ylim(*nx); ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.grid(alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)
        bx = fig.add_axes([0.13, 0.08, 0.82, 0.24])
        bx.axhline(MARGIN, color=(0.75, 0.05, 0.05), ls=':', lw=1.5, label='deconfliction margin 7.5 m')
        bx.plot(t[:i], err[:i], color='0.2', lw=1.5, label='tracking error')
        bx.set_xlim(t[0], t[-1]); bx.set_ylim(0, 9)
        bx.set_xlabel('mission time (s)'); bx.set_ylabel('error (m)'); bx.grid(alpha=0.3)
        bx.legend(loc='upper left', fontsize=8, ncol=2)
        buf = io.BytesIO(); fig.savefig(buf, format='png', dpi=100)
        right = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)

        c = np.full((H, W, 3), DARK, np.uint8)
        text(c, 'Hardware-in-the-loop: UAV 15 survivor response on a Pixhawk 6C', (40, 58), 1.15, (255, 255, 255), 2)
        text(c, 'A Jetson Orin Nano Super streams the verified transit reference; PX4 flies it on the flight '
                'controller (motors not driven).', (40, 104), 0.8, (255, 200, 150), 1)
        y0 = 140
        x0 = 30 + (1150 - photo.shape[1]) // 2
        c[y0:y0 + ph, x0:x0 + photo.shape[1]] = photo
        rs = 690
        c[y0:y0 + rs, 1210:1210 + rs] = cv2.resize(right, (rs, rs))
        text(c, 'Bench: X500 with Pixhawk 6C, Jetson Orin Nano Super, host laptop', (x0, y0 + ph + 34), 0.75,
             (220, 220, 220), 1)
        text(c, 'Logged flight, 5 October 2026', (1210, y0 + rs + 34), 0.75, (220, 220, 220), 1)
        text(c, f'mission time {tk:5.0f} s    |    time-lapse, {speed:.1f}x real time', (40, H - 40), 0.85, (255, 255, 255), 1)
        text(c, 'PX4 1.15.1 simulation-in-hardware  |  Pixhawk 6C  |  Jetson Orin Nano Super',
             (W - 1040, H - 40), 0.7, (200, 200, 200), 1)
        cv2.imwrite(os.path.join(out, f'f{k:04d}.png'), c)
    print(len(times), 'frames;', 'max error %.1f m' % err.max())


if __name__ == '__main__':
    main()
