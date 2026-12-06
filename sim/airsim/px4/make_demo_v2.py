#!/usr/bin/env python3
"""
Supplementary demo video v2 (IEEE Access): legend page, event-driven segments trimmed to the motion (+~30 %),
colour map with legend in every frame, and a banner stating the event and the planner's response.
Post-processing of the recorded demo flight only (frames, bridge logs, replay).

  make_demo_v2.py DEMO_DIR OUT_DIR
DEMO_DIR holds frames_demo_overview/, frames_demo_chase/, demo_overview.jsonl, demo_chase.jsonl, r10_m13_wsr.json.
Writes one PNG sequence per segment to OUT_DIR/<segment>/ and a segments.json (name, fps, caption).
"""
import glob
import io
import json
import os
import sys

import cv2
import matplotlib
import numpy as np

import px4_common  # noqa: F401
from px4_common import scenario_from_replay
from make_video import load_positions
from demo_compose import enhance, project, TAN30

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch  # noqa: E402

W, H = 1920, 1080
BLUE = (200, 110, 20)
DARK = (43, 31, 26)          # BGR of #1a1f2b
FONT = cv2.FONT_HERSHEY_DUPLEX

# (name, t0, t1, fps, title, what the planner does)
SEGMENTS = [
    ('s1_initial', 0, 395, 10, 'Initial deployment (0-395 s)',
     'CFDE places 16 UAVs over the likely survivor areas, every camera footprint clear of the no-fly zones.'),
    ('s2_survivor', 395, 480, 4, 'Survivors reported at 400 s',
     'The report becomes a priority zone; the warm-started replanner sends UAV 15 to cover it.'),
    ('s3_weather', 645, 700, 3, 'Weather turns rainy (650 s)',
     'Detection weakens; the replanner makes a small adjustment.'),
    ('s4_nfz900', 895, 990, 4, 'New no-fly zone over UAVs 2 and 4 (900 s)',
     'They exit at once (immediate exit); the replan then re-balances the team.'),
    ('s5_end', 1395, 1420, 2, 'UAV 11 lost (1150 s) and a third zone (1400 s)',
     'No better plan exists after either event, so the team keeps its positions.'),
]
CHASE = ('s6_chase', 395, 480, 10, 'Chase camera behind UAV 15',
         'UAV 15 leaves its hover point and flies to the reported survivor cluster.')
CHASE_DIR, CHASE_LOG = 'frames_demo_chase_u15', 'demo_chase_u15.jsonl'


def legend_handles():
    return [Patch(facecolor='#c7e9c0', edgecolor='none', label='survivor likelihood'),
            Line2D([], [], marker='o', ls='none', color=(0.1, 0.35, 0.8), ms=6, label='UAV position'),
            Patch(facecolor=(0.1, 0.35, 0.8, 0.12), edgecolor=(0.1, 0.35, 0.8), label='camera footprint'),
            Patch(facecolor=(0.85, 0.1, 0.1, 0.2), edgecolor=(0.75, 0.05, 0.05), hatch='////', label='no-fly zone'),
            Patch(facecolor='none', edgecolor=(0.9, 0.45, 0), ls='--', label='survivor report'),
            Line2D([], [], marker='x', ls='none', color='0.25', ms=7, mew=1.5, label='lost UAV (returning)')]


def map_panel(fig, scen, L, ups, P, act, t, size, chase=None):
    fig.clf()
    ax = fig.add_axes([0.1, 0.25, 0.86, 0.72])
    ax.imshow(scen.survivor_map, origin='lower', extent=[0, L, 0, L], cmap='YlGn', alpha=0.9)
    for u in ups:
        if u['t'] > t:
            break
        tr = u['truth']
        if tr['kind'] == 'nfz':
            ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fc=(0.85, 0.1, 0.1, 0.2), hatch='////',
                                ec=(0.75, 0.05, 0.05), lw=1.3))
        elif tr['kind'] == 'survivor':
            ax.add_patch(Circle((tr['x'], tr['y']), tr['radius'], fill=False, ls='--', ec=(0.9, 0.45, 0), lw=1.5))
    for n in range(len(P)):
        x, y, z = P[n]
        if not act[n]:
            ax.plot(x, y, 'x', ms=8, color='0.25', mew=1.8)
            continue
        ax.add_patch(Circle((x, y), max(z, 0) * TAN30, fc=(0.1, 0.35, 0.8, 0.12), ec=(0.1, 0.35, 0.8), lw=0.7))
        big = chase is not None and n == chase
        ax.plot(x, y, 'o', ms=9 if big else 4.5, color=(0.1, 0.35, 0.8), mfc='white' if big else (0.1, 0.35, 0.8),
                mew=2 if big else 1)
        ax.text(x + 25, y + 25, str(n + 1), fontsize=8, color=(0.05, 0.2, 0.55),
                fontweight='bold' if big else 'normal')
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect('equal')
    ax.set_xticks([0, 500, 1000, 1500, 2000])
    ax.set_xticklabels(['0', '0.5', '1', '1.5', '2'])
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.set_yticklabels(['0', '0.5', '1', '1.5', '2'])
    ax.set_xlabel('east (km)', fontsize=9)
    ax.set_ylabel('north (km)', fontsize=9)
    ax.tick_params(labelsize=8)
    fig.legend(handles=legend_handles(), loc='lower center', ncol=2, fontsize=11, frameon=False,
               bbox_to_anchor=(0.53, 0.0), handlelength=1.6, columnspacing=1.5, markerscale=1.3)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100)
    img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (size, size))


def text(img, s, org, scale, color, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def frame(left, right, t, title, what, speed):
    canvas = np.full((H, W, 3), DARK, np.uint8)
    # banner
    text(canvas, title, (40, 58), 1.15, (255, 255, 255), 2)
    text(canvas, what, (40, 104), 0.8, (255, 200, 150), 1)
    # panels: left camera 1180 wide, right map square
    lh = int(left.shape[0] * 1180 / left.shape[1])
    left = cv2.resize(left, (1180, lh))
    y0 = 140
    canvas[y0:y0 + lh, 30:30 + 1180] = left
    rs = 690
    right = cv2.resize(right, (rs, rs))
    canvas[y0:y0 + rs, 1210:1210 + rs] = right
    text(canvas, 'AirSim camera (contrast-enhanced)', (30, y0 + lh + 34), 0.75, (220, 220, 220), 1)
    text(canvas, 'Recorded map at the same instant', (1210, y0 + rs + 34), 0.75, (220, 220, 220), 1)
    text(canvas, f'mission time {t:5.0f} s    |    {speed}', (40, H - 40), 0.85, (255, 255, 255), 1)
    text(canvas, 'PX4 SITL + AirSim  |  16 UAVs  |  CFDE initial deployment, DE WS-R replanning',
         (W - 1040, H - 40), 0.7, (200, 200, 200), 1)
    return canvas


def overview_segments(demo, out, fig, scen, L, ups):
    pos = load_positions(os.path.join(demo, 'demo_overview.jsonl'))
    tp = np.array([p[0] for p in pos])
    files = sorted(glob.glob(os.path.join(demo, 'frames_demo_overview', 'frame_*.png')))
    meta = []
    for name, t0, t1, fps, title, what in SEGMENTS:
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        k = 0
        for f in files:
            side = json.load(open(f[:-4] + '.json'))
            t = side['t_mis']
            if t < t0 or t > t1:
                continue
            j = int(np.clip(np.searchsorted(tp, t), 0, len(pos) - 1))
            _, P, act = pos[j]
            img = enhance(cv2.imread(f))
            for n, uv in enumerate(project(side)):
                if uv is None or not act[n]:
                    continue
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                    cv2.circle(img, (u, v), 12, (255, 255, 255), 4, cv2.LINE_AA)
                    cv2.circle(img, (u, v), 12, BLUE, 2, cv2.LINE_AA)
                    cv2.putText(img, str(n + 1), (u + 14, v - 10), FONT, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
                    cv2.putText(img, str(n + 1), (u + 14, v - 10), FONT, 0.6, BLUE, 1, cv2.LINE_AA)
            right = map_panel(fig, scen, L, ups, P, act, t, 690)
            speed = f'time-lapse, {5 * fps:.0f}x real time'
            cv2.imwrite(os.path.join(d, f'f{k:04d}.png'), frame(img, right, t, title, what, speed))
            k += 1
        meta.append({'name': name, 'fps': fps, 'frames': k, 'title': title, 'what': what})
        print(name, k, 'frames', flush=True)
    return meta


def chase_segment(demo, out, fig, scen, L, ups):
    name, t0, t1, fps, title, what = CHASE
    pos = load_positions(os.path.join(demo, CHASE_LOG))
    tp = np.array([p[0] for p in pos])
    files = sorted(glob.glob(os.path.join(demo, CHASE_DIR, 'chase_*.png')))
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    k = 0
    for f in files:
        side = json.load(open(f[:-4] + '.json'))
        t = side['t_mis']
        if t < t0 or t > t1:
            continue
        j = int(np.clip(np.searchsorted(tp, t), 0, len(pos) - 1))
        _, P, act = pos[j]
        img = enhance(cv2.imread(f))
        right = map_panel(fig, scen, L, ups, P, act, t, 690, chase=side['chase_uav'] - 1)
        cv2.imwrite(os.path.join(d, f'f{k:04d}.png'), frame(img, right, t, title, what, f'{fps:.0f}x real time'))
        k += 1
    print(name, k, 'frames', flush=True)
    return {'name': name, 'fps': fps, 'frames': k, 'title': title, 'what': what}


def legend_page(out, fig, scen, L, ups, demo):
    pos = load_positions(os.path.join(demo, 'demo_overview.jsonl'))
    tp = np.array([p[0] for p in pos])
    j = int(np.clip(np.searchsorted(tp, 1250), 0, len(pos) - 1))
    _, P, act = pos[j]
    right = map_panel(fig, scen, L, ups, P, act, 1250, 800)
    canvas = np.full((H, W, 3), DARK, np.uint8)
    text(canvas, 'Video demonstration', (60, 90), 1.5, (255, 255, 255), 2)
    lines = [('Left panel', 'AirSim camera view (contrast-enhanced).'),
             ('Circles', 'each marks one UAV; the number is its ID.'),
             ('Right panel', 'top-down map of the 2 km x 2 km area, same instant.'),
             ('Green shading', 'where survivors are most likely to be.'),
             ('Blue dot and disc', 'a UAV and the ground its camera covers.'),
             ('Footprints', 'never overlap a no-fly zone in this flight.'),
             ('Red hatched circle', 'a no-fly zone, shown once declared.'),
             ('Orange dashed circle', 'a reported survivor cluster.'),
             ('Grey cross', 'a failed UAV returning to its launch pad.'),
             ('Banner', 'the event and the planner\'s response.'),
             ('Speed', 'idle periods are cut from every clip.')]
    y = 180
    for a, b in lines:
        text(canvas, a, (60, y), 0.72, (255, 200, 150), 1)
        text(canvas, b, (390, y), 0.72, (235, 235, 235), 1)
        y += 60
    canvas[140:140 + 800, 1090:1090 + 800] = right
    cv2.imwrite(os.path.join(out, 'legend.png'), canvas)


def main():
    demo, out = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3:          # {segment: fps}, e.g. fitted to the narration length
        fps = json.load(open(sys.argv[3]))
        global SEGMENTS, CHASE
        SEGMENTS = [(n, a, b, fps.get(n, f), t, w) for n, a, b, f, t, w in SEGMENTS]
        if CHASE is not None:
            CHASE = (CHASE[0], CHASE[1], CHASE[2], fps.get(CHASE[0], CHASE[3])) + CHASE[4:]
    os.makedirs(out, exist_ok=True)
    rep = json.load(open(os.path.join(demo, 'r10_m13_wsr.json')))
    scen = scenario_from_replay(rep)
    L = float(scen.grid_size[0] * scen.grid_resolution)
    ups = sorted(rep.get('truth_updates', []), key=lambda u: u['t'])
    fig = plt.figure(figsize=(6.9, 6.9), dpi=100)
    legend_page(out, fig, scen, L, ups, demo)
    meta = overview_segments(demo, out, fig, scen, L, ups)
    if CHASE is not None:
        meta.append(chase_segment(demo, out, fig, scen, L, ups))
    json.dump(meta, open(os.path.join(out, 'segments.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
