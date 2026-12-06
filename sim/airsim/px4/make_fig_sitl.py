#!/usr/bin/env python3
"""
Publication figure fig_sitl.pdf: PX4 SITL + AirSim replay of the E3 missions.

  (a) AirSim frame of the 8 PX4 UAVs over LandscapeMountains (mission 0), with
      the vehicles circled (projected from their ground-truth positions)
  (b) top-down executed trajectories (AirSim ground truth) vs the verified
      references the bridge streamed, Landscape mission 0, with dispatch goals
      and no-fly zones
  (c) cumulative executed/planned mission-integrated coverage
      J_exec(t) / J_plan(t) for the six flights

Data sources (all in the repository, relative to sim/airsim/px4/):
  (a) results/sitl_frame_landscape.png (+ .json sidecar: camera pose, UAV positions;
      captured by capture_frame.py during a 90 s replay of LS m0 at ClockSpeed 1)
  (b) results/logs/sitl_ls_m0.jsonl.xz   (px4_bridge.py log, 10 Hz)
      results/replays/e3sitl_landscape_m0.json (dispatches, truth updates)
      scenario NFZs: make_scenario(0, 8, 2000, 5000, min_separation_m=20) + NFZ truth updates
  (c) results/sitl/sitl_{ls,nh}_m{0,1,2}_eval.json ('series': t, planned, executed coverage
      from evaluate_replay.py, 5 s steps)

Usage: make_fig_sitl.py [--out ../../../paper/access/figures/fig_sitl.pdf]
"""
import argparse
import json
import lzma
import os

import numpy as np

import px4_common  # noqa: F401  (sys.path: sim/airsim, repo root, experiments/shared)

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')


def load_log(path, every=1.0):
    """Mission-phase samples every `every` s: t, executed area xy, reference area xy."""
    op = lzma.open if path.endswith('.xz') else open
    meta, rows, last = None, [], -1e9
    with op(path, 'rt') as f:
        for line in f:
            if line.startswith('{"type": "meta"'):
                meta = json.loads(line)
                continue
            if not line.startswith('{"type": "sample"') or '"phase": "mission"' not in line[:200]:
                continue
            o = json.loads(line)
            if o['t_mis'] - last < every:
                continue
            last = o['t_mis']
            rows.append(o)
    n0, e0 = meta['frame']['origin_ne']
    t = np.array([o['t_mis'] for o in rows])
    exe = np.array([[v['gta'][:2] for v in o['v']] for o in rows])            # (T, n, 2) x, y
    ref = np.array([[[np.nan, np.nan] if v['ref'] is None else
                     [v['ref'][1] - e0, v['ref'][0] - n0] for v in o['v']] for o in rows])
    act = np.array([[v['st'] in ('active',) for v in o['v']] for o in rows])
    return meta, t, exe, ref, act


def nfz_list(replay):
    from px4_common import scenario_from_replay
    scen = scenario_from_replay(replay)
    z = [(float(cx), float(cy), float(r), 0.0) for cx, cy, r in scen.no_fly_zones]
    for u in replay.get('truth_updates', []):
        if u['truth']['kind'] == 'nfz':
            z.append((u['truth']['x'], u['truth']['y'], u['truth']['radius'], u['t']))
    return z, float(scen.area_size[0]), scen.launch_position


def panel_a(ax, png, crop=True):
    import matplotlib.image as mpimg
    from fly_sar_missions import project
    img = mpimg.imread(png)[..., :3].astype(float)
    # display only: linear percentile contrast stretch of the hazy, snow-covered scene
    # (raw frame kept unmodified in results/sitl_frame_landscape.png)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    side = json.load(open(png.replace('.png', '.json')))
    cam = (np.array(side['camera_ned']), side['pitch_rad'], side['yaw_rad'])
    uv = project(np.array(side['uav_world_ned']), cam, side['width'], side['height'],
                 side['fov_deg'])
    ok = ~np.isnan(uv).any(1) & (uv[:, 0] > 0) & (uv[:, 0] < side['width']) \
        & (uv[:, 1] > 0) & (uv[:, 1] < side['height'])
    ax.imshow(img)
    for k in np.flatnonzero(ok):
        ax.add_patch(__import__('matplotlib').patches.Circle(uv[k], 28, fill=False, lw=0.8,
                                                             ec='black'))
        ax.text(uv[k, 0] + 32, uv[k, 1] - 22, str(k + 1), color='black', fontsize=7,
                fontweight='bold')
    if crop and ok.any():                                  # crop around the fleet
        pad = 160
        x0, x1 = uv[ok, 0].min() - pad, uv[ok, 0].max() + pad
        y0, y1 = uv[ok, 1].min() - pad, uv[ok, 1].max() + pad
        # keep the panel aspect ~ 4:3
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w = max(x1 - x0, (y1 - y0) * 4 / 3)
        h = w * 3 / 4
        x0, x1 = np.clip([cx - w / 2, cx + w / 2], 0, side['width'])
        y0, y1 = np.clip([cy - h / 2, cy + h / 2], 0, side['height'])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.02, 0.97, f"t = {side['t_mis']:.0f} s", transform=ax.transAxes, color='black',
            fontsize=7, va='top')


def panel_b(ax, log, replay, full_area=False):
    from matplotlib.patches import Circle
    meta, t, exe, ref, act = load_log(log)
    zones, L, launch = nfz_list(replay)
    n = exe.shape[1]
    shades = np.linspace(0.0, 0.62, n)
    styles = ['-', '--', '-.', ':'] * 2
    for cx, cy, r, t_add in zones:
        ax.add_patch(Circle((cx, cy), r, fill=True, fc='0.88', ec='0.45', lw=0.6,
                            ls='-' if t_add == 0 else '--', zorder=0))
    for i in range(n):
        m = act[:, i]
        ax.plot(ref[m, i, 0], ref[m, i, 1], color='0.6', lw=0.5, zorder=1)
    for i in range(n):
        m = act[:, i]
        x, y = np.where(m, exe[:, i, 0], np.nan), np.where(m, exe[:, i, 1], np.nan)
        c = str(shades[i])
        ax.plot(x, y, color=c, lw=0.9, ls=styles[i], zorder=2)
    goals = {}
    for d in replay['dispatches']:
        goals.setdefault(d['uav'], []).append(d['goal'][:2])
    for u, g in goals.items():
        g = np.array(g)
        ax.plot(g[:, 0], g[:, 1], ls='none', marker='o', ms=2.2, mfc='white',
                mec=str(shades[u - 1]), mew=0.6, zorder=3)
        ax.text(g[-1, 0] + 25, g[-1, 1] + 25, str(u), fontsize=7, zorder=4)
    ax.plot(*launch, marker='^', ms=4, color='k', zorder=4)
    # zoom to the flown region (square). The mission's NFZs (both added by E3 truth
    # updates, dashed) lie outside it and are clipped; set --full-area to show them.
    if full_area:
        ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect('equal')
        ax.set_xlabel('x east (m)', labelpad=1)
        ax.set_ylabel('y north (m)', labelpad=1)
        return
    pts = np.vstack([exe[act].reshape(-1, 2),
                     np.array([d['goal'][:2] for d in replay['dispatches']]),
                     np.array([launch])])
    lo, hi = pts.min(0) - 60, pts.max(0) + 60
    span = float((hi - lo).max())
    c0 = (lo + hi) / 2
    x0, y0 = max(c0[0] - span / 2, 0), max(c0[1] - span / 2, 0)
    ax.set_xlim(x0, x0 + span)
    ax.set_ylim(y0, y0 + span)
    ax.set_aspect('equal')
    step = 500 if span > 900 else 250
    ax.xaxis.set_major_locator(__import__('matplotlib').ticker.MultipleLocator(step))
    ax.yaxis.set_major_locator(__import__('matplotlib').ticker.MultipleLocator(step))
    ax.set_xlabel('x east (m)', labelpad=1)
    ax.set_ylabel('y north (m)', labelpad=1)


def panel_c(ax, evals, ylim=(0.8, 1.2)):
    import glob
    trap = getattr(np, 'trapezoid', None) or np.trapz
    styles = ['-', '--', ':', '-.', (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2))]
    files = sorted(glob.glob(evals))
    k_env = {}
    for p in files:
        name = os.path.basename(p).replace('_eval.json', '')
        env = 'nh' if '_nh_' in name else 'ls'
        name = name.replace('ras_', '')
        k = k_env.get(env, 0)
        k_env[env] = k + 1
        s = json.load(open(p))['series']
        t, pl, ex = map(np.asarray, (s['t'], s['planned'], s['executed']))
        jp = np.array([trap(pl[:j + 1], t[:j + 1]) for j in range(len(t))])
        je = np.array([trap(ex[:j + 1], t[:j + 1]) for j in range(len(t))])
        ok = t >= 300                       # cumulative ratio ill-conditioned near t = 0
        ax.plot(t[ok], je[ok] / jp[ok], color='k' if env == 'ls' else '0.55',
                ls=styles[k % len(styles)], lw=0.8,
                label=('Landscape' if env == 'ls' else 'Suburb') + ' ' + name.split('_m')[-1])
    ax.axhline(1.0, color='0.3', lw=0.5)
    ax.set_ylim(*ylim)
    ax.set_xlim(0, 1800)
    ax.set_xticks([0, 600, 1200, 1800])
    ax.set_xlabel('mission time (s)', labelpad=1)
    ax.set_ylabel(r'$J_\mathrm{exec}(t)\,/\,J_\mathrm{plan}(t)$', labelpad=1)
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc='lower right', handlelength=2.2,
              columnspacing=0.8, borderaxespad=0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, '..', '..', '..', 'paper', 'access',
                                                  'figures', 'fig_sitl.pdf'))
    ap.add_argument('--log', default=os.path.join(R, 'logs', 'sitl_ls_m0.jsonl.xz'))
    ap.add_argument('--replay', default=os.path.join(R, 'replays', 'e3sitl_landscape_m0.json'))
    ap.add_argument('--full-area', action='store_true', help='(b): whole 2 km area')
    ap.add_argument('--frame', default=os.path.join(R, 'sitl_frame_landscape.png'))
    ap.add_argument('--evals', default=os.path.join(R, 'sitl_r4', 'r4_*_eval.json'))
    ap.add_argument('--ylim', type=float, nargs=2, default=[0.8, 1.2], help='(c) y range')
    ap.add_argument('--no-crop', action='store_true', help='(a): full frame (e.g. chase camera)')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'font.family': 'serif',
                         'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                         'ytick.major.width': 0.6, 'pdf.fonttype': 42})
    replay = json.load(open(a.replay))
    fig = plt.figure(figsize=(7.16, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 0.95, 1.1], wspace=0.32,
                          left=0.01, right=0.975, bottom=0.17, top=0.97)
    axa, axb, axc = (fig.add_subplot(gs[0, k]) for k in range(3))
    if os.path.exists(a.frame):
        panel_a(axa, a.frame, crop=not a.no_crop)
    panel_b(axb, a.log, replay, a.full_area)
    panel_c(axc, a.evals, a.ylim)
    for ax, lab in ((axa, '(a)'), (axb, '(b)'), (axc, '(c)')):
        ax.text(0.0, -0.13 if ax is not axa else -0.07, lab, transform=ax.transAxes,
                fontsize=8, ha='left', va='top')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.replace('.pdf', '.png'), dpi=200)
    print('wrote', os.path.abspath(a.out))


if __name__ == '__main__':
    main()
