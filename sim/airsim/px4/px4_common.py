"""
Shared helpers for the PX4 SITL + AirSim replay stack.

Frames (same as ../fly_sar_missions.py, whose Terrain/Frame/transit are reused):
  area   planner frame, ENU: x east, y north (m), z metres above ground (AGL)
  world  AirSim NED relative to PlayerStart: N = N0 + y, E = E0 + x,
         D = terrain(N, E) - z
  local  PX4 local NED of one vehicle; local = world - offset_i, where offset_i
         is measured at rest before arming (AirSim ground truth minus PX4 EKF).

Replay file (JSON):
  {"scenario": {"idx", "n_uavs", "area_m", "base_seed"},
   "dispatches": [{"t", "uav" (1-based call sign), "goal": [x, y, z_agl],
                   "depart", "source"}],
   "timeline": [{"t", "active": [call signs]}],
   "horizon_s": float (optional; default last event + 60 s),
   "truth_updates": [{"t", "truth"}] (optional; true-world changes, E3 only)}
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AIRSIM_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(AIRSIM_DIR))
for p in (AIRSIM_DIR, ROOT, os.path.join(ROOT, 'experiments', 'shared')):
    if p not in sys.path:
        sys.path.insert(0, p)

from fly_sar_missions import Frame, Terrain, transit, trapezoid, DT  # noqa: E402,F401

TERRAIN_DIR = os.path.join(AIRSIM_DIR, 'terrain')
ENVS = {
    # flight terrain maps (probe_terrain.py) used for terrain following
    'landscape': dict(binary='/opt/AirSim/LandscapeMountains/LinuxNoEditor/LandscapeMountains.sh',
                      terrain=['terrain_landscape_mountains_5m.npz',
                               'terrain_landscape_mountains.npz',
                               'terrain_landscape_mountains_wide.npz']),
    # AirSimNH: suburban neighbourhood on a finite, gently sloping landscape
    # (void outside it; the probe's missing cells are filled with the nearest
    # valid ground). The launch point is put at PlayerStart (on a street).
    'nh': dict(binary='/opt/AirSim/AirSimNH/LinuxNoEditor/AirSimNH.sh',
               terrain=['terrain_nh_20m.npz'], place='launch_at_start'),
    'blocks': dict(binary='/opt/AirSim/LinuxBlocks1.8.1/LinuxNoEditor/Blocks.sh', terrain=[],
                   place='launch_at_start'),
}
PAD_SPACING = 17.5          # m between launch pads (d_sep 10 + tracking margin 7.5)
PADS_PER_ROW = 4
SPAWN_CLEARANCE = 3.0       # spawn this far above mapped ground (vehicle drops onto it);
                            # 1 m let vehicles spawn inside LandscapeMountains slopes
                            # (20-25 m maps) and fall through the terrain
BASE_TCP = 4560             # AirSim TCP server for PX4 instance i: 4560 + i
BASE_CTRL_LOCAL = 14540     # AirSim offboard link (PX4 onboard link 14580+i -> 14540+i)
BASE_CTRL_REMOTE = 14580
BRIDGE_PX4_PORT = 14700     # extra PX4 mavlink instance (onboard mode) listens here + i
BRIDGE_PORT = 14800         # ... and sends to the bridge on this port + i


def load_replay(path):
    with open(path) as f:
        r = json.load(f)
    r['dispatches'] = sorted(r['dispatches'], key=lambda d: (d['t'], d['uav']))
    r['timeline'] = sorted(r['timeline'], key=lambda e: e['t'])
    if 'horizon_s' not in r:
        last = max([d['depart'] for d in r['dispatches']] + [e['t'] for e in r['timeline']])
        r['horizon_s'] = float(last + 60.0)
    return r


def scenario_from_replay(r):
    """Scenario of a replay: make_scenario(idx, n, area, base_seed, min_separation_m),
    with its elevation map replaced by the probed AirSim terrain when the replay
    names a terrain environment (scenario.terrain_env)."""
    from common import make_scenario
    s = r['scenario']
    kw = {}
    if s.get('min_separation_m') is not None:
        kw['min_separation_m'] = float(s['min_separation_m'])
    scen = make_scenario(int(s['idx']), int(s['n_uavs']), float(s['area_m']),
                         base_seed=int(s.get('base_seed', 1000)), **kw)
    if s.get('terrain_env'):
        scen = with_airsim_terrain(scen, s['terrain_env'])
    return scen


def airsim_elevation(scen, env, origin_ne=None):
    """AirSim ground height (m, up-positive, datum = PlayerStart NED origin, i.e.
    height = -D of the probed maps without the per-run rest calibration) on the
    scenario grid of the operational-area window the bridge flies in (same
    make_frame placement). Node [i, j] holds the height at x = j * res,
    y = i * res: the node convention of the coverage model (ScenarioCache
    cell_x = j * res) and of the bilinear comms.Terrain.height.
    Returns (elevation_map, frame)."""
    fr = make_frame(scen, env, origin_ne)
    h, w = scen.grid_size
    res = scen.grid_resolution
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = xx * res, yy * res
    off = fr.t.offset
    fr.t.offset = 0.0
    elev = -fr.t.d(fr.n0 + y, fr.e0 + x)
    fr.t.offset = off
    return elev.astype(np.float64), fr


def with_airsim_terrain(scen, env, origin_ne=None):
    """Copy of the scenario with elevation_map = the AirSim terrain of the window
    (derived elevation_range / elevation_mean updated to match); nothing else
    changes."""
    import copy
    elev, _ = airsim_elevation(scen, env, origin_ne)
    s = copy.copy(scen)
    s.elevation_map = elev
    s.elevation_range = (float(elev.min()), float(elev.max()))
    s.elevation_mean = float(elev.mean())
    return s


def launch_site_offset(env):
    """(dN, dE) of the launch point from PlayerStart for 'launch_at_start' envs,
    from sim/airsim/px4/<env>_pad_site.json (find_pad_site.py); (0, 0) without it."""
    p = os.path.join(HERE, f'{env}_pad_site.json')
    if os.path.exists(p):
        with open(p) as f:
            return tuple(float(x) for x in json.load(f)['shift_ne'])
    return (0.0, 0.0)


def terrain_paths(env):
    paths = [os.path.join(TERRAIN_DIR, p) for p in ENVS[env]['terrain']]
    return [p for p in paths if os.path.exists(p)]


def make_frame(scen, env, origin_ne=None):
    """Frame for the scenario area in the environment. The area is placed on
    the flattest window of the coarsest terrain map that contains it
    (landscape), or with the launch point at PlayerStart (flat envs)."""
    L = float(scen.area_size[0])
    m = {'area_m': L, 'launch_position': list(scen.launch_position),
         'grid_size': list(scen.grid_size), 'grid_resolution': scen.grid_resolution}
    paths = terrain_paths(env)
    if paths and origin_ne is None and ENVS[env].get('place') == 'launch_at_start':
        # launch point at PlayerStart, translated by the env's pad-site offset
        # (find_pad_site.py: open street-level ground for the planner's pad grid)
        lx, ly = scen.launch_position
        dn, de = launch_site_offset(env)
        origin_ne = (-ly + dn, -lx + de)
    if paths:
        # only maps that can hold the area are candidates for placement
        fits = []
        for p in paths:
            d = np.load(p)
            ext = min(d['n'][-1] - d['n'][0], d['e'][-1] - d['e'][0])
            if ext >= L:
                fits.append((ext, p))
        fits = [max(fits)[1]] if fits else []       # place on the widest map
        if not fits and origin_ne is None:
            raise SystemExit(f'no terrain map of {env} covers a {L:.0f} m area; '
                             'probe a wider map (probe_terrain.py --extent)')
        t = Terrain(paths)
        if origin_ne is None:
            # Frame() places on the coarsest map: restrict to fitting maps for placement
            tp = Terrain(fits)
            fr = Frame(m, tp)
            fr.t = t
        else:
            fr = Frame.__new__(Frame)
            fr.m, fr.t, fr.L = m, t, L
            fr.n0, fr.e0 = origin_ne
    else:
        fr = Frame(m, Terrain(None))
        if origin_ne is not None:
            fr.n0, fr.e0 = origin_ne
    return fr


def pad_positions(scen, n, spacing=PAD_SPACING, per_row=PADS_PER_ROW, shift=(0.0, 0.0)):
    """Launch pads (area frame x, y) on a grid starting at the launch point,
    growing into the area (+x, +y)."""
    lx, ly = scen.launch_position
    pads = []
    for i in range(n):
        r, c = divmod(i, per_row)
        pads.append((lx + shift[0] + c * spacing, ly + shift[1] + r * spacing))
    return np.array(pads)


def area_from_world(fr, w):
    """World NED -> area (x east, y north, z AGL)."""
    w = np.asarray(w, float)
    n, e, d = w[..., 0], w[..., 1], w[..., 2]
    return np.stack([e - fr.e0, n - fr.n0, fr.t.d(n, e) - d], axis=-1)


def world_line(a, b, v_h, v_v, a_max=1.5):
    """Straight world-frame line a -> b sampled every DT with a trapezoidal
    profile limited by horizontal/vertical speed (for takeoff and landing
    approach where terrain following is not wanted)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    h = float(np.linalg.norm(b[:2] - a[:2]))
    v = abs(float(b[2] - a[2]))
    span = max(h, v, 1e-3)
    vf = min(v_h / max(h, 1e-3), v_v / max(v, 1e-3))
    f = trapezoid(vf, a_max / span)
    return a + f[:, None] * (b - a)


def active_at(timeline, t):
    act = timeline[0]['active']
    for e in timeline:
        if e['t'] <= t + 1e-9:
            act = e['active']
    return list(act)
