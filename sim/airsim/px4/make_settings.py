#!/usr/bin/env python3
"""
AirSim settings.json for N PX4Multirotor vehicles in lockstep, one per replay UAV.

Vehicle i ("UAV{i}", call sign i+1) waits for PX4 instance i on TCP 4560+i;
AirSim's own offboard link binds UDP 14540+i and talks to PX4's onboard link
on 14580+i (AirSim multi-vehicle PX4 layout). Vehicles spawn on launch pads
(area frame grid at the scenario launch point) placed in the environment by
px4_common.make_frame, SPAWN_CLEARANCE above the mapped ground.

Usage:
  make_settings.py --env landscape --replay R.json [--clock-speed 1] > settings.json
  make_settings.py --env nh --n 4 --scenario 0 4 1000 5000 > settings.json
Writes a sidecar <out>.frame.json (with --out) holding the frame origin and pads.
"""

import argparse
import json
import sys

import numpy as np

from px4_common import (BASE_CTRL_LOCAL, BASE_CTRL_REMOTE, BASE_TCP, SPAWN_CLEARANCE,
                        load_replay, make_frame, pad_positions, scenario_from_replay)


def vehicle(i, w):
    return {
        'VehicleType': 'PX4Multirotor',
        'X': round(float(w[0]), 3), 'Y': round(float(w[1]), 3),
        'Z': round(float(w[2]) - SPAWN_CLEARANCE, 3), 'Yaw': 0,
        'UseSerial': False, 'LockStep': True, 'UseTcp': True,
        'TcpPort': BASE_TCP + i,
        'ControlIp': '127.0.0.1',
        'ControlPortLocal': BASE_CTRL_LOCAL + i, 'ControlPortRemote': BASE_CTRL_REMOTE + i,
        'LocalHostIp': '127.0.0.1',
        'Sensors': {
            'Barometer': {'SensorType': 1, 'Enabled': True, 'PressureFactorSigma': 0.0001825},
            'Imu': {'SensorType': 2, 'Enabled': True},
            'Gps': {'SensorType': 3, 'Enabled': True},
            'Magnetometer': {'SensorType': 4, 'Enabled': True},
        },
    }


def flat_pad_shift(fr, scen, n, spacing, per_row, radius=150.0, step=5.0):
    """Shift of the pad grid (area frame, within `radius` of the launch point and
    inside the area) minimising ground relief under the pads (each pad sampled at
    its centre and +-3 m), with a small penalty on the shift distance."""
    base = pad_positions(scen, n, spacing=spacing, per_row=per_row)
    ring = np.array([[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]], float)
    best = None
    for dx in np.arange(-radius, radius + 1e-6, step):
        for dy in np.arange(-radius, radius + 1e-6, step):
            if dx * dx + dy * dy > radius * radius:
                continue
            p = base + [dx, dy]
            if p.min() < 0 or p.max() > fr.L:
                continue
            pts = (p[:, None, :] + ring[None]).reshape(-1, 2)
            d = fr.world(np.column_stack([pts, np.zeros(len(pts))]))[:, 2]
            key = float(d.max() - d.min()) + 0.01 * float(np.hypot(dx, dy))
            if best is None or key < best[0]:
                best = (key, dx, dy, float(d.max() - d.min()))
    return (best[1], best[2]), best[3]


def assign_pads(pads, goals):
    """Pad for each UAV minimising the summed pad->initial-goal distance. A
    minimum-length perfect matching has no crossing segments, so the initial
    legs do not cross in plan view (exhaustive for n <= 8, else Hungarian)."""
    n = len(goals)
    C = np.linalg.norm(pads[:, None, :] - goals[None, :, :2], axis=-1)   # pad x uav
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(C)
        order = np.empty(n, int)
        order[c] = r
    except ImportError:
        import itertools
        best = min(itertools.permutations(range(n)),
                   key=lambda p: sum(C[p[u], u] for u in range(n)))
        order = np.array(best)
    return pads[order]


def build(scen, env, n, clock_speed, pad_shift=(0.0, 0.0), origin_ne=None, per_row=4,
          spacing=10.0, auto_pads=False, initial_goals=None):
    fr = make_frame(scen, env, origin_ne)
    relief = None
    if auto_pads and not fr.t.flat:
        pad_shift, relief = flat_pad_shift(fr, scen, n, spacing, per_row)
    pads = pad_positions(scen, n, spacing=spacing, per_row=per_row, shift=pad_shift)
    if initial_goals is not None and len(initial_goals) == n:
        pads = assign_pads(pads, np.asarray(initial_goals, float))
    pads3 = np.column_stack([pads, np.zeros(n)])
    ground = fr.world(pads3)
    settings = {
        'SettingsVersion': 1.2, 'SimMode': 'Multirotor',
        'ClockType': 'SteppableClock', 'ClockSpeed': float(clock_speed),
        'ViewMode': 'NoDisplay', 'ApiServerPort': 41451,
        'OriginGeopoint': {'Latitude': 47.641468, 'Longitude': -122.140165, 'Altitude': 122},
        'Vehicles': {f'UAV{i}': vehicle(i, ground[i]) for i in range(n)},
    }
    frame = {'env': env, 'origin_ne': [fr.n0, fr.e0], 'area_m': fr.L,
             'pads_area': pads.round(3).tolist(), 'pads_world': ground.round(3).tolist(),
             'spawn_clearance_m': SPAWN_CLEARANCE, 'pad_shift_area': list(pad_shift),
             'pad_relief_m': relief, 'clock_speed': float(clock_speed)}
    return settings, frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--env', required=True, choices=['landscape', 'nh', 'blocks'])
    ap.add_argument('--replay', help='replay JSON (scenario + n_uavs taken from it)')
    ap.add_argument('--scenario', nargs=4, metavar=('IDX', 'N', 'AREA', 'SEED'),
                    help='scenario params instead of --replay')
    ap.add_argument('--n', type=int, help='number of vehicles (default: scenario n_uavs)')
    ap.add_argument('--clock-speed', type=float, default=1.0)
    ap.add_argument('--pad-shift', type=float, nargs=2, default=(0.0, 0.0),
                    help='shift pads in the area frame (m) to avoid obstacles')
    ap.add_argument('--pads-per-row', type=int, default=None,
                    help='pads per row (default: 8 for nh, whose street runs east, else 4)')
    ap.add_argument('--pad-spacing', type=float, default=17.5,
                    help='pad spacing (m): d_sep 10 + verifier tracking margin 7.5')
    ap.add_argument('--pad-matching', type=int, default=1,
                    help='1: assign pads to UAVs by min-distance matching to the initial goals; '
                         '0: vehicle k on grid pad k (the planner\'s edge.launch_staging layout)')
    ap.add_argument('--auto-pads', type=int, default=None,
                    help='1: search the flattest pad grid near the launch point '
                         '(default: on for landscape)')
    ap.add_argument('--wind', type=float, nargs=3, default=None, metavar=('N', 'E', 'D'),
                    help='AirSim steady wind (m/s, NED), e.g. 4 2 0')
    ap.add_argument('--out', help='write settings here (+ .frame.json sidecar)')
    a = ap.parse_args()
    if a.replay:
        r = load_replay(a.replay)
    elif a.scenario:
        i, n, L, s = a.scenario
        r = {'scenario': {'idx': int(i), 'n_uavs': int(n), 'area_m': float(L),
                          'base_seed': int(s)}}
    else:
        sys.exit('--replay or --scenario required')
    scen = scenario_from_replay(r)
    n = a.n or scen.n_uavs
    per_row = a.pads_per_row or (8 if a.env == 'nh' else 4)
    auto = a.env == 'landscape' if a.auto_pads is None else bool(a.auto_pads)
    goals = None
    if 'dispatches' in r:
        init = {d['uav']: d['goal'] for d in r['dispatches'] if d.get('source') == 'initial'}
        if len(init) == n and a.pad_matching:
            goals = [init[u] for u in range(1, n + 1)]
    settings, frame = build(scen, a.env, n, a.clock_speed, tuple(a.pad_shift), per_row=per_row,
                            spacing=a.pad_spacing, auto_pads=auto, initial_goals=goals)
    frame['scenario'] = r['scenario']
    if a.wind:
        settings['Wind'] = {'X': a.wind[0], 'Y': a.wind[1], 'Z': a.wind[2]}
        frame['wind_ned'] = list(a.wind)
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(settings, f, indent=1)
        with open(a.out.replace('.json', '') + '.frame.json', 'w') as f:
            json.dump(frame, f, indent=1)
        print(f"{a.out}: {n} vehicles, origin N0={frame['origin_ne'][0]:.0f} "
              f"E0={frame['origin_ne'][1]:.0f}, pad shift {np.round(frame['pad_shift_area'], 1).tolist()}"
              f" relief {frame['pad_relief_m']}, pad ground D "
              f"{[round(p[2], 1) for p in frame['pads_world']]}", file=sys.stderr)
    else:
        print(json.dumps(settings, indent=1))


if __name__ == '__main__':
    main()
