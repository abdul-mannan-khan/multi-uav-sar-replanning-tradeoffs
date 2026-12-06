#!/usr/bin/env python3
"""
Map AirSim terrain height with a downward distance sensor on a teleported probe.

Start AirSim with `probe_terrain.py settings` first. The ray starts at
D = -700 m: LandscapeMountains has a blocking volume near D = -863 m that a
higher start would hit instead of the ground.

Output: npz with n (north) and e (east) axes in metres from PlayerStart and
ground[i, j] = terrain NED D (m) at (n[i], e[j]).
"""
import argparse
import json
import sys
import time

import numpy as np

TOP = -700.0
MAX_RANGE = 2000.0


def settings():
    return {
        'SettingsVersion': 1.2, 'SimMode': 'Multirotor', 'ViewMode': 'NoDisplay',
        'ApiServerPort': 41451,
        'Vehicles': {'Probe': {
            'VehicleType': 'SimpleFlight', 'X': 0, 'Y': 0, 'Z': -1,
            'Sensors': {
                'Imu': {'SensorType': 2, 'Enabled': True},
                'Gps': {'SensorType': 3, 'Enabled': True},
                'Magnetometer': {'SensorType': 4, 'Enabled': True},
                'Barometer': {'SensorType': 1, 'Enabled': True},
                'Terrain': {'SensorType': 5, 'Enabled': True, 'MinDistance': 0.2,
                            'MaxDistance': MAX_RANGE, 'X': 0, 'Y': 0, 'Z': 0,
                            'Yaw': 0, 'Pitch': -90, 'Roll': 0}}}},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['settings', 'probe'])
    ap.add_argument('--extent', type=float, default=800.0,
                    help='square half-width around PlayerStart (m) unless --n/--e given')
    ap.add_argument('--n', type=float, nargs=2, default=None, help='north range (m)')
    ap.add_argument('--e', type=float, nargs=2, default=None, help='east range (m)')
    ap.add_argument('--step', type=float, default=20.0)
    ap.add_argument('--out', default='terrain_landscape_mountains.npz')
    a = ap.parse_args()
    if a.mode == 'settings':
        print(json.dumps(settings(), indent=1))
        return

    import airsim
    c = airsim.MultirotorClient()
    c.confirmConnection()
    c.simPause(True)

    def ground(n, e):
        c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(n, e, TOP),
                                        airsim.to_quaternion(0, 0, 0)), True, 'Probe')
        c.simContinueForTime(0.02)
        while not c.simIsPause():
            time.sleep(0.001)
        d = c.getDistanceSensorData('Terrain', 'Probe').distance
        return TOP + d if d < MAX_RANGE - 1 else np.nan

    n_rng = a.n or (-a.extent, a.extent)
    e_rng = a.e or (-a.extent, a.extent)
    n_ax = np.arange(n_rng[0], n_rng[1] + 1e-6, a.step)
    e_ax = np.arange(e_rng[0], e_rng[1] + 1e-6, a.step)
    g = np.full((len(n_ax), len(e_ax)), np.nan)
    t0 = time.time()
    for i, n in enumerate(n_ax):
        for j, e in enumerate(e_ax):
            g[i, j] = ground(float(n), float(e))
        if i % 10 == 0:
            print(f'row {i + 1}/{len(n_ax)} ({time.time() - t0:.0f}s)', flush=True)
    c.simPause(False)
    c.reset()
    np.savez_compressed(a.out, n=n_ax, e=e_ax, ground=g, top=TOP)
    print(f'saved {a.out}: {g.shape}, D range {np.nanmin(g):.1f}..{np.nanmax(g):.1f} m, '
          f'{np.isnan(g).sum()} missing', file=sys.stderr)


if __name__ == '__main__':
    main()
