#!/usr/bin/env python3
"""
Capture AirSim frames of the PX4 fleet during a px4_bridge.py replay (figure panel).

Runs next to the bridge with its own AirSim client. At each requested mission
time it points the external camera 'overview' (declared in settings by
`add_camera`) at the airborne fleet from behind/above and saves a PNG plus a
JSON sidecar (camera pose, FOV, image size, UAV world positions) so the figure
can annotate the (tiny) vehicles.

Usage:
  capture_frame.py add-camera S.json                       # adds ExternalCameras.overview
  capture_frame.py capture S.json LOG.jsonl OUTDIR --t 20 40 60
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

W, H, FOV = 1920, 1080, 70.0


def add_camera(path):
    s = json.load(open(path))
    s['ExternalCameras'] = {
        'overview': {'X': 0, 'Y': 0, 'Z': -100, 'Pitch': -30, 'Roll': 0, 'Yaw': 0,
                     'CaptureSettings': [{'ImageType': 0, 'Width': W, 'Height': H, 'FOV_Degrees': FOV}]},
        'chase': {'X': 0, 'Y': 0, 'Z': -100, 'Pitch': -20, 'Roll': 0, 'Yaw': 0,
                  'CaptureSettings': [{'ImageType': 0, 'Width': 1280, 'Height': 720,
                                       'FOV_Degrees': 60}]}}
    json.dump(s, open(path, 'w'), indent=1)


def mission_start(log):
    if not os.path.exists(log):
        return None
    for line in open(log):
        if '"mission_start"' in line:
            return json.loads(line)['t_sim']
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['add-camera', 'capture'])
    ap.add_argument('settings')
    ap.add_argument('log', nargs='?')
    ap.add_argument('outdir', nargs='?')
    ap.add_argument('--t', type=float, nargs='+', default=[20, 40, 60])
    ap.add_argument('--back', type=float, default=1.3, help='camera distance / fleet extent')
    ap.add_argument('--period', type=float, default=0.0,
                    help='video mode: capture every PERIOD s of mission time from --t[0] '
                         'until --until (frames frame_XXXXX.png; camera follows the fleet '
                         'smoothly, no settle pause)')
    ap.add_argument('--until', type=float, default=1800.0)
    ap.add_argument('--chase', type=int, default=0,
                    help='video mode: chase camera behind this call sign (1-based) instead of the overview')
    ap.add_argument('--chase-back', type=float, default=22.0)
    ap.add_argument('--chase-up', type=float, default=8.0)
    a = ap.parse_args()
    if a.mode == 'add-camera':
        add_camera(a.settings)
        return
    import airsim
    s = json.load(open(a.settings))
    names = sorted(s['Vehicles'], key=lambda v: int(v[3:]))
    spawn = np.array([[s['Vehicles'][v][k] for k in 'XYZ'] for v in names], float)
    os.makedirs(a.outdir, exist_ok=True)
    c = airsim.MultirotorClient()
    c.confirmConnection()
    t0 = None
    while t0 is None:
        t0 = mission_start(a.log)
        time.sleep(1)
    print('mission start', t0, flush=True)
    if a.period > 0 and a.chase:
        chase(a, c, names, spawn, t0)
        return
    if a.period > 0:
        video(a, c, names, spawn, t0)
        return
    for tm in sorted(a.t):
        while c.getMultirotorState(names[0]).timestamp * 1e-9 - t0 < tm:
            time.sleep(0.05)
        def fleet():
            return np.array([spawn[i] + [p.x_val, p.y_val, p.z_val] for i, p in
                             enumerate(c.simGetGroundTruthKinematics(v).position for v in names)])
        pos = fleet()
        cen = pos.mean(0)
        ext = max(float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 1])), 60.0)
        # look from the south-west and above; pitch < 0 looks down (airsim.to_quaternion)
        d = a.back * ext + 40.0
        cam = np.array([cen[0] - 0.8 * d, cen[1] - 0.6 * d, cen[2] - 0.45 * d])
        vec = cen - cam
        yaw = math.atan2(vec[1], vec[0])
        pitch = -math.atan2(vec[2], math.hypot(vec[0], vec[1]))
        pose = airsim.Pose(airsim.Vector3r(*cam), airsim.to_quaternion(pitch, 0, yaw))
        c.simSetCameraPose('overview', pose, external=True)
        time.sleep(2.0)                                  # let auto-exposure settle
        pos = fleet()
        r = c.simGetImages([airsim.ImageRequest('overview', airsim.ImageType.Scene, False, False)],
                           external=True)[0]
        pos = 0.5 * (pos + fleet())
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)
        import cv2
        png = os.path.join(a.outdir, f'frame_t{int(tm):04d}.png')
        cv2.imwrite(png, img)
        json.dump({'t_mis': tm, 'camera_ned': cam.tolist(), 'pitch_rad': pitch, 'yaw_rad': yaw,
                   'fov_deg': FOV, 'width': r.width, 'height': r.height,
                   'uav_world_ned': pos.tolist(), 'names': names},
                  open(png.replace('.png', '.json'), 'w'), indent=1)
        print('saved', png, flush=True)


def chase(a, c, names, spawn, t0):
    """Chase-camera frames behind UAV a.chase: the camera sits a.chase_back m behind the
    vehicle along its (low-pass filtered) horizontal heading and a.chase_up m above it, and
    looks at it. Sidecars hold the mission time and all UAV world positions."""
    import cv2
    import airsim
    k = a.chase - 1
    tm, i, head = a.t[0], 0, np.array([1.0, 0.0])
    while tm <= a.until:
        while c.getMultirotorState(names[0]).timestamp * 1e-9 - t0 < tm:
            time.sleep(0.02)
        kin = [c.simGetGroundTruthKinematics(v) for v in names]
        pos = np.array([spawn[j] + [q.position.x_val, q.position.y_val, q.position.z_val]
                        for j, q in enumerate(kin)])
        vel = np.array([kin[k].linear_velocity.x_val, kin[k].linear_velocity.y_val])
        if np.linalg.norm(vel) > 1.0:
            head = 0.85 * head + 0.15 * vel / np.linalg.norm(vel)
            head /= np.linalg.norm(head)
        cam = pos[k] + np.array([-a.chase_back * head[0], -a.chase_back * head[1], -a.chase_up])
        vec = pos[k] - cam
        yaw = math.atan2(vec[1], vec[0])
        pitch = -math.atan2(vec[2], math.hypot(vec[0], vec[1]))
        c.simSetCameraPose('chase', airsim.Pose(airsim.Vector3r(*cam), airsim.to_quaternion(pitch, 0, yaw)),
                           external=True)
        r = c.simGetImages([airsim.ImageRequest('chase', airsim.ImageType.Scene, False, False)],
                           external=True)[0]
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)
        png = os.path.join(a.outdir, f'chase_{i:05d}.png')
        cv2.imwrite(png, img)
        json.dump({'t_mis': tm, 'chase_uav': a.chase, 'camera_ned': cam.tolist(), 'pitch_rad': pitch,
                   'yaw_rad': yaw, 'fov_deg': 60.0, 'width': r.width, 'height': r.height,
                   'uav_world_ned': pos.tolist(), 'names': names},
                  open(png.replace('.png', '.json'), 'w'))
        if i % 50 == 0:
            print('frame', i, 't', tm, flush=True)
        i += 1
        tm += a.period


def video(a, c, names, spawn, t0):
    """Periodic frames for the supplementary video: the camera pose is low-pass
    filtered so the view follows the fleet without jumps; each frame's sidecar
    holds the mission time and UAV positions for the overlay."""
    import cv2
    import airsim
    tm, k, cam_f, look_f = a.t[0], 0, None, None
    while tm <= a.until:
        while c.getMultirotorState(names[0]).timestamp * 1e-9 - t0 < tm:
            time.sleep(0.02)
        pos = np.array([spawn[i] + [p.x_val, p.y_val, p.z_val] for i, p in
                        enumerate(c.simGetGroundTruthKinematics(v).position for v in names)])
        cen = pos.mean(0)
        ext = max(float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 1])), 80.0)
        d = a.back * ext + 60.0
        cam = np.array([cen[0] - 0.8 * d, cen[1] - 0.6 * d, cen[2] - 0.45 * d])
        cam_f = cam if cam_f is None else 0.9 * cam_f + 0.1 * cam
        look_f = cen if look_f is None else 0.9 * look_f + 0.1 * cen
        vec = look_f - cam_f
        yaw = math.atan2(vec[1], vec[0])
        pitch = -math.atan2(vec[2], math.hypot(vec[0], vec[1]))
        c.simSetCameraPose('overview', airsim.Pose(airsim.Vector3r(*cam_f),
                                                   airsim.to_quaternion(pitch, 0, yaw)),
                           external=True)
        r = c.simGetImages([airsim.ImageRequest('overview', airsim.ImageType.Scene, False, False)],
                           external=True)[0]
        img = np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, 3)
        png = os.path.join(a.outdir, f'frame_{k:05d}.png')
        cv2.imwrite(png, img)
        json.dump({'t_mis': tm, 'camera_ned': cam_f.tolist(), 'pitch_rad': pitch,
                   'yaw_rad': yaw, 'fov_deg': FOV, 'width': r.width, 'height': r.height,
                   'uav_world_ned': pos.tolist(), 'names': names},
                  open(png.replace('.png', '.json'), 'w'))
        if k % 50 == 0:
            print('frame', k, 't', tm, flush=True)
        k += 1
        tm += a.period


if __name__ == '__main__':
    main()
