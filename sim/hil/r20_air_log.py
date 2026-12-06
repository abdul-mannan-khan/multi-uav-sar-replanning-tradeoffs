#!/usr/bin/env python3
"""R20 laptop side: log AirSim's ground-truth pose of the HITL vehicle (5 Hz) and save a chase-camera frame every
few seconds. Stops when OUT/STOP exists.   r20_air_log.py OUT [--frame-every 4]"""
import argparse
import json
import os
import time

import airsim

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--frame-every', type=float, default=4.0)
a = ap.parse_args()
os.makedirs(os.path.join(a.out, 'frames'), exist_ok=True)
c = airsim.MultirotorClient(timeout_value=10)
c.confirmConnection()
log = open(os.path.join(a.out, 'air.jsonl'), 'a')
t_frame, k = 0.0, 0
while not os.path.exists(os.path.join(a.out, 'STOP')):
    try:
        s = c.simGetGroundTruthKinematics('PX4')
        p, v = s.position, s.linear_velocity
        log.write(json.dumps({'t': time.time(), 'pos': [p.x_val, p.y_val, p.z_val],
                              'vel': [v.x_val, v.y_val, v.z_val]}) + '\n')
        log.flush()
        if time.time() - t_frame >= a.frame_every:
            png = c.simGetImage('chase', airsim.ImageType.Scene, 'PX4')
            if png:
                open(os.path.join(a.out, 'frames', f'f{k:05d}_{int(time.time())}.png'), 'wb').write(png)
                k += 1
            t_frame = time.time()
    except Exception as e:                      # AirSim restarting the vehicle link: keep trying
        print(time.strftime('%T'), 'log error', repr(e)[:120], flush=True)
        time.sleep(2.0)
    time.sleep(0.2)
