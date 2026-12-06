#!/usr/bin/env python3
"""
R20 - hardware-in-the-loop flight of one replanner's legs: Pixhawk 6C (PX4 1.15.1, SYS_HITL = 1) with AirSim 1.8.1
on the laptop simulating the vehicle dynamics and sensors; this script runs on the Jetson and talks MAVLink through
the router (udpout:127.0.0.1:14560).

  r20_hitl_fly.py PLANS_DIR --check                      status only, never arms (HIL proof before arming)
  r20_hitl_fly.py PLANS_DIR --method NAME --out LOG      one flight: take off, fly every leg of r20_NAME.json one
                                                         after the other, return above the take-off point, land

Each leg uses the verified reference of the mission (trajectory.transit_path through the leg's waypoints; 12 m/s,
1.5 m/s^2) with position setpoints and the reference velocity as feed-forward at 10 Hz, as in the October flights
(hil_fly.py). One vehicle flies the legs of all UAVs in turn: a leg starts where the vehicle is (horizontal offset)
at the leg's own start altitude above ground, so the path flown has the shape and altitude profile of the plan.
The window of a leg runs from 4 s before its departure to 8 s after the end of its reference.
"""
import argparse
import json
import os
import struct
import sys
import threading
import time

import numpy as np
from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..'), HERE]
import hil_fly as H                                    # noqa: E402

RATE = 10.0
STATE = {'pos': None, 'vel': None, 'boot': None, 'armed': False, 'status': None, 'gps': None, 'ekf': None,
         'mode': None}


def poll(m, wait=0.0):
    """Drain the link; keep the newest position, velocity, heartbeat, GPS and estimator status."""
    t0 = time.time()
    got = False
    while True:
        x = m.recv_match(blocking=False)
        if x is None:
            if got or time.time() - t0 >= wait:
                break
            time.sleep(0.005)
            continue
        ty = x.get_type()
        if ty == 'LOCAL_POSITION_NED':
            STATE['pos'] = np.array([x.x, x.y, x.z])
            STATE['vel'] = np.array([x.vx, x.vy, x.vz])
            STATE['boot'] = x.time_boot_ms
            got = True
        elif ty == 'HEARTBEAT' and x.get_srcSystem() == 1 and x.type != mavutil.mavlink.MAV_TYPE_GCS:
            STATE['armed'] = bool(x.base_mode & 128)
            STATE['status'] = int(x.system_status)
            mode = ((x.custom_mode >> 16) & 255, (x.custom_mode >> 24) & 255)
            if mode != STATE['mode']:
                STATE['mode'] = mode
                print('  mode ->', mode, 'armed' if STATE['armed'] else 'disarmed', flush=True)
        elif ty == 'GPS_RAW_INT':
            STATE['gps'] = (int(x.fix_type), int(x.satellites_visible))
        elif ty == 'ESTIMATOR_STATUS':
            STATE['ekf'] = (round(float(x.pos_horiz_ratio), 3), round(float(x.pos_vert_ratio), 3),
                            round(float(x.vel_ratio), 3), round(float(x.mag_ratio), 3))
        elif ty == 'STATUSTEXT':
            print('  PX4:', x.text, flush=True)
    return STATE['pos']


def hold_mode(m):
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            1, 4, 3, 0, 0, 0, 0)


def stream(m, sp, secs, vel=None):
    t0 = time.time()
    while time.time() - t0 < secs:
        H.setpoint(m, *sp, vel=vel)
        poll(m)
        time.sleep(1 / RATE)


def go_hold(m, sp, tol=1.5, timeout=240.0, settle=2.0):
    """Stream a fixed setpoint until the vehicle is within tol of it and slower than 0.5 m/s for `settle` s."""
    t0, ok_since = time.time(), None
    while time.time() - t0 < timeout:
        H.setpoint(m, *sp)
        p = poll(m)
        if p is not None and np.linalg.norm(p - sp) < tol and np.linalg.norm(STATE['vel']) < 0.5:
            ok_since = ok_since or time.time()
            if time.time() - ok_since >= settle:
                return True
        else:
            ok_since = None
        time.sleep(1 / RATE)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('plans')
    ap.add_argument('--method')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--url', default='udpout:127.0.0.1:14560')
    ap.add_argument('--out', default='flight.jsonl')
    a = ap.parse_args()
    m = mavutil.mavlink_connection(a.url, source_system=255)
    stop = threading.Event()
    threading.Thread(target=H.gcs_heartbeat, args=(m, stop), daemon=True).start()
    if m.wait_heartbeat(timeout=30) is None:
        raise SystemExit('no heartbeat through the router')
    m.target_system, m.target_component = 1, 1
    for mid in (32, 24, 230):                                        # LOCAL_POSITION_NED, GPS_RAW_INT, ESTIMATOR_STATUS
        m.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, mid,
                                50000 if mid == 32 else 500000, 0, 0, 0, 0, 0)
    hitl, buzz = H.param(m, 'SYS_HITL'), H.param(m, 'CBRK_BUZZER')
    print('SYS_HITL', hitl, 'CBRK_BUZZER', buzz, flush=True)
    if hitl != 1:
        raise SystemExit('board is not in HITL mode (SYS_HITL != 1); refusing to arm')
    if buzz != 782097:
        raise SystemExit('buzzer circuit breaker not set; refusing to arm')
    t0 = time.time()
    while time.time() - t0 < 60 and (STATE['pos'] is None or STATE['gps'] is None):
        poll(m, 0.2)
    if a.check:
        hold_mode(m)
        t0 = time.time()
        while time.time() - t0 < 25:
            poll(m, 0.2)
        print('CHECK', json.dumps({'armed': STATE['armed'], 'system_status': STATE['status'], 'gps_fix_sats': STATE['gps'],
                                   'local_position': None if STATE['pos'] is None else STATE['pos'].round(2).tolist(),
                                   'ekf_ratios_posH_posV_vel_mag': STATE['ekf'], 'mode': STATE['mode']}), flush=True)
        return
    if STATE['pos'] is None:
        raise SystemExit('no local position (is AirSim sending sensors?)')
    hold_mode(m)
    t0 = time.time()
    while time.time() - t0 < 150 and STATE['status'] != mavutil.mavlink.MAV_STATE_STANDBY:
        poll(m, 0.2)
        if int(time.time() - t0) % 10 == 0:
            hold_mode(m)
            time.sleep(1.0)
    if STATE['status'] != mavutil.mavlink.MAV_STATE_STANDBY or STATE['armed']:
        raise SystemExit(f"board not ready (status {STATE['status']}, armed {STATE['armed']})")
    home = poll(m, 1.0).copy()
    rep = json.load(open(os.path.join(a.plans, f'r20_{a.method}.json')))
    uavs = sorted(d['uav'] for d in rep['dispatches'])
    legs = {u: H.legs_for(rep, u) for u in uavs}
    z0 = float(legs[uavs[0]][0][1][0][2])
    first = np.array([home[0], home[1], home[2] - z0])
    print('home', home.round(2).tolist(), '| method', a.method, '| legs', len(uavs), '| first altitude', round(z0, 1),
          flush=True)
    H.arm_offboard(m, *first)
    log = open(a.out, 'w')
    if not go_hold(m, first, timeout=300):
        print('  climb did not settle within 300 s; continuing', flush=True)
    anchor = home[:2].copy()
    for u in uavs:
        lg = legs[u]
        vr = H.VerifiedRef(lg)
        dep = lg[-1][0]
        dur = (len(vr._leg(len(lg) - 1)) - 1) * vr.DT_REF
        p0 = np.asarray(vr.at(dep - 4.0)[0], float)
        to_ned = lambda s: np.array([anchor[0] + (s[1] - p0[1]), anchor[1] + (s[0] - p0[0]), home[2] - s[2]])
        start = to_ned(p0)
        ok = go_hold(m, start, timeout=240)
        t_a, t_b = dep - 4.0, dep + dur + 8.0
        print(f'  UAV {u}: reference {dur:.1f} s, start settled {ok}', flush=True)
        tw0 = time.time()
        emax = 0.0
        while True:
            t = t_a + (time.time() - tw0)
            if t > t_b:
                break
            rp, rv = vr.at(t)
            r = to_ned(rp)
            v = (float(rv[1]), float(rv[0]), float(-rv[2]))
            H.setpoint(m, *r, vel=v)
            q = poll(m)
            if q is not None:
                e = float(np.linalg.norm(q - r))
                emax = max(emax, e)
                log.write(json.dumps({'method': a.method, 'uav': u, 't_mis': t, 'depart': dep, 'ref_end': dep + dur,
                                      'ref': r.tolist(), 'pos': q.tolist(), 'vel': STATE['vel'].tolist(), 'err': e,
                                      'ff': v, 't_boot_ms': STATE['boot'], 'armed': STATE['armed']}) + '\n')
            if not STATE['armed']:
                log.flush()
                raise SystemExit(f'vehicle disarmed during the leg of UAV {u}')
            time.sleep(1 / RATE)
        log.flush()
        print(f'  UAV {u}: flown, max error {emax:.2f} m', flush=True)
        anchor = to_ned(np.asarray(vr.at(t_b)[0], float))[:2]
    # return above the take-off point at 10 m/s, then land
    cur = poll(m, 0.5).copy()
    tgt = np.array([home[0], home[1], cur[2]])
    dist = float(np.linalg.norm(tgt[:2] - cur[:2]))
    tw0 = time.time()
    while dist > 1.0:
        s = min(10.0 * (time.time() - tw0) / dist, 1.0)
        H.setpoint(m, *(cur + (tgt - cur) * s))
        poll(m)
        if s >= 1.0:
            break
        time.sleep(1 / RATE)
    go_hold(m, tgt, tol=2.0, timeout=120)
    print('legs flown; returned above home; landing ->', H.land(m, 420), flush=True)
    hold_mode(m)
    time.sleep(2.0)
    print('FLIGHT_DONE', a.method, flush=True)


if __name__ == '__main__':
    main()
