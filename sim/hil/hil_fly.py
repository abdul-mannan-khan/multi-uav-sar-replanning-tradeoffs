#!/usr/bin/env python3
"""
Hardware-in-the-loop flight on the author's Pixhawk 6C (PX4 simulation-in-hardware, SIH, as configured on the
board: SYS_AUTOSTART=1100, SYS_HITL=2, PX4 1.15.1), driven from the Jetson Orin Nano Super over USB MAVLink.
Arming follows the procedure of the project that configured the board: GCS heartbeat at 2 Hz, Hold mode, retry arm.

No parameter is written. The buzzer stays silent (CBRK_BUZZER=782097, the PX4 key, is set on the board; this script
checks it and refuses to arm otherwise).

  hil_fly.py --sanity                                   # take off to 20 m, hover 20 s, land
  hil_fly.py REPLAY.json --uav K --t0 T0 --t1 T1 --out LOG.jsonl
    follows UAV K's dispatched legs of a mission replay from mission time T0 to T1 in real time. With --ref
    verified (default) each leg's reference is sar_coverage_planner.trajectory.transit_path with TransitLimits
    (12 m/s, 1.5 m/s^2; flat ground), i.e. the reference the verifier deconflicted and the SITL bridge flies;
    --ref const moves at a constant 12 m/s from the departure time (the 2026-09-30 flights); position setpoints with the
    reference velocity as feed-forward (--no-ff: position only, as flown on 2026-09-30) are streamed at 10 Hz
    (offboard); the newest LOCAL_POSITION_NED (queue drained every cycle) is logged with the reference. Scenario (x east, y north, z up) is mapped
    to local NED relative to UAV K's reference position at T0 (flat ground in SIH).
"""
import argparse
import json
import struct
import threading
import time

import numpy as np
from pymavlink import mavutil

V_H = 12.0            # planner's horizontal transit speed (TransitLimits.v_h)
RATE = 10.0


def as_int(v):
    return struct.unpack('<i', struct.pack('<f', v))[0]


def param(m, name):
    for _ in range(3):
        m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 3:
            p = m.recv_match(type='PARAM_VALUE', blocking=True, timeout=1)
            if p is not None and p.param_id == name:
                return as_int(p.param_value)
    return None


def legs_for(replay, uav):
    """[(depart, [p0, p1, ...])] for one UAV; p in scenario coordinates (x, y, z)."""
    out = []
    for d in sorted(replay['dispatches'], key=lambda x: x['depart']):
        if d['uav'] == uav:
            wp = [np.array(w[:3], float) for w in d.get('waypoints') or []] + [np.array(d['goal'][:3], float)]
            out.append((float(d['depart']), wp))
    return out


def ref_at(legs, t):
    """Reference position at mission time t: the latest departed leg, flown from where the previous reference was."""
    pos = None
    for k, (dep, wp) in enumerate(legs):
        if dep > t:
            break
        start = pos if pos is not None else wp[0]
        path = [start] + wp
        # distance travelled along this leg by time t (or by the next departure)
        t_end = legs[k + 1][0] if k + 1 < len(legs) and legs[k + 1][0] <= t else t
        s = V_H * max(t_end - dep, 0.0)
        p = path[0]
        for a, b in zip(path[:-1], path[1:]):
            seg = float(np.linalg.norm(b - a))
            if s <= seg:
                p = a + (b - a) * (s / seg if seg > 0 else 1.0)
                break
            s -= seg
            p = b
        pos = p
    return pos


MASK_POS = 0b0000111111111000        # position only
MASK_POS_VEL = 0b0000111111000000    # position + velocity feed-forward (acceleration, yaw, yaw rate ignored)


def setpoint(m, n, e, d, vel=None):
    """Offboard setpoint in local NED; with vel = (vn, ve, vd) the velocity is sent as feed-forward."""
    mask, (vn, ve, vd) = (MASK_POS, (0, 0, 0)) if vel is None else (MASK_POS_VEL, vel)
    m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component,
                                             mavutil.mavlink.MAV_FRAME_LOCAL_NED, mask,
                                             n, e, d, vn, ve, vd, 0, 0, 0, 0, 0)


class VerifiedRef:
    """Reference of the SITL bridge: each dispatched leg is trajectory.transit_path from the reference position
    at its departure time through its waypoints (flat ground, TransitLimits), sampled every DT_REF and
    interpolated like px4_bridge.Reference.at."""
    DT_REF = 0.1

    def __init__(self, legs):
        import os
        import sys
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path[:0] = [os.path.join(here, '..', '..'), here]
        try:                                   # in the repo
            from sar_coverage_planner.trajectory import TransitLimits, transit_path
        except ImportError:                    # on the Jetson: trajectory.py copied next to this script (numpy only)
            from trajectory import TransitLimits, transit_path
        self.legs, self.lim, self.path = legs, TransitLimits(), transit_path
        self.traj = {}

    def _leg(self, k):
        if k not in self.traj:
            dep, wp = self.legs[k]
            start = wp[0] if k == 0 else self._on_leg(k - 1, dep)[0]   # where leg k-1 is at this departure
            flat = lambda x, y: np.zeros_like(np.asarray(x, float))
            self.traj[k] = self.path(np.array([start] + list(wp)), flat, self.lim, self.DT_REF)[0]
        return self.traj[k]

    def at(self, t):
        """(position, velocity) in scenario coordinates at mission time t."""
        k = max((i for i, (dep, _) in enumerate(self.legs) if dep <= t), default=None)
        if k is None:
            return np.asarray(self.legs[0][1][0], float), np.zeros(3)
        return self._on_leg(k, t)

    def _on_leg(self, k, t):
        tr = self._leg(k)
        f = (t - self.legs[k][0]) / self.DT_REF
        i = int(f)
        if i >= len(tr) - 1:
            return tr[-1], np.zeros(3)
        u = f - i
        return (1 - u) * tr[i] + u * tr[i + 1], (tr[i + 1] - tr[i]) / self.DT_REF


def ref_vel(legs, t, h=0.1):
    """Reference velocity (scenario x, y, z per second) by a forward difference of ref_at."""
    return (ref_at(legs, t + h) - ref_at(legs, t)) / h


_LAST = {'mode': None}


def _handle(x):
    """Print PX4 status texts and flight-mode changes; return the message if it is a position."""
    ty = x.get_type()
    if ty == 'STATUSTEXT':
        print('  PX4:', x.text)
    elif ty == 'HEARTBEAT' and x.type != mavutil.mavlink.MAV_TYPE_GCS:
        if x.custom_mode != _LAST['mode']:
            _LAST['mode'] = x.custom_mode
            print('  mode ->', (x.custom_mode >> 16) & 0xFF, (x.custom_mode >> 24) & 0xFF,
                  'armed' if x.base_mode & 128 else 'disarmed')
    elif ty == 'LOCAL_POSITION_NED':
        return x
    return None


def local(m):
    """Newest LOCAL_POSITION_NED: drains every queued message (so the position is not stale), and waits up to
    1 s if none is queued. Also records the board time of that sample in _LAST['t_boot_ms']."""
    types = ['LOCAL_POSITION_NED', 'STATUSTEXT', 'HEARTBEAT']
    newest = None
    while True:
        x = m.recv_match(type=types, blocking=False)
        if x is None:
            break
        newest = _handle(x) or newest
    t0 = time.time()
    while newest is None and time.time() - t0 < 1.0:
        x = m.recv_match(type=types, blocking=True, timeout=0.5)
        if x is not None:
            newest = _handle(x)
    if newest is None:
        return None
    _LAST['t_boot_ms'] = newest.time_boot_ms
    return np.array([newest.x, newest.y, newest.z])


def _report(m, n, e, d, secs):
    """Keep streaming the setpoint and print PX4's acknowledgements and status texts (arming diagnostics)."""
    t0 = time.time()
    while time.time() - t0 < secs:
        setpoint(m, n, e, d)
        x = m.recv_match(type=['COMMAND_ACK', 'STATUSTEXT'], blocking=True, timeout=0.1)
        if x is not None:
            print('  PX4:', x.get_type(), getattr(x, 'command', ''), getattr(x, 'result', ''), getattr(x, 'text', ''))


FORCE = False      # --force-arm: PX4's force-arm magic (21196) skips pre-arm checks for this arming only (bench,
                   # propellers off; the board has no battery on USB power). No parameter is changed.


def gcs_heartbeat(m, stop):
    while not stop.is_set():
        m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS, mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)
        time.sleep(0.5)


def wait_ready(m, timeout=150):
    t0 = time.time()
    while time.time() - t0 < timeout:
        hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=1)
        if hb is not None and hb.system_status == mavutil.mavlink.MAV_STATE_STANDBY:
            print('  ready (standby) after', round(time.time() - t0), 's')
            return True
    return False


def armed(m):
    hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
    return bool(hb and hb.base_mode & 128)


def arm_offboard(m, n, e, d):
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            1, 4, 3, 0, 0, 0, 0)                                    # PX4 Hold (auto loiter)
    time.sleep(1.0)
    for attempt in range(10):                                                      # retry arming until confirmed
        m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                1, 21196 if FORCE else 0, 0, 0, 0, 0, 0)
        time.sleep(1.0)
        if armed(m):
            print('  armed after', attempt + 1, 'attempt(s)')
            break
    else:
        _report(m, n, e, d, 2.0)
        raise SystemExit('arming not confirmed')
    for _ in range(30):                                                            # setpoint stream before OFFBOARD
        setpoint(m, n, e, d)
        time.sleep(0.05)
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
                            1, 6, 0, 0, 0, 0, 0)                                    # PX4 OFFBOARD
    _report(m, n, e, d, 1.0)


def land(m, timeout=120):
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_NAV_LAND, 0,
                            0, 0, 0, 0, 0, 0, 0)
    t0 = time.time()
    while time.time() - t0 < timeout:
        hb = m.recv_match(type='HEARTBEAT', blocking=True, timeout=2)
        if hb is not None and not (hb.base_mode & 128):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('replay', nargs='?')
    ap.add_argument('--sanity', action='store_true')
    ap.add_argument('--uav', type=int)
    ap.add_argument('--t0', type=float)
    ap.add_argument('--t1', type=float)
    ap.add_argument('--out', default='hil_log.jsonl')
    ap.add_argument('--force-arm', action='store_true')
    ap.add_argument('--no-ff', action='store_true', help='position-only setpoints (the 2026-09-30 flights)')
    ap.add_argument('--ref', choices=['verified', 'const'], default='verified',
                    help='verified: transit_path reference of the SITL bridge; const: 12 m/s (2026-09-30 flights)')
    ap.add_argument('--after', type=float, default=8.0,
                    help='without --t0/--t1 (R20): fly from 4 s before the last departure to this many seconds '
                         'after the end of its verified reference')
    ap.add_argument('--climb-timeout', type=float, default=60.0)
    ap.add_argument('--land-timeout', type=float, default=120.0)
    a = ap.parse_args()
    global FORCE
    FORCE = a.force_arm
    m = mavutil.mavlink_connection('/dev/ttyACM0', baud=921600)
    m.wait_heartbeat(timeout=10)
    m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 20, 1)
    if param(m, 'CBRK_BUZZER') != 782097:
        raise SystemExit('buzzer circuit breaker not set; refusing to arm (author: keep the buzzer silent)')
    print('Pre-flight: propellers must be OFF (simulation-in-hardware; motors are not flown).')
    if param(m, 'SYS_HITL') != 2:
        raise SystemExit('board is not in simulation-in-hardware mode (SYS_HITL != 2); refusing to arm')
    stop = threading.Event()
    threading.Thread(target=gcs_heartbeat, args=(m, stop), daemon=True).start()
    if not wait_ready(m):
        raise SystemExit('board not ready (no STANDBY within 150 s)')
    p = None
    while p is None:
        p = local(m)
    home = p.copy()
    log = open(a.out, 'w')
    if a.sanity:
        arm_offboard(m, home[0], home[1], home[2] - 20)
        t0 = time.time()
        while time.time() - t0 < 35:
            setpoint(m, home[0], home[1], home[2] - 20)
            q = local(m)
            if q is not None:
                log.write(json.dumps({'t': time.time() - t0, 'pos': q.tolist()}) + '\n')
            time.sleep(1 / RATE)
        alt = max(float(home[2] - json.loads(line)['pos'][2]) for line in open(a.out).readlines()[-1:]) if False else float(home[2] - q[2])
        print('sanity: altitude at end of hover', round(alt, 1), 'm; landing ->', land(m))
        return
    rep = json.load(open(a.replay))
    legs = legs_for(rep, a.uav)
    if a.ref == 'verified':
        vr = VerifiedRef(legs)
        ref_pv = vr.at
    else:
        ref_pv = lambda t: (ref_at(legs, t), ref_vel(legs, t))
    if a.t0 is None:
        a.t0 = legs[-1][0] - 4.0
    if a.t1 is None:                                    # end of the last leg's verified reference + margin
        a.t1 = legs[-1][0] + (len(vr._leg(len(legs) - 1)) - 1) * vr.DT_REF + a.after
    print('window', round(a.t0, 1), 'to', round(a.t1, 1), 's')
    p0 = ref_pv(a.t0)[0]
    to_ned = lambda s: np.array([home[0] + (s[1] - p0[1]), home[1] + (s[0] - p0[0]), home[2] - s[2]])
    vel_ned = lambda v: (float(v[1]), float(v[0]), float(-v[2]))   # scenario (x east, y north, z up) -> NED
    start = to_ned(p0)
    arm_offboard(m, start[0], start[1], start[2])
    t_c = time.time()                                   # climb to the reference altitude at T0
    while time.time() - t_c < a.climb_timeout:
        setpoint(m, *start)
        q = local(m)
        if q is not None and np.linalg.norm(q - start) < 1.5:
            break
        time.sleep(1 / RATE)
    tw0 = time.time()
    while True:
        t = a.t0 + (time.time() - tw0)
        if t > a.t1:
            break
        rp, rv = ref_pv(t)
        r = to_ned(rp)
        v = None if a.no_ff else vel_ned(rv)
        setpoint(m, *r, vel=v)
        q = local(m)
        if q is not None:
            log.write(json.dumps({'t_mis': t, 'ref': r.tolist(), 'pos': q.tolist(),
                                  'err': float(np.linalg.norm(q - r)), 'ff': v, 'ref_mode': a.ref,
                                  't_boot_ms': _LAST.get('t_boot_ms')}) + '\n')
        time.sleep(1 / RATE)
    log.flush()
    print('mission window flown; landing ->', land(m, a.land_timeout))


if __name__ == '__main__':
    main()
