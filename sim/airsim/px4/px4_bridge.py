#!/usr/bin/env python3
"""
Replay planner dispatches on PX4 SITL autopilots flying in AirSim.

One pymavlink link per PX4 instance (extra MAVLink instance started by
run_stack.sh in onboard mode: PX4 udp 14700+i -> bridge udp 14800+i). Every
vehicle is flown in OFFBOARD mode with SET_POSITION_TARGET_LOCAL_NED
(position + velocity feed-forward):

  1. rest       : AirSim ground truth and PX4 EKF are sampled at rest to fix
                  world <- local offsets and calibrate the terrain map
  2. takeoff    : offboard + arm, vertical climb above the pad to a staging
                  altitude alt_min + k * --stage-step AGL (vehicle k)
  3. mission    : t = 0 when every vehicle hovers at its staging point. At each dispatch
                  (t) the vehicle holds where it is until `depart`, then flies
                  a straight area-frame line to the goal at terrain-following
                  altitude: sar_coverage_planner.trajectory.transit, the same
                  reference the planner's verifier deconflicts, timed on the
                  scenario terrain (scenario.elevation_map) with TransitLimits
                  read from PX4 (v_h = min(scenario transit speed,
                  MPC_XY_VEL_MAX), v_up = MPC_Z_VEL_MAX_UP, v_dn =
                  MPC_Z_VEL_MAX_DN, 1.5 m/s^2); its area-frame samples (z AGL)
                  are mapped to AirSim NED with Frame.world (probed terrain)
  4. lost UAVs  : a call sign that drops out of timeline.active lands in place
                  (--lost land) or flies back to its pad and lands (--lost rtl)
  5. end        : at horizon_s all vehicles land (--end land) or just stop.

Time base: AirSim simulation clock (SteppableClock; PX4 runs in lockstep).
The log (JSON lines) holds one 'sample' line every --log-dt s of sim time with
per-vehicle PX4 local position/velocity, AirSim ground truth (world + area
frame), reference, PX4 position target, battery, mode; 'event' lines; and one
'dispatch' line per dispatch with the time it was processed, when its leg
started, when PX4 acknowledged it (its POSITION_TARGET moved >= ACK_M along
the leg) and when the airframe started moving (ground-truth displacement >=
MOTION_M along the leg).

Usage (on the simulation host, after run_stack.sh start ...):
  px4_bridge.py REPLAY.json --settings S.json --env landscape --out LOG.jsonl
"""

import argparse
import json
import math
import os
import socket
import struct
import threading
import time

import numpy as np
from pymavlink import mavutil

from px4_common import (BRIDGE_PORT, DT, area_from_world, load_replay, make_frame,
                        scenario_from_replay, world_line, active_at)
from sar_coverage_planner.comms import Terrain as ScenarioTerrain
from sar_coverage_planner.trajectory import TransitLimits
from sar_coverage_planner.trajectory import transit as ref_transit
from sar_coverage_planner.trajectory import route, transit_path

ACK_M = 1.0              # PX4 target displacement along the leg that counts as ack
MOTION_M = 2.0           # ground-truth displacement along the leg = motion start
TYPE_MASK_POS_VEL = 448 | 1024 | 2048     # ignore accel, yaw, yaw rate
PX4_OFFBOARD = 6
PX4_AUTO, PX4_AUTO_LAND, PX4_AUTO_LOITER = 4, 6, 3
MODE_NAMES = {(1, 0): 'MANUAL', (2, 0): 'ALTCTL', (3, 0): 'POSCTL', (6, 0): 'OFFBOARD',
              (4, 2): 'TAKEOFF', (4, 3): 'LOITER', (4, 4): 'MISSION', (4, 5): 'RTL',
              (4, 6): 'LAND', (5, 0): 'ACRO', (7, 0): 'STAB'}


# ---------------------------------------------------------------------------
# MAVLink link to one PX4 instance
# ---------------------------------------------------------------------------
class Link:
    def __init__(self, i, events):
        self.i, self.events = i, events
        self.m = mavutil.mavlink_connection(f'udpin:0.0.0.0:{BRIDGE_PORT + i}',
                                            source_system=255, source_component=190,
                                            dialect='common')
        self.sys = None
        self.hb = None                    # (armed, main, sub, system_status, wall)
        self.lpos = None                  # (t_boot_ms, x, y, z, vx, vy, vz, wall)
        self.tgt = None                   # (t_boot_ms, x, y, z, wall)
        self.bat = None                   # (pct, volts, mAh)
        self.landed_state = None
        self.acks = {}
        self.params = {}
        self.target_hook = None           # called with (x, y, z) on each POSITION_TARGET
        self.alive = True
        self.th = threading.Thread(target=self._rx, daemon=True)
        self.th.start()

    def _rx(self):
        while self.alive:
            try:
                msg = self.m.recv_match(blocking=True, timeout=0.5)
            except (OSError, socket.error):
                continue
            if msg is None:
                continue
            t = msg.get_type()
            if t == 'BAD_DATA':
                continue
            if self.sys is None and msg.get_srcComponent() == 1:
                self.sys = msg.get_srcSystem()
            if t == 'HEARTBEAT' and msg.get_srcComponent() == 1:
                armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                main = (msg.custom_mode >> 16) & 0xFF
                sub = (msg.custom_mode >> 24) & 0xFF
                self.hb = (armed, main, sub, msg.system_status, time.time())
            elif t == 'LOCAL_POSITION_NED':
                self.lpos = (msg.time_boot_ms, msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz,
                             time.time())
            elif t == 'POSITION_TARGET_LOCAL_NED':
                self.tgt = (msg.time_boot_ms, msg.x, msg.y, msg.z, time.time())
                if self.target_hook:
                    self.target_hook(np.array([msg.x, msg.y, msg.z]))
            elif t == 'BATTERY_STATUS':
                v = msg.voltages[0] / 1000.0 if msg.voltages[0] != 65535 else None
                self.bat = (msg.battery_remaining, v, msg.current_consumed)
            elif t == 'EXTENDED_SYS_STATE':
                self.landed_state = msg.landed_state
            elif t == 'COMMAND_ACK':
                self.acks[msg.command] = (msg.result, time.time())
            elif t == 'PARAM_VALUE':
                v = msg.param_value
                if msg.param_type <= 8:          # integer types are sent bytewise (PX4)
                    v = struct.unpack('<i', struct.pack('<f', v))[0]
                self.params[msg.param_id] = v
            elif t == 'STATUSTEXT':
                self.events.put(self.i, 'statustext', text=msg.text, severity=msg.severity)

    # -- commands -----------------------------------------------------------
    def heartbeat(self):
        self.m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_GCS,
                                  mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, 0)

    def command(self, cmd, *p, wait=3.0):
        p = list(p) + [0] * (7 - len(p))
        self.acks.pop(cmd, None)
        self.m.mav.command_long_send(self.sys or 1, 1, cmd, 0, *p)
        t0 = time.time()
        while time.time() - t0 < wait:
            if cmd in self.acks:
                return self.acks[cmd][0]
            time.sleep(0.01)
        return None

    def set_mode(self, main, sub=0):
        return self.command(mavutil.mavlink.MAV_CMD_DO_SET_MODE,
                            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, main, sub)

    def arm(self, on=True):
        return self.command(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 1 if on else 0)

    def setpoint(self, pos, vel):
        self.m.mav.set_position_target_local_ned_send(
            0, self.sys or 1, 1, mavutil.mavlink.MAV_FRAME_LOCAL_NED, TYPE_MASK_POS_VEL,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(vel[0]), float(vel[1]), float(vel[2]), 0, 0, 0, 0, 0)

    def get_param(self, name, wait=2.0):
        self.params.pop(name, None)
        self.m.mav.param_request_read_send(self.sys or 1, 1, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < wait:
            if name in self.params:
                return self.params[name]
            time.sleep(0.01)
        return None

    def mode(self):
        if not self.hb:
            return None
        return MODE_NAMES.get((self.hb[1], self.hb[2]), f'{self.hb[1]}.{self.hb[2]}')

    def armed(self):
        return bool(self.hb and self.hb[0])

    def local(self):
        return None if self.lpos is None else np.array(self.lpos[1:4])

    def local_vel(self):
        return None if self.lpos is None else np.array(self.lpos[4:7])


class EventLog:
    """Thread-safe event collector; the main loop stamps and writes events."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items = []

    def put(self, uav, what, **kw):
        with self.lock:
            self.items.append(dict(uav=uav, what=what, wall=time.time(), **kw))

    def drain(self):
        with self.lock:
            out, self.items = self.items, []
        return out


# ---------------------------------------------------------------------------
# Reference for one vehicle: hold point or time-stamped trajectory (world NED)
# ---------------------------------------------------------------------------
class Reference:
    def __init__(self, hold_w):
        self.set_hold(hold_w)

    def set_hold(self, hold_w):
        self.hold = np.asarray(hold_w, float)
        self.traj, self.t_start = None, None

    def set_traj(self, traj_w, t_start, hold_w=None):
        if hold_w is not None:
            self.hold = np.asarray(hold_w, float)
        self.traj, self.t_start = np.asarray(traj_w, float), float(t_start)

    def at(self, t):
        """(position, velocity) in world NED at sim time t."""
        if self.traj is None or t < self.t_start:
            return self.hold, np.zeros(3)
        f = (t - self.t_start) / DT
        k = int(f)
        if k >= len(self.traj) - 1:
            return self.traj[-1], np.zeros(3)
        u = f - k
        p = (1 - u) * self.traj[k] + u * self.traj[k + 1]
        return p, (self.traj[k + 1] - self.traj[k]) / DT

    def done(self, t):
        return self.traj is None or t >= self.t_start + (len(self.traj) - 1) * DT


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------
class Bridge:
    def __init__(self, a):
        import airsim
        self.a = a
        self.airsim = airsim
        self.r = load_replay(a.replay)
        self.scen = scenario_from_replay(self.r)
        with open(a.settings) as f:
            self.settings = json.load(f)
        frame_path = a.settings.replace('.json', '') + '.frame.json'
        self.frame_meta = json.load(open(frame_path)) if os.path.exists(frame_path) else None
        origin = self.frame_meta['origin_ne'] if self.frame_meta else None
        self.fr = make_frame(self.scen, a.env, origin)
        self.names = sorted(self.settings['Vehicles'], key=lambda s: int(s[3:]))
        self.n = len(self.names)
        need = self.scen.n_uavs
        if self.n < need:
            raise SystemExit(f'settings has {self.n} vehicles, replay needs {need}')
        self.spawn = np.array([[self.settings['Vehicles'][v][k] for k in ('X', 'Y', 'Z')]
                               for v in self.names], float)
        self.pads = np.array(self.frame_meta['pads_area']) if self.frame_meta else None
        self.c = airsim.MultirotorClient()
        self.c.confirmConnection()
        self.events = EventLog()
        self.links = [Link(i, self.events) for i in range(self.n)]
        self.refs = [None] * self.n
        self.offset = np.zeros((self.n, 3))
        self.status = ['ground'] * self.n
        # transit limits: replaced by the PX4 parameters in wait_ready()
        self.limits = TransitLimits(v_h=min(self.scen.transit_speed_ms, TransitLimits().v_h))
        self.hs, self.vs = self.limits.v_h, self.limits.v_up
        self.scen_terrain = ScenarioTerrain(self.scen.elevation_map, self.scen.grid_resolution)
        self.log = open(a.out, 'w')
        self._wlock = threading.Lock()
        self.gusting = False
        self.t0 = None                      # sim time of mission t = 0
        self.dispatch_rec = []
        self.pending = {}                   # vehicle -> dispatch record awaiting ack/motion
        self.rounds = []                    # re-plan rounds being deconflicted (--deconflict all)
        self.home_jobs = []                 # verifier-sequenced returns to the pads
        self.pending_disp = []              # received dispatches waiting for their t_dep
        self.last_col = {}
        self.wall0 = time.time()
        self.cs = float(self.settings.get('ClockSpeed', 1.0))

    # -- io ------------------------------------------------------------------
    def write(self, obj):
        with self._wlock:
            self.log.write(json.dumps(obj) + '\n')

    def start_gusts(self):
        """Gusts: steady wind of the settings plus an Ornstein-Uhlenbeck perturbation
        (std --gust-sigma m/s per horizontal axis, 0.3x vertically, correlation time --gust-tau s),
        updated every --gust-dt sim s through simSetWind and logged ('wind' records)."""
        a = self.a
        base = self.settings.get('Wind') or {}
        base = np.array([base.get('X', 0.0), base.get('Y', 0.0), base.get('Z', 0.0)], float)
        scale = np.array([1.0, 1.0, 0.3]) * a.gust_sigma
        rng = np.random.default_rng(a.gust_seed)

        def run():
            c = self.airsim.MultirotorClient()
            c.confirmConnection()
            g = np.zeros(3)
            t_last = c.getMultirotorState(self.names[0]).timestamp * 1e-9
            while self.gusting:
                t = c.getMultirotorState(self.names[0]).timestamp * 1e-9
                dt = t - t_last
                if dt >= a.gust_dt:
                    k = np.exp(-dt / a.gust_tau)
                    g = k * g + np.sqrt(1 - k * k) * scale * rng.normal(size=3)
                    w = base + g
                    c.simSetWind(self.airsim.Vector3r(float(w[0]), float(w[1]), float(w[2])))
                    self.write({'type': 'wind', 't_sim': round(t, 3), 'wind_ned': [round(float(x), 3) for x in w]})
                    t_last = t
                time.sleep(0.05)
        self.gusting = True
        self.guster = threading.Thread(target=run, daemon=True)
        self.guster.start()

    def sim_time(self):
        return self.c.getMultirotorState(self.names[0]).timestamp * 1e-9

    def gt_world(self):
        out = np.zeros((self.n, 3))
        for i, v in enumerate(self.names):
            p = self.c.simGetGroundTruthKinematics(v).position
            out[i] = self.spawn[i] + [p.x_val, p.y_val, p.z_val]
        return out

    def flush_events(self, t_sim):
        for e in self.events.drain():
            e.update(type='event', t_sim=round(t_sim, 3),
                     t_mis=None if self.t0 is None else round(t_sim - self.t0, 3))
            self.write(e)
            if e['what'] == 'statustext':
                print(f"  [UAV{e['uav']}] {e['text']}", flush=True)

    def event(self, uav, what, t_sim, **kw):
        self.events.put(uav, what, **kw)
        self.flush_events(t_sim)

    def wait_sim(self, dt_sim, stream=True):
        """Advance dt_sim seconds of sim time, streaming setpoints meanwhile."""
        t_end = self.sim_time() + dt_sim
        last_hb = 0.0
        while True:
            t = self.sim_time()
            if t >= t_end:
                return t
            if time.time() - last_hb > 0.5:
                for L in self.links:
                    L.heartbeat()
                last_hb = time.time()
            if stream and not getattr(self, 'streaming', False):
                self.stream(t)
            time.sleep(0.02)

    def start_streamer(self):
        """Stream offboard setpoints + GCS heartbeats from a dedicated thread with its
        own AirSim client, so nothing in the control loop can starve PX4 (offboard
        loss -> failsafe)."""
        def run():
            c = self.airsim.MultirotorClient()
            c.confirmConnection()
            last_hb = 0.0
            while self.streaming:
                t = c.getMultirotorState(self.names[0]).timestamp * 1e-9
                if time.time() - last_hb > 0.5:
                    for L in self.links:
                        L.heartbeat()
                    last_hb = time.time()
                self.stream(t)
                self.n_streamed += 1
                time.sleep(self.a.stream_period)
        self.streaming, self.n_streamed = True, 0
        self.streamer = threading.Thread(target=run, daemon=True)
        self.streamer.start()

    def stream(self, t):
        for i, L in enumerate(self.links):
            if self.refs[i] is None or self.status[i] in ('landing', 'landed', 'lost-landing'):
                continue
            p, v = self.refs[i].at(t)
            L.setpoint(p - self.offset[i], v)

    # -- phases ----------------------------------------------------------------
    def wait_ready(self):
        print('waiting for PX4 links ...', flush=True)
        t0 = time.time()
        while time.time() - t0 < self.a.ready_timeout:
            for L in self.links:
                L.heartbeat()
            ok = [L.hb is not None and L.lpos is not None and L.hb[3] >= 3 for L in self.links]
            if all(ok):
                break
            time.sleep(0.5)
        else:
            bad = [i for i, L in enumerate(self.links)
                   if not (L.hb is not None and L.lpos is not None)]
            raise SystemExit(f'PX4 links not ready: {bad}')
        # let EKF settle, then fix offsets and calibrate terrain
        self.wait_sim(self.a.settle_s, stream=False)
        gt = self.gt_world()
        loc = np.array([L.local() for L in self.links])
        self.offset = gt - loc
        fr = self.fr
        resid = gt[:, 2] - fr.t.d(gt[:, 0], gt[:, 1])
        spawn_ground = fr.t.d(self.spawn[:, 0], self.spawn[:, 1])
        bad = [i for i in range(self.n) if not np.isfinite(gt[i]).all()
               or abs(gt[i, 2] - spawn_ground[i]) > self.a.rest_tol
               or np.linalg.norm(gt[i, :2] - self.spawn[i, :2]) > self.a.rest_tol]
        if bad:
            self.write({'type': 'abort', 'reason': 'vehicle not resting on the mapped ground '
                        '(fell through terrain or displaced at spawn)', 'uavs': bad,
                        'rest_world': np.round(gt, 2).tolist(),
                        'map_ground_d': np.round(spawn_ground, 2).tolist()})
            raise SystemExit(f'vehicles {bad} not resting on the mapped ground: rest D '
                             f'{np.round(gt[bad, 2], 1).tolist()} vs map '
                             f'{np.round(spawn_ground[bad], 1).tolist()}')
        med = float(np.median(resid))
        inl = np.abs(resid - med) < 2.0
        fr.t.offset += float(np.median(resid[inl]))
        self.pad_fix = gt[:, 2] - fr.t.d(gt[:, 0], gt[:, 1])
        self.rest = gt
        params = {}
        for name in ('MPC_XY_VEL_MAX', 'MPC_Z_VEL_MAX_UP', 'MPC_Z_VEL_MAX_DN', 'COM_OF_LOSS_T',
                     'NAV_DLL_ACT', 'NAV_RCL_ACT', 'COM_RC_IN_MODE', 'SIM_BAT_DRAIN',
                     'COM_LOW_BAT_ACT'):
            params[name] = self.links[0].get_param(name)
        lim = {}
        for name in ('MPC_XY_VEL_MAX', 'MPC_Z_VEL_MAX_UP', 'MPC_Z_VEL_MAX_DN'):
            vals = [L.get_param(name) for L in self.links]
            if any(v is None for v in vals) or max(vals) - min(vals) > 1e-6:
                raise SystemExit(f'{name} unreadable or differs between instances: {vals}')
            lim[name] = float(vals[0])
        self.limits = TransitLimits(v_h=min(self.scen.transit_speed_ms, lim['MPC_XY_VEL_MAX']),
                                    v_up=lim['MPC_Z_VEL_MAX_UP'], v_dn=lim['MPC_Z_VEL_MAX_DN'],
                                    a_max=TransitLimits().a_max)
        self.hs, self.vs = self.limits.v_h, self.limits.v_up
        cs = self.settings.get('ClockSpeed', 1.0)
        meta = {
            'type': 'meta', 'replay': os.path.abspath(self.a.replay), 'scenario': self.r['scenario'],
            'horizon_s': self.r['horizon_s'], 'env': self.a.env, 'settings': self.settings,
            'frame': {'origin_ne': [fr.n0, fr.e0], 'area_m': fr.L,
                      'terrain_offset': fr.t.offset, 'terrain_flat': fr.t.flat,
                      'terrain_maps': self.frame_meta and self.frame_meta.get('env')},
            'names': self.names, 'spawn': self.spawn.tolist(),
            'rest_world': gt.round(3).tolist(), 'offset_world_minus_local': self.offset.round(3).tolist(),
            'pad_residual_m': self.pad_fix.round(3).tolist(),
            'px4_params_uav0': params, 'clock_speed': cs,
            'hs': self.hs, 'vs': self.vs, 'lost': self.a.lost,
            'transit_limits': vars(self.limits), 'reference': 'sar_coverage_planner.trajectory.transit',
            'scenario_elevation_range': list(self.scen.elevation_range),
            'transit_speed_ms': self.scen.transit_speed_ms, 'alt_min': self.scen.alt_min,
            'log_dt': self.a.log_dt, 'started_wall': time.strftime('%Y-%m-%d %H:%M:%S'),
            'args': vars(self.a),
        }
        self.write(meta)
        print(f'{self.n} PX4 links ready; terrain offset {fr.t.offset:+.2f} m; pad residuals '
              f'{np.round(self.pad_fix, 2).tolist()}; params {params}', flush=True)

    def takeoff(self):
        t = self.sim_time()
        for i in range(self.n):
            self.refs[i] = Reference(self.rest[i])
        # stream hold setpoints before switching to offboard
        self.start_streamer()
        self.wait_sim(1.0)
        for attempt in range(8):
            todo = [i for i, L in enumerate(self.links)
                    if not (L.armed() and L.mode() == 'OFFBOARD')]
            if not todo:
                break
            for i in todo:
                L = self.links[i]
                if L.mode() != 'OFFBOARD':
                    L.set_mode(PX4_OFFBOARD)
                if not L.armed():
                    L.arm(True)
            self.wait_sim(1.0)
        else:
            bad = [(i, L.mode(), L.armed()) for i, L in enumerate(self.links)
                   if not (L.armed() and L.mode() == 'OFFBOARD')]
            self.flush_events(self.sim_time())
            raise SystemExit(f'could not arm/offboard: {bad}')
        t = self.sim_time()
        self.event(-1, 'armed_offboard', t)
        alt = self.scen.alt_min
        pads = area_from_world(self.fr, self.rest)
        # staging: vehicle k hovers at alt_min + k * stage_step so that initial legs
        # leaving from rear pads do not pass through vehicles hovering over front pads
        from sar_coverage_planner.agent.edge import stage_step
        alts = alt + stage_step(alt, self.scen.alt_max, self.n, self.a.stage_step) * np.arange(self.n)
        tops = self.fr.world(np.column_stack([pads[:, :2], alts]))
        t_start = t + 0.5
        for i in range(self.n):
            self.refs[i].set_traj(world_line(self.rest[i], tops[i], 1.0, self.vs), t_start)
            self.status[i] = 'takeoff'
        t_done = t_start + max((len(r.traj) - 1) * DT for r in self.refs)
        print(f'takeoff to {alts.min():.0f}..{alts.max():.0f} m AGL, {t_done - t:.0f} s sim',
              flush=True)
        self.run_loop(t_done + self.a.hover_s, phase='takeoff')
        for i in range(self.n):
            self.status[i] = 'active'

    # -- mission ----------------------------------------------------------------
    def start_leg(self, i, goal_area, t_depart, t_sim, rec, waypoints=None):
        L = self.links[i]
        cur_w = L.local() + self.offset[i]
        a = self.to_area(cur_w)
        a[2] = max(a[2], 1.0)
        if waypoints is not None and len(waypoints) >= 2:
            # the dispatched route (verified around the known no-fly zones); its first
            # point is the planned start, replaced by where the vehicle actually is
            wp = np.array(waypoints, float)
            wp[0] = a
            traj = self.leg_path(wp)
            rec['routed_waypoints'] = int(len(wp))
        else:
            traj = self.leg(a, goal_area)
        traj[0] = cur_w
        self.refs[i].set_traj(traj, max(t_depart, t_sim), hold_w=cur_w)
        rec.update(leg_start_sim=round(max(t_depart, t_sim), 3), leg_duration_s=round(
            (len(traj) - 1) * DT, 2), leg_len_m=round(float(np.linalg.norm(
                np.asarray(goal_area[:2]) - a[:2])), 1))
        rec['_hold_local'] = cur_w - self.offset[i]
        rec['_dir'] = traj[-1] - traj[0]
        rec['_gt0'] = None
        # when the reference itself passes the ack / motion thresholds (separates the
        # commanded acceleration ramp from link + autopilot + airframe lag)
        nrm = np.linalg.norm(rec['_dir'])
        if nrm > 1e-6:
            prog = (traj - traj[0]) @ (rec['_dir'] / nrm)
            t0 = max(t_depart, t_sim)
            for key, thr in (('ref_ack_sim', ACK_M), ('ref_motion_sim', MOTION_M)):
                k = np.flatnonzero(prog >= thr)
                rec[key] = round(t0 + k[0] * DT, 3) if len(k) else None
        self.pending[i] = rec

        def hook(tgt, rec=rec, i=i):
            if rec.get('t_ack_sim') is None and rec.get('_armed_ack'):
                d = rec['_dir']
                nrm = np.linalg.norm(d)
                if nrm < 1e-6:
                    return
                if float(np.dot(tgt - rec['_hold_local'], d / nrm)) >= ACK_M:
                    rec['t_ack_wall'] = time.time()
        L.target_hook = hook

    def process_pending(self, t, gt):
        for i, rec in list(self.pending.items()):
            if t >= rec['leg_start_sim'] and not rec.get('_armed_ack'):
                rec['_armed_ack'] = True
                rec['_gt0'] = gt[i].copy()
                rec['t_sent_sim'] = round(t, 3)
            if rec.get('t_ack_wall') and rec.get('t_ack_sim') is None:
                # back-date from this loop's sim time by the wall time since the target
                # arrived, scaled by the clock speed
                rec['t_ack_sim'] = round(t - (time.time() - rec['t_ack_wall']) * self.cs, 3)
            if rec.get('_gt0') is not None and rec.get('t_motion_sim') is None:
                d = rec['_dir']
                nrm = np.linalg.norm(d)
                if nrm < 1e-6 or float(np.dot(gt[i] - rec['_gt0'], d / nrm)) >= MOTION_M:
                    rec['t_motion_sim'] = round(t, 3)
            if rec.get('t_motion_sim') is not None and rec.get('t_ack_sim') is not None:
                self.pending.pop(i)
            elif rec.get('_gt0') is not None and t > rec['leg_start_sim'] + 60:
                self.pending.pop(i)                   # give up (zero-length or stuck leg)

    def leg(self, a_area, b_area):
        """World-NED reference (every DT) for area-frame a -> b: trajectory.transit on
        the scenario terrain (as verified), mapped to AirSim with the probed terrain."""
        area, _ = ref_transit(np.asarray(a_area, float), np.asarray(b_area, float),
                              self.scen_terrain.height, self.limits, DT)
        return self.to_world(area)

    def leg_path(self, waypoints):
        """World-NED reference along area-frame waypoints: trajectory.transit_path on the
        scenario terrain (the reference the verifier checked), mapped to AirSim."""
        area, _ = transit_path(np.asarray(waypoints, float), self.scen_terrain.height,
                               self.limits, DT)
        return self.to_world(area)

    def ground_d(self, x, y):
        """Ground NED D under area (x, y): --ground scenario (default) uses the
        scenario's own terrain (comms.Terrain.height on elevation_map, the one the
        verifier used) plus the rest calibration; --ground probe uses the probed maps."""
        if self.a.ground == 'probe':
            n, e = self.fr.n0 + np.asarray(y), self.fr.e0 + np.asarray(x)
            return self.fr.t.d(n, e)
        return -np.asarray(self.scen_terrain.height(np.asarray(x), np.asarray(y)), float) \
            + self.fr.t.offset

    def to_world(self, area):
        area = np.asarray(area, float)
        n, e = self.fr.n0 + area[..., 1], self.fr.e0 + area[..., 0]
        return np.stack([n, e, self.ground_d(area[..., 0], area[..., 1]) - area[..., 2]], -1)

    def to_area(self, w):
        w = np.asarray(w, float)
        x, y = w[..., 1] - self.fr.e0, w[..., 0] - self.fr.n0
        return np.stack([x, y, self.ground_d(x, y) - w[..., 2]], -1)

    def home_point(self, i):
        """Hover point above vehicle i's pad at its return layer (area frame)."""
        return np.array([*self.pads[i], self.layer_alt(i)])

    def layer_alt(self, i):
        """Return-transit altitude layer of vehicle i (m AGL): alt_min + 10 m +
        --layer-step * i, so returning vehicles are vertically separated by more than
        the verifier's pairwise minimum (d_sep 10 + tracking margin 7.5)."""
        return self.scen.alt_min + 10.0 + self.a.layer_step * i

    def known_zones(self, t_mis):
        """No-fly zones known to the agent at mission time t_mis (replay belief
        timeline); at or after the horizon the final belief."""
        tl = self.r.get('belief_nfz_timeline')
        if t_mis is None or t_mis >= self.r['horizon_s'] - 1e-6:
            z = self.r.get('final_belief_nfz')
            if z is not None:
                return [tuple(q) for q in z]
        if tl:
            z = tl[0]['zones']
            for e in tl:
                if e['t'] <= t_mis:
                    z = e['zones']
            return [tuple(q) for q in z]
        return [tuple(q) for q in self.scen.no_fly_zones]

    def go_home(self, ids, t, status):
        """Return vehicles `ids` to their pads, routed around the no-fly zones known to
        the agent (replay belief timeline / final belief), each on its own altitude
        layer (layer_alt), in phases:
          A  climb/descend in place to the layer
          B  routed transit at the layer to the pad column (layers >= --layer-step apart)
          C  descent in the pad column to --land-hover (pads >= 17.5 m apart)
          D  AUTO.LAND one pad at a time (landing_sequencer)
        End of mission (several vehicles): A, B and C are separated by barriers (all
        vehicles finish a phase before the next starts); phase A departures come from
        sar_coverage_planner.deconfliction.schedule_departures (the verifier's
        deconfliction), min_sep = --return-sep. A single lost vehicle flies A+B+C as
        one reference, scheduled against the other airborne vehicles holding. The
        combined references are re-checked with schedule_departures (zero delays) and
        with verifier.transit_nfz_violations against the known zones. Runs in a
        thread; the vehicles hold meanwhile (status '<status>-wait')."""
        air = [i for i in range(self.n) if i in ids or self.status[i] in
               ('active', 'rtl', 'lost-rtl', 'rtl-wait', 'lost-rtl-wait', 'rtl-hover')]
        cur_w = {i: self.links[i].local() + self.offset[i] for i in air}
        cur = {i: self.to_area(cur_w[i]) for i in air}
        for i in air:
            cur[i][2] = max(cur[i][2], 1.0)
        t_mis = None if self.t0 is None else t - self.t0
        zones = self.known_zones(t_mis)
        for i in ids:
            self.refs[i].set_hold(cur_w[i])
            self.status[i] = status + '-wait'
        res = {}
        H = self.scen_terrain.height

        def path(wp):
            return transit_path(np.asarray(wp, float), H, self.limits, DT)[0]

        def absolute(ar):
            ab = np.array(ar, float)
            ab[:, 2] += H(ab[:, 0], ab[:, 1])
            return ab[::5]                                   # dt 0.5 s, as the verifier

        def hold(p, n):
            return np.repeat(np.asarray(p, float)[None], max(int(n), 0), axis=0)

        def work():
            from sar_coverage_planner.deconfliction import schedule_departures
            from sar_coverage_planner.agent.verifier import transit_nfz_violations
            from sar_coverage_planner.sensor_model import position_bounds
            import copy
            others = [i for i in air if i not in ids]
            fixed = [absolute(cur[i][None]) for i in others]
            phases = {}
            for i in ids:
                z = self.layer_alt(i)
                top = np.array([cur[i][0], cur[i][1], z])
                pad_top = np.array([*self.pads[i], z])
                mid = route(top, pad_top, zones, bounds=position_bounds(self.scen))
                phases[i] = [path([cur[i], top]), path(mid),
                             path([pad_top, [self.pads[i][0], self.pads[i][1], self.a.land_hover]])]
            if len(ids) == 1:
                # a single returning (lost) UAV passes vehicles still on their mission:
                # try every transit layer and take the first one the verifier's
                # deconfliction accepts (min_sep --return-sep), else the one with the
                # largest separation from the other airborne vehicles (holding)
                i = ids[0]
                lo, hi = self.scen.alt_min, self.scen.alt_max
                layers = [self.layer_alt(i)] + [z for z in np.arange(lo + 10.0, hi + 1e-6, 6.0)
                                                if abs(z - self.layer_alt(i)) > 1e-6]
                best = None
                for z in layers:
                    top = np.array([cur[i][0], cur[i][1], z])
                    pad_top = np.array([*self.pads[i], z])
                    mid = route(top, pad_top, zones, bounds=position_bounds(self.scen))
                    full = np.vstack([path([cur[i], top]), path(mid)[1:],
                                      path([pad_top, [self.pads[i][0], self.pads[i][1],
                                                      self.a.land_hover]])[1:]])
                    sch = schedule_departures([absolute(full)] + fixed, 0.5,
                                              min_sep=self.a.return_sep, crossing_gap=5.0,
                                              max_delay_s=120.0)
                    key = (bool(sch.feasible), float(sch.min_separation_m))
                    if best is None or key > best[0]:
                        best = (key, z, full, sch)
                    if sch.feasible:
                        break
                (feas, msep), z, full, sch = best
                d0 = float(sch.delays_s[0])
                trajs = {i: np.vstack([hold(cur[i], round(d0 / DT)), full])}
                sched = {'delay_s': d0, 'feasible': feas, 'min_sep_m': msep, 'layer_m': float(z),
                         'layers_tried': len(layers) if not feas else layers.index(z) + 1}
            else:
                trajs = {i: [] for i in ids}
                sched = {}
                t_off = 0                                    # samples since start
                for ph in range(3):
                    seg = [phases[i][ph] for i in ids]
                    sch = schedule_departures([absolute(x) for x in seg] + fixed, 0.5,
                                              min_sep=self.a.return_sep, crossing_gap=5.0,
                                              max_delay_s=600.0)
                    dl = [int(round(float(x) / DT)) for x in sch.delays_s[:len(ids)]]
                    ends = [dl[k] + len(seg[k]) for k in range(len(ids))]
                    T = max(ends)
                    for k, i in enumerate(ids):
                        start_p = seg[k][0]
                        trajs[i].append(np.vstack([hold(start_p, dl[k]), seg[k],
                                                   hold(seg[k][-1], T - ends[k])]))
                    sched[f'phase_{"ABC"[ph]}'] = {
                        'delays_s': {str(i + 1): dl[k] * DT for k, i in enumerate(ids)},
                        'feasible': bool(sch.feasible), 'min_sep_m': float(sch.min_separation_m),
                        'duration_s': T * DT}
                trajs = {i: np.vstack(v) for i, v in trajs.items()}
            # final check on the combined references (zero delays): the verifier's
            # deconfliction and known-zone clearance
            chk = schedule_departures([absolute(trajs[i]) for i in ids] + fixed, 0.5,
                                      min_sep=self.a.return_sep, crossing_gap=5.0,
                                      max_delay_s=0.0)
            chk0 = schedule_departures([absolute(trajs[i]) for i in ids] + fixed, 0.5,
                                       min_sep=self.a.return_sep, crossing_gap=0.0,
                                       max_delay_s=0.0)
            from sar_coverage_planner.deconfliction import _pair_stats
            allt = [absolute(trajs[i]) for i in ids] + fixed
            names = [i + 1 for i in ids] + [i + 1 for i in others]
            pairs = []
            for x in range(len(allt)):
                for y in range(x + 1, len(allt)):
                    sep_, gap_ = _pair_stats(allt[x], 0, allt[y], 0, 0.5, self.a.return_sep, 3)
                    if sep_ < self.a.return_sep or gap_ < 5.0:
                        pairs.append({'uavs': [names[x], names[y]], 'sep_m': round(sep_, 2),
                                      'crossing_gap_s': (round(gap_, 1)
                                                         if np.isfinite(gap_) else None)})
            sz = copy.copy(self.scen)
            sz.no_fly_zones = list(zones)
            bad = transit_nfz_violations([trajs[i] for i in ids], sz)
            res.update(trajs=trajs, sched=sched, check_feasible=bool(chk.feasible),
                       check_min_sep=float(chk.min_separation_m),
                       check_sep_only_feasible=bool(chk0.feasible), check_failing_pairs=pairs,
                       nfz_bad=[ids[k] + 1 for k in bad])
        th = threading.Thread(target=work, daemon=True)
        th.start()
        self.home_jobs.append(dict(ids=list(ids), status=status, th=th, res=res, cur=cur,
                                   cur_w=cur_w, t_req=t, n_zones=len(zones)))

    def finish_home_jobs(self, t):
        for job in list(self.home_jobs):
            if job['th'].is_alive():
                continue
            self.home_jobs.remove(job)
            res = job['res']
            for i in job['ids']:
                if self.status[i] != job['status'] + '-wait':
                    continue
                traj = self.to_world(res['trajs'][i])
                traj[0] = job['cur_w'][i]
                self.refs[i].set_traj(traj, t, hold_w=job['cur_w'][i])
                self.status[i] = job['status']
            self.event(-1, 'home_scheduled', t, uavs=[i + 1 for i in job['ids']],
                       kind=job['status'], schedule=res['sched'],
                       check_feasible=res['check_feasible'], check_min_sep_m=res['check_min_sep'],
                       check_sep_only_feasible=res['check_sep_only_feasible'],
                       check_failing_pairs=res['check_failing_pairs'],
                       return_sep_m=self.a.return_sep, known_zones=job['n_zones'],
                       nfz_clearance_violations=res['nfz_bad'],
                       layers={str(i + 1): self.layer_alt(i) for i in job['ids']},
                       compute_sim_s=round(t - job['t_req'], 3))
            print(f"return scheduled for {[i + 1 for i in job['ids']]}: check feasible "
                  f"{res['check_feasible']} (separation only {res['check_sep_only_feasible']}) "
                  f"min sep {res['check_min_sep']:.1f} m, failing pairs {res['check_failing_pairs']}, "
                  f"NFZ clearance violations {res['nfz_bad']}", flush=True)

    def landing_sequencer(self, t):
        """One pad at a time: a vehicle hovering in its pad column ('rtl-hover') is
        switched to AUTO.LAND only when no other vehicle is landing."""
        busy = any(st in ('landing', 'lost-landing') for st in self.status)
        if busy:
            return
        waiting = [i for i, st in enumerate(self.status) if st == 'rtl-hover']
        if waiting:
            i = waiting[0]
            self.links[i].set_mode(PX4_AUTO, PX4_AUTO_LAND)
            self.status[i] = 'landing'
            self.event(i, 'land', t)

    def initial_delays(self, disp, di, tm, emit=True):
        """Departure delays for the 'initial' round (which the planner dispatches with
        depart = 0 for every UAV from one launch point, i.e. undeconflicted):
        sar_coverage_planner.deconfliction.schedule_departures on the actual legs
        from the pads. Returns {dispatch index: delay s}."""
        from sar_coverage_planner.deconfliction import schedule_departures
        idx = [k for k in range(di, len(disp)) if disp[k]['t'] <= tm
               and disp[k].get('source') == 'initial' and disp[k]['uav'] - 1 < self.n]
        if len(idx) < 2:
            return {}
        trajs = []
        for k in idx:
            i = disp[k]['uav'] - 1
            a = self.to_area(self.links[i].local() + self.offset[i])
            trajs.append(self.leg(a, disp[k]['goal']))
        sch = schedule_departures(trajs, DT, min_sep=self.a.min_sep, crossing_gap=5.0)
        out = {k: float(d) for k, d in zip(idx, sch.delays_s)}
        self.events.put(-1, 'deconflict_initial', delays={str(k): v for k, v in out.items()},
                        min_separation_m=float(sch.min_separation_m),
                        feasible=bool(sch.feasible))
        print(f'initial round deconflicted: delays {np.round(sch.delays_s, 1).tolist()} s, '
              f'min sep {sch.min_separation_m:.1f} m', flush=True)
        return out

    def start_round(self, disp, di, tm, t):
        """--deconflict all: a re-plan round is held (vehicles hold where they are, as in
        MissionRunner) while schedule_departures runs in a thread on the executed
        trajectories (terrain following, trapezoid profile), each prefixed by its
        planner delay (depart - t); the extra delays are added to depart."""
        recs, trajs, ks = [], [], []
        while di < len(disp) and disp[di]['t'] <= tm:
            d = disp[di]
            i = d['uav'] - 1
            rec = dict(type='dispatch', idx=di, uav=d['uav'], t=d['t'], depart=d['depart'],
                       goal=d['goal'], source=d.get('source'), t_rx_sim=round(t, 3),
                       t_rx_mis=round(tm, 3))
            if i < self.n and self.status[i] == 'active':
                cur_w = self.links[i].local() + self.offset[i]
                self.refs[i].set_hold(cur_w)
                a = self.to_area(cur_w)
                a[2] = max(a[2], 1.0)
                tr = self.leg(a, d['goal'])
                pre = int(round(max(d['depart'] - tm, 0.0) / DT))
                trajs.append(np.vstack([np.repeat(tr[:1], pre, axis=0), tr]))
                recs.append(rec)
                ks.append(di)
            else:
                rec['skipped'] = self.status[i] if i < self.n else 'no-vehicle'
            self.dispatch_rec.append(rec)
            di += 1
        if not recs:
            return di
        res = {}

        def work():
            from sar_coverage_planner.deconfliction import schedule_departures
            if len(trajs) > 1:
                sch = schedule_departures(trajs, DT, min_sep=self.a.min_sep, crossing_gap=5.0)
                res.update(delays=sch.delays_s, sep=float(sch.min_separation_m),
                           feasible=bool(sch.feasible))
            else:
                res.update(delays=np.zeros(1), sep=None, feasible=True)
        th = threading.Thread(target=work, daemon=True)
        th.start()
        self.rounds.append((recs, th, res))
        return di

    def finish_rounds(self, t):
        for item in list(self.rounds):
            recs, th, res = item
            if th.is_alive():
                continue
            self.rounds.remove(item)
            for rec, dly in zip(recs, res['delays']):
                i = rec['uav'] - 1
                rec['bridge_delay_s'] = float(dly)
                rec['t_sched_sim'] = round(t, 3)
                if self.status[i] == 'active':
                    self.start_leg(i, rec['goal'], self.t0 + rec['depart'] + float(dly), t, rec)
                else:
                    rec['skipped'] = self.status[i]
            self.event(-1, 'deconflict_round', t, t_round=recs[0]['t'],
                       delays=[float(x) for x in res['delays']], min_separation_m=res['sep'],
                       feasible=res['feasible'], compute_sim_s=round(t - recs[0]['t_rx_sim'], 3))

    def lose(self, i, t):
        L = self.links[i]
        self.pending.pop(i, None)
        if self.a.lost == 'rtl' and self.pads is not None:
            self.go_home([i], t, 'lost-rtl')
        else:
            L.set_mode(PX4_AUTO, PX4_AUTO_LAND)
            self.status[i] = 'lost-landing'
        self.event(i, 'lost', t, action=self.a.lost, call_sign=i + 1)

    def run_loop(self, t_until, phase, mission=False, stop=None):
        disp = self.r['dispatches'] if mission else []
        tl = self.r['timeline'] if mission else []
        di = 0
        active = set(range(1, self.n + 1))
        next_log = self.sim_time()
        next_col = next_log
        last_hb = 0.0
        last_print = time.time()
        while True:
            t = self.sim_time()
            if t >= t_until or (stop is not None and stop()):
                return
            now = time.time()
            if now - last_hb > 0.5:
                for L in self.links:
                    L.heartbeat()
                last_hb = now
            if mission:
                tm = t - self.t0
                # timeline: UAVs that dropped out
                act_now = set(active_at(tl, tm))
                for cs in sorted(active - act_now):
                    if cs - 1 < self.n and self.status[cs - 1] == 'active':
                        self.lose(cs - 1, t)
                active = act_now
                extra = self.pre_delays if di == 0 else {}
                if (di > 0 and self.a.deconflict == 'all' and di < len(disp)
                        and disp[di]['t'] <= tm):
                    di = self.start_round(disp, di, tm, t)
                self.finish_rounds(self.sim_time())
                # receipt: a dispatch is received at its 't'; it takes over the vehicle's
                # reference at its departure epoch 't_dep' (MissionRunner: the UAV keeps
                # flying its current leg until t_dep, then holds at waypoints[0] until
                # 'depart'); records without 't_dep' take over at receipt (old replays)
                while di < len(disp) and disp[di]['t'] <= tm:
                    d = disp[di]
                    rec = dict(type='dispatch', idx=di, uav=d['uav'], t=d['t'],
                               t_dep=d.get('t_dep'), depart=d['depart'], goal=d['goal'],
                               source=d.get('source'), t_rx_sim=round(t, 3), t_rx_mis=round(tm, 3))
                    if di in extra:
                        rec['bridge_delay_s'] = extra[di]
                    self.dispatch_rec.append(rec)
                    self.pending_disp.append((d.get('t_dep', d['t']), di, d, rec))
                    di += 1
                self.pending_disp.sort(key=lambda x: (x[0], x[1]))
                while self.pending_disp and self.pending_disp[0][0] <= tm:
                    t_take, k_, d, rec = self.pending_disp.pop(0)
                    i = d['uav'] - 1
                    # a dispatch for the same UAV that was received earlier and has not
                    # taken over yet is superseded by this one
                    for q in [q for q in self.pending_disp if q[2]['uav'] == d['uav']
                              and q[2]['t'] < d['t']]:
                        self.pending_disp.remove(q)
                        q[3]['skipped'] = 'superseded'
                    rec['t_take_sim'] = round(t, 3)
                    if i < self.n and self.status[i] == 'active':
                        self.start_leg(i, d['goal'], self.t0 + d['depart'] + extra.get(k_, 0.0),
                                       t, rec, d.get('waypoints'))
                    else:
                        rec['skipped'] = self.status[i] if i < self.n else 'no-vehicle'
            if self.home_jobs:
                self.finish_home_jobs(t)
            for i, st in enumerate(self.status):
                if st in ('lost-rtl', 'rtl') and self.refs[i].done(t):
                    self.status[i] = 'rtl-hover'
                    self.event(i, 'pad_column', t)
                if st in ('lost-landing', 'landing') and self.links[i].landed_state == 1:
                    self.status[i] = 'landed'
                    self.event(i, 'landed', t)
            self.landing_sequencer(t)
            if t >= next_log or self.pending:
                gt = self.gt_world()
                if self.pending:
                    self.process_pending(t, gt)
            if t >= next_col:
                for i, v in enumerate(self.names):
                    ci = self.c.simGetCollisionInfo(v)
                    if ci.has_collided and ci.time_stamp != self.last_col.get(v):
                        self.last_col[v] = ci.time_stamp
                        self.event(i, 'collision', t, object=ci.object_name,
                                   penetration=ci.penetration_depth,
                                   position=[ci.position.x_val, ci.position.y_val,
                                             ci.position.z_val], status=self.status[i])
                next_col = t + 0.5
            if t >= next_log:
                self.sample(t, gt, phase)
                next_log += self.a.log_dt
                if next_log < t:
                    next_log = t + self.a.log_dt
            self.flush_events(t)
            if time.time() - last_print > 10:
                last_print = time.time()
                el = time.time() - self.wall0
                tm = '' if self.t0 is None else f' t_mis={t - self.t0:7.1f}'
                gta = area_from_world(self.fr, gt)
                print(f'  [{phase}] sim {t:8.1f}{tm}  AGL {np.round(gta[:, 2]).astype(int).tolist()}'
                      f'  modes {[L.mode() for L in self.links]}  wall {el:6.0f}s', flush=True)
            time.sleep(self.a.loop_sleep)

    def sample(self, t, gt, phase):
        gta = area_from_world(self.fr, gt)
        vs = []
        for i, L in enumerate(self.links):
            loc, vel = L.local(), L.local_vel()
            ref = self.refs[i].at(t)[0] if self.refs[i] is not None else None
            vs.append({
                'px4': None if loc is None else np.round(loc, 3).tolist(),
                'px4v': None if vel is None else np.round(vel, 3).tolist(),
                'px4w': None if loc is None else np.round(loc + self.offset[i], 3).tolist(),
                'gt': np.round(gt[i], 3).tolist(), 'gta': np.round(gta[i], 3).tolist(),
                'ref': None if ref is None else np.round(ref, 3).tolist(),
                'tgt': None if L.tgt is None else np.round(L.tgt[1:4], 3).tolist(),
                'bat': None if L.bat is None else L.bat[0],
                'batV': None if L.bat is None else L.bat[1],
                'mAh': None if L.bat is None else L.bat[2],
                'mode': L.mode(), 'armed': L.armed(), 'landed': L.landed_state,
                'st': self.status[i]})
        self.write({'type': 'sample', 't_sim': round(t, 3),
                    't_mis': None if self.t0 is None else round(t - self.t0, 3),
                    't_wall': round(time.time() - self.wall0, 3), 'phase': phase, 'v': vs})

    def mission(self):
        self.pre_delays = {}
        if self.a.deconflict in ('initial', 'all'):
            # the initial round leaves from the current hover points: schedule it now
            # (in a thread; the hover keeps streaming) and start the clock afterwards
            disp = self.r['dispatches']
            t0 = disp[0]['t']
            res = {}
            th = threading.Thread(target=lambda: res.update(
                d=self.initial_delays(disp, 0, t0, emit=False)))
            th.start()
            while th.is_alive():
                self.wait_sim(0.5)
            self.pre_delays = res['d']
        self.t0 = self.sim_time()
        self.event(-1, 'mission_start', self.t0)
        H = self.r['horizon_s']
        print(f'mission: {len(self.r["dispatches"])} dispatches, horizon {H:.0f} s', flush=True)
        w0 = time.time()
        self.run_loop(self.t0 + H, phase='mission', mission=True)
        wall = time.time() - w0
        t = self.sim_time()
        self.event(-1, 'mission_end', t, sim_s=t - self.t0, wall_s=wall,
                   rtf=(t - self.t0) / wall)
        print(f'mission done: {t - self.t0:.0f} s sim in {wall:.0f} s wall '
              f'(RTF {(t - self.t0) / wall:.2f})', flush=True)
        for rec in self.dispatch_rec:
            self.write({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in rec.items() if not k.startswith('_')
                        and k != 't_ack_wall'} | {
                'latency_motion_from_dispatch_s': _sub(rec.get('t_motion_sim'), self.t0, rec['t']),
                # 'depart' here includes any bridge (initial deconfliction) delay
                'latency_motion_from_depart_s': _sub(rec.get('t_motion_sim'), self.t0,
                                                     rec['depart'] + rec.get('bridge_delay_s', 0)),
                'latency_ack_from_depart_s': _sub(rec.get('t_ack_sim'), self.t0,
                                                  rec['depart'] + rec.get('bridge_delay_s', 0)),
                'ack_lag_s': _lag(rec.get('t_ack_sim'), rec.get('ref_ack_sim')),
                'motion_lag_s': _lag(rec.get('t_motion_sim'), rec.get('ref_motion_sim'))})

    def end(self):
        if self.a.end == 'none':
            return
        t = self.sim_time()
        home = []
        for i, L in enumerate(self.links):
            if self.status[i] in ('active', 'takeoff'):
                if self.a.end == 'rtl' and self.pads is not None:
                    home.append(i)
                else:
                    L.set_mode(PX4_AUTO, PX4_AUTO_LAND)
                    self.status[i] = 'landing'
        if home:
            self.go_home(home, t, 'rtl')
        self.event(-1, 'end_' + self.a.end, t)
        print(f'end: {self.a.end}', flush=True)
        busy = ('landing', 'lost-landing', 'rtl', 'lost-rtl', 'rtl-wait', 'lost-rtl-wait',
                'rtl-hover')
        self.run_loop(t + self.a.land_timeout, phase='landing',
                      stop=lambda: not any(s in busy for s in self.status))

    def close(self):
        self.streaming = False
        t = self.sim_time()
        self.write({'type': 'end', 't_sim': t, 'wall_s': time.time() - self.wall0,
                    'status': self.status})
        self.log.close()
        for L in self.links:
            L.alive = False


def _lag(t, t_ref):
    return None if t is None or t_ref is None else round(t - t_ref, 3)


def _sub(t_sim, t0, t_ref):
    return None if t_sim is None else round(t_sim - t0 - t_ref, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('replay')
    ap.add_argument('--settings', required=True, help='settings.json given to AirSim')
    ap.add_argument('--env', required=True, choices=['landscape', 'nh', 'blocks'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--lost', choices=['land', 'rtl'], default='rtl')
    ap.add_argument('--end', choices=['land', 'rtl', 'none'], default='rtl',
                    help='after the horizon: land in place, fly to the pads and land, or stop')
    ap.add_argument('--land-timeout', type=float, default=2400.0, help='sim s allowed for --end')
    ap.add_argument('--layer-step', type=float, default=18.0,
                    help='return altitude layer spacing (m); > d_sep 10 + margin 7.5')
    ap.add_argument('--land-hover', type=float, default=15.0,
                    help='hover height over the pad before the sequenced AUTO.LAND (m AGL)')
    ap.add_argument('--return-sep', type=float, default=17.25,
                    help='min_sep for scheduling returns (m): d_sep 10 + tracking margin 7.5, '
                         'less 0.25 m tolerance for the 17.5 m pad columns')
    ap.add_argument('--ground', choices=['scenario', 'probe'], default='scenario',
                    help='ground under the AGL reference: the scenario terrain the verifier '
                         'used (flown reference == verified reference) or the probed maps')
    ap.add_argument('--deconflict', choices=['none', 'initial', 'all'], default='none',
                    help='initial: stagger the initial round (the planner dispatches it '
                         'undeconflicted from one launch point) with schedule_departures on '
                         'the executed pad->goal legs; all: also re-schedule every re-plan '
                         'round on the executed trajectories (adds to the planner delays)')
    ap.add_argument('--deconflict-initial', dest='deconflict', action='store_const',
                    const='initial', help='same as --deconflict initial')
    ap.add_argument('--stream-period', type=float, default=0.02,
                    help='wall s between setpoint bursts (streamer thread)')
    ap.add_argument('--min-sep', type=float, default=17.5,
                    help='separation for --deconflict-initial (m)')
    ap.add_argument('--stage-step', type=float, default=10.0,
                    help='hover altitude step between vehicles after takeoff (m)')
    ap.add_argument('--hover-s', type=float, default=5.0, help='hover after takeoff (sim s)')
    ap.add_argument('--settle-s', type=float, default=5.0)
    ap.add_argument('--rest-tol', type=float, default=5.0,
                    help='max distance (m) between a resting vehicle and its mapped pad')
    ap.add_argument('--log-dt', type=float, default=0.1, help='sample period (sim s)')
    ap.add_argument('--gust-sigma', type=float, default=0.0, help='gust std per horizontal axis (m/s); 0 = steady')
    ap.add_argument('--gust-tau', type=float, default=5.0, help='gust correlation time (s)')
    ap.add_argument('--gust-dt', type=float, default=0.5, help='gust update period (sim s)')
    ap.add_argument('--gust-seed', type=int, default=0)
    ap.add_argument('--loop-sleep', type=float, default=0.01)
    ap.add_argument('--ready-timeout', type=float, default=180.0)
    a = ap.parse_args()
    b = Bridge(a)
    try:
        b.wait_ready()
        if a.gust_sigma > 0:
            b.start_gusts()
        b.takeoff()
        b.mission()
        b.end()
    finally:
        b.gusting = False
        b.close()
    print('log ->', a.out, flush=True)


if __name__ == '__main__':
    main()
