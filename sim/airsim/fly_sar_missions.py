#!/usr/bin/env python3
"""
Fly SAR coverage planner missions (export_sar_missions.py JSON) in AirSim.

Frames:
  area   - planner frame, ENU: x east, y north (m in the operational area),
           z altitude above ground (m)
  world  - AirSim NED relative to PlayerStart: N = N0 + y, E = E0 + x,
           D = terrain(N, E) - z   (terrain-following altitude)
  local  - per-vehicle NED, origin at the vehicle's spawn point

Terrain comes from probe_terrain.py (--terrain); without it the ground is
flat at the launch-site level measured at startup. With terrain, the bridge
places the operational area on the flattest window of the terrain map.

Transitions between planner phases are straight lines at terrain-following
altitude; departures are sequenced by the paper's temporal deconfliction
(sar_coverage_planner.deconfliction). Each vehicle tracks its sampled
reference with velocity feed-forward + position correction while the
simulation is stepped (simPause / simContinueForTime).

Usage:
  fly_sar_missions.py settings MISSION.json --terrain T.npz > settings.json
  fly_sar_missions.py plan     MISSION.json --terrain T.npz
  fly_sar_missions.py fly      MISSION.json --terrain T.npz --out /workspace/videos
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from sar_coverage_planner.deconfliction import schedule_departures  # noqa: E402

DT = 0.1                 # control / sim step (s)
KP = 3.5                 # position-correction gain (1/s), tuned in AirSim
LEAD_S = 0.2             # velocity feed-forward lead (s), tuned in AirSim
VMAX = 15.0
A_MAX = 1.5              # reference acceleration limit (m/s^2)
HOLD = 6.0               # loiter at each phase (s)
CROSSING_GAP = 5.0       # deconfliction: time separation at track crossings (s)
FPS = 15
OVERVIEW = dict(W=1440, H=810, FOV=75.0)
TILE = dict(W=480, H=270)
DOWNCAM_FOV = 60.0       # matches planner sensor half-angle 30 deg
CHASE_UAVS = (0, 1)
SPAWN_CLEARANCE = 2.5    # spawn this far above mapped ground; spawning inside the
                         # landscape makes a vehicle fall through it


def speeds(m):
    """(horizontal, vertical) cruise speed limits (m/s). SimpleFlight sustains
    ~8 m/s level but only ~6 m/s combined while climbing or descending, so large
    areas cruise at 5 m/s horizontal / 2 m/s vertical (<= 5.4 m/s combined)."""
    return (5.0, 2.0) if m.get('area_m', 100.0) >= 300 else (4.0, 2.0)


# ---------------------------------------------------------------------------
# Terrain and frames
# ---------------------------------------------------------------------------
class Terrain:
    """Ground height from one or more probe_terrain.py maps. Queries use the
    finest map covering the point; area placement uses the coarsest map."""

    def __init__(self, paths=None):
        self.flat = not paths
        self.offset = 0.0      # calibration (vehicle-measured minus map), set at startup
        self.maps = []
        for path in paths or []:
            d = np.load(path)
            self.maps.append((float(d['n'][1] - d['n'][0]), d['n'], d['e'], d['ground']))
        self.maps.sort(key=lambda t: t[0])

    @staticmethod
    def _interp(ax_n, ax_e, g, n, e):
        fi = np.clip((n - ax_n[0]) / (ax_n[1] - ax_n[0]), 0, len(ax_n) - 1.001)
        fj = np.clip((e - ax_e[0]) / (ax_e[1] - ax_e[0]), 0, len(ax_e) - 1.001)
        i, j = fi.astype(int), fj.astype(int)
        u, v = fi - i, fj - j
        return ((1 - u) * (1 - v) * g[i, j] + u * (1 - v) * g[i + 1, j]
                + (1 - u) * v * g[i, j + 1] + u * v * g[i + 1, j + 1])

    def d(self, n, e):
        """Ground NED D at world (n, e); vectorised bilinear interpolation."""
        n, e = np.broadcast_arrays(np.asarray(n, float), np.asarray(e, float))
        if self.flat:
            return np.zeros(n.shape) + self.offset
        out = np.full(n.shape, np.nan)
        for _, ax_n, ax_e, g in self.maps:           # finest first
            inside = (np.isnan(out) & (n >= ax_n[0]) & (n <= ax_n[-1])
                      & (e >= ax_e[0]) & (e <= ax_e[-1]))
            if inside.any():
                out[inside] = self._interp(ax_n, ax_e, g, n[inside], e[inside])
        rest = np.isnan(out)
        if rest.any():                                # outside every map: clamp to coarsest
            _, ax_n, ax_e, g = self.maps[-1]
            out[rest] = self._interp(ax_n, ax_e, g, n[rest], e[rest])
        return out + self.offset

    def flattest_window(self, size):
        """(N0, E0) of the size x size window with the least relief (coarsest map)."""
        step, ax_n, ax_e, g = self.maps[-1]
        w = int(round(size / step)) + 1
        best = None
        for i in range(len(ax_n) - w + 1):
            for j in range(len(ax_e) - w + 1):
                win = g[i:i + w, j:j + w]
                key = (win.max() - win.min(), win.std())
                if best is None or key < best[0]:
                    best = (key, ax_n[i], ax_e[j])
        return float(best[1]), float(best[2])


class Frame:
    """Area (ENU, AGL) <-> AirSim world NED."""

    def __init__(self, m, terrain):
        self.m, self.t = m, terrain
        self.L = m.get('area_m', m['grid_size'][0] * m['grid_resolution'])
        if terrain.flat:
            lx, ly = m['launch_position']
            self.n0, self.e0 = -ly, -lx       # launch position at PlayerStart
        else:
            self.n0, self.e0 = terrain.flattest_window(self.L)

    def ne(self, p):
        p = np.asarray(p, float)
        return self.n0 + p[..., 1], self.e0 + p[..., 0]

    def world(self, p):
        """Area (x, y, z_agl) -> world NED with terrain-following D."""
        p = np.asarray(p, float)
        n, e = self.ne(p)
        return np.stack([n, e, self.t.d(n, e) - p[..., 2]], axis=-1)

    def ground(self, p):
        q = np.array(p, float)
        q[..., 2] = 0.0
        return self.world(q)


def overview_pose(fr):
    """External camera on the side of the area with the lowest terrain,
    looking at the area centre. Returns (position NED, pitch, yaw)."""
    L = fr.L
    c = fr.world([L / 2, L / 2, 0.0])
    best = None
    for yaw_deg, (dn, de) in [(180, (1, 0)), (0, (-1, 0)), (90, (0, -1)), (270, (0, 1))]:
        dist = 1.05 * L + 60
        cn, ce = c[0] + dn * dist, c[1] + de * dist
        ground = float(fr.t.d(cn, ce))
        if best is None or ground > best[0]:          # larger D = lower ground
            best = (ground, cn, ce, math.radians(yaw_deg))
    _, cn, ce, yaw = best
    area_top = float(np.min(fr.world([[x, y, 0] for x in np.linspace(0, L, 11)
                                       for y in np.linspace(0, L, 11)])[:, 2]))
    pos = np.array([cn, ce, area_top - (0.75 * L + 40)])
    horiz = math.hypot(c[0] - cn, c[1] - ce)
    pitch = -math.atan2(c[2] - pos[2], horiz)
    return pos, pitch, yaw


def cam_rotation(pitch, yaw):
    """Body(x fwd, y right, z down) -> world NED, yaw then pitch."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Ry


def project(points_w, cam, W, H, fov_deg):
    pos, pitch, yaw = cam
    pc = (np.atleast_2d(points_w) - pos) @ cam_rotation(pitch, yaw)
    f = (W / 2) / math.tan(math.radians(fov_deg) / 2)
    uv = np.full((len(pc), 2), np.nan)
    ok = pc[:, 0] > 0.5
    uv[ok, 0] = W / 2 + f * pc[ok, 1] / pc[ok, 0]
    uv[ok, 1] = H / 2 + f * pc[ok, 2] / pc[ok, 0]
    return uv


# ---------------------------------------------------------------------------
# Reference trajectory
# ---------------------------------------------------------------------------
def smoothstep(t):
    return t * t * (3 - 2 * t)


def trapezoid(vf, af):
    """Path fraction f(t) sampled every DT for a trapezoidal velocity profile
    with peak rate vf (1/s) and acceleration af (1/s^2); triangular if short."""
    t_acc = vf / af
    if af * t_acc ** 2 >= 1.0:                   # never reaches cruise
        t_acc = math.sqrt(1.0 / af)
        vf, T = af * t_acc, 2 * t_acc
    else:
        T = 1.0 / vf + t_acc
    t = np.append(np.arange(0.0, T, DT), T)
    f = np.where(t < t_acc, 0.5 * af * t ** 2,
                 np.where(t < T - t_acc, 0.5 * af * t_acc ** 2 + vf * (t - t_acc),
                          1.0 - 0.5 * af * (T - t) ** 2))
    return np.clip(f, 0.0, 1.0)


def transit(fr, a, b, hs, vs, pad_fix=(0.0, 0.0)):
    """Straight line a -> b (area frame) at terrain-following altitude, timed by
    a trapezoidal profile within the horizontal/vertical speed and A_MAX limits.
    pad_fix = (start, end) D corrections blended in along the path, used to
    take off from / land on a pad's measured ground instead of the map.
    Returns (K, 3) world samples every DT."""
    s = np.linspace(0, 1, 60)[:, None]
    path = fr.world(a + s * (b - a))
    h = float(np.linalg.norm(b[:2] - a[:2]))
    dz = float(np.abs(np.diff(path[:, 2])).sum()) + abs(pad_fix[0]) + abs(pad_fix[1])
    span = max(h, dz, 1e-3)
    vf = min(hs / max(h, 1e-3), vs / max(dz, 1e-3))
    f = trapezoid(vf, A_MAX / span)
    traj = fr.world(a + f[:, None] * (b - a))
    traj[:, 2] += (1 - f) * pad_fix[0] + f * pad_fix[1]
    return traj


def build_reference(m, fr, hold=HOLD, pad_fix=None):
    """Returns ref (T, N, 3) world NED, events, per-transition schedules.
    pad_fix: per-UAV D correction (measured pad ground minus terrain model)."""
    hs, vs = speeds(m)
    pad_fix = np.zeros(m['n_uavs']) if pad_fix is None else np.asarray(pad_fix)
    min_sep = m.get('min_separation_m') or 5.0
    phases = m['phases']
    n = m['n_uavs']
    p0 = np.array(phases[0]['positions'])
    ground = p0.copy(); ground[:, 2] = 0.0
    start = fr.world(ground)
    start[:, 2] += pad_fix
    frames, events, schedules = [start], [], []

    def add(block, phase_idx, what, extra=None):
        events.append(dict(start=len(frames), phase=phase_idx, what=what, **(extra or {})))
        frames.extend(block)

    def hold_block(pos, seconds):
        return [pos] * int(seconds / DT)

    # Takeoff: all pads are > min_sep apart, so vertical climbs run together
    trajs = [transit(fr, ground[i], p0[i], hs, vs, (pad_fix[i], 0.0)) for i in range(n)]
    K = max(len(t) for t in trajs)
    add([np.array([t[min(k, len(t) - 1)] for t in trajs]) for k in range(1, K)], 0, 'takeoff')
    add(hold_block(frames[-1], hold), 0, 'hold')
    prev, prev_active = p0, [True] * n
    for k in range(1, len(phases)):
        tgt = np.array(phases[k]['positions'])
        active = phases[k].get('active', [True] * n)
        failed = [i for i in range(n) if prev_active[i] and not active[i]]
        trajs = [transit(fr, prev[i], tgt[i], hs, vs,
                         (0.0, pad_fix[i] if tgt[i][2] == 0 else 0.0)) for i in range(n)]
        sch = schedule_departures(trajs, DT, min_sep=min_sep, crossing_gap=CROSSING_GAP)
        gap = sch.min_crossing_gap_s
        schedules.append(dict(phase=k, delays_s=sch.delays_s.round(2).tolist(), order=sch.order,
                              min_separation_m=round(sch.min_separation_m, 2),
                              min_crossing_gap_s=round(gap, 2) if np.isfinite(gap) else None,
                              feasible=sch.feasible))
        d = np.round(sch.delays_s / DT).astype(int)
        K = int(max(d[i] + len(trajs[i]) for i in range(n)))
        block = [np.array([trajs[i][int(np.clip(s - d[i], 0, len(trajs[i]) - 1))]
                           for i in range(n)]) for s in range(1, K)]
        what = 'transit (deconflicted)' + (f', UAV{failed[0]} RTL' if failed else '')
        add(block, k, what, dict(max_delay_s=float(sch.delays_s.max()), failed=failed))
        add(hold_block(frames[-1], hold), k, 'hold')
        prev, prev_active = tgt, active
    return np.array(frames), events, schedules


# ---------------------------------------------------------------------------
# AirSim settings
# ---------------------------------------------------------------------------
def make_settings(m, fr):
    pads = fr.ground(np.array(m['phases'][0]['positions']))
    cam_pos, pitch, yaw = overview_pose(fr)
    vehicles = {}
    for i, p in enumerate(pads):
        cams = {'bottom_center': {
            'CaptureSettings': [{'ImageType': 0, 'Width': TILE['W'], 'Height': TILE['H'],
                                 'FOV_Degrees': DOWNCAM_FOV}],
            'X': 0, 'Y': 0, 'Z': 0.3, 'Pitch': -90, 'Roll': 0, 'Yaw': 0}}
        if i in CHASE_UAVS:
            cams['chase'] = {
                'CaptureSettings': [{'ImageType': 0, 'Width': TILE['W'], 'Height': TILE['H'],
                                     'FOV_Degrees': 70}],
                'X': -3.0, 'Y': 0, 'Z': -1.0, 'Pitch': -15, 'Roll': 0, 'Yaw': 0}
        vehicles[f'UAV{i}'] = {
            'VehicleType': 'SimpleFlight', 'X': round(float(p[0]), 3),
            'Y': round(float(p[1]), 3), 'Z': round(float(p[2]) - SPAWN_CLEARANCE, 3), 'Yaw': 0,
            'Cameras': cams,
        }
    return {
        'SettingsVersion': 1.2, 'SimMode': 'Multirotor', 'ViewMode': 'NoDisplay',
        'ApiServerPort': 41451, 'ClockSpeed': 1.0,
        'Vehicles': vehicles,
        'ExternalCameras': {'overview': {
            'X': round(float(cam_pos[0]), 3), 'Y': round(float(cam_pos[1]), 3),
            'Z': round(float(cam_pos[2]), 3), 'Pitch': round(math.degrees(pitch), 3),
            'Roll': 0, 'Yaw': round(math.degrees(yaw), 3),
            'CaptureSettings': [{'ImageType': 0, 'Width': OVERVIEW['W'],
                                 'Height': OVERVIEW['H'], 'FOV_Degrees': OVERVIEW['FOV']}]}},
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
COLORS = [(66, 135, 245), (60, 200, 90), (245, 90, 66), (230, 190, 40),
          (190, 90, 230), (40, 200, 210), (245, 140, 40), (200, 200, 200),
          (255, 105, 180), (150, 220, 60), (100, 149, 237), (255, 215, 0),
          (0, 206, 180), (205, 92, 92), (147, 112, 219), (240, 230, 140)]
YELLOW, GREEN, GREY, WHITE, RED = ((80, 220, 255), (120, 230, 120), (120, 120, 120),
                                   (255, 255, 255), (60, 60, 255))


def bgr(i):
    r, g, b = COLORS[i % len(COLORS)]
    return (b, g, r)


def decode(resp):
    if resp is None or resp.width == 0:
        return None
    img = np.frombuffer(resp.image_data_uint8, dtype=np.uint8)
    return img.reshape(resp.height, resp.width, 3).copy()


class Renderer:
    def __init__(self, m, fr, events, speedup):
        import cv2
        self.cv2, self.m, self.fr, self.events = cv2, m, fr, events
        self.cam = overview_pose(fr)
        self.speedup = speedup
        self.trails = [[] for _ in range(m['n_uavs'])]
        self.maps = {k: self._heat(np.array(m[k])) for k in
                     ('survivor_map_initial', 'survivor_map_final')}
        L = fr.L
        edge = np.linspace(0, L, 60)
        zero = 0 * edge
        self.outline = fr.ground(np.concatenate([
            np.stack([edge, zero, zero], 1), np.stack([zero + L, edge, zero], 1),
            np.stack([edge[::-1], zero + L, zero], 1), np.stack([zero, edge[::-1], zero], 1)]))
        self.nfz = [fr.ground([[cx + r * math.cos(a), cy + r * math.sin(a), 0]
                               for a in np.linspace(0, 2 * math.pi, 48)])
                    for cx, cy, r in m['no_fly_zones']]

    def _heat(self, a):
        cv2 = self.cv2
        img = cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        return cv2.resize(cv2.flip(img, 0), (250, 250), interpolation=cv2.INTER_NEAREST)

    def event_at(self, k):
        ev = self.events[0]
        for e in self.events:
            if e['start'] <= k:
                ev = e
        return ev

    def _poly(self, C, pts_w, color, thick=1, fill_alpha=0.0):
        cv2 = self.cv2
        uv = project(pts_w, self.cam, OVERVIEW['W'], OVERVIEW['H'], OVERVIEW['FOV'])
        uv = uv[~np.isnan(uv).any(1)].astype(np.int32)
        if len(uv) < 3:
            return
        if fill_alpha > 0:
            ov = C.copy()
            cv2.fillPoly(ov, [uv], color)
            C[:] = cv2.addWeighted(ov, fill_alpha, C, 1 - fill_alpha, 0)
        cv2.polylines(C, [uv], True, color, thick, cv2.LINE_AA)

    def frame(self, k, overview, tiles, act_w, err, failed_now):
        cv2, m, fr = self.cv2, self.m, self.fr
        ow, oh = OVERVIEW['W'], OVERVIEW['H']
        canvas = np.full((1080, 1920, 3), 22, np.uint8)
        if overview is not None:
            canvas[:oh, :ow] = overview
        ev = self.event_at(k)
        ph = m['phases'][ev['phase']]
        active = ph.get('active', [True] * m['n_uavs'])
        C = canvas[:oh, :ow]       # drawing into the view clips overlays to it

        self._poly(C, self.outline, WHITE, 1)
        for ring in self.nfz:
            self._poly(C, ring, RED, 2)
        targets = fr.world(np.array(ph['positions']))
        for i, p in enumerate(act_w):
            n, e = p[0], p[1]
            agl = max(0.0, float(fr.t.d(n, e)) - p[2])
            dead = i in failed_now
            if agl > 2 and not dead:
                r = agl * math.tan(math.radians(30))
                ring = np.array([[n + r * math.cos(a), e + r * math.sin(a)]
                                 for a in np.linspace(0, 2 * math.pi, 40)])
                ring = np.column_stack([ring, fr.t.d(ring[:, 0], ring[:, 1])])
                self._poly(C, ring, bgr(i), 1,
                           fill_alpha=0.22 if ev['what'] == 'hold' and ev['phase'] > 0 else 0.0)
            if active[i]:
                t = project(targets[i], self.cam, ow, oh, OVERVIEW['FOV'])[0]
                if not np.isnan(t).any():
                    cv2.drawMarker(C, tuple(t.astype(int)), bgr(i), cv2.MARKER_TILTED_CROSS, 10, 1)
            u = project(p, self.cam, ow, oh, OVERVIEW['FOV'])[0]
            if np.isnan(u).any():
                continue
            self.trails[i].append(tuple(u.astype(int)))
            tr = self.trails[i][-400:]
            for a, b in zip(tr[:-1], tr[1:]):
                cv2.line(C, a, b, bgr(i), 2, cv2.LINE_AA)
            gp = project(np.array([n, e, fr.t.d(n, e)]), self.cam, ow, oh, OVERVIEW['FOV'])[0]
            if not np.isnan(gp).any():
                cv2.line(C, tuple(u.astype(int)), tuple(gp.astype(int)), bgr(i), 1, cv2.LINE_AA)
            cv2.circle(C, tuple(u.astype(int)), 7, RED if dead else bgr(i), 2, cv2.LINE_AA)
            cv2.putText(C, f'UAV{i}' + (' FAILED' if dead else ''), (int(u[0]) + 9, int(u[1]) - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, RED if dead else bgr(i), 1, cv2.LINE_AA)

        # Right column: HUD + chase cameras + downward camera
        x0 = ow + 16
        cv2.putText(canvas, 'SAR Coverage Planner', (x0, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    WHITE, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"AirSim LandscapeMountains | {m['n_uavs']} UAVs | "
                    f"{fr.L:.0f} x {fr.L:.0f} m", (x0, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 200, 200), 1, cv2.LINE_AA)
        lines = [
            (f"Phase {ev['phase']}: {ph['label']}", YELLOW),
            (f"Status: {ev['what']}", (220, 220, 220)),
            (f"Weather: {ph['weather']}   Active UAVs: {int(sum(active))}", (220, 220, 220)),
            (f"Coverage score: {ph['score']:.1f}", GREEN),
            (f"Solve time: {ph['solve_time_ms']:.0f} ms" if ph['solve_time_ms'] else
             'Solve time: -', (220, 220, 220)),
            (f"Deconfliction max delay: {ev['max_delay_s']:.1f} s" if 'max_delay_s' in ev
             else 'Deconfliction: -', (220, 220, 220)),
            (f"Tracking err (max): {err:.2f} m   t = {k * DT:5.1f} s", (160, 160, 160)),
        ]
        for j, (s, c) in enumerate(lines):
            cv2.putText(canvas, s, (x0, 92 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1,
                        cv2.LINE_AA)
        a, b = CHASE_UAVS
        y = 250
        for img, lab, col in zip(tiles, [f'UAV{a} chase camera', f'UAV{b} chase camera',
                                         f'UAV{a} downward camera (60 deg FOV)'],
                                 [bgr(a), bgr(b), bgr(a)]):
            if img is not None:
                canvas[y:y + TILE['H'], ow:ow + TILE['W']] = img
            cv2.rectangle(canvas, (ow, y), (ow + TILE['W'] - 1, y + TILE['H'] - 1), col, 2)
            (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (ow + 2, y + 2), (ow + tw + 14, y + th + 14), (22, 22, 22), -1)
            cv2.putText(canvas, lab, (ow + 8, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1,
                        cv2.LINE_AA)
            y += TILE['H'] + 6

        # Bottom strip: planner mini-map + phase list
        key = ('survivor_map_final' if ph['name'] in ('replan_2', 'replan_3')
               else 'survivor_map_initial')
        mm = self.maps[key].copy()
        s = 250 / fr.L
        for cx, cy, r in m['no_fly_zones']:
            cv2.circle(mm, (int(cx * s), int(250 - cy * s)), int(r * s), (60, 60, 255), 1)
        for i, g in enumerate(np.array(ph['positions'])):
            if not active[i]:
                continue
            c = (int(g[0] * s), int(250 - g[1] * s))
            cv2.circle(mm, c, max(2, int(g[2] * math.tan(math.radians(30)) * s)), bgr(i), 1,
                       cv2.LINE_AA)
            cv2.circle(mm, c, 3, bgr(i), -1)
        yb = oh + 10
        canvas[yb:yb + 250, 10:260] = mm
        cv2.putText(canvas, f'Planner frame: survivor map + targets   |   playback '
                    f'{self.speedup:.1f}x', (270, yb + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        for j, p in enumerate(m['phases']):
            done = j < ev['phase'] or (j == ev['phase'] and ev['what'] == 'hold')
            cur = j == ev['phase']
            col = GREEN if done else (YELLOW if cur else GREY)
            t = f" ({p['solve_time_ms']:.0f} ms)" if p['solve_time_ms'] else ''
            cv2.putText(canvas, f"{j}. {p['label']} - score {p['score']:.1f}{t}",
                        (270, yb + 50 + 30 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.58, col,
                        2 if cur else 1, cv2.LINE_AA)
        return canvas


# ---------------------------------------------------------------------------
# Flight
# ---------------------------------------------------------------------------
class Fleet:
    def __init__(self, m, spawn_w):
        import airsim
        self.airsim = airsim
        self.n = m['n_uavs']
        self.names = [f'UAV{i}' for i in range(self.n)]
        self.spawn = spawn_w
        self.c = airsim.MultirotorClient()
        self.c.confirmConnection()
        self.last_ts = {}
        self.lead = max(1, int(round(LEAD_S / DT)))

    def arm(self):
        for v in self.names:
            self.c.enableApiControl(True, v)
            self.c.armDisarm(True, v)

    def actual_world(self):
        out = []
        for i, v in enumerate(self.names):
            p = self.c.getMultirotorState(v).kinematics_estimated.position
            out.append(self.spawn[i] + [p.x_val, p.y_val, p.z_val])
        return np.array(out)

    def collisions(self):
        """New collisions since the last call (by collision time stamp)."""
        hits = []
        for v in self.names:
            ci = self.c.simGetCollisionInfo(v)
            if ci.has_collided and ci.time_stamp != self.last_ts.get(v):
                self.last_ts[v] = ci.time_stamp
                hits.append((v, ci.object_name))
        return hits

    def command(self, ref_w, k, act_w):
        """Velocity feed-forward (led to offset SimpleFlight's lag) + P correction."""
        la = min(k + self.lead, len(ref_w) - 2)
        nxt = min(k + 1, len(ref_w) - 1)
        for i, v in enumerate(self.names):
            vel = (ref_w[la + 1, i] - ref_w[la, i]) / DT + KP * (ref_w[nxt, i] - act_w[i])
            sp = np.linalg.norm(vel)
            if sp > VMAX:
                vel *= VMAX / sp
            self.c.moveByVelocityAsync(float(vel[0]), float(vel[1]), float(vel[2]),
                                       DT * 3, vehicle_name=v)

    def step(self):
        self.c.simContinueForTime(DT)
        t0 = time.time()
        while not self.c.simIsPause() and time.time() - t0 < 5:
            time.sleep(0.002)

    def grab(self):
        a = self.airsim
        ov = self.c.simGetImages([a.ImageRequest('overview', a.ImageType.Scene, False, False)],
                                 external=True)
        tiles = []
        for cam, i in [('chase', CHASE_UAVS[0]), ('chase', CHASE_UAVS[1]),
                       ('bottom_center', CHASE_UAVS[0])]:
            if i >= self.n:
                tiles.append(None)
                continue
            r = self.c.simGetImages([a.ImageRequest(cam, a.ImageType.Scene, False, False)],
                                    vehicle_name=self.names[i])
            tiles.append(decode(r[0]) if r else None)
        return decode(ov[0]) if ov else None, tiles


def run(m, fr, out_path, log_path, capture_every, record=True):
    import cv2
    spawn = fr.ground(np.array(m['phases'][0]['positions']))
    spawn[:, 2] = np.round(spawn[:, 2] - SPAWN_CLEARANCE, 3)     # as in make_settings
    fleet = Fleet(m, spawn)
    listed = fleet.c.listVehicles()
    missing = set(fleet.names) - set(listed)
    if missing:
        sys.exit(f'Missing vehicles {missing}: settings.json does not match mission')
    fleet.c.reset()
    time.sleep(3)
    fleet.c.simPause(True)
    fleet.arm()
    # Calibrate the terrain model against where the vehicles actually rest
    rest = fleet.actual_world()
    resid = rest[:, 2] - fr.t.d(rest[:, 0], rest[:, 1])
    med = np.median(resid)
    inliers = np.abs(resid - med) < 2.0
    fr.t.offset += float(np.median(resid[inliers]))
    pad_fix = rest[:, 2] - fr.t.d(rest[:, 0], rest[:, 1])
    print(f'{len(listed)} vehicles; terrain offset {fr.t.offset:+.2f} m; pad residuals '
          f'{np.round(pad_fix, 2).tolist()}', flush=True)
    ref_w, events, schedules = build_reference(m, fr, pad_fix=pad_fix)
    speedup = DT * capture_every * FPS
    rend = Renderer(m, fr, events, speedup)
    fleet.collisions()             # consume ground contact at spawn
    n = m['n_uavs']
    writer, log, err_by_event, first_hit = None, [], {}, {}
    min_sep = (np.inf, None)
    t_wall = time.time()
    for k in range(len(ref_w) - 1):
        act = fleet.actual_world()
        err_v = np.linalg.norm(act - ref_w[k], axis=1)
        ev = rend.event_at(k)
        key = f"{ev['phase']}:{ev['what']}"
        failed_now = [i for e in rend.events if e['start'] <= k for i in e.get('failed', [])]
        live = [i for i in range(n) if i not in failed_now]
        err_by_event[key] = max(err_by_event.get(key, 0.0), float(err_v[live].max()))
        agl = fr.t.d(act[:, 0], act[:, 1]) - act[:, 2]
        air = np.flatnonzero(agl > 2.0)
        if len(air) > 1:
            dd = np.linalg.norm(act[air, None] - act[None, air], axis=-1)
            np.fill_diagonal(dd, np.inf)
            if dd.min() < min_sep[0]:
                min_sep = (float(dd.min()), round(k * DT, 1))
        if k % capture_every == 0:
            ref_agl = fr.t.d(ref_w[k][:, 0], ref_w[k][:, 1]) - ref_w[k][:, 2]
            for v, obj in fleet.collisions():
                i = fleet.names.index(v)
                if ref_agl[i] > 1.5 and v not in first_hit:
                    first_hit[v] = (round(k * DT, 2), obj)
                    print(f'  COLLISION {v} with {obj} at t={k * DT:.1f}s', flush=True)
            log.append({'t': round(k * DT, 2), 'ref': ref_w[k].round(2).tolist(),
                        'act': act.round(2).tolist()})
            if record:
                ov, tiles = fleet.grab()
                frame = rend.frame(k, ov, tiles, act, float(err_v[live].max()), failed_now)
                if writer is None:
                    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), FPS,
                                             (frame.shape[1], frame.shape[0]))
                writer.write(frame)
        fleet.command(ref_w, k, act)
        fleet.step()
        if k % 300 == 0:
            print(f'  t={k * DT:6.1f}s  {key:42s} max err {err_v[live].max():5.2f} m  '
                  f'({(k + 1) / (time.time() - t_wall):.1f} steps/s)', flush=True)
    if writer:
        writer.release()
    final = np.linalg.norm(fleet.actual_world() - ref_w[-1], axis=1)
    fleet.c.simPause(False)
    summary = {'n_uavs': n, 'area_m': fr.L, 'origin_ne': [fr.n0, fr.e0],
               'terrain_offset_m': round(fr.t.offset, 2),
               'pad_residuals_m': np.round(pad_fix, 2).tolist(),
               'duration_s': round(len(ref_w) * DT, 1), 'playback_speedup': speedup,
               'max_tracking_err_m': {k: round(v, 3) for k, v in err_by_event.items()},
               'min_actual_separation_m': [round(min_sep[0], 2), min_sep[1]],
               'collisions': first_hit, 'deconfliction': schedules,
               'final_err_m': final.round(3).tolist()}
    with open(log_path, 'w') as f:
        json.dump({'summary': summary, 'events': events, 'log': log}, f)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['settings', 'plan', 'fly'])
    ap.add_argument('mission')
    ap.add_argument('--terrain', nargs='*', default=None,
                    help='terrain npz file(s) from probe_terrain.py (default: flat)')
    ap.add_argument('--out', default='/workspace/videos')
    ap.add_argument('--capture-every', type=int, default=None,
                    help='record a frame every N sim steps (default: 1 for L<=100 m, else 3)')
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()
    m = json.load(open(args.mission))
    fr = Frame(m, Terrain(args.terrain))
    tag = f"{int(fr.L)}m_{m['n_uavs']}uav"

    if args.mode == 'settings':
        print(json.dumps(make_settings(m, fr), indent=1))
        return
    ref, events, schedules = build_reference(m, fr)
    print(f'{tag}: origin N0={fr.n0:.0f} E0={fr.e0:.0f}; {len(ref)} steps = '
          f'{len(ref) * DT:.1f} s sim')
    for s in schedules:
        print(f"  phase {s['phase']}: delay max {max(s['delays_s']):.1f} s mean "
              f"{np.mean(s['delays_s']):.1f} s | min sep {s['min_separation_m']:.1f} m | "
              f"min crossing gap {s['min_crossing_gap_s']} s | feasible {s['feasible']}")
    if args.mode == 'plan':
        return
    cap = args.capture_every or (1 if fr.L <= 100 else 3)
    os.makedirs(args.out, exist_ok=True)
    s = run(m, fr, os.path.join(args.out, f'sar_{tag}.mp4'),
            os.path.join(args.out, f'sar_{tag}_log.json'), cap, record=not args.no_video)
    print(json.dumps({k: v for k, v in s.items() if k != 'deconfliction'}, indent=1))


if __name__ == '__main__':
    main()
