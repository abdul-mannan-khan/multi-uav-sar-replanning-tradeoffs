#!/usr/bin/env python3
"""
R20: parameter backup, switch and restore for the shared Pixhawk 6C (author's approval of 5 Dec 2026).

  r20_params.py dump OUT                 save every parameter (name, raw float value, type)
  r20_params.py diff A B                 list parameters that differ between two dumps
  r20_params.py apply TARGET [NAME=VAL]  make the board match dump TARGET: SYS_AUTOSTART and SYS_HITL first, then a
                                         reboot, then every other differing parameter, then a reboot; optional
                                         overrides (decimal values) are written last, before the final reboot
Values are kept as the raw MAVLink float (PX4 sends integers byte-wise), so a dump restores bit for bit.
The board is never armed here; apply refuses to run if it is armed.
"""
import struct
import sys
import time

from pymavlink import mavutil

PORT, BAUD = '/dev/ttyACM0', 921600
FIRST = ('SYS_AUTOSTART', 'SYS_HITL')


def connect():
    for _ in range(40):
        try:
            m = mavutil.mavlink_connection(PORT, baud=BAUD)
            hb = m.wait_heartbeat(timeout=5)
            if hb is not None:
                return m, hb
        except Exception:
            pass
        time.sleep(3)
    raise SystemExit('no heartbeat')


def read_all(m):
    for _ in range(3):
        m.mav.param_request_list_send(m.target_system, m.target_component)
        params, total, t0 = {}, None, time.time()
        while time.time() - t0 < 90:
            p = m.recv_match(type='PARAM_VALUE', blocking=True, timeout=3)
            if p is None:
                if total and len(params) >= total:
                    break
                continue
            params[p.param_id] = (p.param_value, p.param_type)
            total = p.param_count
            if total and len(params) >= total:
                break
        if total and len(params) >= total:
            return params
    raise SystemExit(f'incomplete parameter list ({len(params)} of {total})')


def raw(v):
    return struct.pack('<f', v)


def load(path):
    out = {}
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        f = line.rstrip('\n').split('\t')
        if len(f) == 5:                      # other tool's format: vehicle, component, name, value, type
            f = f[2:]
        out[f[0]] = (float(f[1]), int(f[2]))
    return out


def save(params, path):
    with open(path, 'w') as f:
        for k in sorted(params):
            f.write(f'{k}\t{params[k][0]!r}\t{params[k][1]}\n')


def differing(a, b):
    """Names in both whose raw value differs, plus names only in one."""
    both = sorted(k for k in a if k in b and raw(a[k][0]) != raw(b[k][0]))
    return both, sorted(set(a) - set(b)), sorted(set(b) - set(a))


def shown(v, t):
    return struct.unpack('<i', raw(v))[0] if t in (1, 2, 3, 4, 5, 6) else v


def set_one(m, name, value, ptype):
    for _ in range(4):
        m.mav.param_set_send(m.target_system, m.target_component, name.encode(), value, ptype)
        t0 = time.time()
        while time.time() - t0 < 3:
            p = m.recv_match(type='PARAM_VALUE', blocking=True, timeout=1)
            if p is not None and p.param_id == name:
                if raw(p.param_value) == raw(value):
                    return True
                break
    return False


def reboot(m):
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN,
                            0, 1, 0, 0, 0, 0, 0, 0)
    m.close()
    time.sleep(12)
    return connect()


def apply(target_path, overrides):
    tgt = load(target_path)
    m, hb = connect()
    if hb.base_mode & 128:
        raise SystemExit('board is armed; refusing')
    cur = read_all(m)
    first = [k for k in FIRST if k in tgt and k in cur and raw(cur[k][0]) != raw(tgt[k][0])]
    for k in first:
        ok = set_one(m, k, *tgt[k])
        print('set', k, shown(*cur[k]), '->', shown(*tgt[k]), 'ok' if ok else 'FAILED')
        if not ok:
            raise SystemExit('could not set ' + k)
    if first:
        m, hb = reboot(m)
        cur = read_all(m)
    diff, only_cur, only_tgt = differing(cur, tgt)
    failed = []
    for k in diff:
        if not set_one(m, k, *tgt[k]):
            failed.append(k)
    print('wrote', len(diff) - len(failed), 'parameters; failed:', failed)
    for ov in overrides:
        k, v = ov.split('=')
        t = cur[k][1]
        val = struct.unpack('<f', struct.pack('<i', int(v)))[0] if t in (1, 2, 3, 4, 5, 6) else float(v)
        print('override', k, '=', v, 'ok' if set_one(m, k, val, t) else 'FAILED')
    m, hb = reboot(m)
    cur = read_all(m)
    diff, only_cur, only_tgt = differing(cur, tgt)
    print('after reboot: differing from target', len(diff), diff[:40])
    print('only on board', len(only_cur), only_cur[:15], '| only in target', len(only_tgt), only_tgt[:15])
    for k in ('SYS_AUTOSTART', 'SYS_HITL', 'COM_RC_IN_MODE', 'CBRK_BUZZER', 'GF_MAX_HOR_DIST', 'GF_MAX_VER_DIST'):
        if k in cur:
            print(' ', k, shown(*cur[k]))
    return cur


def main():
    cmd = sys.argv[1]
    if cmd == 'dump':
        m, hb = connect()
        p = read_all(m)
        save(p, sys.argv[2])
        print('saved', len(p), 'parameters ->', sys.argv[2], '| armed', bool(hb.base_mode & 128))
    elif cmd == 'diff':
        a, b = load(sys.argv[2]), load(sys.argv[3])
        d, oa, ob = differing(a, b)
        print('differing', len(d))
        for k in d:
            print(' ', k, shown(*a[k]), '->', shown(*b[k]))
        print('only in first', len(oa), oa[:30])
        print('only in second', len(ob), ob[:30])
    elif cmd == 'apply':
        cur = apply(sys.argv[2], sys.argv[3:])
        save(cur, sys.argv[2] + '.readback')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
