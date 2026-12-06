#!/usr/bin/env python3
"""
Machine-readable summary of the RAS SITL campaign (R6): one object per flight, read
by experiments/ras/analyze.py (r6).

Usage: write_ras_summary.py OUT.json --replays DIR --evals EVAL.json ... [--note TEXT] [--wind '4 2 0']
The replay of flight TAG is DIR/TAG.json (make_replay.py e3-sitl output with the
mission loop's events, dispatches and verifier verdicts).
"""
import argparse
import json
import os
import subprocess

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--replays', required=True)
    ap.add_argument('--evals', nargs='+', required=True)
    ap.add_argument('--note', default='')
    ap.add_argument('--wind', default='')
    a = ap.parse_args()
    flights = []
    for p in a.evals:
        d = json.load(open(p))
        tag = os.path.basename(p).replace('_eval.json', '')
        rep = json.load(open(os.path.join(a.replays, tag + '.json')))
        ev = [e for e in rep.get('events', []) if e.get('truth', {}).get('kind', 'none') != 'none'
              and not e.get('family', '').startswith('link')]
        disp = [x for x in rep['dispatches'] if x.get('source') == 'gcs']
        rounds = sorted({round(x.get('t_dep', x['t']), 3) for x in disp})
        solve = [e['solve_s'] for e in ev if e.get('solve_s')]
        e2d = []
        for e in ev:
            if e.get('verdict', {}).get('accepted') and e.get('delivered'):
                e2d.append(float(e.get('reason_s', 0.0)) + float(e.get('solve_s', 0.0)))
        v = rep.get('verifier') or {}
        lat = d['latency']
        energy = [b['model_energy_wh'] for b in d['battery']]
        nfz = d.get('nfz_executed') or {}
        flights.append({
            'flight': tag, 'env': d['env'], 'mission': d['scenario']['idx'],
            'n_uavs': d['n_vehicles'], 'scenario': d['scenario'], 'clock_speed': d['clock_speed'],
            'real_time_factor': d['real_time_factor_mission'], 'horizon_s': d['horizon_s'],
            'policy': rep.get('policy'), 'code_commit': rep.get('code_commit'),
            'n_events': len(ev), 'n_replans': len(rounds), 'n_dispatches': len(disp),
            'events': [{'t': e['t'], 'family': e.get('family'), 'kind': e['truth']['kind'],
                        'solve_s': e.get('solve_s'), 'accepted': (e.get('verdict') or {}).get('accepted'),
                        'evacuated': (e.get('verdict') or {}).get('evacuated', False),
                        'kept_incumbent': (e.get('verdict') or {}).get('kept_incumbent', False),
                        'reasons': (e.get('verdict') or {}).get('reasons')} for e in ev],
            'arm': 'wsr' if 'ws_repair=True' in str(rep.get('policy')) else 'ws',
            'max_tracking_err_m': d['tracking_err_m']['max'],
            'J_planned': d['J_planned'], 'J_executed': d['J_executed'],
            'J_mission_loop': d.get('J_mission_loop'),
            'coverage_ratio_exec_over_plan': d['coverage_ratio_exec_over_plan'],
            'min_separation_3d_m_mission': (d.get('min_separation_3d_m') or {}).get('value'),
            'min_separation_3d_m_all_phases': (d.get('min_separation_3d_m_all_phases') or {}).get('value'),
            'min_separation_3d_m_by_phase': {k: (x or {}).get('value') for k, x in
                                             (d.get('min_separation_3d_m_by_phase') or {}).items()},
            'reference_separation_replan_min_m': (d.get('reference_separation_replan_rounds') or {}).get('min_m'),
            'tracking_err_median_m': d['tracking_err_m']['median'],
            'tracking_err_p95_m': d['tracking_err_m']['p95'],
            'tracking_err_max_m': d['tracking_err_m']['max'],
            'ekf_err_p95_m': d['ekf_err_m']['p95'],
            'vertical_deviation_m': d.get('vertical_deviation'),
            'dispatch_to_motion_median_s': (lat.get('motion_from_dispatch_s') or {}).get('median'),
            'dispatch_to_motion_p95_s': (lat.get('motion_from_dispatch_s') or {}).get('p95'),
            'depart_to_motion_median_s': (lat.get('motion_from_depart_s') or {}).get('median'),
            'ack_lag_median_s': (lat.get('ack_lag_s') or {}).get('median'),
            'motion_lag_median_s': (lat.get('motion_lag_s') or {}).get('median'),
            'solve_s_median': float(np.median(solve)) if solve else None,
            'solve_s_max': float(max(solve)) if solve else None,
            'event_to_dispatch_median_s': float(np.median(e2d)) if e2d else None,
            'event_to_dispatch_max_s': float(max(e2d)) if e2d else None,
            'verifier_checked': v.get('checked'), 'verifier_rejected': v.get('rejected'),
            'verifier_rejections': v.get('rejections'),
            'airborne_collisions': len(d['collisions_airborne']),
            'airborne_collisions_mission': sum(1 for c in d['collisions_airborne']
                                               if c.get('status') not in ('takeoff', 'landing')),
            'airborne_collisions_takeoff_landing': [
                {k: c.get(k) for k in ('uav', 'object', 'agl_m', 'status')}
                for c in d['collisions_airborne'] if c.get('status') in ('takeoff', 'landing')],
            'ground_contacts': d['collisions_ground_contact'] if isinstance(d['collisions_ground_contact'], int) else len(d['collisions_ground_contact']),
            'nfz_entries': len(nfz.get('entered_active_zone', []) or []),
            'nfz_uav_s_mission': (nfz.get('uav_s_by_phase') or {}).get('mission'),
            'energy_wh_per_uav': float(np.mean(energy)),
            'energy_wh_per_uav_list': energy,
            'all_landed': all(s.get('landed', s.get('landed_state') == 1) if isinstance(s, dict) else True
                              for s in (d.get('final_status') or [])),
            'final_status': d.get('final_status'), 'statustext_warnings': d.get('statustext_warnings'),
            'wind_ned': d.get('wind_ned'),
        })
    try:
        host = subprocess.check_output(['hostname'], text=True).strip()
    except Exception:
        host = ''
    with open(a.out, 'w') as f:
        json.dump({'note': a.note, 'wind': a.wind, 'host': host,
                   'code_commit': flights[0]['code_commit'] if flights else None,
                   'flights': flights}, f, indent=1)
    print(f'{a.out}: {len(flights)} flights')


if __name__ == '__main__':
    main()
