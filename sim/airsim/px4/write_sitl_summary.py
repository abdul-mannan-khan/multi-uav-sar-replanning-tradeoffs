#!/usr/bin/env python3
"""
Machine-readable summary of terrain-consistent E3 SITL flights.

Usage: write_sitl_summary.py OUT.json EVAL.json ... [--note TEXT]
One object per flight: env, mission, clock speed, coverage, separation, tracking,
latency, collisions, mission-loop verifier outcome (from the replay), code note.
"""
import argparse
import json
import os


def classify(rejections):
    dec = [r for r in rejections if any('deconflict' in x for x in (r.get('reasons') or []))]
    dnh = [r for r in rejections if any('incumbent' in x for x in (r.get('reasons') or []))]
    other = [r for r in rejections if r not in dec and r not in dnh]
    return len(dec), len(dnh), len(other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('evals', nargs='+')
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    flights = []
    for p in a.evals:
        d = json.load(open(p))
        v = d.get('verifier') or {}
        dec, dnh, other = classify(v.get('rejections', []))
        lat = d['latency']
        flights.append({
            'flight': os.path.basename(p).replace('_eval.json', ''),
            'env': d['env'], 'mission': d['scenario']['idx'], 'n_uavs': d['n_vehicles'],
            'scenario': d['scenario'], 'clock_speed': d['clock_speed'],
            'real_time_factor': d['real_time_factor_mission'], 'horizon_s': d['horizon_s'],
            'J_planned': d['J_planned'], 'J_executed': d['J_executed'],
            'J_mission_loop': d.get('J_mission_loop'),
            'coverage_ratio_exec_over_plan': d['coverage_ratio_exec_over_plan'],
            'min_separation_3d_m_mission': d['min_separation_3d_m'],
            'min_separation_ge_10m': d.get('min_separation_ge_10m'),
            'min_separation_3d_m_all_phases': d.get('min_separation_3d_m_all_phases'),
            'min_separation_3d_m_by_phase': {k: (v or {}).get('value') for k, v in
                                             (d.get('min_separation_3d_m_by_phase') or {}).items()},
            'min_separation_ge_10m_all_phases': (
                d.get('min_separation_3d_m_all_phases', {}).get('value') is not None
                and d['min_separation_3d_m_all_phases']['value'] >= 10.0),
            'vertical_deviation_m': d.get('vertical_deviation'),
            'agent': d.get('agent'), 'wind_ned': d.get('wind_ned'),
            'n_dispatches': d.get('n_dispatches'),
            'code_commit': d.get('code_commit'),
            'held_events': d.get('held_events'), 'held_event_times': d.get('held_event_times'),
            'operator_queries_loop': d.get('operator_queries_loop'),
            'operator_answers': d.get('operator_answers'),
            'xcheck_agreement': d.get('xcheck_agreement'),
            'true_violations_loop': d.get('true_violations_loop'),
            'nfz_executed': d.get('nfz_executed'),
            'nfz_uav_s_executed_mission': (d.get('nfz_executed') or {}).get(
                'uav_s_by_phase', {}).get('mission'),
            'entered_true_nfz': (d.get('nfz_executed') or {}).get('entered_true_nfz'),
            'nfz_entered_by_cause': (d.get('nfz_executed') or {}).get('entered_by_cause'),
            'nfz_caught_by_popup': len((d.get('nfz_executed') or {}).get('caught_by_popup', [])),
            'nfz_planned_uav_s_mission': (d.get('nfz_executed') or {}).get('planned_uav_s_mission'),
            'nfz_categories': (d.get('nfz_executed') or {}).get('categories'),
            'return_schedules': d.get('return_schedules'),
            'reference_separation': d.get('reference_separation'),
            'reference_separation_replan_min_m': (d.get('reference_separation_replan_rounds')
                                                  or {}).get('min_m'),
            'reference_separation_replan_rounds': d.get('reference_separation_replan_rounds'),
            'min_separation_3d_m_by_activity': {k: (v or {}).get('value') for k, v in
                                                (d.get('min_separation_3d_m_by_activity')
                                                 or {}).items()},
            'J_mission_loop_over_J_planned': (round(d['J_mission_loop'] / d['J_planned'], 4)
                                              if d.get('J_mission_loop') else None),
            'tracking_err_m': d['tracking_err_m'], 'ekf_err_m': d['ekf_err_m'],
            'latency_dispatch_to_motion_s': lat.get('motion_from_dispatch_s'),
            'latency_depart_to_motion_s': lat.get('motion_from_depart_s'),
            'ack_lag_s': lat.get('ack_lag_s'), 'motion_lag_s': lat.get('motion_lag_s'),
            'collisions_airborne': d['collisions_airborne'],
            'collisions_ground_contact': d['collisions_ground_contact'],
            'verifier_checked': v.get('checked'), 'plans_not_dispatched': v.get('rejected'),
            'verifier_rejections_deconfliction': dec, 'do_no_harm_rejections': dnh,
            'other_rejections': other,
            'constraint_violation_samples': d['constraint_violation_samples'],
            'model_energy_wh_per_uav': [b['model_energy_wh'] for b in d['battery']],
            'final_status': d['final_status'], 'statustext_warnings': d['statustext_warnings'],
        })
    with open(a.out, 'w') as f:
        json.dump({'note': a.note, 'flights': flights}, f, indent=1)
    print(f'{a.out}: {len(flights)} flights')


if __name__ == '__main__':
    main()
