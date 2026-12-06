#!/usr/bin/env python3
"""Markdown table of evaluate_replay.py outputs. Usage: summarize_runs.py EVAL.json ..."""
import json
import os
import sys


def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def f(x, fmt='{:.2f}'):
    return '-' if x is None else fmt.format(x)


def main():
    print('| run | env | N | CS | RTF | horizon s | J exec/plan | final cov plan/exec | '
          'motion from depart s (med/p95) | ack lag s (med) | motion lag s (med) | '
          'min sep m mission (all) | airborne coll. | track err m (med/p95/max) | EKF err m (med/p95) | '
          'energy Wh/UAV (mean) |')
    print('|' + '---|' * 16)
    for p in sys.argv[1:]:
        d = json.load(open(p))
        e = [b['model_energy_wh'] for b in d['battery']]
        print(f"| {os.path.basename(p).replace('_eval.json', '')} | {d['env']} | {d['n_vehicles']} | "
              f"{d['clock_speed']:g} | {f(d['real_time_factor_mission'])} | {d['evaluated_s']:.0f} | "
              f"{f(d['coverage_ratio_exec_over_plan'], '{:.3f}')} | "
              f"{d['coverage_final_planned']:.1f} / {d['coverage_final_executed']:.1f} | "
              f"{f(g(d, 'latency', 'motion_from_depart_s', 'median'))} / "
              f"{f(g(d, 'latency', 'motion_from_depart_s', 'p95'))} | "
              f"{f(g(d, 'latency', 'ack_lag_s', 'median'))} | "
              f"{f(g(d, 'latency', 'motion_lag_s', 'median'))} | "
              f"{f(d['min_separation_3d_m']['value'])} "
              f"({f((d.get('min_separation_3d_m_all_phases') or {}).get('value'))}) | "
              f"{len(d['collisions_airborne'])} | "
              f"{f(g(d, 'tracking_err_m', 'median'))} / {f(g(d, 'tracking_err_m', 'p95'))} / "
              f"{f(g(d, 'tracking_err_m', 'max'))} | "
              f"{f(g(d, 'ekf_err_m', 'median'))} / {f(g(d, 'ekf_err_m', 'p95'))} | "
              f"{sum(e) / len(e):.1f} |")


if __name__ == '__main__':
    main()
