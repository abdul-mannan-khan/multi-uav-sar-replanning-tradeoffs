"""R16 ten-pair SITL campaign, WS vs WS-R (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md).

Primary: mission-integrated executed coverage J_exec, WS-R vs WS over the pairs: two-sided Wilcoxon signed-rank,
rank-biserial effect size, median paired difference with a bootstrap 95 % CI. Secondary (per pair, medians, no
tests): UAV-s in declared no-fly zones (mission phase), planned transit distance, rejected replans,
J_exec/J_plan, tracking error p95. Safety: minimum 3-D separation of airborne UAVs >= 10 m."""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon


def _transit_km(replay):
    last, tot = {}, 0.0
    for d in sorted(replay['dispatches'], key=lambda x: x['t']):
        g = np.array(d['goal'][:2], float)
        if d['uav'] in last and d.get('source') != 'initial':
            tot += float(np.linalg.norm(g - last[d['uav']]))
        last[d['uav']] = g
    return tot / 1000.0


def r16(out, base):
    ev = {}
    for f in sorted(glob.glob(os.path.join(base, 'evals', 'r16_m*_eval.json'))):
        tag = os.path.basename(f)[:-10]
        m, arm = int(tag.split('_')[1][1:]), tag.split('_')[2]
        ev[(m, arm)] = (json.load(open(f)), json.load(open(os.path.join(base, 'replays', tag + '.json'))))
    src = [os.path.relpath(base)]
    pairs = sorted(m for m in {k[0] for k in ev} if (m, 'ws') in ev and (m, 'wsr') in ev)
    wind = {0: '0', 1: '4.5', 2: '8.9'}
    lines = [r'\begin{tabular}{llcccccc}', r'\toprule',
             r'Mission (wind) & Arm & $J_{\mathrm{exec}}$ & $J_{\mathrm{exec}}/J_{\mathrm{plan}}$ & NFZ (UAV$\cdot$s) & '
             r'Transit (km) & Rejected & Min sep.\ (m)\\', r'\midrule']
    J, nfz, km = {}, {}, {}
    for m in pairs:
        for arm in ('ws', 'wsr'):
            e, rep = ev[(m, arm)]
            J[(m, arm)] = e['J_executed']
            nfz[(m, arm)] = float(e['nfz_executed']['uav_s_by_phase'].get('mission', 0.0))
            km[(m, arm)] = _transit_km(rep)
            lines.append(f"{m} ({wind[m % 3]}\\,m/s) & {'WS-R' if arm == 'wsr' else 'WS'} & {e['J_executed'] / 1000:.1f}k & "
                         f"{e['coverage_ratio_exec_over_plan']:.3f} & {nfz[(m, arm)]:.0f} & {km[(m, arm)]:.2f} & "
                         f"{e['verifier']['rejected']} & {e['min_separation_3d_m_all_phases']['value']:.1f}" + r'\\')
        if m != pairs[-1]:
            lines.append(r'\addlinespace[1pt]')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r16_sitl', '\n'.join(lines), src, 'R16 paired SITL flights (WS vs WS-R), 8 UAVs')
    d = np.array([J[(m, 'wsr')] - J[(m, 'ws')] for m in pairs])
    rel = np.array([100 * (J[(m, 'wsr')] / J[(m, 'ws')] - 1) for m in pairs])
    res = wilcoxon(d)
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    rb = float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())
    rng = np.random.default_rng(0)
    boot = [np.median(rel[rng.integers(0, len(rel), len(rel))]) for _ in range(10000)]
    out.macro('r16:n_pairs', str(len(pairs)), src)
    out.macro('r16:n_flights', str(2 * len(pairs)), src)
    out.macro('r16:wsr_better', str(int((d > 0).sum())), src)
    out.macro('r16:p', f'{res.pvalue:.3f}', src)
    out.macro('r16:rb', rb, src, '{:+.2f}')
    out.macro('r16:rel_med', float(np.median(rel)), src, '{:+.1f}')
    out.macro('r16:rel_lo', float(np.percentile(boot, 2.5)), src, '{:+.1f}')
    out.macro('r16:rel_hi', float(np.percentile(boot, 97.5)), src, '{:+.1f}')
    for arm in ('ws', 'wsr'):
        out.macro(f'r16:nfz_med:{arm}', float(np.median([nfz[(m, arm)] for m in pairs])), src, '{:.0f}')
        out.macro(f'r16:km_med:{arm}', float(np.median([km[(m, arm)] for m in pairs])), src, '{:.2f}')
    out.macro('r16:nfz_lower_wsr', str(sum(1 for m in pairs if nfz[(m, 'wsr')] < nfz[(m, 'ws')])), src)
    fl = [ev[k][0] for k in ev]
    out.macro('r16:sep_min', float(min(e['min_separation_3d_m_all_phases']['value'] for e in fl)), src, '{:.1f}')
    out.macro('r16:sep_ok', str(sum(1 for e in fl if e['min_separation_ge_10m'])), src)
    out.macro('r16:coll', str(sum(len(e['collisions_airborne']) for e in fl)), src)
    out.macro('r16:ratio_min', float(min(e['coverage_ratio_exec_over_plan'] for e in fl)), src, '{:.3f}')
    out.macro('r16:ratio_max', float(max(e['coverage_ratio_exec_over_plan'] for e in fl)), src, '{:.3f}')
    out.macro('r16:trk_p95_max', float(max(e['tracking_err_m']['p95'] for e in fl)), src, '{:.1f}')
    out.macro('r16:trk_max', float(max(e['tracking_err_m']['max'] for e in fl)), src, '{:.1f}')
