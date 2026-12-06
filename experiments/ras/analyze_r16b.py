"""R16b: R16 re-flown with immediate exit (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md, section R16b).
Primary: UAV-s inside declared no-fly zones (mission phase), R16b vs R16, paired over the 20 flights (two-sided
Wilcoxon), with medians per arm. Also the safety criterion and the WS-R vs WS comparison of J_exec as in R16."""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon


def _ev(base, tag):
    return json.load(open(os.path.join(base, 'evals', tag + '_eval.json')))


def r16b(out, base_b, base_a):
    src = [os.path.relpath(base_b), os.path.relpath(base_a)]
    pa, pb, byarm = [], [], {'ws': ([], []), 'wsr': ([], [])}
    J = {}
    fl = []
    for m in range(60, 70):
        for arm in ('ws', 'wsr'):
            fb = os.path.join(base_b, 'evals', f'r16b_m{m}_{arm}_eval.json')
            if not os.path.exists(fb):
                continue
            eb, ea = _ev(base_b, f'r16b_m{m}_{arm}'), _ev(base_a, f'r16_m{m}_{arm}')
            nb = float(eb['nfz_executed']['uav_s_by_phase'].get('mission', 0.0))
            na = float(ea['nfz_executed']['uav_s_by_phase'].get('mission', 0.0))
            pa.append(na)
            pb.append(nb)
            byarm[arm][0].append(na)
            byarm[arm][1].append(nb)
            J[(m, arm)] = eb['J_executed']
            fl.append(eb)
    d = np.array(pb) - np.array(pa)
    out.macro('r16b:n_flights', str(len(fl)), src)
    out.macro('r16b:nfz:med:before', float(np.median(pa)), src, '{:.0f}')
    out.macro('r16b:nfz:med:after', float(np.median(pb)), src, '{:.0f}')
    out.macro('r16b:nfz:lower', str(int((d < 0).sum())), src)
    out.macro('r16b:nfz:p', f'{wilcoxon(d).pvalue:.3f}', src)
    for arm, (a, b) in byarm.items():
        out.macro(f'r16b:nfz:{arm}:before', float(np.median(a)), src, '{:.0f}')
        out.macro(f'r16b:nfz:{arm}:after', float(np.median(b)), src, '{:.0f}')
    out.macro('r16b:sep_min', float(min(e['min_separation_3d_m_all_phases']['value'] for e in fl)), src, '{:.1f}')
    out.macro('r16b:coll', str(sum(len(e['collisions_airborne']) for e in fl)), src)
    out.macro('r16b:ratio_min', float(min(e['coverage_ratio_exec_over_plan'] for e in fl)), src, '{:.3f}')
    out.macro('r16b:ratio_max', float(max(e['coverage_ratio_exec_over_plan'] for e in fl)), src, '{:.3f}')
    pairs = [m for m in range(60, 70) if (m, 'ws') in J and (m, 'wsr') in J]
    dj = np.array([J[(m, 'wsr')] - J[(m, 'ws')] for m in pairs])
    out.macro('r16b:wsr_better', str(int((dj > 0).sum())), src)
    out.macro('r16b:n_pairs', str(len(pairs)), src)
    out.macro('r16b:J:p', f'{wilcoxon(dj).pvalue:.3f}', src)
