"""R15 connected coverage (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md): macros r15:* and table tab_r15.

Scenario-level values: median over seeds, then (replanning) the mean over the seven change types of a scenario.
Tests: two-sided Wilcoxon signed-rank on scenario values, Holm-adjusted within each family
(initial: best population method vs connected greedy + LS over the six settings; replanning: DE WS-R vs
connected greedy re-placement over the six settings)."""
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

INIT = ['connected greedy', 'connected greedy+LS', 'DE', 'CFDE', 'CMA-ES']
POP = ['DE', 'CFDE', 'CMA-ES']
REP = ['do nothing', 'repair only', 'DE WS-R', 'CMA-ES WS-R', 'connected greedy re-placement', 'DE scratch 4000']
SLUG = {'connected greedy': 'cg', 'connected greedy+LS': 'cgls', 'DE': 'de', 'CFDE': 'cfde', 'CMA-ES': 'cma',
        'do nothing': 'none', 'repair only': 'rep', 'DE WS-R': 'dewsr', 'CMA-ES WS-R': 'cmawsr',
        'connected greedy re-placement': 'cgre', 'DE scratch 4000': 'descratch'}


def _load(path):
    rows = [json.loads(line) for line in open(path)]
    return [r for r in rows if not r.get('_meta') and 'method' in r]


def _scen(rows, methods, key, by_change):
    """{(n, rc): {method: {scenario: value}}}."""
    d = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r['method'] in methods:
            d[(r['n_uavs'], r['rc_frac'])][r['method']][(r['scenario'], r.get('change'))].append(float(r[key]))
    out = {}
    for g, per in d.items():
        out[g] = {}
        for m, vals in per.items():
            s = defaultdict(list)
            for (sc, _c), v in vals.items():
                s[sc].append(float(np.median(v)))
            out[g][m] = {sc: float(np.mean(v)) for sc, v in s.items()}
    return out


def _holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def _pfmt(p):
    return '<10^{-4}' if p < 1e-4 else f'{p:.4f}'


def r15(out, init_path, rep_path):
    ini, rep = _load(init_path), _load(rep_path)
    src = [init_path, rep_path]
    cov_i = _scen(ini, INIT, 'conn_pct', False)
    cov_r = _scen(rep, REP, 'conn_pct', True)
    dist_r = _scen(rep, REP, 'dist_sum_m', True)
    conn_i = _scen(ini, INIT, 'all_connected', False)
    groups = sorted(cov_i)
    fam_i, fam_r = [], []
    for g in groups:
        n, rc = g
        tag = f'N{n}:rc{int(round(rc * 100))}'
        for m in INIT:
            out.macro(f'r15:init:{SLUG[m]}:{tag}', float(np.mean(list(cov_i[g][m].values()))), src, '{:.1f}')
            out.macro(f'r15:conn:{SLUG[m]}:{tag}', 100 * float(np.mean(list(conn_i[g][m].values()))), src, '{:.0f}')
        best = max(POP, key=lambda m: np.mean(list(cov_i[g][m].values())))
        k = sorted(cov_i[g]['connected greedy+LS'])
        a = np.array([cov_i[g][best][s] for s in k])
        b = np.array([cov_i[g]['connected greedy+LS'][s] for s in k])
        fam_i.append((tag, best, float(np.mean(a - b)), float(wilcoxon(a, b).pvalue)))
        for m in REP:
            out.macro(f'r15:rep:{SLUG[m]}:{tag}', float(np.mean(list(cov_r[g][m].values()))), src, '{:.1f}')
            out.macro(f'r15:dist:{SLUG[m]}:{tag}', float(np.mean(list(dist_r[g][m].values()))) / 1000, src, '{:.2f}')
        k = sorted(cov_r[g]['DE WS-R'])
        a = np.array([cov_r[g]['DE WS-R'][s] for s in k])
        b = np.array([cov_r[g]['connected greedy re-placement'][s] for s in k])
        fam_r.append((tag, float(np.mean(a - b)), float(wilcoxon(a, b).pvalue)))
        da = np.array([dist_r[g]['DE WS-R'][s] for s in k])
        db = np.array([dist_r[g]['connected greedy re-placement'][s] for s in k])
        out.macro(f'r15:distratio:{tag}', float(np.mean(db) / max(np.mean(da), 1e-9)), src, '{:.1f}')
    for (tag, best, dm, _p), pa in zip(fam_i, _holm([f[3] for f in fam_i])):
        out.macro(f'r15:init:best:{tag}', {'DE': 'DE', 'CFDE': 'CFDE', 'CMA-ES': 'CMA-ES'}[best], src)
        out.macro(f'r15:init:diff:{tag}', dm, src, '{:+.1f}')
        out.macro(f'r15:init:diff:{tag}:abs', abs(dm), src, '{:.1f}')
        out.macro(f'r15:init:p:{tag}', _pfmt(pa), src)
    for (tag, dm, _p), pa in zip(fam_r, _holm([f[2] for f in fam_r])):
        out.macro(f'r15:rep:diff:{tag}', dm, src, '{:+.1f}')
        out.macro(f'r15:rep:diff:{tag}:abs', abs(dm), src, '{:.1f}')
        out.macro(f'r15:rep:p:{tag}', _pfmt(pa), src)
    out.macro('r15:init:pmax', _pfmt(max(_holm([f[3] for f in fam_i]))), src)
    out.macro('r15:rep:pmax', _pfmt(max(_holm([f[2] for f in fam_r]))), src)
    rng = [f[1] for f in fam_r]
    out.macro('r15:rep:diff:min', abs(max(rng)), src, '{:.1f}')
    out.macro('r15:rep:diff:max', abs(min(rng)), src, '{:.1f}')
    ratios = []
    for g in groups:
        k = sorted(dist_r[g]['DE WS-R'])
        ratios.append(np.mean([dist_r[g]['connected greedy re-placement'][s] for s in k])
                      / max(np.mean([dist_r[g]['DE WS-R'][s] for s in k]), 1e-9))
    out.macro('r15:distratio:min', float(min(ratios)), src, '{:.1f}')
    out.macro('r15:distratio:max', float(max(ratios)), src, '{:.1f}')
    out.macro('r15:n_scen', str(len(cov_i[groups[0]]['DE'])), src)
    # table: rows = settings; initial (CG+LS, best pop) and replanning (coverage, distance) for WS-R and CG re-placement
    lines = [r'\begin{tabular}{lcccccccc}', r'\toprule',
             r' & & \multicolumn{3}{c}{Initial deployment (\%)} & \multicolumn{4}{c}{Replanning: coverage (\%) / distance (km)}\\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-9}',
             r' & & & & & \multicolumn{2}{c}{DE WS-R} & \multicolumn{2}{c}{Conn.\ greedy re-pl.}\\',
             r'\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
             r'$N$ & $R_c$ & Conn.\ greedy + LS & CFDE & CMA-ES & cov. & km & cov. & km\\',
             r'\midrule']
    for g in groups:
        n, rc = g
        tag = f'N{n}:rc{int(round(rc * 100))}'

        lines.append(f'{n} & {rc:.2f}$L$ & ' + ' & '.join([
            f"{np.mean(list(cov_i[g]['connected greedy+LS'].values())):.1f}",
            f"{np.mean(list(cov_i[g]['CFDE'].values())):.1f}",
            f"{np.mean(list(cov_i[g]['CMA-ES'].values())):.1f}",
            f"{np.mean(list(cov_r[g]['DE WS-R'].values())):.1f}",
            f"{np.mean(list(dist_r[g]['DE WS-R'].values())) / 1000:.2f}",
            f"{np.mean(list(cov_r[g]['connected greedy re-placement'].values())):.1f}",
            f"{np.mean(list(dist_r[g]['connected greedy re-placement'].values())) / 1000:.2f}"]) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r15', '\n'.join(lines), src, 'R15 connected coverage: initial deployment and replanning')
