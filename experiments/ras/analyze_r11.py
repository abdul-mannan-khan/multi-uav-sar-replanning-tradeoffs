"""
Analysis of the round-2 revision experiments R11 (replan / sequence / anytime), R12 (SITL, recommended
pipeline) and R7c (embedded timing). Called from analyze.py; writes through its Out object.

Conventions (stated in the manuscript):
  * one normaliser per scenario: the Nemhauser bound on the fixed 50x50x16 lattice evaluated at the
    greedy deployment of that scenario (for replanning: of the changed scenario);
  * effective coverage: UAVs inside a declared no-fly zone contribute nothing;
  * unit of analysis: the base scenario (median over seeds first, then mean over incumbents and change
    types of that scenario); Wilcoxon signed-rank, Holm within the family named in the macro prefix,
    matched-pairs rank-biserial r, bootstrap 95 % CI of the mean paired difference, TOST (1 point).
"""
from collections import defaultdict

import numpy as np

from analyze import _META, boot_ci, holm, load, pfmt, rank_biserial, tost, wilcoxon

RP_ORDER = ['do nothing', 'repair only', 'es11-wsr', 'de-wsr', 'cmaes-wsr', 'greedy re-placement',
            'greedy+de-wsr', 'de restart 4000', 'RCG 120', 'RCG 360', 'RCG inf']
RP_NAME = {'do nothing': 'Do nothing', 'repair only': 'Repair only', 'es11-wsr': '(1+1)-ES WS-R',
           'de-wsr': 'DE WS-R', 'cmaes-wsr': 'CMA-ES WS-R', 'greedy re-placement': 'Greedy re-placement',
           'greedy+de-wsr': 'Greedy + DE WS-R', 'de restart 4000': 'DE from scratch (4000)',
           'RCG 120': 'RCG, reach 120\\,m', 'RCG 360': 'RCG, reach 360\\,m', 'RCG inf': 'RCG, unbounded'}


def slug(m):
    return m.lower().replace(' ', '').replace('+', 'p').replace('-', '').replace('(', '').replace(')', '')


# ================================================================ replan
def r11_replan(out, path):
    src, rows = load(path)
    for inc, tag in (('greedy', 'g'), ('de', 'd'), (None, 'all')):
        sub = [r for r in rows if inc is None or r.get('incumbent') == inc]
        _replan_block(out, src, sub, tag)


def _replan_block(out, src, rows, tag):
    cfg = _META[src]['config']
    ub = {(r['scenario'], r['n_uavs'], r['incumbent'], r['change']): r['upper_bound'] for r in rows if r.get('bound')}
    runs = [r for r in rows if not r.get('bound')]
    for r in runs:
        u = ub[(r['scenario'], r['n_uavs'], r['incumbent'], r['change'])]
        r['pct'] = 100 * r['eff'] / u
        r['ipct'] = 100 * r['int_eff_300s'] / u
        r['km'] = r['dist_sum_m'] / 1000
    ns = sorted({r['n_uavs'] for r in runs})
    changes = list(cfg['changes'])
    out.macro('r11r'+tag+':seeds', str(cfg['seeds']), src)
    out.macro('r11r'+tag+':n_scen', str(len({r['scenario'] for r in runs})), src)
    out.macro('r11r'+tag+':n_changes', str(len(changes)), src)

    def cell(meth, n, key, change=None):
        """base scenario -> mean over (incumbent, change) of the median over seeds."""
        d = defaultdict(list)
        for r in runs:
            if r['method'] == meth and r['n_uavs'] == n and (change is None or r['change'] == change):
                d[(r['scenario'], r['incumbent'], r['change'])].append(r[key])
        per = defaultdict(list)
        for (s, _, _), v in d.items():
            per[s].append(float(np.median(v)))
        return {s: float(np.mean(v)) for s, v in per.items()}

    def mean(d):
        return float(np.mean(list(d.values()))) if d else float('nan')

    # main table: per N, final effective %, integrated %, km, completion, solve time, admissible
    lines = [r'\begin{tabular}{l' + 'rrrr' * len(ns) + '}', r'\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
             ' '.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(len(ns))),
             'Method' + ' & Final & 300\\,s & km & s' * len(ns) + r'\\', r'\midrule']
    for m in RP_ORDER:
        cells = []
        for n in ns:
            f, i_, km, t = cell(m, n, 'pct'), cell(m, n, 'ipct'), cell(m, n, 'km'), cell(m, n, 'time_ms')
            adm = cell(m, n, 'feasible')
            for k, v, fm in (('pct', f, '{:.1f}'), ('int', i_, '{:.1f}'), ('km', km, '{:.2f}'),
                             ('t', t, '{:.0f}'), ('adm', adm, '{:.1f}')):
                val = mean(v) * (100 if k == 'adm' else 1) / (1000 if k == 't' else 1)
                out.macro(f'r11r{tag}:{k}:{slug(m)}:N{n}', val, src, '{:.2f}' if k in ('km', 't') else '{:.1f}')
            cmp_ = cell(m, n, 'complete_s')
            out.macro(f'r11r{tag}:complete:{slug(m)}:N{n}', mean(cmp_), src, '{:.0f}')
            cells += [f'{mean(f):.1f}', f'{mean(i_):.1f}', f'{mean(km):.2f}', f'{mean(t) / 1000:.2f}']
        lines.append(RP_NAME[m] + ' & ' + ' & '.join(cells) + r'\\')
        if m in ('repair only', 'de restart 4000'):
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r11_replan_' + tag, '\n'.join(lines), [src],
              'R11 replanning: final and 300 s integrated effective coverage (% of bound), team km, solve time (s), per N')
    # per change type, pooled over N (final %)
    key_m = ['do nothing', 'repair only', 'cmaes-wsr', 'greedy re-placement', 'de restart 4000', 'RCG 360', 'RCG inf']
    cname = {'survivor_near': 'Surv.\\ near', 'survivor_far': 'Surv.\\ far', 'uav_loss_random': 'Loss (rand.)',
             'uav_loss_max': 'Loss (max)', 'double_loss': 'Two lost', 'nfz_on_uav': 'NFZ on UAV',
             'nfz_random': 'NFZ rand.'}
    lines = [r'\begin{tabular}{l' + 'r' * len(changes) + '}', r'\toprule',
             'Method & ' + ' & '.join(cname[c] for c in changes) + r'\\', r'\midrule']
    for m in key_m:
        vals = []
        for c in changes:
            v = [x for n in ns for x in cell(m, n, 'pct', c).values()]
            vals.append(float(np.mean(v)))
            out.macro(f'r11r{tag}:pct:{slug(m)}:{c}', vals[-1], src)
        lines.append(RP_NAME[m] + ' & ' + ' & '.join(f'{v:.1f}' for v in vals) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r11_change_' + tag, '\n'.join(lines), [src], 'R11 final effective coverage per change type, pooled over N')
    # paired tests (per N): family 'rcg'
    pairs = [('RCG 360', 'cmaes-wsr'), ('RCG 360', 'de-wsr'), ('RCG 360', 'repair only'),
             ('RCG 360', 'greedy re-placement'), ('RCG inf', 'greedy re-placement'), ('RCG inf', 'de restart 4000'),
             ('RCG 360', 'de restart 4000'), ('RCG inf', 'RCG 360'), ('greedy re-placement', 'cmaes-wsr')]
    for key in ('pct', 'ipct'):
        tests = []
        for a_, b_ in pairs:
            for n in ns:
                x, y = cell(a_, n, key), cell(b_, n, key)
                ks = sorted(set(x) & set(y))
                xa, ya = [x[k] for k in ks], [y[k] for k in ks]
                tests.append((a_, b_, n, np.array(xa) - np.array(ya), wilcoxon(xa, ya), rank_biserial(xa, ya)))
        adj = holm([t[4] for t in tests])
        for (a_, b_, n, d, p, rb), pa in zip(tests, adj):
            k = f'r11r{tag}:{key}:{slug(a_)}_vs_{slug(b_)}:N{n}'
            out.macro(k, float(np.mean(d)), src, '{:+.1f}')
            out.macro(k + ':p', pfmt(pa), src)
            out.macro(k + ':rb', rb, src, '{:.2f}')
            lo, hi = boot_ci(d)
            out.macro(k + ':ci', f'[{lo:.1f}, {hi:.1f}]', src)
            out.macro(k + ':tost', pfmt(tost(d)), src)
        out.macro(f'r11r{tag}:{key}:ntests', str(len(tests)), src)
    # certified reach bound (lattice score / reach bound) for finite reach
    for m in ('RCG 120', 'RCG 360'):
        for n in ns:
            v = [100 * r['lattice_score'] / r['reach_bound'] for r in runs
                 if r['method'] == m and r['n_uavs'] == n and r.get('reach_bound')]
            out.macro(f'r11r{tag}:cert:{slug(m)}:N{n}', float(np.mean(v)), src)
            out.macro(f'r11r{tag}:certmin:{slug(m)}:N{n}', float(np.min(v)), src)
    # scheduling and layering
    for n in ns:
        for m in ('RCG 360', 'greedy re-placement', 'de restart 4000'):
            v = [r for r in runs if r['method'] == m and r['n_uavs'] == n]
            out.macro(f'r11r{tag}:sched:{slug(m)}:N{n}', 100 * np.mean([r['sched_feasible'] for r in v]), src)
            out.macro(f'r11r{tag}:layer:{slug(m)}:N{n}', 100 * np.mean([r['layered'] for r in v]), src)
    # RCG leaves UAVs unplaced?
    out.macro('r11r'+tag+':unplaced', str(sum(r.get('unplaced', 0) > 0 for r in runs if r['method'].startswith('RCG'))), src)
    out.macro('r11r'+tag+':n_rcg', str(sum(1 for r in runs if r['method'].startswith('RCG'))), src)


# ================================================================ sequence
SQ_NAME = {'do nothing': 'Do nothing', 'de-wsr': 'DE WS-R', 'cmaes-wsr': 'CMA-ES WS-R',
           'greedy re-placement': 'Greedy re-placement', 'RCG 360': 'RCG, reach 360\\,m', 'RCG inf': 'RCG, unbounded'}


def r11_sequence(out, path):
    src, rows = load(path)
    ns = sorted({r['n_uavs'] for r in rows})
    out.macro('r11s:n_scen', str(len({r['scenario'] for r in rows})), src)
    out.macro('r11s:seeds', str(_META[src]['config']['seeds']), src)

    def per(m, n, key='mission_cov'):
        d = defaultdict(list)
        for r in rows:
            if r['method'] == m and r['n_uavs'] == n:
                d[r['scenario']].append(100 * r[key] / r['mass'] if key == 'mission_cov' else r[key])
        return {k: float(np.median(v)) for k, v in d.items()}
    lines = [r'\begin{tabular}{l' + 'rrr' * len(ns) + '}', r'\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
             ' '.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ns))),
             'Method' + ' & \\% mass & rel. & km' * len(ns) + r'\\', r'\midrule']
    for m in SQ_NAME:
        cells = []
        for n in ns:
            v, base, km = per(m, n), per('do nothing', n), per(m, n, 'km')
            mv = float(np.mean(list(v.values())))
            rel = 100 * (mv / float(np.mean(list(base.values()))) - 1)
            out.macro(f'r11s:{slug(m)}:N{n}', mv, src, '{:.2f}')
            out.macro(f'r11s:rel:{slug(m)}:N{n}', rel, src, '{:+.1f}')
            out.macro(f'r11s:km:{slug(m)}:N{n}', float(np.mean(list(km.values()))), src, '{:.1f}')
            cells += [f'{mv:.2f}', f'{rel:+.1f}', f'{float(np.mean(list(km.values()))):.1f}']
        lines.append(SQ_NAME[m] + ' & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r11_seq', '\n'.join(lines), [src], 'R11 sequences: mission-integrated detected mass (%), relative to do nothing, team km')
    tests = []
    for a_, b_ in (('RCG 360', 'greedy re-placement'), ('RCG 360', 'cmaes-wsr'), ('RCG inf', 'greedy re-placement'),
                   ('RCG 360', 'de-wsr')):
        for n in ns:
            x, y = per(a_, n), per(b_, n)
            ks = sorted(set(x) & set(y))
            d = np.array([x[k] - y[k] for k in ks])
            tests.append((a_, b_, n, d, wilcoxon([x[k] for k in ks], [y[k] for k in ks])))
    adj = holm([t[4] for t in tests])
    for (a_, b_, n, d, p), pa in zip(tests, adj):
        k = f'r11s:{slug(a_)}_vs_{slug(b_)}:N{n}'
        out.macro(k, float(np.mean(d)), src, '{:+.2f}')
        out.macro(k + ':p', pfmt(pa), src)
        lo, hi = boot_ci(d)
        out.macro(k + ':ci', f'[{lo:.2f}, {hi:.2f}]', src)
    out.macro('r11s:ntests', str(len(tests)), src)


# ================================================================ anytime
ANY_NAME = {(0, 'de'): 'DE', (1, 'cmaes'): 'CMA-ES', (2, 'sepcma'): 'sep-CMA-ES', (3, 'ipop'): 'IPOP-CMA-ES',
            (4, 'de'): 'DE + repair decoding', (5, 'cmaes'): 'CMA-ES + repair decoding'}
CHECK = [1000, 4000, 10000, 40000, 100000]


def r11_anytime(out, path, greedy_path):
    src, rows = load(path)
    gsrc, grows = load(greedy_path)
    ub = {(r['scenario'], r['n_uavs'], r['area_m']): r['upper_bound'] for r in grows if r.get('bound')}
    gre = {(r['scenario'], r['n_uavs'], r['area_m'], r['algo']): r for r in grows
           if not r.get('bound') and r['algo'] in ('greedy', 'greedy+bca')}
    settings = sorted({(r['n_uavs'], r['area_m']) for r in rows})
    out.macro('r11a:budget', f"{int(_META[src]['config']['budget']):,}".replace(',', '\\,'), src)
    out.macro('r11a:seeds', str(_META[src]['config']['seeds']), src)
    out.macro('r11a:n_scen', str(len({r['scenario'] for r in rows})), src)

    def best_at(tr, e=None, t=None):
        v = 0.0
        for ev, ts, sc in tr:
            if (e is not None and ev <= e) or (t is not None and ts <= t):
                v = sc
        return v
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, len(settings), figsize=(7.2, 3.9), sharey='col')
    cols = plt.get_cmap('tab10')
    lines = [r'\begin{tabular}{ll' + 'r' * (len(CHECK) + 2) + '}', r'\toprule',
             '$N$ & Method & ' + ' & '.join(f'{c:,}'.replace(',', '\\,') for c in CHECK) + r' & Full grid & s\\', r'\midrule']
    for j, (n, a) in enumerate(settings):
        scen = sorted({r['scenario'] for r in rows if r['n_uavs'] == n})
        g = {k: np.mean([100 * gre[(s, n, a, k)]['score'] / ub[(s, n, a)] for s in scen]) for k in ('greedy', 'greedy+bca')}
        gt = {k: np.median([gre[(s, n, a, k)]['time_ms'] / 1000 for s in scen]) for k in ('greedy', 'greedy+bca')}
        for k, lab in (('greedy', 'greedy'), ('greedy+bca', 'greedyls')):
            out.macro(f'r11a:{lab}:N{n}', float(g[k]), gsrc)
            out.macro(f'r11a:{lab}:time:N{n}', float(gt[k]), gsrc, '{:.1f}')
        first = True
        for (mi, algo), lab in ANY_NAME.items():
            sub = [r for r in rows if r['n_uavs'] == n and r['variant'] == mi]
            if not sub:
                continue
            grid_e = np.unique(np.logspace(2, 5, 40).astype(int))
            curve_e, curve_t = [], []
            tmax = max(r['time_ms'] for r in sub) / 1000
            grid_t = np.logspace(-1, np.log10(max(tmax, 1)), 40)
            for e in grid_e:
                curve_e.append(np.mean([np.median([100 * best_at(r['trace'], e=e) / ub[(s, n, a)] for r in sub if r['scenario'] == s]) for s in scen]))
            for t in grid_t:
                curve_t.append(np.mean([np.median([100 * best_at(r['trace'], t=t) / ub[(s, n, a)] for r in sub if r['scenario'] == s]) for s in scen]))
            c = cols(mi)
            axes[0, j].plot(grid_e, curve_e, color=c, lw=1.1, label=lab)
            axes[1, j].plot(grid_t, curve_t, color=c, lw=1.1)
            vals = []
            for e in CHECK:
                v = float(np.mean([np.median([100 * best_at(r['trace'], e=e) / ub[(s, n, a)] for r in sub if r['scenario'] == s]) for s in scen]))
                vals.append(v)
                out.macro(f'r11a:{slug(lab)}:E{e}:N{n}', v, src)
            fin = float(np.mean([np.median([100 * r['score'] / ub[(s, n, a)] if r['feasible'] else 0 for r in sub if r['scenario'] == s]) for s in scen]))
            out.macro(f'r11a:{slug(lab)}:final:N{n}', fin, src)
            ts = float(np.median([r['time_ms'] for r in sub]) / 1000)
            out.macro(f'r11a:{slug(lab)}:time:N{n}', ts, src, '{:.0f}')
            # evaluations needed to reach greedy's value (first crossing of the mean curve), if any
            cross = next((int(e) for e, v in zip(grid_e, curve_e) if v >= g['greedy']), None)
            out.macro(f'r11a:{slug(lab)}:cross:N{n}', f'{cross:,}'.replace(',', '\\,') if cross else 'not reached', src)
            lines.append((f'{n}' if first else '') + f' & {lab} & ' + ' & '.join(f'{v:.1f}' for v in vals) + f' & {fin:.1f} & {ts:.0f}' + r'\\')
            first = False
        lines.append(f' & Greedy & \\multicolumn{{{len(CHECK)}}}{{c}}{{--}} & {g["greedy"]:.1f} & {gt["greedy"]:.1f}' + r'\\')
        lines.append(f' & Greedy + LS & \\multicolumn{{{len(CHECK)}}}{{c}}{{--}} & {g["greedy+bca"]:.1f} & {gt["greedy+bca"]:.1f}' + r'\\')
        if j < len(settings) - 1:
            lines.append(r'\midrule')
        for i, xkey in enumerate(('e', 't')):
            ax = axes[i, j]
            for k, ls in (('greedy', '--'), ('greedy+bca', ':')):
                ax.axhline(g[k], color='k', ls=ls, lw=0.9, label=('Greedy' if k == 'greedy' else 'Greedy + LS') if (i == 0 and j == 0) else None)
            if xkey == 't':
                ax.axvline(gt['greedy'], color='k', ls='--', lw=0.5)
            ax.set_xscale('log')
            ax.tick_params(labelsize=6.5)
            ax.grid(alpha=0.3)
        axes[0, j].set_title(f'$N={n}$ ({a / 1000:.0f} km)', fontsize=8)
        axes[0, j].set_xlabel('evaluations', fontsize=7)
        axes[1, j].set_xlabel('wall time (s)', fontsize=7)
    axes[0, 0].set_ylabel('% of normalizer', fontsize=8)
    axes[1, 0].set_ylabel('% of normalizer', fontsize=8)
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out.figure('fig_r11_anytime', fig, [src, gsrc], 'R11 anytime: best admissible % of bound vs evaluations and wall time')
    plt.close(fig)
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r11_anytime', '\n'.join(lines), [src, gsrc], 'R11 anytime: % of bound at evaluation checkpoints')


# ================================================================ tuned settings (appendix table)
def settings_table(out, sel_path, tune_path, tab='tab_settings'):
    import json
    sel = json.load(open(sel_path))
    tsrc, _ = load(tune_path)
    grid = _META[tsrc]['config']
    name = {'de': 'DE', 'cmaes': 'CMA-ES', 'psoc': 'PSO', 'ga': 'GA', 'ipop': 'IPOP-CMA-ES', 'bipop': 'BIPOP-CMA-ES',
            'lshade': 'L-SHADE', 'es11': '(1+1)-ES'}
    sym = {'pop': 'pop.', 'sigma0': r'$\sigma_0$', 'popmult': 'pop.\\ $\\times$', 'mutation_sigma': r'mut.\ $\sigma$',
           'rho': r'$\eta$', 'sigma': r'$\sigma$', 'F': r'$F_{\mathrm{DE}}$', 'CR': r'$C_r$'}

    def val(v):
        return f'$U({v[0]:g},{v[1]:g})$' if isinstance(v, (list, tuple)) else f'{v:g}'

    def fmt(cfg):
        return ', '.join(f'{sym[k]} {val(v)}' for k, v in cfg.items()) if cfg else 'defaults'

    def gridfmt(g):
        keys = sorted({k for c in g for k in c})
        return '; '.join(f'{sym[k]} $\\in\\{{{", ".join(f"{v:g}" for v in sorted({c[k] for c in g if k in c}))}\\}}$'
                         for k in keys) if keys else '--'
    classes = sorted(sel['initial'], key=int)
    lines = [r'\begin{tabular}{llp{0.33\textwidth}' + 'l' * len(classes) + '}', r'\toprule',
             'Use & Method & Grid & ' + ' & '.join(f'$N{{=}}{c}$' for c in classes) + r'\\', r'\midrule']
    for kind, gkey in (('initial', 'init_grid'), ('replan', 'replan_grid')):
        for algo in sorted(sel[kind][classes[0]], key=lambda a: name[a]):
            lines.append(('Initial' if kind == 'initial' else 'Replan') + f' & {name[algo]} & '
                         + gridfmt(grid[gkey].get(algo, [])) + ' & '
                         + ' & '.join(fmt(sel[kind][c][algo]['cfg']) for c in classes) + r'\\')
        if kind == 'initial':
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table(tab, '\n'.join(lines), [tsrc, sel_path], 'Tuning grids and selected settings per team-size class')
    if tab == 'tab_settings':
        out.macro('tune:classes', ', '.join(classes), tsrc)


# ================================================================ R12 SITL (recommended pipeline, 24 UAVs)
def r12(out, base):
    """base = sim/airsim/px4/results/ras/r12 with A/ and B/ holding, per mission m: <tag>_eval.json,
    <tag>_extra.json and the replay <tag>.json (tag r12_m<m> in A, r12b_m<m> in B)."""
    import json
    import os
    rows = []
    for cfg, pre in (('A', 'r12'), ('B', 'r12b')):
        for m in (20, 21, 22):
            tag = f'{pre}_m{m}'
            fe, fx, fr = (os.path.join(base, cfg, f'{tag}{s}') for s in ('_eval.json', '_extra.json', '.json'))
            if not (os.path.exists(fe) and os.path.exists(fx) and os.path.exists(fr)):
                continue
            e, x, r = json.load(open(fe)), json.load(open(fx)), json.load(open(fr))
            src = os.path.relpath(fe, os.path.dirname(os.path.dirname(os.path.dirname(base))))
            _META.setdefault(src, {'experiment': f'r12_sitl_{cfg}', 'git_commit': e.get('code_commit'),
                                   'started': '', 'host': 'sar-ras-sim2'})
            verd = [ev['verdict'] for ev in r['events'] if 'verdict' in ev]
            rows.append({'cfg': cfg, 'm': m, 'src': src, 'n': e['n_vehicles'],
                         'sep': e['min_separation_3d_m']['value'], 'refsep': e['reference_separation_replan_rounds']['min_m'],
                         'init_ok': r['initial_verdict']['accepted'],
                         'init_delay': max(d['depart'] for d in r['dispatches'] if d.get('source') == 'initial'),
                         'rejected': sum(1 for v in verd if not v.get('accepted') and not v.get('kept_incumbent')),
                         'kept': sum(1 for v in verd if v.get('kept_incumbent')),
                         'layered': sum(1 for v in verd if v.get('layered')) + int(bool(r['initial_verdict'].get('layered'))),
                         'rounds': len(verd), 'ratio': e['coverage_ratio_exec_over_plan'],
                         'ratio_tr': x['coverage_ratio_transit'], 'trk_max': x['tracking']['max_m'],
                         'trk_share': 100 * x['tracking']['share_above_margin'], 'trk_p99': x['tracking']['p99_m'],
                         'nn_p1': x['nn_airborne_m']['p1'], 'coll': len(e['collisions_airborne']),
                         'ground': e['collisions_ground_contact'],
                         'nfz_s': e['nfz_executed']['uav_s_by_phase']['mission'],
                         'wind': float(np.hypot(*x['wind']['steady_ned'][:2])),
                         'gust': float(np.mean(x['wind']['std_ned'][:2])) if x['wind']['std_ned'] else 0.0,
                         'wind_max': x['wind']['max_horizontal_speed'] or 0.0,
                         'solve': float(np.median([d.get('solve_s', 0) for d in r['events'] if 'solve_s' in d] or [0]))})
    if not rows:
        return
    srcs = sorted({r['src'] for r in rows})
    src = srcs[0]
    out.macro('r12:n_uavs', str(rows[0]['n']), src)
    out.macro('r12:margin', '16', src)
    out.macro('r12:sep_plan', f"{json.load(open(os.path.join(base, 'A', 'r12_m20.json')))['scenario']['min_separation_m']:.0f}"
              if os.path.exists(os.path.join(base, 'A', 'r12_m20.json')) else '26', src)
    for m in (20, 21, 22):
        rr = [r for r in rows if r['m'] == m]
        out.macro(f'r12:wind:m{m}', rr[0]['wind'], rr[0]['src'])
        out.macro(f'r12:gust:m{m}', float(np.mean([r['gust'] for r in rr])), rr[0]['src'])
    for r in rows:
        k = f"r12:{r['cfg']}:m{r['m']}"
        for f, fm in (('sep', '{:.1f}'), ('refsep', '{:.1f}'), ('init_delay', '{:.0f}'), ('ratio', '{:.3f}'),
                      ('ratio_tr', '{:.3f}'), ('trk_max', '{:.1f}'), ('trk_share', '{:.3f}'), ('nn_p1', '{:.1f}'),
                      ('ground', '{:.0f}'), ('nfz_s', '{:.0f}'), ('rejected', '{:.0f}'), ('rounds', '{:.0f}'),
                      ('layered', '{:.0f}')):
            out.macro(f'{k}:{f}', float(r[f]), r['src'], fm)
    for cfg in ('A', 'B'):
        rr = [r for r in rows if r['cfg'] == cfg]
        if not rr:
            continue
        s_ = rr[0]['src']
        out.macro(f'r12:{cfg}:n', str(len(rr)), s_)
        out.macro(f'r12:{cfg}:pass', str(sum(r['sep'] >= 10.0 for r in rr)), s_)
        out.macro(f'r12:{cfg}:sep_min', min(r['sep'] for r in rr), s_)
        out.macro(f'r12:{cfg}:trk_max', max(r['trk_max'] for r in rr), s_)
        out.macro(f'r12:{cfg}:trk_share_max', max(r['trk_share'] for r in rr), s_, '{:.3f}')
        out.macro(f'r12:{cfg}:nn_p1_min', min(r['nn_p1'] for r in rr), s_)
        out.macro(f'r12:{cfg}:ratio_min', min(r['ratio'] for r in rr), s_, '{:.3f}')
        out.macro(f'r12:{cfg}:ratio_max', max(r['ratio'] for r in rr), s_, '{:.3f}')
        out.macro(f'r12:{cfg}:ratio_tr_min', min(r['ratio_tr'] for r in rr), s_, '{:.3f}')
        out.macro(f'r12:{cfg}:ratio_tr_max', max(r['ratio_tr'] for r in rr), s_, '{:.3f}')
        out.macro(f'r12:{cfg}:coll', str(sum(r['coll'] for r in rr)), s_)
        out.macro(f'r12:{cfg}:rejected', str(sum(r['rejected'] for r in rr)), s_)
        out.macro(f'r12:{cfg}:rounds', str(sum(r['rounds'] for r in rr)), s_)
        out.macro(f'r12:{cfg}:layered', str(sum(r['layered'] for r in rr)), s_)
        out.macro(f'r12:{cfg}:init_delay_max', max(r['init_delay'] for r in rr), s_, '{:.0f}')
        out.macro(f'r12:{cfg}:wind_max', max(r['wind_max'] for r in rr), s_)
    lines = [r'\begin{tabular}{llrrrrrrrrrr}', r'\toprule',
             r'Config. & Mission & Min sep. & NN p1 & Track.\ max & $>\delta_{\mathrm{trk}}$ & Init.\ delay & Rej./rounds & Layered & $J_{\mathrm{exec}}/J_{\mathrm{plan}}$ & transits & Coll.\\',
             r' & (wind) & (m) & (m) & (m) & (\%) & (s) & & & & & \\', r'\midrule']
    for r in rows:
        lines.append(f"{r['cfg']} & {r['m']} ({r['wind']:.1f}) & {r['sep']:.1f} & {r['nn_p1']:.1f} & {r['trk_max']:.1f} & "
                     f"{r['trk_share']:.3f} & {r['init_delay']:.0f}{'' if r['init_ok'] else '$^\\ast$'} & "
                     f"{r['rejected']}/{r['rounds']} & {r['layered']} & {r['ratio']:.3f} & {r['ratio_tr']:.3f} & {r['coll']}" + r'\\')
        if r['cfg'] == 'A' and r['m'] == 22:
            lines.append(r'\midrule')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r12_sitl', '\n'.join(lines), srcs, 'R12 SITL: recommended pipeline, 24 UAVs, gusts; configurations A and B')


def fig_r12(out, path):
    import json
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    d = json.load(open(path))
    src = os.path.relpath(path, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(path))))))
    _META.setdefault(src, {'experiment': 'r12_figdata', 'git_commit': '', 'started': '', 'host': 'sar-ras-sim2'})
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={'width_ratios': [1, 1.35]})
    tr = d['track']
    L = tr['area_m']
    xy = tr['xy']
    n = len(xy[0]) - 1
    cm = plt.get_cmap('viridis')
    for u in range(n):
        P = np.array([row[1 + u] for row in xy])
        a0.plot(P[:, 0], P[:, 1], lw=0.5, color=cm(u / max(n - 1, 1)))
    zones = tr['nfz'][-1]['zones'] if tr['nfz'] else []
    first = {tuple(z) for z in tr['nfz'][0]['zones']} if tr['nfz'] else set()
    for z in zones:
        a0.add_patch(Circle((z[0], z[1]), z[2], fc='0.85', ec='0.3', lw=0.6, ls='-' if tuple(z) in first else '--'))
    g = np.array([gg[2] for gg in tr['goals']])
    a0.plot(g[:, 0], g[:, 1], 'o', ms=1.5, color='k')
    a0.set_xlim(0, L)
    a0.set_ylim(0, L)
    a0.set_aspect('equal')
    a0.set_xlabel('x (m)', fontsize=7)
    a0.set_ylabel('y (m)', fontsize=7)
    a0.tick_params(labelsize=6)
    a0.set_title(f"(a) executed paths, {tr['tag'].replace('B', 'B, mission ')}", fontsize=7.5)
    for tag, ser in sorted(d['min_sep'].items()):
        S = np.array(ser)
        cfg = tag[0]
        a1.plot(S[:, 0], S[:, 1], lw=0.8 if cfg == 'B' else 0.6, ls='-' if cfg == 'B' else ':',
                color={'20': '#0072B2', '21': '#D55E00', '22': '#009E73'}[tag[1:]], label=f'{cfg}, mission {tag[1:]}')
    a1.axhline(10, color='k', lw=1.0, ls='--')
    a1.text(1780, 10.8, 'criterion 10 m', ha='right', fontsize=6.5)
    a1.axhline(26, color='0.5', lw=0.8, ls='-.')
    a1.text(1780, 26.8, 'planning separation', ha='right', fontsize=6.5, color='0.4')
    a1.set_ylim(0, 60)
    a1.set_xlim(0, 1800)
    a1.set_xlabel('mission time (s)', fontsize=7)
    a1.set_ylabel('min. distance between airborne UAVs (m)', fontsize=7)
    a1.tick_params(labelsize=6)
    a1.legend(fontsize=6, ncol=2, frameon=True, framealpha=0.9, loc='lower right', bbox_to_anchor=(1.0, 0.2))
    a1.set_title('(b) smallest pairwise distance, all flights', fontsize=7.5)
    fig.tight_layout()
    out.figure('fig_r12', fig, [src], 'R12: executed paths of one flight and minimum pairwise distance over time')
    plt.close(fig)
