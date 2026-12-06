"""
Analysis of the revision experiments R9 (initial / replan / sequence) and R10 (paired SITL).
Called from analyze.py; writes macros, tables and figures through its Out object.

Conventions (stated in the manuscript):
  * every coverage value is normalised by the scenario's upper bound U (Nemhauser bound on the lattice,
    computed around the best deployment found by any run; U >= best known in every case, checked);
  * the unit of analysis is the scenario: the median over optimiser seeds is taken first;
  * paired tests: Wilcoxon signed-rank over scenarios, Holm-adjusted within the family named in each
    macro prefix; effect size = matched-pairs rank-biserial r; 95 % CI of the mean paired difference by
    percentile bootstrap; "no difference" claims by TOST with a 1-point margin.
"""
from collections import defaultdict

import numpy as np

from analyze import (ALGO_NAME, _META, boot_ci, holm, load, pfmt, rank_biserial, tost, wilcoxon)

LABEL = {('greedy', 'lattice'): 'Greedy', ('de', 'greedy+wsr'): 'Greedy + DE WS-R', ('greedy+bca', 'lattice'): 'Greedy + LS',
         ('de', 'cold'): 'DE', ('de', 'cf'): 'DE-TS', ('de', 'rs'): 'DE-RS',
         ('cmaes', 'cold'): 'CMA-ES', ('cmaes', 'cf'): 'CMA-ES-TS', ('ipop', 'cold'): 'IPOP-CMA-ES',
         ('bipop', 'cold'): 'BIPOP-CMA-ES', ('lshade', 'cold'): 'L-SHADE', ('psoc', 'cold'): 'PSO',
         ('ga', 'cold'): 'GA', ('ga', 'cf'): 'GA-TS'}
KEYS = {v: k for k, v in LABEL.items()}
UNBUDGETED = ('Greedy', 'Greedy + LS')
ORDER = ['Greedy', 'Greedy + LS', 'Greedy + DE WS-R', 'DE', 'DE-TS', 'DE-RS', 'L-SHADE', 'CMA-ES', 'CMA-ES-TS',
         'IPOP-CMA-ES', 'BIPOP-CMA-ES', 'PSO', 'GA', 'GA-TS']


def load_initial(path):
    """R9 initial file plus re-run files r9_initial_L<area>_*.jsonl (same directory), whose settings
    replace the base file's rows for those settings (search-grid fix for the 2 km area)."""
    import glob
    import os
    src, rows = load(path)
    for sp in sorted(glob.glob(os.path.join(os.path.dirname(path), 'r9_initial_L*.jsonl'))):
        if 'quick' in sp:
            continue
        ssrc, srows = load(sp)
        sets = {tuple(x) for x in _META[ssrc]['config']['settings']}
        rows = [r for r in rows if (r['n_uavs'], r['area_m']) not in sets or abs(r['alpha'] - 0.015) > 1e-9] + srows
        src = src + ' + ' + ssrc
    return _apply_r11(src, rows, os.path.dirname(path))


DEFAULT_ALPHA = 0.015


def _apply_r11(src, rows, d):
    """R11 (panel round 2): greedy on one fixed lattice in every setting and ONE normaliser per
    scenario, the Nemhauser bound evaluated at the greedy deployment (independent of the other
    methods). Replaces R9's greedy / greedy + DE WS-R rows and R9's bounds for the default alpha;
    best_known is recomputed from all runs. The alpha-sensitivity block keeps R9's greedy and bounds."""
    import glob
    import os
    fs = sorted(f for f in glob.glob(os.path.join(d, 'r11_greedy_2*.jsonl')) if 'quick' not in f)
    if not fs:
        return src, rows
    gsrc, grows = load(fs[-1])
    dflt = lambda r: abs(r.get('alpha', DEFAULT_ALPHA) - DEFAULT_ALPHA) < 1e-9
    old_b = {(r['n_uavs'], r['area_m'], r['scenario']): r for r in rows if r.get('bound') and dflt(r)}
    conn = {}
    for r in rows:
        if not r.get('bound') and 'connectivity' in r:
            conn[(r['n_uavs'], r['area_m'], r['scenario'])] = r['connectivity']
    keep = [r for r in rows if not dflt(r) or not (r.get('bound') or r['algo'] == 'greedy' or r.get('mode') == 'greedy+wsr')]
    new = []
    for r in grows:
        k = (r['n_uavs'], r['area_m'], r['scenario'])
        base = {'alpha': DEFAULT_ALPHA, 'connectivity': conn.get(k, False)}
        if r.get('bound'):
            new.append({**r, **base, 'best_known': -1.0, 'old_upper_bound': old_b.get(k, {}).get('upper_bound')})
        elif r['algo'] == 'greedy':
            new.append({**r, **base, 'budget': 0})
        elif r['algo'] == 'greedy+bca':
            new.append({**r, **base, 'mode': 'lattice', 'budget': 0})
        else:
            new.append({**r, **base, 'algo': 'de', 'mode': 'greedy+wsr'})
    rows = keep + new
    best = defaultdict(lambda: -1.0)
    for r in rows:
        if not r.get('bound') and r.get('feasible'):
            k = (r['n_uavs'], r['area_m'], r['scenario'], r.get('alpha', DEFAULT_ALPHA))
            best[k] = max(best[k], r['score'])
    for r in rows:
        if r.get('bound'):
            r['best_known'] = best[(r['n_uavs'], r['area_m'], r['scenario'], r.get('alpha', DEFAULT_ALPHA))]
    return src + ' + ' + gsrc, rows


def slug(label):
    return label.lower().replace(' + ', '+').replace(' ', '').replace('-', '')


# ================================================================ R9 initial
def r9_initial(out, path):
    src, rows = load_initial(path)
    bounds = {(r['n_uavs'], r['area_m'], r['scenario'], r['alpha']): r for r in rows if r.get('bound')}
    runs = [r for r in rows if not r.get('bound')]
    viol = sum(1 for b in bounds.values() if b['best_known'] > b['upper_bound'] + 1e-9)
    out.macro('r9:bound_violations', str(viol), src)
    out.macro('r9:n_bounds', str(len(bounds)), src)
    for r in runs:
        b = bounds[(r['n_uavs'], r['area_m'], r['scenario'], r['alpha'])]
        r['pct'] = 100.0 * r['score'] / b['upper_bound'] if r['feasible'] else 0.0
        r['label'] = LABEL[(r['algo'], r['mode'])]
    cfg = _META[src.split(' + ')[0]]['config']
    out.macro('r9:seeds', str(cfg['seeds']), src)
    out.macro('r9:n_scen', str(cfg['scenarios']), src)
    alphas = sorted({r['alpha'] for r in runs})
    dflt = max(alphas, key=lambda a: sum(1 for r in runs if r['alpha'] == a))
    main = [r for r in runs if r['alpha'] == dflt]
    settings = sorted({(r['n_uavs'], r['area_m']) for r in main})
    std = [(n, a) for n, a in settings if (n <= 10 and a == 1000.0) or (n >= 20 and a == 2000.0)]
    budgets = sorted({int(r['budget']) for r in main if r['label'] not in ('Greedy',)})

    def per_scen(label, n, area, b, key='pct', subset=None):
        """scenario -> median over seeds."""
        d = defaultdict(list)
        for r in main if subset is None else subset:
            if r['label'] == label and r['n_uavs'] == n and r['area_m'] == area and \
                    (label in UNBUDGETED or int(r['budget']) == b):
                d[r['scenario']].append(r[key])
        return {k: float(np.median(v)) for k, v in d.items()}

    def seed_iqr(label, n, area, b):
        d = defaultdict(list)
        for r in main:
            if r['label'] == label and r['n_uavs'] == n and r['area_m'] == area and int(r['budget']) == b:
                d[r['scenario']].append(r['pct'])
        return float(np.median([np.subtract(*np.percentile(v, [75, 25])) for v in d.values()])) if d else float('nan')

    # bound tightness and absolute coverage
    for n, a in settings:
        bs = [b for k, b in bounds.items() if k[0] == n and k[1] == a and k[3] == dflt]
        out.macro(f'r9:tight:N{n}:L{a:.0f}', 100 * float(np.mean([b['best_known'] / b['upper_bound'] for b in bs])), src)
        out.macro(f'r9:absbest:N{n}:L{a:.0f}', 100 * float(np.mean([b['best_known'] / b['mass'] for b in bs])), src)
    # main table: % of bound at the largest budget, standard settings
    bmax = budgets[-1]
    labels = [l for l in ORDER if any(r['label'] == l for r in main)]
    lines = [r'\begin{tabular}{l' + 'c' * len(std) + '}', r'\toprule',
             'Method & ' + ' & '.join(f'$N{{=}}{n}$' for n, _ in std) + r'\\', r'\midrule']
    best_by = {}
    for lab in labels:
        cells = []
        for n, a in std:
            d = per_scen(lab, n, a, bmax)
            m = float(np.mean(list(d.values()))) if d else float('nan')
            out.macro(f'r9:init:{slug(lab)}:{bmax}:N{n}', m, src)
            iq = seed_iqr(lab, n, a, bmax) if lab not in UNBUDGETED else 0.0
            out.macro(f'r9:iqr:{slug(lab)}:{bmax}:N{n}', iq, src)
            cells.append(m)
            best_by.setdefault(n, []).append((m, lab))
        lines.append(lab + ' & ' + ' & '.join(f'{c:.1f}' for c in cells) + r'\\')
        if lab in ('Greedy + DE WS-R', 'DE-RS', 'BIPOP-CMA-ES'):
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_initial', '\n'.join(lines), [src],
              f'R9 initial deployment, {bmax} evaluations: mean over scenarios of the median over seeds, % of upper bound')
    for n, _ in std:
        (m, lab) = max(best_by[n])
        out.macro(f'r9:best:N{n}', lab, src)
        out.macro(f'r9:best:N{n}:val', m, src)
    # smaller budget table as macros
    for lab in labels:
        for n, a in std:
            for b in budgets:
                d = per_scen(lab, n, a, b)
                if d:
                    out.macro(f'r9:init:{slug(lab)}:{b}:N{n}', float(np.mean(list(d.values()))), src)
                    t = per_scen(lab, n, a, b, key='time_ms')
                    out.macro(f'r9:time:{slug(lab)}:{b}:N{n}', float(np.median(list(t.values()))) / 1000, src, '{:.2f}')
    # families of paired tests at bmax over standard settings, per N
    fams = {
        'ts': [('DE-TS', 'DE'), ('CMA-ES-TS', 'CMA-ES'), ('GA-TS', 'GA')],
        'restart': [('DE-TS', 'DE-RS'), ('CMA-ES-TS', 'IPOP-CMA-ES'), ('CMA-ES-TS', 'BIPOP-CMA-ES'), ('DE-TS', 'L-SHADE')],
        'greedy': [('Greedy + DE WS-R', 'Greedy'), ('Greedy + DE WS-R', 'CMA-ES-TS'), ('Greedy + DE WS-R', 'DE-TS'),
                   ('Greedy', 'CMA-ES-TS'), ('Greedy + LS', 'Greedy'), ('Greedy + LS', 'Greedy + DE WS-R'),
                   ('Greedy + LS', 'DE'), ('Greedy + LS', 'CMA-ES'), ('Greedy', 'DE'), ('Greedy', 'CMA-ES')],
    }
    for fam, pairs in fams.items():
        tests = []
        for a_, b_ in pairs:
            if a_ not in labels or b_ not in labels:
                continue
            for n, a in std:
                for b in budgets:
                    x, y = per_scen(a_, n, a, b), per_scen(b_, n, a, b)
                    ks = sorted(set(x) & set(y))
                    d = np.array([x[k] - y[k] for k in ks])
                    tests.append((a_, b_, n, b, d, wilcoxon([x[k] for k in ks], [y[k] for k in ks]),
                                  rank_biserial([x[k] for k in ks], [y[k] for k in ks])))
        adj = holm([t[5] for t in tests])
        pos = neg = 0
        for (a_, b_, n, b, d, p, rb), pa in zip(tests, adj):
            k = f'r9:{fam}:{slug(a_)}_vs_{slug(b_)}:{b}:N{n}'
            out.macro(k, float(np.mean(d)), src, '{:+.1f}')
            out.macro(k + ':p', pfmt(pa), src)
            out.macro(k + ':rb', rb, src, '{:.2f}')
            lo, hi = boot_ci(d)
            out.macro(k + ':ci', f'[{lo:.1f}, {hi:.1f}]', src)
            out.macro(k + ':tost', pfmt(tost(d)), src)
        for a_, b_ in pairs:
            g = [(t, pa) for t, pa in zip(tests, adj) if t[0] == a_ and t[1] == b_]
            if g:
                out.macro(f'r9:{fam}:{slug(a_)}_vs_{slug(b_)}:pos', str(sum(1 for t, pa in g if pa < 0.05 and np.mean(t[4]) > 0)), src)
                out.macro(f'r9:{fam}:{slug(a_)}_vs_{slug(b_)}:neg', str(sum(1 for t, pa in g if pa < 0.05 and np.mean(t[4]) < 0)), src)
                out.macro(f'r9:{fam}:{slug(a_)}_vs_{slug(b_)}:cells', str(len(g)), src)
        out.macro(f'r9:{fam}:ntests', str(len(tests)), src)
    # factorial N x area: best method and DE-TS vs CMA-ES-TS at both areas
    for n in (10, 20):
        for a in (1000.0, 2000.0):
            if (n, a) in settings:
                for lab in ('DE-TS', 'CMA-ES-TS', 'GA', 'Greedy + DE WS-R', 'Greedy'):
                    d = per_scen(lab, n, a, bmax)
                    out.macro(f'r9:fact:{slug(lab)}:N{n}:L{a:.0f}', float(np.mean(list(d.values()))), src)
                x, y = per_scen('DE-TS', n, a, bmax), per_scen('CMA-ES-TS', n, a, bmax)
                ks = sorted(set(x) & set(y))
                out.macro(f'r9:fact:de_vs_cmaes:N{n}:L{a:.0f}', float(np.mean([x[k] - y[k] for k in ks])), src, '{:+.1f}')
                out.macro(f'r9:fact:de_vs_cmaes:N{n}:L{a:.0f}:p', pfmt(wilcoxon([x[k] for k in ks], [y[k] for k in ks])), src)
    # connectivity subset: does the DE-TS vs CMA-ES-TS difference depend on the mesh constraint?
    for flag in (True, False):
        sub = [r for r in main if r['connectivity'] == flag]
        diffs = []
        for n, a in std:
            x = per_scen('DE-TS', n, a, bmax, subset=sub)
            y = per_scen('CMA-ES-TS', n, a, bmax, subset=sub)
            diffs += [x[k] - y[k] for k in set(x) & set(y)]
        out.macro(f'r9:conn:{"on" if flag else "off"}:de_vs_cmaes', float(np.mean(diffs)), src, '{:+.1f}')
        out.macro(f'r9:conn:{"on" if flag else "off"}:n', str(len(diffs)), src)
    # alpha sensitivity (N = 10): ranking per alpha
    for al in alphas:
        sub = [r for r in runs if r['alpha'] == al and r['n_uavs'] == 10 and r['area_m'] == 1000.0]
        for lab in ('DE-TS', 'CMA-ES-TS', 'GA', 'Greedy'):
            d = defaultdict(list)
            for r in sub:
                if r['label'] == lab and (lab == 'Greedy' or int(r['budget']) == bmax):
                    d[r['scenario']].append(r['pct'])
            if d:
                out.macro(f'r9:alpha{al:g}:{slug(lab)}', float(np.mean([np.median(v) for v in d.values()])), src)
    out.macro('r9:alphas', ', '.join(f'{a:g}' for a in alphas), src)
    # greedy cost
    for n, a in std:
        t = per_scen('Greedy', n, a, 0, key='time_ms')
        e = per_scen('Greedy', n, a, 0, key='evals_used')
        out.macro(f'r9:greedy:time:N{n}', float(np.median(list(t.values()))) / 1000, src, '{:.2f}')
        out.macro(f'r9:greedy:evals:N{n}', f'{float(np.median(list(e.values()))):.0f}', src)
    # figure: % of bound vs N for the main methods at both budgets
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(budgets), figsize=(7.2, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    show = ['Greedy', 'Greedy + DE WS-R', 'DE-TS', 'L-SHADE', 'CMA-ES-TS', 'BIPOP-CMA-ES', 'PSO', 'GA']
    marks = ['x', '*', 'o', 'v', 's', 'P', '^', 'D']
    shades = ['0.0', '0.0', '0.25', '0.45', '0.15', '0.35', '0.55', '0.3']
    for ax, b in zip(axes, budgets):
        xs = [n for n, _ in std]
        for lab, mk, sh in zip(show, marks, shades):
            if lab not in labels:
                continue
            ys = [float(np.mean(list(per_scen(lab, n, a, b).values()))) for n, a in std]
            ax.plot(range(len(xs)), ys, marker=mk, color=sh, ms=4, lw=1.0, label=lab,
                    ls='--' if lab.startswith('Greedy') else '-')
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(n) for n in xs], fontsize=7)
        ax.set_xlabel('team size $N$', fontsize=8)
        ax.set_title(f'{b} evaluations', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('% of upper bound', fontsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.subplots_adjust(bottom=0.3)
    out.figure('fig_r9_initial', fig, [src], 'R9 % of upper bound vs team size, main methods, both budgets')
    plt.close(fig)
    # IEEE Access version: plain DE next to CFDE, paper names, positive budgets only
    pb = [b for b in budgets if b > 0]
    fig, axes = plt.subplots(1, len(pb), figsize=(7.2, 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    show = [('Greedy', 'Greedy placement'), ('Greedy + LS', 'Greedy + LS'), ('DE', 'DE'), ('DE-TS', 'CFDE'),
            ('CMA-ES', 'CMA-ES'), ('L-SHADE', 'L-SHADE'), ('PSO', 'PSO'), ('GA', 'GA')]
    style = {'Greedy placement': ('x', '#222222', '--'), 'Greedy + LS': ('+', '#222222', ':'),
             'DE': ('o', '#6baed6', '-'), 'CFDE': ('o', '#08519c', '-'), 'CMA-ES': ('s', '#e6550d', '-'),
             'L-SHADE': ('v', '#756bb1', '-'), 'PSO': ('^', '#31a354', '-'), 'GA': ('D', '#c51b8a', '-')}
    for ax, b in zip(axes, pb):
        xs = [n for n, _ in std]
        for lab, name in show:
            if lab not in labels:
                continue
            bb = 0 if lab.startswith('Greedy') else b
            ys = [float(np.mean(list(per_scen(lab, n, a, bb).values()))) for n, a in std]
            mk, col, ls = style[name]
            ax.plot(range(len(xs)), ys, marker=mk, color=col, ms=4.5, lw=1.8 if name == 'CFDE' else 1.1,
                    ls=ls, label=name, mfc='w' if name == 'DE' else col, zorder=3 if name == 'CFDE' else 2)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([str(n) for n in xs], fontsize=7)
        ax.set_xlabel('team size $N$', fontsize=8)
        ax.set_title(f'{b} evaluations', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('% of normalizer', fontsize=8)
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, loc='lower center', ncol=8, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(bottom=0.27)
    out.figure('fig_r9_initial_access', fig, [src], 'R9 initial deployment vs team size (IEEE Access labels)')
    plt.close(fig)


# ================================================================ R9 replan
def r9_replan(out, path):
    src, rows = load(path)
    bounds = {(r['n_uavs'], r['scenario'], r['incumbent'], r['change']): r for r in rows if r.get('bound')}
    runs = [r for r in rows if not r.get('bound')]
    for r in runs:
        b = bounds[(r['n_uavs'], r['scenario'], r['incumbent'], r['change'])]
        r['pct'] = 100.0 * r['score'] / b['upper_bound'] if r['feasible'] else 0.0
        if 'int_cov_300s' in r:
            r['ipct'] = 100.0 * r['int_cov_300s'] / b['upper_bound']
        r['label'] = {'nothing': 'do nothing', 'repair': 'repair only'}.get(r['mode']) or \
            f"{ALGO_NAME.get(r['algo'], {'psoc': 'PSO', 'es11': '(1+1)-ES'}.get(r['algo'], r['algo']))}-" \
            f"{ {'cold': 'cold', 'cf': 'TS', 'ws': 'WS', 'wsr': 'WS-R'}[r['mode']]}"
    cfg = _META[src]['config']
    out.macro('r9r:seeds', str(cfg['seeds']), src)
    out.macro('r9r:move_seeds', str(cfg.get('move_seeds', 3)), src)
    out.macro('r9r:window', f"{cfg['window_s']:.0f}", src)
    ns = sorted({r['n_uavs'] for r in runs})
    changes = list(cfg['changes'])
    CH = {'weather': 'Weather', 'survivor_near': 'Survivor (near)', 'survivor_far': 'Survivor (far)',
          'uav_loss_random': 'UAV loss', 'uav_loss_max': 'UAV loss (worst)', 'double_loss': 'Two UAVs lost',
          'nfz_on_uav': 'NFZ on a UAV', 'nfz_random': 'NFZ anywhere'}
    labels = ['do nothing', 'repair only', 'DE-cold', 'DE-TS', 'DE-WS', 'DE-WS-R', 'CMA-ES-WS-R', 'GA-WS-R',
              'PSO-WS-R', '(1+1)-ES-WS-R']
    labels = [l for l in labels if any(r['label'] == l for r in runs)]

    def ps(label, key='pct', change=None, n=None, inc=None):
        """(n, scenario, incumbent, change) -> median over seeds."""
        d = defaultdict(list)
        for r in runs:
            if r['label'] == label and key in r and (change is None or r['change'] == change) and \
                    (n is None or r['n_uavs'] == n) and (inc is None or r['incumbent'] == inc):
                d[(r['n_uavs'], r['scenario'], r['incumbent'], r['change'])].append(r[key])
        return {k: float(np.median(v)) for k, v in d.items()}

    # table: quality per change type, pooled over N and incumbents
    lines = [r'\begin{tabular}{l' + 'c' * len(changes) + 'c}', r'\toprule',
             'Method & ' + ' & '.join(CH[c] for c in changes) + r' & All\\', r'\midrule']
    for lab in labels:
        vals = [float(np.mean(list(ps(lab, change=c).values()))) for c in changes]
        allv = float(np.mean(list(ps(lab).values())))
        for c, v in zip(changes, vals):
            out.macro(f'r9r:q:{slug(lab)}:{c}', v, src)
        out.macro(f'r9r:q:{slug(lab)}:all', allv, src)
        lines.append(lab + ' & ' + ' & '.join(f'{v:.1f}' for v in vals) + f' & {allv:.1f}' + r'\\')
        if lab in ('repair only', 'DE-WS-R'):
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_replan', '\n'.join(lines), [src],
              'R9 replanning (500 evaluations): % of upper bound per change type, pooled over N and incumbents')
    # movement table: pooled over changes, per N
    lines = [r'\begin{tabular}{ll' + 'cccc' + '}', r'\toprule',
             r'$N$ & Method & Final (\%) & Transit (km) & Complete (s) & Integrated (\%)\\', r'\midrule']
    for n in ns:
        for lab in labels:
            q = float(np.mean(list(ps(lab, n=n).values())))
            dk = float(np.mean(list(ps(lab, key='dist_sum_m', n=n).values()))) / 1000
            tc = float(np.mean(list(ps(lab, key='complete_s', n=n).values())))
            ic = float(np.mean(list(ps(lab, key='ipct', n=n).values())))
            for k_, v_ in (('final', q), ('km', dk), ('complete', tc), ('int', ic)):
                out.macro(f'r9r:{k_}:{slug(lab)}:N{n}', v_, src, '{:.2f}' if k_ == 'km' else '{:.1f}')
            if lab in ('do nothing', 'repair only', 'DE-cold', 'DE-TS', 'DE-WS-R', 'CMA-ES-WS-R', '(1+1)-ES-WS-R'):
                lines.append(f'{n} & {lab} & {q:.1f} & {dk:.2f} & {tc:.0f} & {ic:.1f}' + r'\\')
        if n != ns[-1]:
            lines.append(r'\addlinespace[2pt]')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_move', '\n'.join(lines), [src],
              'R9 replanning with movement: final coverage, total transit distance, completion time with deconfliction, coverage integrated over 300 s including transits (% of bound)')
    # tests, aggregated per base scenario (mean over incumbents and changes) to avoid pseudo-replication
    def per_base(label, key='pct', change=None):
        d = defaultdict(list)
        for (n, sc, inc, ch), v in ps(label, key=key, change=change).items():
            d[(n, sc)].append(v)
        return {k: float(np.mean(v)) for k, v in d.items()}
    pairs = [('DE-WS-R', 'DE-WS', 'nfz_on_uav'), ('DE-WS-R', 'DE-WS', 'nfz_random'), ('DE-WS-R', 'DE-WS', None),
             ('DE-WS-R', 'repair only', None), ('DE-WS-R', 'do nothing', None), ('DE-WS-R', 'DE-cold', None),
             ('DE-WS-R', 'DE-TS', None), ('CMA-ES-WS-R', 'DE-WS-R', None), ('DE-WS-R', '(1+1)-ES-WS-R', None),
             ('GA-WS-R', 'DE-WS-R', None), ('DE-WS-R', 'DE-TS', 'survivor_far'), ('DE-WS-R', 'DE-TS', 'double_loss')]
    for key in ('pct', 'ipct'):
        tests = []
        for a_, b_, ch in pairs:
            x, y = per_base(a_, key, ch), per_base(b_, key, ch)
            ks = sorted(set(x) & set(y))
            d = np.array([x[k] - y[k] for k in ks])
            tests.append((a_, b_, ch, d, wilcoxon([x[k] for k in ks], [y[k] for k in ks]),
                          rank_biserial([x[k] for k in ks], [y[k] for k in ks])))
        adj = holm([t[4] for t in tests])
        for (a_, b_, ch, d, p, rb), pa in zip(tests, adj):
            k = f'r9r:{key}:{slug(a_)}_vs_{slug(b_)}:{ch or "all"}'
            out.macro(k, float(np.mean(d)), src, '{:+.1f}')
            out.macro(k + ':p', pfmt(pa), src)
            out.macro(k + ':rb', rb, src, '{:.2f}')
            lo, hi = boot_ci(d)
            out.macro(k + ':ci', f'[{lo:.1f}, {hi:.1f}]', src)
            out.macro(k + ':tost', pfmt(tost(d)), src)
        out.macro(f'r9r:{key}:ntests', str(len(tests)), src)
    # incumbent effect: DE-WS-R and CMA-ES-WS-R by incumbent
    for inc in sorted({r['incumbent'] for r in runs}):
        for lab in ('DE-WS-R', 'CMA-ES-WS-R'):
            out.macro(f'r9r:inc:{inc}:{slug(lab)}', float(np.mean(list(ps(lab, inc=inc).values()))), src)
    # scheduling
    sch = [r for r in runs if 'sched_feasible' in r and r['mode'] not in ('nothing',)]
    for n in ns:
        s_ = [r for r in sch if r['n_uavs'] == n]
        out.macro(f'r9r:sched_ok:N{n}', 100 * float(np.mean([r['sched_feasible'] for r in s_])), src)
        out.macro(f'r9r:layered:N{n}', 100 * float(np.mean([r['layered'] for r in s_])), src)
        out.macro(f'r9r:layered_ok:N{n}', 100 * float(np.mean([r['sched_feasible'] for r in s_ if r['layered']])) if any(r['layered'] for r in s_) else float('nan'), src)
    # monotonicity on the full grid: DE-WS-R vs its repaired incumbent (when that is admissible)
    rep = {(r['n_uavs'], r['scenario'], r['incumbent'], r['change']): r for r in runs if r['mode'] == 'repair'}
    reg = tot = 0
    worst = 0.0
    for r in runs:
        if r['label'] == 'DE-WS-R':
            k = (r['n_uavs'], r['scenario'], r['incumbent'], r['change'])
            if k in rep and rep[k]['feasible']:
                tot += 1
                if r['score'] < rep[k]['score'] - 1e-9:
                    reg += 1
                    worst = max(worst, 100 * (rep[k]['score'] - r['score']) / max(rep[k]['score'], 1e-9))
    out.macro('r9r:mono:regressions', str(reg), src)
    out.macro('r9r:mono:cases', f'{tot:,}'.replace(',', '\\,'), src)
    out.macro('r9r:mono:worst', worst, src, '{:.1f}')
    rep_inf = sum(1 for r in rep.values() if not r['feasible'])
    out.macro('r9r:repair_inadmissible', str(rep_inf), src)
    out.macro('r9r:repair_cases', str(len(rep)), src)


# ================================================================ R9 sequence
def r9_sequence(out, path):
    src, rows = load(path)
    lab = {('none', 'nothing'): 'do nothing', ('de', 'wsr'): 'DE-WS-R', ('cmaes', 'wsr'): 'CMA-ES-WS-R',
           ('de', 'cf'): 'DE-TS restart', ('greedy', 'lattice'): 'Greedy re-placement'}
    for r in rows:
        r['label'] = lab[(r['algo'], r['mode'])]
        r['frac'] = 100 * r['mission_cov'] / r['mass']
    ns = sorted({r['n_uavs'] for r in rows})

    def ps(label, n):
        d = defaultdict(list)
        for r in rows:
            if r['label'] == label and r['n_uavs'] == n:
                d[r['scenario']].append(r['frac'])
        return {k: float(np.median(v)) for k, v in d.items()}
    lines = [r'\begin{tabular}{l' + 'c' * len(ns) + '}', r'\toprule',
             'Replanner & ' + ' & '.join(f'$N{{=}}{n}$' for n in ns) + r'\\', r'\midrule']
    for L in lab.values():
        vals = [float(np.mean(list(ps(L, n).values()))) for n in ns]
        for n, v in zip(ns, vals):
            out.macro(f'r9s:{slug(L)}:N{n}', v, src, '{:.2f}')
        lines.append(L + ' & ' + ' & '.join(f'{v:.2f}' for v in vals) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_seq', '\n'.join(lines), [src],
              'R9 event sequences: mission-integrated detected fraction of survivor mass (%), including transits')
    tests = []
    for a_, b_ in (('DE-WS-R', 'do nothing'), ('CMA-ES-WS-R', 'DE-WS-R'), ('DE-WS-R', 'DE-TS restart'),
                   ('DE-WS-R', 'Greedy re-placement')):
        for n in ns:
            x, y = ps(a_, n), ps(b_, n)
            ks = sorted(set(x) & set(y))
            d = np.array([x[k] - y[k] for k in ks])
            tests.append((a_, b_, n, d, wilcoxon([x[k] for k in ks], [y[k] for k in ks])))
    adj = holm([t[4] for t in tests])
    for (a_, b_, n, d, p), pa in zip(tests, adj):
        k = f'r9s:{slug(a_)}_vs_{slug(b_)}:N{n}'
        out.macro(k, float(np.mean(d)), src, '{:+.2f}')
        out.macro(k + ':p', pfmt(pa), src)
        lo, hi = boot_ci(d)
        out.macro(k + ':ci', f'[{lo:.2f}, {hi:.2f}]', src)
    for n in ns:
        base = float(np.mean(list(ps('do nothing', n).values())))
        for L in lab.values():
            v = float(np.mean(list(ps(L, n).values())))
            out.macro(f'r9s:rel:{slug(L)}:N{n}', 100 * (v / base - 1), src, '{:+.1f}')
    out.macro('r9s:events', '9', src)
    out.macro('r9s:n_scen', str(len({r['scenario'] for r in rows})), src)


# ================================================================ R9 ablation (two-stage variants)
def r9_ablation(out, path, initial_path):
    src, rows = load(path)
    isrc, irows = load_initial(initial_path)
    bounds = {(r['n_uavs'], r['scenario']): r['upper_bound'] for r in irows
              if r.get('bound') and r['area_m'] == (1000.0 if r['n_uavs'] <= 10 else 2000.0)
              and abs(r['alpha'] - 0.015) < 1e-9}
    for r in rows:
        r['pct'] = 100.0 * r['score'] / bounds[(r['n_uavs'], r['scenario'])] if r['feasible'] else 0.0
    ns = sorted({r['n_uavs'] for r in rows})
    budgets = sorted({int(r['budget']) for r in rows})
    V = {'cold': 'cold', 'cfc': 'TS, coarse first stage', 'cfs': 'TS, first stage on search grid',
         'rs': 'RS (no re-seeding)', 'cfc_cells': 'TS, coarse, cell-weighted budget'}

    def ps(algo, var, n, b):
        d = defaultdict(list)
        for r in rows:
            if r['algo'] == algo and r['variant'] == var and r['n_uavs'] == n and int(r['budget']) == b:
                d[r['scenario']].append(r['pct'])
        return {k: float(np.median(v)) for k, v in d.items()}
    lines = [r'\begin{tabular}{llc' + 'c' * len(ns) + '}', r'\toprule',
             'Alg. & Variant & Budget & ' + ' & '.join(f'$N{{=}}{n}$' for n in ns) + r'\\', r'\midrule']
    for algo in ('de', 'cmaes'):
        for b in budgets:
            for var, lab in V.items():
                vals = [float(np.mean(list(ps(algo, var, n, b).values()))) for n in ns]
                for n, v in zip(ns, vals):
                    out.macro(f'r9a:{algo}:{var}:{b}:N{n}', v, src)
                lines.append(f'{ALGO_NAME[algo]} & {lab} & {b} & ' + ' & '.join(f'{v:.1f}' for v in vals) + r'\\')
            lines.append(r'\addlinespace[2pt]')
    lines = lines[:-1] + [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_ablation', '\n'.join(lines), [src, isrc],
              'R9 ablation of the two-stage search (10 seeds, % of upper bound)')
    tests = []
    for algo in ('de', 'cmaes'):
        for a_, b_ in (('cfc', 'cold'), ('cfs', 'cold'), ('cfc', 'cfs'), ('cfc', 'rs'), ('cfc_cells', 'cfc')):
            for b in budgets:
                xs, ys = [], []
                for n in ns:
                    x, y = ps(algo, a_, n, b), ps(algo, b_, n, b)
                    for k in sorted(set(x) & set(y)):
                        xs.append(x[k]); ys.append(y[k])
                d = np.array(xs) - np.array(ys)
                tests.append((algo, a_, b_, b, d, wilcoxon(xs, ys), rank_biserial(xs, ys)))
    adj = holm([t[5] for t in tests])
    for (algo, a_, b_, b, d, p, rb), pa in zip(tests, adj):
        k = f'r9a:{algo}:{a_}_vs_{b_}:{b}'
        out.macro(k, float(np.mean(d)), src, '{:+.1f}')
        out.macro(k + ':p', pfmt(pa), src)
        out.macro(k + ':rb', rb, src, '{:.2f}')
        lo, hi = boot_ci(d)
        out.macro(k + ':ci', f'[{lo:.1f}, {hi:.1f}]', src)
        out.macro(k + ':tost', pfmt(tost(d)), src)
    out.macro('r9a:ntests', str(len(tests)), src)


# ================================================================ PPO against R9
def r9_ppo(out, ppo_path, initial_path):
    src, rows = load(ppo_path)
    isrc, irows = load_initial(initial_path)
    bounds = {(r['n_uavs'], r['scenario']): r['upper_bound'] for r in irows
              if r.get('bound') and r['area_m'] == (1000.0 if r['n_uavs'] <= 10 else 2000.0)
              and abs(r['alpha'] - 0.015) < 1e-9}
    ref = defaultdict(list)
    for r in irows:
        if r.get('bound') or abs(r['alpha'] - 0.015) > 1e-9:
            continue
        if r['area_m'] != (1000.0 if r['n_uavs'] <= 10 else 2000.0):
            continue
        lab = LABEL[(r['algo'], r['mode'])]
        if lab in ('Greedy', 'DE-TS', 'CMA-ES-TS') and (lab == 'Greedy' or int(r['budget']) == 1000):
            ref[(lab, r['n_uavs'], r['scenario'])].append(100 * r['score'] / bounds[(r['n_uavs'], r['scenario'])]
                                                         if r['feasible'] else 0.0)
    train = _META[src]['config'].get('training', {})
    ns = sorted({r['n_uavs'] for r in rows})
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r'$N$ & Policy (seed) & PPO (\%) & Feas.\,(\%) & Train (min) & Greedy (\%) & DE-TS 1000 (\%)\\', r'\midrule']
    tests = []
    for n in ns:
        for m in sorted({r['model'] for r in rows if r['n_uavs'] == n}):
            s_ = {r['scenario']: (100 * r['score'] / bounds[(n, r['scenario'])] if r['feasible'] else 0.0)
                  for r in rows if r['n_uavs'] == n and r['model'] == m}
            feas = 100 * float(np.mean([r['feasible'] for r in rows if r['n_uavs'] == n and r['model'] == m]))
            g = {sc: float(np.median(ref[('Greedy', n, sc)])) for sc in s_}
            de = {sc: float(np.median(ref[('DE-TS', n, sc)])) for sc in s_}
            seed = m.split('_s')[-1].replace('.zip', '') if '_s' in m else '0'
            tm = train.get(m, {}).get('train_s', float('nan')) / 60
            lines.append(f'{n} & {seed} & {np.mean(list(s_.values())):.1f} & {feas:.0f} & {tm:.0f} & '
                         f'{np.mean(list(g.values())):.1f} & {np.mean(list(de.values())):.1f}' + r'\\')
            for k_, v_ in (('ppo', np.mean(list(s_.values()))), ('feas', feas), ('greedy', np.mean(list(g.values()))),
                           ('de1000', np.mean(list(de.values()))), ('train', tm)):
                out.macro(f'r9p:{k_}:N{n}:s{seed}', float(v_), src, '{:.0f}' if k_ in ('feas', 'train') else '{:.1f}')
            ks = sorted(s_)
            for other, od in (('greedy', g), ('de1000', de)):
                d = np.array([od[k] - s_[k] for k in ks])
                tests.append((n, seed, other, d, wilcoxon([od[k] for k in ks], [s_[k] for k in ks])))
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r9_ppo', '\n'.join(lines), [src, isrc], 'PPO policies (each training seed) against greedy and DE-TS on the R9 bounds')
    adj = holm([t[4] for t in tests])
    for (n, seed, other, d, p), pa in zip(tests, adj):
        out.macro(f'r9p:{other}_minus_ppo:N{n}:s{seed}', float(np.mean(d)), src, '{:+.1f}')
        out.macro(f'r9p:{other}_minus_ppo:N{n}:s{seed}:p', pfmt(pa), src)


# ================================================================ R10 paired SITL
def r10(out, path):
    import json
    import os
    src = os.path.relpath(path, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    d = json.load(open(path))
    _META[src] = {'experiment': 'r10_sitl', 'git_commit': d.get('code_commit'), 'started': '', 'host': d.get('host')}
    fl = d['flights']
    ws = {}
    for f in fl:
        w = f.get('wind_ned') or {}
        ws[f['mission']] = float(np.hypot(w.get('X', 0.0), w.get('Y', 0.0)))
    for m_, v in ws.items():
        out.macro(f'r10:wind:m{m_}', v, src)
    out.macro('r10:wind_max', max(ws.values()), src)
    by = defaultdict(dict)
    for f in fl:
        by[f['mission']][f['arm']] = f
    lines = [r'\begin{tabular}{llccccccc}', r'\toprule',
             r'Mission (wind) & Arm & $J_{\mathrm{exec}}$ & $J_{\mathrm{exec}}/J_{\mathrm{plan}}$ & NFZ (UAV$\cdot$s) & Replans & Evac. & Min sep.\ (m) & Coll.\\',
             r'\midrule']
    wind = {10: '0', 11: '4.5', 12: '8.9', 13: '4.5'}
    for m in sorted(by):
        for arm in ('ws', 'wsr'):
            if arm not in by[m]:
                continue
            f = by[m][arm]
            ev = f['events']
            evac = sum(1 for e in ev if e.get('evacuated'))
            nfz = f.get('nfz_uav_s_mission') or 0.0
            lines.append(f"{m} ({wind.get(m, '')}\\,m/s, $N{{=}}{f['n_uavs']}$) & {'WS-R' if arm == 'wsr' else 'WS'} & "
                         f"{f['J_executed'] / 1000:.1f}k & {f['coverage_ratio_exec_over_plan']:.3f} & {nfz:.0f} & "
                         f"{f['n_replans']} & {evac} & {f['min_separation_3d_m_all_phases']:.1f} & "
                         f"{f['airborne_collisions_mission']}" + r'\\')
            k = f'r10:m{m}:{arm}'
            out.macro(k + ':J', f['J_executed'], src, '{:.0f}')
            out.macro(k + ':ratio', f['coverage_ratio_exec_over_plan'], src, '{:.3f}')
            out.macro(k + ':nfz', nfz, src, '{:.0f}')
            out.macro(k + ':evac', str(evac), src)
            out.macro(k + ':sep', f['min_separation_3d_m_all_phases'], src)
        if 'ws' in by[m] and 'wsr' in by[m]:
            out.macro(f'r10:m{m}:Jgain', 100 * (by[m]['wsr']['J_executed'] / by[m]['ws']['J_executed'] - 1), src, '{:+.1f}')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r10_sitl', '\n'.join(lines), [src], 'R10 paired SITL flights (WS vs WS-R)')
    out.macro('r10:n_flights', str(len(fl)), src)
    out.macro('r10:sep_min', float(min(f['min_separation_3d_m_all_phases'] for f in fl)), src)
    out.macro('r10:coll', str(sum(f['airborne_collisions_mission'] for f in fl)), src)
    out.macro('r10:coll_tl', str(sum(len(f['airborne_collisions_takeoff_landing']) for f in fl)), src)
    out.macro('r10:trk_max', float(max(f['max_tracking_err_m'] for f in fl)), src)
    out.macro('r10:trk_p95_max', float(max(f['tracking_err_p95_m'] for f in fl)), src)
    pairs = [m for m in by if 'ws' in by[m] and 'wsr' in by[m]]
    out.macro('r10:n_pairs', str(len(pairs)), src)
    out.macro('r10:wsr_better', str(sum(1 for m in pairs if by[m]['wsr']['J_executed'] > by[m]['ws']['J_executed'])), src)
    big = [f for f in fl if f['n_uavs'] > 8]
    out.macro('r10:big_flown', str(len(big)), src)
    if big:
        f = big[0]
        out.macro('r10:big:n', str(f['n_uavs']), src)
        out.macro('r10:big:ratio', f['coverage_ratio_exec_over_plan'], src, '{:.3f}')
        out.macro('r10:big:sep', f['min_separation_3d_m_all_phases'], src)
        out.macro('r10:big:rtf', f['real_time_factor'], src, '{:.2f}')
