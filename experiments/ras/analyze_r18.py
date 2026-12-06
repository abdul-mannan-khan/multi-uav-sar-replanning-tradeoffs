"""
Analysis of the Access-2026-50972 resubmission blocks (pre-registered in docs/preregistrations/ACCESS_R18_PREREGISTRATION.md):

  A  coverage-movement front: R13 replan rows (restarts, re-placement, RCG, WS-R) pooled with R18 replan rows
     (Lloyd, WS-R with movement cost, WS-R on the 300 s integral); R18 rows of methods also in R13 are used
     only for the reproduction check.
  B  exact optimum on the reduced lattice (R13 milp).
  C  sensitivity and binding constraints (R18 sens).
  D  tuning for large teams (R18 tune + test).
  +  belief-update missions (R13 mission), answering R1-M8.

Conventions (as pre-registered): unit = scenario; per scenario x incumbent x N, mean over the 7 change types and
over seeds; coverage = executed effective coverage as % of the per-change Nemhauser bound; distance = team km;
two-sided paired Wilcoxon, Holm within each named family, bootstrap 95 % CI of the mean paired difference.
Called from analyze.py; writes through its Out object.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from analyze import boot_ci, holm, load, pfmt, wilcoxon

R13_METHODS = ['do nothing', 'repair only', 'de-wsr 500', 'cmaes-wsr 500', 'de-wsr 4000', 'de restart 4000',
               'greedy re-placement', 'greedy re-placement + LS', 'RCG inf + Hungarian', 'RCG 60', 'RCG 120',
               'RCG 360', 'RCG 720', 'RCG-A']
R18_METHODS = ['lloyd 1', 'lloyd 5', 'lloyd conv', 'de-wsr 4000 lam1', 'de-wsr 4000 lam3', 'de-wsr 4000 lam10',
               'de-wsr 4000 lam30', 'de-wsr 4000 int']
REPRO = {'do nothing': 'do nothing', 'repair only': 'repair only', 'greedy re-placement + LS': 'greedy re-placement + LS',
         'RCG 120': 'RCG 120', 'RCG 360': 'RCG 360', 'de-wsr 4000': 'de-wsr 4000 lam0'}
NAME = {'do nothing': 'Do nothing', 'repair only': 'Repair only', 'de-wsr 500': 'DE WS-R (500)',
        'cmaes-wsr 500': 'CMA-ES WS-R (500)', 'de-wsr 4000': 'DE WS-R (4000)', 'de restart 4000': 'DE restart (4000)',
        'greedy re-placement': 'Greedy re-placement', 'greedy re-placement + LS': 'Greedy re-placement + LS',
        'RCG inf + Hungarian': 'Reach-limited greedy, no limit', 'RCG 60': 'Reach-limited greedy, 60\\,m',
        'RCG 120': 'Reach-limited greedy, 120\\,m', 'RCG 360': 'Reach-limited greedy, 360\\,m',
        'RCG 720': 'Reach-limited greedy, 720\\,m', 'RCG-A': 'Reach-limited greedy, adaptive',
        'lloyd 1': 'Lloyd, 1 step', 'lloyd 5': 'Lloyd, 5 steps', 'lloyd conv': 'Lloyd, converged',
        'de-wsr 4000 lam1': 'DE WS-R, $\\lambda{=}1$', 'de-wsr 4000 lam3': 'DE WS-R, $\\lambda{=}3$',
        'de-wsr 4000 lam10': 'DE WS-R, $\\lambda{=}10$', 'de-wsr 4000 lam30': 'DE WS-R, $\\lambda{=}30$',
        'de-wsr 4000 int': 'DE WS-R, 300\\,s objective'}
INC_NAME = {'greedy': 'Greedy', 'greedy+ls': 'Greedy + LS', 'de': 'CFDE'}


def slug(m):
    return (m.lower().replace(' + ', 'p').replace(' ', '').replace('+', 'p').replace('-', '')
            .replace('(', '').replace(')', ''))


def _prep(rows):
    key = lambda r: (r['scenario'], r['n_uavs'], r['incumbent'], r['change'], r.get('variant'))  # sens: bound per variant
    ub = {key(r): r['upper_bound'] for r in rows if r.get('bound')}
    runs = []
    for r in rows:
        if r.get('bound'):
            continue
        u = ub[key(r)]
        r['pct'] = 100 * r['eff'] / u
        r['ipct'] = 100 * r['int_eff_300s'] / u
        r['km'] = r['dist_sum_m'] / 1000
        runs.append(r)
    return runs


def _per_scen(runs, meth, n, inc, key):
    """scenario -> mean over changes and seeds (pre-registered aggregation)."""
    d = defaultdict(list)
    for r in runs:
        if r['method'] == meth and r['n_uavs'] == n and (inc is None or r['incumbent'] == inc):
            d[r['scenario']].append(r[key])
    return {s: float(np.mean(v)) for s, v in d.items()}


def _paired(a, b):
    ks = sorted(set(a) & set(b))
    return np.array([a[k] for k in ks]), np.array([b[k] for k in ks])


# ================================================================ Block A
def front(out, r13_path, r18_path=None):
    s13, rows13 = load(r13_path)
    runs = _prep(rows13)
    runs = [r for r in runs if r['method'] in R13_METHODS]
    srcs = [s13]
    methods = list(R13_METHODS)
    if r18_path:
        s18, rows18 = load(r18_path)
        srcs.append(s18)
        r18 = _prep(rows18)
        _repro(out, runs, r18, srcs)
        runs += [r for r in r18 if r['method'] in R18_METHODS]
        methods += [m for m in R18_METHODS if any(r['method'] == m for r in r18)]
    ns = sorted({r['n_uavs'] for r in runs})
    incs = ['greedy', 'greedy+ls', 'de']
    out.macro('front:n_scen', str(len({r['scenario'] for r in runs})), srcs)
    out.macro('front:n_methods', str(len(methods)), srcs)

    cache = {}
    for n in ns:
        for inc in incs + [None]:
            for m in methods:
                for k in ('pct', 'km', 'ipct', 'feasible'):
                    cache[(m, n, inc, k)] = _per_scen(runs, m, n, inc, k)

    def mean(m, n, inc, k):
        v = cache[(m, n, inc, k)]
        return float(np.mean(list(v.values()))) if v else float('nan')

    # one table per incumbent: coverage, km, 300 s integral per N
    for inc in incs:
        lines = [r'\begin{tabular}{l' + 'rrr' * len(ns) + '}', r'\toprule',
                 ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
                 ' '.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ns))),
                 'Method' + ' & Cov. & km & 300\\,s' * len(ns) + r'\\', r'\midrule']
        for m in methods:
            cells = []
            for n in ns:
                c, km, ii = mean(m, n, inc, 'pct'), mean(m, n, inc, 'km'), mean(m, n, inc, 'ipct')
                cells += [f'{c:.1f}', f'{km:.2f}', f'{ii:.1f}']
                tag = f'front:{slug(inc)}:{slug(m)}:N{n}'
                out.macro(tag + ':cov', c, srcs)
                out.macro(tag + ':km', km, srcs, '{:.2f}')
                out.macro(tag + ':int', ii, srcs)
            lines.append(NAME.get(m, m) + ' & ' + ' & '.join(cells) + r'\\')
        lines += [r'\bottomrule', r'\end{tabular}']
        out.table(f'tab_front_{slug(inc)}', '\n'.join(lines) + '\n', srcs,
                  f'Coverage (% of bound), team km and 300 s integral per method and N, incumbent {inc}')

    # A1, A3, A4, A5 contrasts (pooled over incumbents per scenario; Holm within each family)
    fams = {
        'a1': [('de-wsr 4000', 'de restart 4000', k) for k in ('pct', 'km', 'ipct')],
        'a3': [('de-wsr 4000', 'repair only', 'pct')],
        'a4': [('de-wsr 4000', b, k) for b in ('RCG 120', 'lloyd conv') for k in ('pct', 'km')],
        'a5': [('de-wsr 4000 int', 'de-wsr 4000', 'ipct')] + [('de-wsr 4000 lam30', 'de-wsr 4000', k) for k in ('pct', 'km')],
    }
    for fam, tests in fams.items():
        res = []
        for a, b, k in tests:
            for n in ns:
                x, y = _paired(cache.get((a, n, None, k), {}), cache.get((b, n, None, k), {}))
                if len(x) < 2:
                    continue
                d = x - y
                res.append((a, b, k, n, float(d.mean()), boot_ci(d), wilcoxon(x, y)))
        if not res:
            continue
        adj = holm([r[-1] for r in res])
        for (a, b, k, n, dm, ci, _), pa in zip(res, adj):
            tag = f'{fam}:{slug(a)}:vs:{slug(b)}:{k}:N{n}'
            fmt = '{:+.2f}' if k == 'km' else '{:+.1f}'
            out.macro(tag, dm, srcs, fmt)
            out.macro(tag + ':lo', ci[0], srcs, fmt)
            out.macro(tag + ':hi', ci[1], srcs, fmt)
            out.macro(tag + ':p', pfmt(pa), srcs)

    # Descriptive (not pre-registered): reach-limited greedy 120 m minus DE WS-R 4000 per starting deployment,
    # because the pooled A4 contrast mixes good (greedy) and poor (DE, large N) starts. Mean paired difference, 95 % CI.
    for inc in incs:
        for n in ns:
            for k in ('pct', 'km'):
                x, y = _paired(cache[('RCG 120', n, inc, k)], cache[('de-wsr 4000', n, inc, k)])
                d = x - y
                ci = boot_ci(d)
                tag = f'a4s:{slug(inc)}:rcg120:vs:dewsr4000:{k}:N{n}'
                fmt = '{:+.2f}' if k == 'km' else '{:+.1f}'
                out.macro(tag, float(d.mean()), srcs, fmt)
                out.macro(tag + ':lo', ci[0], srcs, fmt)
                out.macro(tag + ':hi', ci[1], srcs, fmt)
    # Seed-to-seed spread of the evolutionary replanners (justifies the +-1 pp equivalence margin): SD over seeds of
    # the coverage of one case (scenario x start x change), median over cases.
    for m in ('de-wsr 4000', 'de restart 4000', 'cmaes-wsr 500'):
        for n in ns:
            d = defaultdict(list)
            for r in runs:
                if r['method'] == m and r['n_uavs'] == n:
                    d[(r['scenario'], r['incumbent'], r['change'])].append(r['pct'])
            sd = [float(np.std(v, ddof=1)) for v in d.values() if len(v) > 2]
            out.macro(f'seedsd:{slug(m)}:N{n}', float(np.median(sd)), srcs, '{:.2f}')
            out.macro(f'seedsd:{slug(m)}:N{n}:p90', float(np.percentile(sd, 90)), srcs, '{:.2f}')

    # A5 monotonicity of distance in lambda
    lams = [m for m in ('de-wsr 4000', 'de-wsr 4000 lam1', 'de-wsr 4000 lam3', 'de-wsr 4000 lam10', 'de-wsr 4000 lam30')
            if (m, ns[0], None, 'km') in cache and cache[(m, ns[0], None, 'km')]]
    if len(lams) == 5:
        for n in ns:
            kms = [mean(m, n, None, 'km') for m in lams]
            out.macro(f'a5:monotone:N{n}', 'yes' if all(np.diff(kms) <= 1e-9) else 'no', srcs)
            out.macro(f'a5:kmsaved:N{n}', kms[0] - kms[-1], srcs, '{:.2f}')
            out.macro(f'a5:covlost:N{n}', mean('de-wsr 4000', n, None, 'pct') - mean('de-wsr 4000 lam30', n, None, 'pct'),
                      srcs, '{:.2f}')

    # A2 dominance per (N, incumbent): Holm over all pairwise tests in the cell
    dom_lines = [r'\begin{tabular}{llp{0.62\linewidth}}', r'\toprule', r'$N$ & Start & Non-dominated methods\\', r'\midrule']
    for n in ns:
        for inc in incs:
            ms = [m for m in methods if cache[(m, n, inc, 'pct')]]
            tests, keys = [], []
            for a, b in combinations(ms, 2):
                for k in ('pct', 'km'):
                    x, y = _paired(cache[(a, n, inc, k)], cache[(b, n, inc, k)])
                    tests.append(wilcoxon(x, y))
                    keys.append((a, b, k))
            adj = dict(zip(keys, holm(tests))) if tests else {}
            dominated = set()
            for a, b in combinations(ms, 2):
                for x, y in ((a, b), (b, a)):
                    cx, cy = mean(x, n, inc, 'pct'), mean(y, n, inc, 'pct')
                    kx, ky = mean(x, n, inc, 'km'), mean(y, n, inc, 'km')
                    pk = (a, b) if (a, b, 'pct') in adj else (b, a)
                    sig = adj[(*pk, 'pct')] < 0.05 or adj[(*pk, 'km')] < 0.05
                    if cx >= cy and kx <= ky and sig:
                        dominated.add(y)
            nd = [m for m in ms if m not in dominated]
            out.macro(f'a2:{slug(inc)}:N{n}:wsr4000', 'yes' if 'de-wsr 4000' in nd else 'no', srcs)
            out.macro(f'a2:{slug(inc)}:N{n}:restart', 'yes' if 'de restart 4000' in nd else 'no', srcs)
            dom_lines.append(f'{n} & {INC_NAME[inc]} & ' + ', '.join(NAME.get(m, m) for m in nd) + r'\\')
    dom_lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_front_nondominated', '\n'.join(dom_lines) + '\n', srcs,
              'Non-dominated replanners per N and incumbent (coverage up, distance down; Holm within cell)')
    _fig_front(out, cache, methods, ns, srcs)


def _repro(out, r13, r18, srcs):
    """Pre-registered reproduction check: means must agree within 0.1 pp."""
    worst = 0.0
    for m13, m18 in REPRO.items():
        for n in sorted({r['n_uavs'] for r in r18}):
            a = [r['pct'] for r in r13 if r['method'] == m13 and r['n_uavs'] == n and r['seed'] < 5]
            b = [r['pct'] for r in r18 if r['method'] == m18 and r['n_uavs'] == n]
            if a and b:
                worst = max(worst, abs(np.mean(a) - np.mean(b)))
    out.macro('a:repro:maxdiff', worst, srcs, '{:.2f}')
    out.macro('a:repro:ok', 'yes' if worst <= 0.1 else 'no', srcs)


def _fig_front(out, cache, methods, ns, srcs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    # family -> (method prefixes, colour, marker, legend label); colour and marker both differ (readable in grey)
    fam = [('ws', ('de-wsr', 'cmaes-wsr'), '#0f6f8f', 'o', 'Warm start (WS-R)'),
           ('rcg', ('RCG',), '#c2410c', 's', 'Reach-limited greedy'),
           ('gr', ('greedy',), '#15202b', '^', 'Greedy re-placement'),
           ('rs', ('de restart',), '#b42318', 'X', 'DE restart (4000)'),
           ('ll', ('lloyd',), '#7a5af8', 'D', 'Lloyd'),
           ('base', ('do nothing', 'repair only'), '#6b7785', 'P', 'Do nothing / repair only')]
    fig, axs = plt.subplots(1, len(ns), figsize=(7.16, 2.75))
    for ax, n in zip(np.atleast_1d(axs), ns):
        for m in methods:
            c, k = cache[(m, n, None, 'pct')], cache[(m, n, None, 'km')]
            if not c:
                continue
            f = next((f for f in fam if any(m.startswith(p) for p in f[1])), fam[-1])
            ax.scatter(max(np.mean(list(k.values())), 0.01), np.mean(list(c.values())), s=16, color=f[2], marker=f[3],
                       zorder=3, linewidths=0)
        ax.set_xscale('log')
        ax.set_title(f'$N={n}$', fontsize=8)
        ax.set_xlabel('team distance (km, log scale)', fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.3)
    np.atleast_1d(axs)[0].set_ylabel('coverage (% of bound)', fontsize=7)
    fig.legend(handles=[Line2D([], [], color=f[2], marker=f[3], linestyle='', markersize=4, label=f[4]) for f in fam],
               loc='lower center', ncol=6, fontsize=6.5, frameon=False, handletextpad=0.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.figure('fig_front', fig, srcs, 'Coverage against team distance per replanner and N (pooled over incumbents)')
    plt.close(fig)


# ================================================================ Block B
def milp(out, path):
    src, rows = load(path)
    lines = [r'\begin{tabular}{rrrrr}', r'\toprule',
             r'$N$ & Greedy & Greedy + LS & Optimum / bound & Instances\\', r'\midrule']
    for n in sorted({r['n_uavs'] for r in rows}):
        r = [x for x in rows if x['n_uavs'] == n and 'Optimal' in x.get('message', '')]
        g = 100 * np.array([x['greedy'] / x['obj'] for x in r])
        gl = 100 * np.array([x['greedy_ls'] / x['obj'] for x in r])
        ob = 100 * np.array([x['obj'] / x['nemhauser_ub'] for x in r])
        for k, v in (('greedy', g), ('greedyls', gl), ('optbound', ob)):
            out.macro(f'milp:{k}:N{n}', float(v.mean()), src)
            out.macro(f'milp:{k}:N{n}:min', float(v.min()), src)
        out.macro(f'milp:n:N{n}', str(len(r)), src)
        lines.append(f'{n} & {g.mean():.1f} & {gl.mean():.1f} & {ob.mean():.1f} & {len(r)}' + r'\\')
    allr = [x for x in rows if 'Optimal' in x.get('message', '')]
    out.macro('milp:greedyls:min', float(min(100 * x['greedy_ls'] / x['obj'] for x in allr)), src)
    out.macro('milp:greedy:min', float(min(100 * x['greedy'] / x['obj'] for x in allr)), src)
    out.macro('milp:n', str(len(allr)), src)
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_milp', '\n'.join(lines) + '\n', [src],
              'Greedy and greedy+LS as % of the exact optimum of the reduced lattice (MILP), and the optimum as % of the bound')


# ================================================================ belief-update missions (R13)
def missions(out, path):
    src, rows = load(path)
    meths = ['static', 'greedy re-placement', 'greedy re-placement + LS', 'RCG 360', 'RCG-A', 'cmaes-wsr']
    name = {'static': 'Do nothing', 'cmaes-wsr': 'CMA-ES WS-R'}
    ns = sorted({r['n_uavs'] for r in rows})
    lines = [r'\begin{tabular}{l' + 'rrr' * len(ns) + '}', r'\toprule',
             ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
             'Method' + ' & $P_D$ & ETD & km' * len(ns) + r'\\', r'\midrule']

    def per(m, n, k):
        d = defaultdict(list)
        for r in rows:
            if r['method'] == m and r['n_uavs'] == n:
                d[r['scenario']].append(r[k])
        return {s: float(np.mean(v)) for s, v in d.items()}
    for m in meths:
        cells = []
        for n in ns:
            pd_, etd, km = per(m, n, 'pd_final'), per(m, n, 'etd_s'), per(m, n, 'km')
            v = [100 * np.mean(list(pd_.values())), np.mean(list(etd.values())) / 60, np.mean(list(km.values()))]
            cells += [f'{v[0]:.1f}', f'{v[1]:.1f}', f'{v[2]:.1f}']
            out.macro(f'miss:{slug(m)}:N{n}:pd', v[0], src)
            out.macro(f'miss:{slug(m)}:N{n}:km', v[2], src)
        lines.append(NAME.get(m, name.get(m, m)) + ' & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_missions_belief', '\n'.join(lines) + '\n', [src],
              '30-min missions with belief update: detected fraction, expected time to detection (min), team km')
    res = []
    for n in ns:
        x, y = _paired({s: 100 * v for s, v in per('cmaes-wsr', n, 'pd_final').items()},
                       {s: 100 * v for s, v in per('greedy re-placement + LS', n, 'pd_final').items()})
        res.append((n, float((x - y).mean()), boot_ci(x - y), wilcoxon(x, y)))
    for (n, d, ci, _), pa in zip(res, holm([r[-1] for r in res])):
        out.macro(f'miss:wsr:vs:greedyls:N{n}', d, src, '{:+.1f}')
        out.macro(f'miss:wsr:vs:greedyls:N{n}:p', pfmt(pa), src)


# ================================================================ Block C
def sens(out, path):
    src, rows = load(path)
    bind = defaultdict(lambda: {'adm': [], 'unc': []})       # per variant, mean over the 30 scenarios
    for r in rows:
        if r.get('binding'):
            bind[r['variant']]['adm'].append(r['admissible_frac'])
            bind[r['variant']]['unc'].append(not r['unconstrained_greedy_feasible'])
    runs = _prep([r for r in rows if not r.get('binding')])
    variants = [v for v in ('base', 'p_base_0.6', 'alpha_x0.5', 'alpha_x2', 'half_20', 'half_40', 'prior_flat',
                            'battery_tight', 'relay_tight') if any(r['variant'] == v for r in runs)]
    vname = {'base': 'Base', 'p_base_0.6': '$P_{\\mathrm{base}}=0.6$', 'alpha_x0.5': 'Attenuation $\\times0.5$',
             'alpha_x2': 'Attenuation $\\times2$', 'half_20': 'Half-angle $20^\\circ$', 'half_40': 'Half-angle $40^\\circ$',
             'prior_flat': 'Prior flattened', 'battery_tight': 'Energy reach $0.6L$', 'relay_tight': 'Relay $0.4L$'}
    meths = ['repair only', 'de-wsr 4000', 'RCG 120', 'RCG 360', 'greedy re-placement + LS', 'lloyd conv',
             'de restart 4000']
    lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
             r'Variant & Admissible & Binds & WS-R cov. & RCG\,120 cov. & WS-R km & C1 & C2 / C3\\', r'\midrule']

    def per(v, m, k):
        d = defaultdict(list)
        for r in runs:
            if r['variant'] == v and r['method'] == m:
                d[r['scenario']].append(r[k])
        return {s: float(np.mean(x)) for s, x in d.items()}
    base_rank = None
    from scipy.stats import kendalltau
    for v in variants:
        cov = {m: per(v, m, 'pct') for m in meths}
        km = {m: per(v, m, 'km') for m in meths}
        mc = {m: np.mean(list(cov[m].values())) for m in meths}
        mk = {m: np.mean(list(km[m].values())) for m in meths}
        x, y = _paired(cov['de-wsr 4000'], cov['de restart 4000'])
        xk, yk = _paired(km['de-wsr 4000'], km['de restart 4000'])
        c1 = mc['de-wsr 4000'] >= mc['de restart 4000'] and mk['de-wsr 4000'] <= mk['de restart 4000'] and \
            (wilcoxon(x, y) < 0.05 or wilcoxon(xk, yk) < 0.05)
        c2 = all(mk['de-wsr 4000'] < mk[b] for b in ('RCG 120', 'greedy re-placement + LS', 'lloyd conv'))
        c3 = mc['RCG 120'] >= mc['de-wsr 4000']
        rank = [mc[m] for m in meths]
        tau = 1.0 if base_rank is None else float(kendalltau(base_rank, rank)[0])
        base_rank = base_rank or rank
        adm = 100 * float(np.mean(bind[v]['adm'])) if v in bind else float('nan')
        binds = 100 * float(np.mean(bind[v]['unc'])) if v in bind else float('nan')
        out.macro(f'sens:{slug(v)}:binds', binds, src, '{:.0f}')
        yn = lambda b: 'yes' if b else 'no'
        for k, val in (('c1', yn(c1)), ('c2', yn(c2)), ('c3', yn(c3))):
            out.macro(f'sens:{slug(v)}:{k}', val, src)
        out.macro(f'sens:{slug(v)}:tau', tau, src, '{:.2f}')
        out.macro(f'sens:{slug(v)}:adm', adm, src, '{:.0f}')
        lines.append(f'{vname[v]} & {adm:.0f}\\,\\% & {binds:.0f}\\,\\% & {mc["de-wsr 4000"]:.1f} & {mc["RCG 120"]:.1f} & '
                     f'{mk["de-wsr 4000"]:.2f} & {yn(c1)} & {yn(c2)} / {yn(c3)}' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_sens', '\n'.join(lines) + '\n', [src],
              'Sensitivity (N=20, greedy+LS start): admissible lattice share, share of scenarios where unconstrained greedy is infeasible, coverage, distance and pre-registered checks C1-C3')


# ================================================================ Block D
def tuning(out, tune_path, test_path):
    st, trows = load(tune_path)
    ss, rows = load(test_path)
    sel = __import__('analyze')._META[ss]['config']['selected']
    for key, s in sel.items():
        algo, n, b = key.split('|')
        out.macro(f'tune:{algo}:N{n}:B{b}:cfg', ', '.join(f'{k}={v}' for k, v in s['cfg'].items()), [st])
    ns = sorted({r['n_uavs'] for r in rows})
    lines = [r'\begin{tabular}{lr' + 'r' * len(ns) + '}', r'\toprule',
             'Method & Budget & ' + ' & '.join(f'$N{{=}}{n}$' for n in ns) + r'\\', r'\midrule']
    best = defaultdict(float)
    for r in rows:
        if r['feasible']:
            best[(r['n_uavs'], r['scenario'])] = max(best[(r['n_uavs'], r['scenario'])], r['score'])

    def per(algo, b, n):
        d = defaultdict(list)
        for r in rows:
            if r['algo'] == algo and r['budget'] == b and r['n_uavs'] == n:
                d[r['scenario']].append(100 * r['score'] / best[(n, r['scenario'])] if r['feasible'] else 0.0)
        return {s: float(np.mean(v)) for s, v in d.items()}
    combos = [('greedy', 0), ('greedy+ls', 0)] + sorted({(r['algo'], r['budget']) for r in rows if r['budget'] > 0})
    for algo, b in combos:
        cells = []
        for n in ns:
            v = per(algo, b, n)
            m = float(np.mean(list(v.values()))) if v else float('nan')
            cells.append(f'{m:.1f}')
            out.macro(f'tune:test:{slug(algo)}:B{b}:N{n}', m, [ss])
        lines.append(f'{algo} & {b if b else "--"} & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_tuned_large', '\n'.join(lines) + '\n', [st, ss],
              'Tuned DE and L-SHADE vs greedy and greedy+LS on the test scenarios (% of best per scenario)')
    res = []
    for algo in ('de', 'lshade'):
        for n in ns:
            x, y = _paired(per(algo, 20000, n), per('greedy+ls', 0, n))
            if len(x) > 1:
                res.append((algo, n, float((x - y).mean()), wilcoxon(x, y)))
    for (algo, n, d, _), pa in zip(res, holm([r[-1] for r in res])):
        out.macro(f'tune:{algo}:vs:greedyls:N{n}', d, [ss], '{:+.1f}')
        out.macro(f'tune:{algo}:vs:greedyls:N{n}:p', pfmt(pa), [ss])


# ================================================================ diagnosis from existing R13 data (no new runs)
def diagnosis(out, path):
    """(a) Share of replans in which a warm-started evolutionary solver returns the repaired incumbent unchanged
    (same planned coverage and same movement as 'repair only' on the same case).
    (b) Share of plans the departure scheduler rejects (sched_ok false; the UAVs then keep the incumbent),
    with Clopper-Pearson 95 % bounds over runs and the number of scenarios affected. Runs within a scenario are
    not independent, so the bounds describe the runs observed, not a population of scenarios."""
    from scipy.stats import beta
    src, rows = load(path)
    rows = [r for r in rows if not r.get('bound')]
    key = lambda r: (r['scenario'], r['n_uavs'], r['incumbent'], r['change'])
    rep = {key(r): r for r in rows if r['method'] == 'repair only'}
    ns = sorted({r['n_uavs'] for r in rows})
    for m in ('de-wsr 500', 'de-wsr 4000', 'cmaes-wsr 500'):
        for n in ns:
            rr = [r for r in rows if r['method'] == m and r['n_uavs'] == n]
            same = sum(abs(r['eff_plan'] - rep[key(r)]['eff_plan']) < 1e-9
                       and abs(r['dist_sum_m'] - rep[key(r)]['dist_sum_m']) < 1e-6 for r in rr)
            out.macro(f'diag:unchanged:{slug(m)}:N{n}', 100 * same / len(rr), src)
            out.macro(f'diag:unchanged:{slug(m)}:N{n}:k', str(same), src)
            out.macro(f'diag:unchanged:{slug(m)}:N{n}:n', str(len(rr)), src)
    meths = ['greedy re-placement', 'greedy re-placement + LS', 'RCG 60', 'RCG 120', 'RCG 360', 'RCG inf', 'RCG-A',
             'de-wsr 4000', 'de restart 4000', 'cmaes-wsr 500']
    lines = [r'\begin{tabular}{l' + 'r' * len(ns) + '}', r'\toprule',
             'Method & ' + ' & '.join(f'$N={n}$' for n in ns) + r'\\', r'\midrule']
    for m in meths:
        cells = []
        for n in ns:
            rr = [r for r in rows if r['method'] == m and r['n_uavs'] == n]
            k = sum(not r['sched_ok'] for r in rr)
            lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, len(rr) - k + 1))
            hi = 1.0 if k == len(rr) else float(beta.ppf(0.975, k + 1, len(rr) - k))
            sc = len({r['scenario'] for r in rr if not r['sched_ok']})
            b = f'diag:reject:{slug(m)}:N{n}'
            out.macro(b, 100 * k / len(rr), src)
            out.macro(b + ':lo', 100 * lo, src)
            out.macro(b + ':hi', 100 * hi, src)
            out.macro(b + ':k', str(k), src)
            out.macro(b + ':n', str(len(rr)), src)
            out.macro(b + ':scen', str(sc), src)
            cells.append(f'{100 * k / len(rr):.1f} ({k}/{len(rr)})')
        lines.append(f'{m} & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_diag_reject', '\n'.join(lines) + '\n', [src],
              'Share of plans rejected by the departure scheduler (%, count/runs) per method and team size, R13')
