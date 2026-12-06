"""
Analysis of R19, WS-R with priced relocation (Relocation WS-R; "sws-r" in the result files); criteria fixed in docs/preregistrations/R19_SWSR_PREREGISTRATION.md
before the test runs.

Data
  primary    fresh scenarios (base seed 5000): results/ras/r19_partial_63512481 (269 of 270 tasks) plus the resumed
             task in results/ras/r19_final_63641057.
  secondary  the R13/R18 scenarios (base seed 1000), two files: from the first only N = 100 (the process was stopped
             when all its N = 100 units were complete), from the second everything (N = 5, 20). See VASTAI_LOG.
  missions   30-min missions with belief update on both scenario sets.

Conventions as R18: unit = scenario; mean over the 7 change types and the seeds; coverage = executed coverage as % of
the per-change lattice bound; distance = team km; two-sided paired Wilcoxon; Holm over all tests of one hypothesis;
bootstrap 95 % CI of the mean paired difference; TOST with a +-1 pp margin. Called from analyze.py.
"""
import glob
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from analyze import RES, boot_ci, holm, load, pfmt, tost, wilcoxon
from analyze_r18 import INC_NAME, _paired, _per_scen, _prep, slug

PRIMARY = 'sws-r lam1'
INCS = ['greedy', 'greedy+ls', 'de']
NAME = {'repair only': 'Repair only', 'de-wsr 4000': 'DE WS-R (4000)',
        'greedy re-placement + LS': 'Greedy re-placement + LS', 'greedy re-placement': 'Greedy re-placement',
        'RCG 60': 'Reach-limited greedy, 60\\,m', 'RCG 120': 'Reach-limited greedy, 120\\,m',
        'RCG 360': 'Reach-limited greedy, 360\\,m', 'RCG 720': 'Reach-limited greedy, 720\\,m',
        'lloyd 1': 'Lloyd, 1 step', 'lloyd 5': 'Lloyd, 5 steps', 'lloyd conv': 'Lloyd, converged',
        'do nothing': 'Do nothing',
        'sws-r lam0': 'Reloc.\\ WS-R, $\\lambda{=}0$', 'sws-r lam1': 'Reloc.\\ WS-R, $\\lambda{=}1$', 'sws-r lam3': 'Reloc.\\ WS-R, $\\lambda{=}3$',
        'sws-r lam10': 'Reloc.\\ WS-R, $\\lambda{=}10$', 'sws-r lam30': 'Reloc.\\ WS-R, $\\lambda{=}30$',
        'sws-r lam1 notrack': 'Reloc.\\ WS-R, $\\lambda{=}1$, no track rule', 'sws-r lam0 polish': 'Reloc.\\ WS-R, $\\lambda{=}0$ + polish',
        'static': 'Do nothing', 'cmaes-wsr': 'CMA-ES WS-R', 'RCG-A': 'Reach-limited greedy, adaptive'}
MAIN = ['repair only', 'de-wsr 4000', 'greedy re-placement + LS', 'RCG 120', 'sws-r lam0', 'sws-r lam1']


def _files():
    f = lambda p: sorted(glob.glob(str(RES / p)))
    prim = f('r19_partial_63512481/r19_replan_s5000_*.jsonl') + f('r19_final_63641057/r19_replan_s5000_*.jsonl')
    sec = f('r19_final_63641057/r19_replan_s1000_*.jsonl')
    return prim, sec, f('r19_final_63641057/r19_mission_s5000_*.jsonl'), f('r19_final_63641057/r19_mission_s1000_*.jsonl')


def available():
    prim, sec, m5, m1 = _files()
    return len(prim) == 2 and len(sec) == 2 and m5 and m1


def _load_replan(paths, first_only_n100=False):
    srcs, rows = [], []
    for i, p in enumerate(paths):
        s, rr = load(p)
        srcs.append(s)
        if first_only_n100 and i == 0:                       # merge rule of the split run
            rr = [r for r in rr if r['n_uavs'] == 100]
        rows += rr
    key = lambda r: (r['scenario'], r['n_uavs'], r['incumbent'], r['change'])
    done = {key(r) for r in rows if r.get('method') == 'de-wsr 4000' and r.get('seed') == 4}
    rows = [r for r in rows if key(r) in done]               # complete units only
    return srcs, _prep(rows), len(done)


def _mcnemar(a_fail, b_fail):
    """Exact McNemar on paired binary outcomes (dicts case -> bool)."""
    ks = set(a_fail) & set(b_fail)
    b = sum(a_fail[k] and not b_fail[k] for k in ks)
    c = sum(b_fail[k] and not a_fail[k] for k in ks)
    return (1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)), b, c


def replan(out):
    prim, sec, _, _ = _files()
    srcs, runs, units = _load_replan(prim)
    out.macro('r19:units', str(units), srcs)
    out.macro('r19:n_scen', str(len({r['scenario'] for r in runs})), srcs)
    ns = sorted({r['n_uavs'] for r in runs})
    methods = sorted({r['method'] for r in runs})
    base = [m for m in methods if not m.startswith('sws-r')]
    cache = {(m, n, inc, k): _per_scen(runs, m, n, inc, k) for m in methods for n in ns for inc in INCS
             for k in ('pct', 'km', 'ipct')}
    mean = lambda m, n, inc, k: float(np.mean(list(cache[(m, n, inc, k)].values())))
    rej = defaultdict(dict)
    tms = defaultdict(list)
    for r in runs:
        rej[(r['method'], r['n_uavs'], r['incumbent'])][(r['scenario'], r['change'], r['seed'])] = not r['sched_ok']
        tms[(r['method'], r['n_uavs'])].append(r['time_ms'] / 1000)

    def rejpct(m, n, inc):
        v = list(rej[(m, n, inc)].values())
        return 100 * float(np.mean(v))

    # tables: main (good and poor start) and full (supplement, all methods and starts)
    for name, incs, meths in (('tab_r19_main', ['greedy+ls', 'de'], MAIN), ('tab_r19_full', INCS, methods)):
        for inc in incs:
            lines = [r'\begin{tabular}{l' + 'rrr' * len(ns) + '}', r'\toprule',
                     ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
                     ' '.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(ns))),
                     'Method' + ' & Cov. & km & Rej.' * len(ns) + r'\\', r'\midrule']
            for m in meths:
                cells = []
                for n in ns:
                    c, km, rj = mean(m, n, inc, 'pct'), mean(m, n, inc, 'km'), rejpct(m, n, inc)
                    cells += [f'{c:.1f}', f'{km:.2f}', f'{rj:.1f}']
                    tag = f'r19:{slug(inc)}:{slug(m)}:N{n}'
                    out.macro(tag + ':cov', c, srcs)
                    out.macro(tag + ':km', km, srcs, '{:.2f}')
                    out.macro(tag + ':rej', rj, srcs)
                lines.append(NAME.get(m, m) + ' & ' + ' & '.join(cells) + r'\\')
            lines += [r'\bottomrule', r'\end{tabular}']
            out.table(f'{name}_{slug(inc)}', '\n'.join(lines) + '\n', srcs,
                      f'R19 fresh scenarios: coverage (% of bound), team km, scheduler rejections (%), start {inc}')

    cells_ = [(n, inc) for n in ns for inc in INCS]

    def contrast(a, b, k, n, inc):
        x, y = _paired(cache[(a, n, inc, k)], cache[(b, n, inc, k)])
        return x - y, wilcoxon(x, y)

    # H1: Relocation WS-R lambda 1 not dominated by any baseline (R18 A2 rule; Holm within the cell)
    h1 = 0
    for n, inc in cells_:
        tests = [(b, k, *contrast(PRIMARY, b, k, n, inc)) for b in base for k in ('pct', 'km')]
        adj = dict(zip([(t[0], t[1]) for t in tests], holm([t[3] for t in tests])))
        dom = [b for b in base if mean(b, n, inc, 'pct') >= mean(PRIMARY, n, inc, 'pct')
               and mean(b, n, inc, 'km') <= mean(PRIMARY, n, inc, 'km')
               and (adj[(b, 'pct')] < 0.05 or adj[(b, 'km')] < 0.05)]
        out.macro(f'r19:h1:{slug(inc)}:N{n}', 'yes' if not dom else 'no', srcs)
        out.macro(f'r19:h1:{slug(inc)}:N{n}:by', ', '.join(NAME.get(b, b) for b in dom) or 'none', srcs)
        h1 += not dom
    out.macro('r19:h1:cells', str(h1), srcs)

    # H2-H4: contrasts of Relocation WS-R lambda 1 against one baseline; Holm over all tests of the hypothesis
    summary = [r'\begin{tabular}{llrrrr}', r'\toprule',
               r'$N$ & Start & vs.\ greedy + LS & & vs.\ reach-lim.\ 120\,m & vs.\ DE WS-R\\',
               r' & & $\Delta$cov. (pp) & $\Delta$km & $\Delta$cov. (pp) & $\Delta$cov. (pp)\\', r'\midrule']
    res = {}
    for hyp, b in (('h2', 'RCG 120'), ('h3', 'greedy re-placement + LS'), ('h4', 'de-wsr 4000')):
        tests = []
        for n, inc in cells_:
            for k in ('pct', 'km'):
                d, p = contrast(PRIMARY, b, k, n, inc)
                tests.append((n, inc, k, d, p))
        adj = holm([t[-1] for t in tests])
        for (n, inc, k, d, _), pa in zip(tests, adj):
            tag = f'r19:{hyp}:{slug(inc)}:N{n}:{k}'
            fmt = '{:+.2f}' if k == 'km' else '{:+.1f}'
            ci = boot_ci(d)
            out.macro(tag, float(d.mean()), srcs, fmt)
            out.macro(tag + ':lo', ci[0], srcs, fmt)
            out.macro(tag + ':hi', ci[1], srcs, fmt)
            out.macro(tag + ':p', pfmt(pa), srcs)
            res[(hyp, n, inc, k)] = (float(d.mean()), pa, d)
    ok = {'h2': 0, 'h3': 0, 'h4': 0}
    tost_p = holm([tost(res[('h3', n, inc, 'pct')][2], 1.0) for n, inc in cells_])
    for (n, inc), tp in zip(cells_, tost_p):
        dc, pc, _ = res[('h2', n, inc, 'pct')]
        dk, pk, _ = res[('h2', n, inc, 'km')]
        h2 = dc >= 0 and dk <= 0 and (pc < 0.05 or pk < 0.05)
        dc3, pc3, _ = res[('h3', n, inc, 'pct')]
        dk3, pk3, _ = res[('h3', n, inc, 'km')]
        h3 = (tp < 0.05 or (dc3 > 0 and pc3 < 0.05)) and dk3 < 0 and pk3 < 0.05
        dc4, pc4, _ = res[('h4', n, inc, 'pct')]
        h4 = dc4 > 0 and pc4 < 0.05
        for hyp, v in (('h2', h2), ('h3', h3), ('h4', h4)):
            out.macro(f'r19:{hyp}:{slug(inc)}:N{n}', 'yes' if v else 'no', srcs)
            ok[hyp] += bool(v)
        out.macro(f'r19:h3:{slug(inc)}:N{n}:tost', pfmt(tp), srcs)
        mark = lambda v: r'$^{\ast}$' if v else ''
        summary.append(f'{n} & {INC_NAME[inc]} & {dc3:+.1f}{mark(tp < 0.05)} & {dk3:+.2f}{mark(pk3 < 0.05)} & '
                       f'{dc:+.1f}{mark(pc < 0.05)} & {dc4:+.1f}{mark(pc4 < 0.05)}' + r'\\')
    for hyp, v in ok.items():
        out.macro(f'r19:{hyp}:cells', str(v), srcs)
    summary += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r19_tests', '\n'.join(summary) + '\n', srcs,
              'R19 pre-registered contrasts of Relocation WS-R lambda 1 per N and start (mean paired difference; * = Holm p < 0.05; '
              'for greedy + LS coverage * = equivalent within 1 pp by TOST)')

    # H6: scheduler rejections at N = 100, exact McNemar on paired plans (pooled over starts)
    n = max(ns)
    pool = lambda m: {(inc, *k): v for inc in INCS for k, v in rej[(m, n, inc)].items()}
    a = pool(PRIMARY)
    out.macro('r19:h6:swsr:rej', 100 * float(np.mean(list(a.values()))), srcs, '{:.2f}')
    out.macro('r19:h6:swsr:k', str(sum(a.values())), srcs)
    out.macro('r19:h6:swsr:n', str(len(a)), srcs)
    tests = []
    for b in ('greedy re-placement + LS', 'RCG 120', 'sws-r lam1 notrack'):
        bb = pool(b)
        p, x, y = _mcnemar(a, bb)
        tests.append((b, p, bb))
    for (b, _, bb), pa in zip(tests, holm([t[1] for t in tests])):
        rb = 100 * float(np.mean(list(bb.values())))
        out.macro(f'r19:h6:{slug(b)}:rej', rb, srcs, '{:.2f}')
        out.macro(f'r19:h6:{slug(b)}:k', str(sum(bb.values())), srcs)
        out.macro(f'r19:h6:{slug(b)}:p', pfmt(pa), srcs)
        out.macro(f'r19:h6:{slug(b)}', 'yes' if pa < 0.05 and rb > 100 * np.mean(list(a.values())) else 'no', srcs)

    # H7: solve time at N = 100 (no claim)
    for m in (PRIMARY, 'RCG 120', 'greedy re-placement + LS', 'de-wsr 4000'):
        out.macro(f'r19:time:{slug(m)}:N{n}', float(np.median(tms[(m, n)])), srcs, '{:.2f}')
        out.macro(f'r19:time:{slug(m)}:N{n}:p95', float(np.percentile(tms[(m, n)], 95)), srcs, '{:.1f}')

    # ablation: effect of the CMA-ES polish on coverage (largest absolute change of a cell mean)
    out.macro('r19:polish:maxdiff', max(abs(mean('sws-r lam0 polish', nn, inc, 'pct') - mean('sws-r lam0', nn, inc, 'pct'))
                                        for nn in ns for inc in INCS), srcs, '{:.2f}')
    # ablation: UAVs moved by Relocation WS-R lambda 1
    for nn in ns:
        mv = [r['moved_uavs'] for r in runs if r['method'] == PRIMARY and r['n_uavs'] == nn and r['incumbent'] == 'greedy+ls']
        out.macro(f'r19:moved:greedypls:N{nn}', float(np.mean(mv)), srcs)

    # secondary data: reproduction against R13 and the same table
    s2, runs2, units2 = _load_replan(sec, first_only_n100=True)
    out.macro('r19:sec:units', str(units2), s2)
    r13p = sorted(glob.glob(str(RES / 'r13_replan_2*.jsonl')))
    if r13p:
        s13, rows13 = load(r13p[-1])
        r13 = _prep(rows13)
        worst = 0.0
        for m in ('repair only', 'greedy re-placement + LS', 'RCG 120', 'RCG 360', 'de-wsr 4000'):
            for nn in ns:
                a_ = [r['pct'] for r in r13 if r['method'] == m and r['n_uavs'] == nn and r['seed'] < 5]
                b_ = [r['pct'] for r in runs2 if r['method'] == m and r['n_uavs'] == nn]
                if a_ and b_:
                    worst = max(worst, abs(float(np.mean(a_)) - float(np.mean(b_))))
        out.macro('r19:repro:maxdiff', worst, s2 + [s13], '{:.2f}')
        out.macro('r19:repro:ok', 'yes' if worst <= 0.1 else 'no', s2 + [s13])
    c2 = {(m, nn, inc, k): _per_scen(runs2, m, nn, inc, k) for m in MAIN for nn in ns for inc in INCS for k in ('pct', 'km')}
    for inc in ('greedy+ls', 'de'):
        lines = [r'\begin{tabular}{l' + 'rr' * len(ns) + '}', r'\toprule',
                 ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{$N{{=}}{nn}$}}' for nn in ns) + r'\\',
                 'Method' + ' & Cov. & km' * len(ns) + r'\\', r'\midrule']
        for m in MAIN:
            cells = []
            for nn in ns:
                c = float(np.mean(list(c2[(m, nn, inc, 'pct')].values())))
                km = float(np.mean(list(c2[(m, nn, inc, 'km')].values())))
                cells += [f'{c:.1f}', f'{km:.2f}']
                out.macro(f'r19:sec:{slug(inc)}:{slug(m)}:N{nn}:cov', c, s2)
                out.macro(f'r19:sec:{slug(inc)}:{slug(m)}:N{nn}:km', km, s2, '{:.2f}')
            lines.append(NAME.get(m, m) + ' & ' + ' & '.join(cells) + r'\\')
        lines += [r'\bottomrule', r'\end{tabular}']
        out.table(f'tab_r19_sec_{slug(inc)}', '\n'.join(lines) + '\n', s2,
                  f'R19 on the R13/R18 scenarios: coverage (% of bound) and team km, start {inc}')


def missions(out):
    _, _, m5, m1 = _files()
    meths = ['static', 'greedy re-placement + LS', 'RCG 360', 'RCG-A', 'cmaes-wsr', 'sws-r lam0', 'sws-r lam1']
    for label, path in (('', m5[-1]), ('sec:', m1[-1])):
        src, rows = load(path)
        ns = sorted({r['n_uavs'] for r in rows})

        def per(m, n, k):
            d = defaultdict(list)
            for r in rows:
                if r['method'] == m and r['n_uavs'] == n:
                    d[r['scenario']].append(r[k])
            return {s: float(np.mean(v)) for s, v in d.items()}
        lines = [r'\begin{tabular}{l' + 'rr' * len(ns) + '}', r'\toprule',
                 ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{$N{{=}}{n}$}}' for n in ns) + r'\\',
                 'Method' + ' & $P_D$ & km' * len(ns) + r'\\', r'\midrule']
        for m in meths:
            cells = []
            for n in ns:
                pd_ = 100 * float(np.mean(list(per(m, n, 'pd_final').values())))
                km = float(np.mean(list(per(m, n, 'km').values())))
                cells += [f'{pd_:.1f}', f'{km:.1f}']
                out.macro(f'r19:miss:{label}{slug(m)}:N{n}:pd', pd_, src)
                out.macro(f'r19:miss:{label}{slug(m)}:N{n}:km', km, src)
            lines.append(NAME.get(m, m) + ' & ' + ' & '.join(cells) + r'\\')
        lines += [r'\bottomrule', r'\end{tabular}']
        out.table('tab_r19_missions' + ('_sec' if label else ''), '\n'.join(lines) + '\n', [src],
                  '30-min missions with belief update, Relocation WS-R added: detected fraction (%) and team km'
                  + (' (R13 scenarios)' if label else ' (fresh scenarios)'))
        # H5: detection equivalent (TOST +-1 pp) or higher than greedy + LS, with lower km; Holm over the 3 team sizes
        res = []
        for n in ns:
            x, y = _paired({s: 100 * v for s, v in per(PRIMARY, n, 'pd_final').items()},
                           {s: 100 * v for s, v in per('greedy re-placement + LS', n, 'pd_final').items()})
            kx, ky = _paired(per(PRIMARY, n, 'km'), per('greedy re-placement + LS', n, 'km'))
            res.append((n, x - y, tost(x - y, 1.0), wilcoxon(x, y), kx - ky, wilcoxon(kx, ky)))
        tp, wp, kp = holm([r[2] for r in res]), holm([r[3] for r in res]), holm([r[5] for r in res])
        for (n, d, _, _, dk, _), a, b, c in zip(res, tp, wp, kp):
            tag = f'r19:h5:{label}N{n}'
            ci, cik = boot_ci(d), boot_ci(dk)
            out.macro(tag + ':pd', float(d.mean()), src, '{:+.1f}')
            out.macro(tag + ':pd:lo', ci[0], src, '{:+.1f}')
            out.macro(tag + ':pd:hi', ci[1], src, '{:+.1f}')
            out.macro(tag + ':tost', pfmt(a), src)
            out.macro(tag + ':km', float(dk.mean()), src, '{:+.1f}')
            out.macro(tag + ':km:lo', cik[0], src, '{:+.1f}')
            out.macro(tag + ':km:hi', cik[1], src, '{:+.1f}')
            out.macro(tag + ':km:p', pfmt(c), src)
            holds = (a < 0.05 or (d.mean() > 0 and b < 0.05)) and dk.mean() < 0 and c < 0.05
            out.macro(tag, 'yes' if holds else 'no', src)
            x2, y2 = _paired({s: 100 * v for s, v in per(PRIMARY, n, 'pd_final').items()},
                             {s: 100 * v for s, v in per('cmaes-wsr', n, 'pd_final').items()})
            out.macro(f'r19:miss:{label}swsr:vs:cmaes:N{n}', float((x2 - y2).mean()), src, '{:+.1f}')
