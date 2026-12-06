"""
R21 - PPO placement policy with an admissibility mask (Reviewer 1, Major 9).
Preregistration: docs/preregistrations/R21_MASKED_PPO_PREREGISTRATION.md. Called from analyze.py.

Coverage is in percent of the normalizer (inadmissible = 0), as in the R4/R9 comparison. Per scenario the mean over
the 5 training seeds is compared with greedy placement and with DE-TS at 1000 evaluations (median over its seeds):
paired Wilcoxon tests, Holm-corrected over the 6 tests. Admissible share with the exact (Clopper-Pearson) interval.
"""
from collections import defaultdict

import numpy as np
from scipy.stats import beta, pearsonr

from analyze import _META, holm, load, pfmt, wilcoxon
from analyze_r9 import LABEL, load_initial


def _cp(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def masked_ppo(out, path, ppo_path, initial_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    src, rows = load(path)
    osrc, orows = load(ppo_path)
    isrc, irows = load_initial(initial_path)
    cfg = _META[src]['config']
    ok = lambda r: r['area_m'] == (1000.0 if r['n_uavs'] <= 10 else 2000.0) and abs(r['alpha'] - 0.015) < 1e-9
    bounds = {(r['n_uavs'], r['scenario']): r['upper_bound'] for r in irows if r.get('bound') and ok(r)}
    ref = defaultdict(list)
    for r in irows:
        if r.get('bound') or not ok(r):
            continue
        lab = LABEL[(r['algo'], r['mode'])]
        if lab == 'Greedy' or (lab == 'DE-TS' and int(r['budget']) == 1000):
            ref[(lab, r['n_uavs'], r['scenario'])].append(
                100 * r['score'] / bounds[(r['n_uavs'], r['scenario'])] if r['feasible'] else 0.0)
    pct = lambda r: 100 * r['score'] / bounds[(r['n_uavs'], r['scenario'])] if r['feasible'] else 0.0
    test = [r for r in rows if r.get('kind') == 'test']
    curve = [r for r in rows if r.get('kind') == 'curve']
    stop = {r['n_uavs']: r for r in rows if r.get('kind') == 'stop'}
    ns = sorted(stop)
    seeds = sorted({r['train_seed'] for r in test})
    out.macro('r21:seeds', str(len(seeds)), src)
    out.macro('r21:n_scen', str(len({r['scenario'] for r in test})), src)
    out.macro('r21:actions', str(int(np.prod(cfg['lattice']))), src)
    out.macro('r21:eps', cfg['eps'], src, '{:.2f}')
    out.macro('r21:window:M', cfg['window'] / 1e6, src, '{:.0f}')
    out.macro('r21:min:M', cfg['min_steps'] / 1e6, src, '{:.0f}')
    out.macro('r21:max:M', cfg['max_steps'] / 1e6, src, '{:.0f}')
    out.macro('r21:eval:M', cfg['eval_every'] / 1e6, src, '{:.1f}')
    out.macro('r21:n_val', str(cfg['n_val']), src)
    lines = [r'\begin{tabular}{llccccc}', r'\toprule',
             r'$N$ & Policy & Seeds & Coverage (\%) & Admissible (\%) & Greedy (\%) & CFDE 1000 (\%)\\', r'\midrule']
    tests = []
    for n in ns:
        T = [r for r in test if r['n_uavs'] == n]
        per_seed = [np.mean([pct(r) for r in T if r['train_seed'] == s]) for s in seeds]
        by_sc = defaultdict(list)
        for r in T:
            by_sc[r['scenario']].append(pct(r))
        sc = sorted(by_sc)
        m = np.array([np.mean(by_sc[k]) for k in sc])
        g = np.array([float(np.median(ref[('Greedy', n, k)])) for k in sc])
        de = np.array([float(np.median(ref[('DE-TS', n, k)])) for k in sc])
        kf, nt = int(sum(r['feasible'] for r in T)), len(T)
        lo, hi = _cp(kf, nt)
        O = [r for r in orows if r['n_uavs'] == n]
        o_seed = [np.mean([pct(r) for r in O if r['model'] == mm]) for mm in sorted({r['model'] for r in O})]
        o_feas = 100 * float(np.mean([r['feasible'] for r in O]))
        v0 = np.array([r['value0'] for r in T])
        ret = np.array([r['return'] for r in T])
        last = [max(x['elapsed_s'] for x in curve if x['n_uavs'] == n and x['seed'] == s) for s in seeds]
        for k_, v_, f_ in (('cov', np.mean(per_seed), '{:.1f}'), ('cov:sd', np.std(per_seed, ddof=1), '{:.1f}'),
                           ('cov:min', np.min(per_seed), '{:.1f}'), ('cov:max', np.max(per_seed), '{:.1f}'),
                           ('feas', 100 * kf / nt, '{:.0f}'), ('feas:lo', 100 * lo, '{:.1f}'), ('runs', nt, '{:.0f}'),
                           ('greedy', g.mean(), '{:.1f}'), ('de1000', de.mean(), '{:.1f}'),
                           ('nomask:cov', np.mean(o_seed), '{:.1f}'), ('nomask:feas', o_feas, '{:.0f}'),
                           ('gain_vs_nomask', np.mean(per_seed) - np.mean(o_seed), '{:+.1f}'),
                           ('steps:M', stop[n]['steps'] / 1e6, '{:.1f}'), ('train:min', np.mean(last) / 60, '{:.0f}'),
                           ('value:err', float(np.mean(v0 - ret)), '{:+.2f}'),
                           ('value:mae', float(np.mean(np.abs(v0 - ret))), '{:.2f}'),
                           ('value:r', float(pearsonr(v0, ret)[0]), '{:.2f}')):
            out.macro(f'r21:{k_}:N{n}', float(v_), src, f_)
        out.macro(f'r21:stop:N{n}', 'the stopping rule' if stop[n]['reason'] == 'rule' else 'the maximum budget', src)
        lines.append(f'{n} & PPO without mask & {len(o_seed)} & {np.mean(o_seed):.1f} & {o_feas:.0f} & '
                     f'{g.mean():.1f} & {de.mean():.1f}' + r'\\')
        lines.append(f'{n} & PPO with mask & {len(seeds)} & {np.mean(per_seed):.1f} $\\pm$ {np.std(per_seed, ddof=1):.1f} & '
                     f'{100 * kf / nt:.0f} & {g.mean():.1f} & {de.mean():.1f}' + r'\\')
        for other, od in (('greedy', g), ('de1000', de)):
            tests.append((n, other, od - m, wilcoxon(list(od), list(m))))
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r21_ppo', '\n'.join(lines), [src, osrc, isrc],
              'PPO placement with and without the admissibility mask against greedy and DE-TS at 1000 evaluations')
    adj = holm([t[3] for t in tests])
    for (n, other, d, p), pa in zip(tests, adj):
        out.macro(f'r21:{other}_minus_ppo:N{n}', float(np.mean(d)), src, '{:+.1f}')
        out.macro(f'r21:{other}_minus_ppo:N{n}:p', pfmt(pa), src)
        out.macro(f'r21:{other}_minus_ppo:N{n}:wins', str(int(np.sum(d < 0))), src)
    out.macro('r21:ntests', str(len(tests)), src)
    # learning curves: validation coverage (percent of survivor mass), mean and min-max band over the seeds
    fig, axes = plt.subplots(1, len(ns), figsize=(7.0, 2.0))
    for ax, n in zip(axes, ns):
        ks = sorted({x['k'] for x in curve if x['n_uavs'] == n})
        V = np.array([[next(x['val'] for x in curve if x['n_uavs'] == n and x['seed'] == s and x['k'] == k)
                       for k in ks] for s in seeds])
        x = (np.array(ks) + 1) * cfg['eval_every'] / 1e6
        ax.fill_between(x, V.min(0), V.max(0), alpha=0.3, lw=0)
        ax.plot(x, V.mean(0), marker='o', ms=3, lw=1)
        ax.set_title(f'$N={n}$', fontsize=8)
        ax.set_xlabel('training steps (millions)', fontsize=7)
        ax.tick_params(labelsize=7)
        best = V.max(0)
        w = cfg['window'] // cfg['eval_every']
        gain = max(float(np.max(V[i, :]) - np.max(V[i, :len(ks) - w])) for i in range(len(seeds)))
        out.macro(f'r21:lastgain:N{n}', gain, src, '{:.2f}')
        out.macro(f'r21:val:N{n}', float(V[:, -1].mean()), src, '{:.2f}')
        out.macro(f'r21:lastgain:rel:N{n}', 100 * gain / float(V[:, -1].mean()), src, '{:.0f}')
    axes[0].set_ylabel('validation coverage\n(% of survivor mass)', fontsize=7)
    fig.tight_layout()
    out.figure('fig_r21_curves', fig, [src], 'R21 learning curves: validation coverage, mean and min-max band over 5 seeds')
    plt.close(fig)
