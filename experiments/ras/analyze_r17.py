"""R17 CFDE anytime traces (docs/preregistrations/ACCESS_R15_R16_PREREGISTRATION.md, section R17): restores the earlier
finite-time quality bound and gap-decay rate on current data. Macros r17:*, table tab_r17, figure fig_r17_gap.

gamma(E) = 100 * (1 - F_best(E) / F*), F* = the best score any R17 run found on the scenario (the analogue of the
earlier 'oracle'); the preregistered gap to the R11 normaliser U is also reported (r17:*:norm:*), but it mostly measures
the looseness of the bound (best deployments reach 58-71 % of U). Only the second (search-grid) stage of a trace is used. Trace values are on the search grid; each run's trace
is rescaled by (final full-grid score / final trace value), so gamma is on the same scale as the tables (for the 2 km
settings the search grid is the full grid and the factor is 1).
Per setting: median and 95th percentile of gamma at E = 1000, 2000, 4000 (runs with budget 4000) and 16000 (budget
16000); an exponential fit gamma_med(E) = g_inf + g0 exp(-lambda E) to the median curve of the 16000-evaluation runs
from the end of stage 1 (lambda per 1000 evaluations, with R^2; R^2 < 0.9 is reported as not exponential)."""
import json
from collections import defaultdict

import numpy as np
from scipy.optimize import curve_fit

GRID = np.arange(0, 16001, 250)


def _bounds(path):
    b = {}
    for line in open(path):
        r = json.loads(line)
        if r.get('bound'):
            b[(r['scenario'], r['n_uavs'], float(r['area_m']))] = r['upper_bound']
    return b


def _curve(run, ref):
    """Gap in percent of `ref` (the normaliser U, or the best-known score F*) over the second stage."""
    tr = [(e, s) for e, _t, s in run['trace'] if e > run['coarse_evals']]
    if not tr or ref <= 0:
        return None
    scale = run['score'] / tr[-1][1] if tr[-1][1] > 0 else 1.0
    es = np.array([e for e, _ in tr], float)
    fs = np.array([s for _, s in tr], float) * scale
    out = np.full(len(GRID), np.nan)
    for k, E in enumerate(GRID):
        if E > run['budget']:
            break
        j = np.searchsorted(es, E, side='right') - 1
        if j >= 0:
            out[k] = 100.0 * (1.0 - fs[j] / ref)
    return out


def r17(out, trace_path, greedy_path):
    U = _bounds(greedy_path)
    runs = [json.loads(line) for line in open(trace_path)]
    runs = [r for r in runs if 'trace' in r]
    src = [trace_path, greedy_path]
    best = defaultdict(float)                              # best-known score per scenario (any R17 run)
    for r in runs:
        key = (r['scenario'], r['n_uavs'], float(r['area_m']))
        best[key] = max(best[key], r['score'])
    curves = defaultdict(lambda: defaultdict(list))        # gap to the best-known score: n -> budget -> [curve]
    ncurves = defaultdict(lambda: defaultdict(list))       # gap to the normaliser (preregistered quantity)
    for r in runs:
        key = (r['scenario'], r['n_uavs'], float(r['area_m']))
        c = _curve(r, best[key])
        cn = _curve(r, U.get(key, 0.0))
        if c is not None:
            curves[r['n_uavs']][r['budget']].append(c)
        if cn is not None:
            ncurves[r['n_uavs']][r['budget']].append(cn)
    ns = sorted(curves)

    def at(n, budget, E, q, src_curves=None):
        k = int(np.where(GRID == E)[0][0])
        v = np.array([c[k] for c in (src_curves or curves)[n][budget]])
        v = v[~np.isnan(v)]
        return float(np.percentile(v, q)) if len(v) else float('nan')

    lines = [r'\begin{tabular}{lcccccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{$E=2000$} & \multicolumn{2}{c}{$E=4000$} & \multicolumn{2}{c}{$E=16\,000$} & & \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
             r'$N$ & median & 95\,\% & median & 95\,\% & median & 95\,\% & $\lambda$ (per $10^3$) & $R^2$\\', r'\midrule']
    lam_all, r2_all = [], []
    for n in ns:
        row = []
        for budget, E in ((4000, 2000), (4000, 4000), (16000, 16000)):
            m, p = at(n, budget, E, 50), at(n, budget, E, 95)
            out.macro(f'r17:N{n}:E{E}:med', m, src, '{:.1f}')
            out.macro(f'r17:N{n}:E{E}:p95', p, src, '{:.1f}')
            row += [f'{m:.1f}', f'{p:.1f}']
        # preregistered quantity: gap to the normaliser (mostly the looseness of the bound)
        out.macro(f'r17:N{n}:norm:E4000:med', at(n, 4000, 4000, 50, ncurves), src, '{:.1f}')
        out.macro(f'r17:N{n}:norm:E16000:med', at(n, 16000, 16000, 50, ncurves), src, '{:.1f}')
        # exponential fit to the median curve of the long runs, from the end of stage 1
        med = np.nanmedian(np.array(curves[n][16000]), axis=0)
        k0 = int(np.searchsorted(GRID, 0.3 * 16000))
        x, y = GRID[k0:] / 1000.0, med[k0:]
        ok = ~np.isnan(y)
        x, y = x[ok] - x[ok][0], y[ok]
        try:
            (ginf, g0, lam), _ = curve_fit(lambda t, a, b, c: a + b * np.exp(-c * t), x, y,
                                           p0=(y[-1], max(y[0] - y[-1], 1e-3), 0.5), maxfev=20000)
            pred = ginf + g0 * np.exp(-lam * x)
            r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
        except RuntimeError:
            lam, r2, ginf = float('nan'), float('nan'), float('nan')
        out.macro(f'r17:N{n}:lambda', lam, src, '{:.2f}')
        out.macro(f'r17:N{n}:r2', r2, src, '{:.2f}')
        out.macro(f'r17:N{n}:ginf', ginf, src, '{:.1f}')
        lam_all.append(lam)
        r2_all.append(r2)
        lines.append(f'{n} & ' + ' & '.join(row) + f' & {lam:.2f} & {r2:.2f}' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    out.table('tab_r17', '\n'.join(lines), src, 'R17 CFDE gap to the best-known score (%) and decay rate')
    out.macro('r17:lambda:min', float(np.nanmin(lam_all)), src, '{:.2f}')
    out.macro('r17:lambda:max', float(np.nanmax(lam_all)), src, '{:.2f}')
    out.macro('r17:r2:min', float(np.nanmin(r2_all)), src, '{:.2f}')
    out.macro('r17:n_runs', str(len(runs)), src)
    # figure: median gap curves (16000-evaluation runs), stage 2 only
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = ['#08519c', '#3182bd', '#6baed6', '#e6550d', '#fd8d3c', '#a63603']
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for n, col in zip(ns, cols):
        a = np.array(curves[n][16000])
        med = np.nanmedian(a, axis=0)
        lo, hi = np.nanpercentile(a, 25, axis=0), np.nanpercentile(a, 75, axis=0)
        ax.plot(GRID / 1000, med, color=col, lw=1.4, label=f'N = {n}')
        ax.fill_between(GRID / 1000, lo, hi, color=col, alpha=0.12, lw=0)
    ax.set_xlabel('evaluations ($\\times 10^3$)', fontsize=8)
    ax.set_ylabel('gap to best-known score (%)', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, ncol=2, frameon=False)
    fig.tight_layout()
    out.figure('fig_r17_gap', fig, src, 'R17 CFDE median gap to the normaliser vs evaluations (stage 2)')
    plt.close(fig)
