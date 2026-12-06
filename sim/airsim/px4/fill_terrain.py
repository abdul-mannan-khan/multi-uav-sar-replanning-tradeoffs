#!/usr/bin/env python3
"""
Fill cells a probe_terrain.py map could not hit (void outside a finite map,
NaN) with the nearest valid ground height, keeping a 'void' mask.

Usage: fill_terrain.py IN.npz OUT.npz
"""
import sys

import numpy as np


def main():
    src, dst = sys.argv[1], sys.argv[2]
    d = dict(np.load(src))
    g = d['ground']
    void = np.isnan(g)
    if void.any():
        ii, jj = np.nonzero(~void)
        vi, vj = np.nonzero(void)
        for a, b in zip(vi, vj):
            k = np.argmin((ii - a) ** 2 + (jj - b) ** 2)
            g[a, b] = g[ii[k], jj[k]]
    d['ground'], d['void'] = g, void
    np.savez_compressed(dst, **d)
    n, e = d['n'], d['e']
    ok = ~void
    rows, cols = np.nonzero(ok)
    print(f'{dst}: {void.sum()} of {void.size} cells void; valid ground N '
          f'{n[rows.min()]:.0f}..{n[rows.max()]:.0f} E {e[cols.min()]:.0f}..{e[cols.max()]:.0f}; '
          f'D {np.nanmin(np.where(ok, g, np.nan)):.1f}..{np.nanmax(np.where(ok, g, np.nan)):.1f}')


if __name__ == '__main__':
    main()
