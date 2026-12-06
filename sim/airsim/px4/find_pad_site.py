#!/usr/bin/env python3
"""
Find a clear site for the planner's launch-pad grid in an environment with
buildings (AirSimNH): the smallest translation (dN, dE) of the launch point from
PlayerStart such that every pad of edge.launch_staging's grid (PADS_PER_ROW per
row, PAD_SPACING_M apart, growing into +x east / +y north) lies on open ground at
street level, with nothing above it.

Input: a fine probe_terrain.py map around PlayerStart (the probe ray starts high
and returns the FIRST surface hit, so roofs, porches and tree canopies show up as
raised ground). A pad is clear if every probe within --radius m of it is within
--tol m of the street level (the PlayerStart ground) and the local range is
<= --flat m.

Usage: find_pad_site.py FINE.npz [--n 8] [--search 150] > site.json
"""
import argparse
import json
import sys

import numpy as np

import px4_common  # noqa: F401  (sys.path)
from sar_coverage_planner.agent.edge import PAD_SPACING_M, PADS_PER_ROW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('probe')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--search', type=float, default=150.0, help='max |shift| per axis (m)')
    ap.add_argument('--step', type=float, default=2.5)
    ap.add_argument('--radius', type=float, default=5.0)
    ap.add_argument('--tol', type=float, default=1.0)
    ap.add_argument('--flat', type=float, default=0.8)
    a = ap.parse_args()
    d = np.load(a.probe)
    n_ax, e_ax, g = d['n'], d['e'], d['ground']
    step = float(n_ax[1] - n_ax[0])
    i0, j0 = np.argmin(abs(n_ax)), np.argmin(abs(e_ax))
    street = float(np.nanmedian(g[i0 - 1:i0 + 2, j0 - 1:j0 + 2]))
    r = int(np.ceil(a.radius / step))
    ok = np.zeros_like(g, bool)
    for i in range(r, len(n_ax) - r):
        for j in range(r, len(e_ax) - r):
            w = g[i - r:i + r + 1, j - r:j + r + 1]
            if np.isnan(w).any():
                continue
            ok[i, j] = (np.abs(w - street).max() <= a.tol) and (w.max() - w.min() <= a.flat)
    pads = np.array([(c * PAD_SPACING_M, rr * PAD_SPACING_M) for rr, c in
                     (divmod(k, PADS_PER_ROW) for k in range(a.n))])   # (east, north)
    best = None
    for dn in np.arange(-a.search, a.search + 1e-6, a.step):
        for de in np.arange(-a.search, a.search + 1e-6, a.step):
            good = True
            for pe, pn in pads:
                i = int(round((dn + pn - n_ax[0]) / step))
                j = int(round((de + pe - e_ax[0]) / step))
                if not (0 <= i < len(n_ax) and 0 <= j < len(e_ax)) or not ok[i, j]:
                    good = False
                    break
            if good:
                cost = float(np.hypot(dn, de))
                if best is None or cost < best[0]:
                    best = (cost, float(dn), float(de))
    if best is None:
        sys.exit('no clear site within the search window')
    out = {'shift_ne': [best[1], best[2]], 'street_d': street, 'probe': a.probe,
           'pads_rel_ne': [[float(pn), float(pe)] for pe, pn in pads],
           'criteria': {'radius_m': a.radius, 'tol_m': a.tol, 'flat_m': a.flat}}
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
