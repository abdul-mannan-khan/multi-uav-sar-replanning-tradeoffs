#!/usr/bin/env python3
"""
Baselines and bounds added for the RAS revision.

  lshade(obj, dim, budget, rng, ...)   L-SHADE (Tanabe & Fukunaga 2014): current-to-pbest/1 with
                                       archive, success-history parameter adaptation and linear
                                       population-size reduction; population capped by the budget.
  one_plus_one(obj, x0, budget, rng)   (1+1)-ES with the 1/5 success rule (local search).
  CoverageLattice(scenario)            single-UAV detection patches on a candidate lattice:
    .greedy(n, ...)                    lazy greedy placement respecting no-fly zones, energy
                                       reserve and separation (Nemhauser et al. 1978).
    .upper_bound(positions, n)         F(S) + sum of the n largest marginal gains over the
                                       lattice: an upper bound on the optimum of the
                                       lattice-restricted, constraint-relaxed problem, because the
                                       coverage objective is monotone submodular in the set of
                                       hover points.

The optimisers minimise a callable objective on [0, 1]^dim and stop when it raises
(budget exhausted, see solvers._Objective); they return nothing, the objective keeps its best.
"""

import heapq

import numpy as np

from . import sensor_model as _sm
from .sensor_model import (P_BASE, TIME_MULTIPLIER, WEATHER_VISIBILITY,
                           altitude_bounds, check_constraints, precompute_scenario)

TAN30 = np.tan(np.radians(30.0))


# ---------------------------------------------------------------- L-SHADE
def lshade(obj, dim, budget, rng, init=None, h_mem=6, p_best=0.11, arc_rate=1.4, np_min=4, np_init_mult=18.0):
    np_init = int(min(round(np_init_mult * dim), max(20, budget // 10)))
    pop = rng.random((np_init, dim))
    if init is not None:
        k = min(len(init), np_init)
        pop[:k] = init[:k]
    fit = np.array([obj(x) for x in pop])
    m_cr, m_f, k = np.full(h_mem, 0.5), np.full(h_mem, 0.5), 0
    archive = np.empty((0, dim))
    nfe = len(pop)
    while True:
        n = len(pop)
        r = rng.integers(h_mem, size=n)
        cr = np.clip(rng.normal(m_cr[r], 0.1), 0.0, 1.0)
        f = np.empty(n)
        for i in range(n):
            v = -1.0
            while v <= 0:
                v = m_f[r[i]] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            f[i] = min(v, 1.0)
        order = np.argsort(fit)
        n_best = max(2, int(round(p_best * n)))
        union = np.vstack([pop, archive]) if len(archive) else pop
        trials = np.empty_like(pop)
        for i in range(n):
            pb = pop[order[rng.integers(n_best)]]
            r1 = rng.integers(n)
            while r1 == i:
                r1 = rng.integers(n)
            r2 = rng.integers(len(union))
            while r2 == i or r2 == r1:
                r2 = rng.integers(len(union))
            v = pop[i] + f[i] * (pb - pop[i]) + f[i] * (pop[r1] - union[r2])
            lo, hi = v < 0, v > 1                      # midpoint bound handling
            v[lo] = pop[i][lo] / 2
            v[hi] = (pop[i][hi] + 1) / 2
            jr = rng.integers(dim)
            mask = rng.random(dim) < cr[i]
            mask[jr] = True
            trials[i] = np.where(mask, v, pop[i])
        s_cr, s_f, s_w = [], [], []
        for i in range(n):
            ft = obj(trials[i])
            nfe += 1
            if ft <= fit[i]:
                if ft < fit[i]:
                    archive = np.vstack([archive, pop[i]]) if len(archive) else pop[i][None]
                    s_cr.append(cr[i]); s_f.append(f[i]); s_w.append(fit[i] - ft)
                pop[i], fit[i] = trials[i], ft
        cap = int(round(arc_rate * n))
        if len(archive) > cap:
            archive = archive[rng.choice(len(archive), cap, replace=False)]
        if s_w:
            w = np.array(s_w) / np.sum(s_w)
            m_cr[k] = float(np.sum(w * np.array(s_cr)))
            sf = np.array(s_f)
            m_f[k] = float(np.sum(w * sf ** 2) / max(np.sum(w * sf), 1e-12))
            k = (k + 1) % h_mem
        n_new = int(round(np_init + (np_min - np_init) * min(nfe / budget, 1.0)))
        if n_new < n:
            keep = np.argsort(fit)[:max(n_new, np_min)]
            pop, fit = pop[keep], fit[keep]


# ---------------------------------------------------------------- (1+1)-ES
def one_plus_one(obj, x0, rng, sigma=0.01):
    x = np.clip(np.asarray(x0, float), 0, 1)
    fx = obj(x)
    while True:
        y = np.clip(x + sigma * rng.normal(size=x.shape), 0, 1)
        fy = obj(y)
        if fy <= fx:
            x, fx = y, fy
            sigma *= np.exp(1.0 / 3.0)
        else:
            sigma *= np.exp(-1.0 / 12.0)                  # 1/5 success rule (Kern et al. form)
        sigma = float(np.clip(sigma, 1e-5, 0.5))


# ---------------------------------------------------------------- lattice greedy and bound
class CoverageLattice:
    """Single-UAV detection patches on the full-resolution grid for a lattice of candidate hover
    points (x, y on every `step`-th cell centre, `nz` altitude levels)."""

    def __init__(self, scenario, step=2, nz=16):
        self.s = scenario
        self.c = precompute_scenario(scenario, downsample=1)
        c = self.c
        self.res = scenario.grid_resolution
        self.p_env = P_BASE * WEATHER_VISIBILITY.get(scenario.weather, 1.0) * \
            TIME_MULTIPLIER.get(scenario.time_of_day, 1.0)
        lo, hi = altitude_bounds(scenario)
        self.zs = np.linspace(lo, hi, nz)
        xs = c.cell_x[0, ::step]
        ys = c.cell_y[::step, 0]
        X, Y, Z = np.meshgrid(xs, ys, self.zs, indexing='ij')
        cand = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
        self.cand = cand
        self.total = float(c.survivor_weighted.sum())

    def patch(self, q):
        c = self.c
        x, y, z = q
        r = z * TAN30
        j0 = max(int(np.ceil((x - r) / self.res)), 0)
        j1 = min(int(np.floor((x + r) / self.res)) + 1, c.grid_w)
        i0 = max(int(np.ceil((y - r) / self.res)), 0)
        i1 = min(int(np.floor((y + r) / self.res)) + 1, c.grid_h)
        if j0 >= j1 or i0 >= i1:
            return i0, i1, j0, j1, np.zeros((0, 0))
        dx = c.cell_x[i0:i1, j0:j1] - x
        dy = c.cell_y[i0:i1, j0:j1] - y
        d2 = dx * dx + dy * dy
        p = self.p_env * np.exp(-_sm.ALPHA_ATTENUATION * z) * np.exp(-d2 / (2 * (0.6 * r) ** 2))
        return i0, i1, j0, j1, np.where(d2 <= r * r, p, 0.0)

    def detection_map(self, positions):
        det = np.zeros((self.c.grid_h, self.c.grid_w))
        for q in np.asarray(positions, float).reshape(-1, 3):
            i0, i1, j0, j1, p = self.patch(q)
            if p.size:
                np.maximum(det[i0:i1, j0:j1], p, out=det[i0:i1, j0:j1])
        return det

    def gain(self, q, det):
        i0, i1, j0, j1, p = self.patch(q)
        if not p.size:
            return 0.0
        return float((self.c.survivor_weighted[i0:i1, j0:j1] * np.maximum(p - det[i0:i1, j0:j1], 0)).sum())

    def score(self, positions):
        return float((self.detection_map(positions) * self.c.survivor_weighted).sum())

    def upper_bound(self, positions, n):
        """F(S) + sum of the n largest marginal gains over the lattice (Nemhauser et al. 1978)."""
        det = self.detection_map(positions)
        f = float((det * self.c.survivor_weighted).sum())
        g = np.array([self.gain(q, det) for q in self.cand])
        return f + float(np.sort(g)[-n:].sum()), f

    def greedy(self, n, respect_constraints=True):
        """Lazy greedy placement of n UAVs on the lattice. With respect_constraints, a candidate is
        admissible only if the partial deployment with it satisfies check_constraints (bounds, NFZ,
        energy reserve, separation, mesh range)."""
        det = np.zeros((self.c.grid_h, self.c.grid_w))
        heap = [(-self.gain(q, det), i) for i, q in enumerate(self.cand)]
        heapq.heapify(heap)
        chosen, evals = [], len(self.cand)
        import copy
        while len(chosen) < n and heap:
            neg, i = heapq.heappop(heap)
            q = self.cand[i]
            g = self.gain(q, det)
            evals += 1
            if heap and g < -heap[0][0] - 1e-12:
                heapq.heappush(heap, (-g, i))
                continue
            if respect_constraints:
                s = copy.copy(self.s)
                s.n_uavs = len(chosen) + 1
                if check_constraints(np.array(chosen + [q]), s)[1] > 0:
                    continue
            chosen.append(q)
            i0, i1, j0, j1, p = self.patch(q)
            if p.size:
                np.maximum(det[i0:i1, j0:j1], p, out=det[i0:i1, j0:j1])
        while len(chosen) < n:                       # lattice exhausted: fall back to launch point
            lx, ly = self.s.launch_position
            chosen.append(np.array([lx, ly, self.zs[0]]))
        return np.array(chosen), evals


# ---------------------------------------------------------------- replanning with bounded movement
def assign_goals(prev, goal):
    """Reorder `goal` so that goal[i] is flown by the UAV at prev[i], minimising the total 3-D
    transit distance (Hungarian algorithm). Coverage and constraints are permutation-invariant."""
    from scipy.optimize import linear_sum_assignment
    prev = np.asarray(prev, float).reshape(-1, 3)
    goal = np.asarray(goal, float).reshape(-1, 3)
    cost = np.linalg.norm(prev[:, None, :] - goal[None, :, :], axis=-1)
    r, c = linear_sum_assignment(cost)
    out = goal.copy()
    out[r] = goal[c]
    return out


def _admissible_points(pts, scenario):
    """Per-point admissibility (bounds, no-fly zones, energy reserve); pairwise constraints excluded."""
    p = np.asarray(pts, float).reshape(-1, 3)
    w, h = _sm.position_bounds(scenario)
    lo, hi = altitude_bounds(scenario)
    ok = (p[:, 0] >= 0) & (p[:, 0] <= w) & (p[:, 1] >= 0) & (p[:, 1] <= h) & \
         (p[:, 2] >= lo - 1e-9) & (p[:, 2] <= hi + 1e-9)
    for cx, cy, r in scenario.no_fly_zones:
        ok &= np.hypot(p[:, 0] - cx, p[:, 1] - cy) >= r
    lx, ly = scenario.launch_position
    wh = scenario.cruise_power_w * 2.0 * np.sqrt((p[:, 0] - lx) ** 2 + (p[:, 1] - ly) ** 2 + p[:, 2] ** 2) \
        / (max(scenario.transit_speed_ms, 1.0) * 3600.0)
    ok &= scenario.battery_wh - wh >= 0.15 * scenario.battery_wh
    return ok


def _pair_ok(q, others, scenario):
    """Separation and mesh range of point q against already placed points."""
    if len(others) == 0:
        return True
    o = np.asarray(others, float).reshape(-1, 3)
    sep = getattr(scenario, 'min_separation_m', 0.0)
    if sep > 0 and np.min(np.linalg.norm(o - q, axis=1)) < sep:
        return False
    if scenario.connectivity_required and \
            np.max(np.hypot(o[:, 0] - q[0], o[:, 1] - q[1])) > scenario.max_separation_m:
        return False
    return True


def _reach_greedy(lat, prev, reach_m, local_rounds=1, ls_radius_m=150.0):
    """Reach-constrained greedy replanning (RCG).

    Each UAV u may end at a lattice point within horizontal distance `reach_m` of its current
    position prev[u], or stay at its repaired current position. Choosing one point per UAV is a
    partition matroid, so lazy greedy over (UAV, point) pairs gives at least half the optimum of
    the reach-constrained lattice problem without pairwise constraints (Fisher et al. 1978);
    pairwise constraints (separation, mesh range) are enforced by rejecting points. Among the
    UAVs that can reach the chosen point, the nearest one takes it. A block-coordinate local
    search then moves one UAV at a time to its best reachable point near its goal.
    Returns (goal (m, 3) aligned with prev, gain evaluations, stats dict)."""
    from scipy.spatial import cKDTree
    from .solvers import repair_incumbent
    s = lat.s
    prev = np.asarray(prev, float).reshape(-1, 3)
    m = len(prev)
    stay = repair_incumbent(prev, s)
    L = len(lat.cand)
    ok_lat = _admissible_points(lat.cand, s)
    ok_stay = _admissible_points(stay, s)
    finite = np.isfinite(reach_m)
    tree_u = cKDTree(prev[:, :2])
    if finite:
        reach_of = tree_u.query_ball_point(lat.cand[:, :2], reach_m)
        live = [i for i in range(L) if ok_lat[i] and reach_of[i]]
    else:
        reach_of = None
        live = [i for i in range(L) if ok_lat[i]]
    det = np.zeros((lat.c.grid_h, lat.c.grid_w))

    def elem(e):
        return lat.cand[e] if e < L else stay[e - L]

    heap = [(-lat.gain(lat.cand[i], det), i) for i in live] + \
           [(-lat.gain(stay[u], det), L + u) for u in range(m) if ok_stay[u]]
    evals = len(heap)
    heapq.heapify(heap)
    goal = stay.copy()
    free = set(range(m))
    placed = []
    while free and heap:
        _, e = heapq.heappop(heap)
        q = elem(e)
        g = lat.gain(q, det)
        evals += 1
        if heap and g < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g, e))
            continue
        if e >= L:
            cands = [e - L] if (e - L) in free else []
        else:
            cands = [u for u in (reach_of[e] if finite else free) if u in free]
        if not cands or not _pair_ok(q, placed, s):
            continue
        u = min(cands, key=lambda k: np.linalg.norm(prev[k] - q))
        goal[u] = q
        free.discard(u)
        placed.append(q)
        i0, i1, j0, j1, p = lat.patch(q)
        if p.size:
            np.maximum(det[i0:i1, j0:j1], p, out=det[i0:i1, j0:j1])
    unplaced = len(free)
    # block-coordinate local search
    tree_c = cKDTree(lat.cand[:, :2])
    moves = 0
    for _ in range(local_rounds):
        improved = False
        for u in range(m):
            others = np.delete(goal, u, 0)
            d_o = lat.detection_map(others)
            cur = lat.gain(goal[u], d_o)
            idx = tree_c.query_ball_point(goal[u, :2], ls_radius_m)
            if finite:
                idx = [i for i in idx if np.hypot(*(lat.cand[i, :2] - prev[u, :2])) <= reach_m]
            best, best_q = cur, None
            opts = [lat.cand[i] for i in idx if ok_lat[i]] + ([stay[u]] if ok_stay[u] else [])
            for q in opts:
                g = lat.gain(q, d_o)
                evals += 1
                if g > best + 1e-9 and _pair_ok(q, others, s):
                    best, best_q = g, q
            if best_q is not None:
                goal[u] = best_q
                moves += 1
                improved = True
        if not improved:
            break
    return goal, evals, {'unplaced': unplaced, 'ls_moves': moves}


def _reach_bound(lat, positions, prev, reach_m):
    """Upper bound on the reach-constrained lattice optimum (no pairwise constraints):
    F(S) + sum over UAVs of the largest marginal gain w.r.t. S among the points that UAV can
    reach (or its repaired current position). Valid for any S by monotone submodularity."""
    from scipy.spatial import cKDTree
    from .solvers import repair_incumbent
    s = lat.s
    prev = np.asarray(prev, float).reshape(-1, 3)
    det = lat.detection_map(positions)
    f = float((det * lat.c.survivor_weighted).sum())
    ok = _admissible_points(lat.cand, s)
    stay = repair_incumbent(prev, s)
    ok_s = _admissible_points(stay, s)
    tree = cKDTree(lat.cand[:, :2])
    cache = {}
    tot = 0.0
    for u in range(len(prev)):
        idx = tree.query_ball_point(prev[u, :2], reach_m) if np.isfinite(reach_m) else range(len(lat.cand))
        best = lat.gain(stay[u], det) if ok_s[u] else 0.0
        for i in idx:
            if ok[i]:
                if i not in cache:
                    cache[i] = lat.gain(lat.cand[i], det)
                best = max(best, cache[i])
        tot += best
    return f + tot, f


CoverageLattice.reach_greedy = _reach_greedy
CoverageLattice.reach_bound = _reach_bound


# ---------------------------------------------------------------- lattice simulated annealing
def lattice_sa(lat, n, time_s, rng, init=None, radius_m=200.0, p_far=0.2, t0_frac=0.05, t_end_frac=1e-4):
    """Simulated annealing on the lattice: state = one lattice point (or the initial point) per UAV;
    move = relocate one UAV to an admissible point within `radius_m` (probability 1 - p_far) or
    anywhere; delta evaluated incrementally on the union of the old and new footprints;
    Metropolis acceptance with a geometric temperature schedule over the wall-time budget.
    Returns (best positions, footprint operations, moves)."""
    import time as _t
    from scipy.spatial import cKDTree
    s = lat.s
    ok = _admissible_points(lat.cand, s)
    idx_ok = np.flatnonzero(ok)
    tree = cKDTree(lat.cand[idx_ok, :2])
    if init is None:
        pos = []
        while len(pos) < n:
            q = lat.cand[idx_ok[rng.integers(len(idx_ok))]]
            if _pair_ok(q, pos, s):
                pos.append(q)
        pos = np.array(pos)
    else:
        pos = np.array(init, float)
    patches = [lat.patch(q) for q in pos]
    w = lat.c.survivor_weighted

    def others_on(i0, i1, j0, j1, u):
        d = np.zeros((i1 - i0, j1 - j0))
        for v, (a0, a1, b0, b1, p) in enumerate(patches):
            if v == u or not p.size:
                continue
            x0, x1, y0, y1 = max(a0, i0), min(a1, i1), max(b0, j0), min(b1, j1)
            if x0 < x1 and y0 < y1:
                np.maximum(d[x0 - i0:x1 - i0, y0 - j0:y1 - j0], p[x0 - a0:x1 - a0, y0 - b0:y1 - b0],
                           out=d[x0 - i0:x1 - i0, y0 - j0:y1 - j0])
        return d

    def contrib(pt, d, i0, j0):
        a0, a1, b0, b1, p = pt
        if not p.size:
            return 0.0
        sub = d[a0 - i0:a1 - i0, b0 - j0:b1 - j0]
        return float((w[a0:a1, b0:b1] * np.maximum(p - sub, 0)).sum())

    score = lat.score(pos)
    best, best_pos = score, pos.copy()
    g0 = score / max(n, 1)
    T0, T1 = t0_frac * g0, t_end_frac * g0
    t_start = _t.perf_counter()
    ops, moves = n, 0
    while True:
        el = _t.perf_counter() - t_start
        if el >= time_s:
            break
        T = T0 * (T1 / T0) ** (el / time_s)
        u = int(rng.integers(n))
        if rng.random() < p_far:
            q = lat.cand[idx_ok[rng.integers(len(idx_ok))]]
        else:
            near = tree.query_ball_point(pos[u, :2], radius_m)
            if not near:
                continue
            q = lat.cand[idx_ok[near[rng.integers(len(near))]]]
        others = np.delete(pos, u, 0)
        if not _pair_ok(q, others, s):
            continue
        new = lat.patch(q)
        old = patches[u]
        i0, i1 = min(old[0], new[0]), max(old[1], new[1])
        j0, j1 = min(old[2], new[2]), max(old[3], new[3])
        if i1 <= i0 or j1 <= j0:
            continue
        d = others_on(i0, i1, j0, j1, u)
        delta = contrib(new, d, i0, j0) - contrib(old, d, i0, j0)
        ops += 2
        if delta >= 0 or rng.random() < np.exp(delta / max(T, 1e-12)):
            pos[u] = q
            patches[u] = new
            score += delta
            moves += 1
            if score > best:
                best, best_pos = score, pos.copy()
    return best_pos, ops, moves


# ---------------------------------------------------------------- exact lattice optimum (MILP)
def lattice_milp(lat, n, time_limit=900.0):
    """Exact maximum of the lattice coverage problem WITHOUT pairwise constraints (separation, mesh)
    by the facility-location MILP  max sum_c w_c sum_p P_cp z_cp  s.t.  sum_p z_cp <= 1,
    z_cp <= x_p, sum_p x_p = n, x binary, over the admissible points of `lat` (HiGHS via SciPy).
    An upper bound on the constrained lattice optimum. Returns dict(status, obj, bound, gap, time)."""
    import time as _t
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    s = lat.s
    ok = np.flatnonzero(_admissible_points(lat.cand, s))
    w = lat.c.survivor_weighted
    gw = w.shape[1]
    rows_c, cols_p, vals = [], [], []
    for k, i in enumerate(ok):
        i0, i1, j0, j1, p = lat.patch(lat.cand[i])
        if not p.size:
            continue
        ii, jj = np.nonzero((p > 0) & (w[i0:i1, j0:j1] > 0))
        if not len(ii):
            continue
        cells = (ii + i0) * gw + (jj + j0)
        rows_c.append(cells)
        cols_p.append(np.full(len(cells), k))
        vals.append(p[ii, jj] * w[ii + i0, jj + j0])
    cells = np.concatenate(rows_c)
    pidx = np.concatenate(cols_p)
    val = np.concatenate(vals)
    P = len(ok)
    Z = len(val)
    ucell, cell_row = np.unique(cells, return_inverse=True)
    C = len(ucell)
    # variables: x (P) then z (Z)
    c_obj = np.concatenate([np.zeros(P), -val])
    # sum_p z_cp <= 1 per cell
    A1 = coo_matrix((np.ones(Z), (cell_row, P + np.arange(Z))), shape=(C, P + Z))
    # z_cp - x_p <= 0
    A2 = coo_matrix((np.concatenate([np.ones(Z), -np.ones(Z)]),
                     (np.concatenate([np.arange(Z), np.arange(Z)]),
                      np.concatenate([P + np.arange(Z), pidx]))), shape=(Z, P + Z))
    A3 = coo_matrix((np.ones(P), (np.zeros(P, int), np.arange(P))), shape=(1, P + Z))
    cons = [LinearConstraint(A1.tocsr(), -np.inf, 1.0), LinearConstraint(A2.tocsr(), -np.inf, 0.0),
            LinearConstraint(A3.tocsr(), n, n)]
    integ = np.concatenate([np.ones(P), np.zeros(Z)])
    t0 = _t.perf_counter()
    r = milp(c_obj, constraints=cons, integrality=integ, bounds=Bounds(0, 1),
             options={'time_limit': time_limit, 'disp': False, 'mip_rel_gap': 1e-4})
    el = _t.perf_counter() - t0
    obj = float(-r.fun) if r.x is not None else float('nan')
    bound = float(-getattr(r, 'mip_dual_bound', np.nan)) if getattr(r, 'mip_dual_bound', None) is not None else float('nan')
    return {'status': int(r.status), 'message': str(r.message), 'obj': obj, 'bound': bound,
            'gap': float(getattr(r, 'mip_gap', np.nan) or np.nan), 'time_s': el, 'n_points': int(P),
            'n_pairs': int(Z), 'n_cells': int(C)}


def block_ls(lat, goal, rounds=1, radius_m=150.0):
    """Block-coordinate local search on the lattice: each UAV in turn moves to its best admissible
    lattice point within `radius_m` of its current point (others fixed) if that improves coverage and
    keeps separation and mesh range; repeated for `rounds` passes or until no UAV moves."""
    from scipy.spatial import cKDTree
    goal = np.array(goal, float)
    ok = _admissible_points(lat.cand, lat.s)
    tree = cKDTree(lat.cand[:, :2])
    for _ in range(rounds):
        improved = False
        for u in range(len(goal)):
            others = np.delete(goal, u, 0)
            d_o = lat.detection_map(others)
            best, best_q = lat.gain(goal[u], d_o), None
            for i in tree.query_ball_point(goal[u, :2], radius_m):
                if ok[i]:
                    g = lat.gain(lat.cand[i], d_o)
                    if g > best + 1e-9 and _pair_ok(lat.cand[i], others, lat.s):
                        best, best_q = g, lat.cand[i]
            if best_q is not None:
                goal[u] = best_q
                improved = True
        if not improved:
            break
    return goal


# ---------------------------------------------------------------- relay connectivity (R15)
def relay_connected(positions, base_xy, relay_range_m):
    """Boolean mask of the UAVs connected to the base station through the relay graph (nodes: base
    + UAVs; link when the horizontal distance is <= relay_range_m); breadth-first search."""
    p = np.asarray(positions, float).reshape(-1, 3)
    xy = np.vstack([np.asarray(base_xy, float)[None, :2], p[:, :2]])
    adj = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) <= relay_range_m
    seen = np.zeros(len(xy), bool)
    seen[0] = True
    frontier = [0]
    while frontier:
        nxt = np.flatnonzero(adj[frontier].any(0) & ~seen)
        seen[nxt] = True
        frontier = nxt.tolist()
    return seen[1:]


def connected_coverage(scenario, positions, relay_range_m, cache=None):
    """Coverage objective (sensor_model.compute_coverage_score) over only the UAVs connected to the
    base at scenario.launch_position. Returns (score, connected mask)."""
    p = np.asarray(positions, float).reshape(-1, 3)
    mask = relay_connected(p, scenario.launch_position, relay_range_m)
    score = float(_sm.compute_coverage_score(p[mask], scenario, cache=cache)) if mask.any() else 0.0
    return score, mask


def _components(xy, relay_range_m):
    """Connected-component label per point of the relay graph on `xy` (m, 2)."""
    m = len(xy)
    adj = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) <= relay_range_m
    lab = -np.ones(m, int)
    c = 0
    for s in range(m):
        if lab[s] >= 0:
            continue
        lab[s] = c
        frontier = [s]
        while frontier:
            nxt = np.flatnonzero(adj[frontier].any(0) & (lab < 0))
            lab[nxt] = c
            frontier = nxt.tolist()
        c += 1
    return lab


def _pad_at_base(chosen, n, lat):
    """Fill the unplaced UAVs at the base (connected by construction), stacked in altitude by the
    separation distance (+2 m) within the altitude bounds."""
    lx, ly = lat.s.launch_position
    lo, hi = altitude_bounds(lat.s)
    step = getattr(lat.s, 'min_separation_m', 0.0) + 2.0
    k = 0
    while len(chosen) < n:
        chosen.append(np.array([lx, ly, min(lo + step * k, hi)]))
        k += 1
    return chosen


def connected_greedy(lat, n, relay_range_m, base_xy):
    """Connected greedy placement on the lattice: at each step, place the UAV at the admissible
    lattice point of highest marginal gain among those within relay_range_m (horizontal) of the
    base or of an already placed UAV, subject to separation and mesh range (_pair_ok). Lazy
    evaluation: the singleton gain is a valid upper bound when a point first becomes reachable.
    If no candidate remains, placement stops; the remaining UAVs are parked at the base
    (_pad_at_base). Returns (positions (n, 3), gain evaluations, number placed on the lattice)."""
    from scipy.spatial import cKDTree
    s = lat.s
    ok = _admissible_points(lat.cand, s)
    tree = cKDTree(lat.cand[:, :2])
    det = np.zeros((lat.c.grid_h, lat.c.grid_w))
    queued = np.zeros(len(lat.cand), bool)
    dead = ~ok
    heap, evals = [], 0

    def open_around(xy):
        nonlocal evals
        for i in tree.query_ball_point(xy, relay_range_m):
            if not queued[i] and not dead[i]:
                queued[i] = True
                heap.append((-lat.gain(lat.cand[i], det), i))
                evals += 1

    open_around(np.asarray(base_xy, float)[:2])
    heapq.heapify(heap)
    chosen = []
    while len(chosen) < n and heap:
        _, i = heapq.heappop(heap)
        if dead[i]:
            continue
        q = lat.cand[i]
        g = lat.gain(q, det)
        evals += 1
        if heap and g < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g, i))
            continue
        if not _pair_ok(q, chosen, s):          # separation / mesh only get tighter: drop for good
            dead[i] = True
            continue
        chosen.append(q)
        dead[i] = True
        ip, i1, j0, j1, p = lat.patch(q)
        if p.size:
            np.maximum(det[ip:i1, j0:j1], p, out=det[ip:i1, j0:j1])
        before = len(heap)
        open_around(q[:2])
        if len(heap) != before:
            heapq.heapify(heap)
    placed = len(chosen)
    return np.array(_pad_at_base(chosen, n, lat)), evals, placed


def connected_block_ls(lat, goal, relay_range_m, base_xy, rounds=3, radius_m=150.0):
    """Connectivity-preserving block-coordinate local search: as block_ls (each UAV in turn moves to
    its best admissible lattice point within radius_m that improves coverage and keeps separation
    and mesh range), but a move is accepted only if the whole relay graph (base + UAVs) stays
    connected. Returns (goal, gain evaluations, moves)."""
    from scipy.spatial import cKDTree
    goal = np.array(goal, float)
    ok = _admissible_points(lat.cand, lat.s)
    tree = cKDTree(lat.cand[:, :2])
    base = np.asarray(base_xy, float)[:2]
    evals, moves = 0, 0
    for _ in range(rounds):
        improved = False
        for u in range(len(goal)):
            others = np.delete(goal, u, 0)
            nodes = np.vstack([base[None], others[:, :2]])
            lab = _components(nodes, relay_range_m)
            n_comp = lab.max() + 1
            d_o = lat.detection_map(others)
            cur = lat.gain(goal[u], d_o)
            cands = []
            for i in tree.query_ball_point(goal[u, :2], radius_m):
                if ok[i]:
                    g = lat.gain(lat.cand[i], d_o)
                    evals += 1
                    if g > cur + 1e-9:
                        cands.append((g, i))
            cands.sort(key=lambda t: -t[0])
            for g, i in cands:
                q = lat.cand[i]
                near = np.hypot(nodes[:, 0] - q[0], nodes[:, 1] - q[1]) <= relay_range_m
                if len(np.unique(lab[near])) < n_comp:      # q must touch every component
                    continue
                if not _pair_ok(q, others, lat.s):
                    continue
                goal[u] = q
                moves += 1
                improved = True
                break
        if not improved:
            break
    return goal, evals, moves
