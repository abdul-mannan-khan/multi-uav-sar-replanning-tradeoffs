"""Sparse warm-start replanning (SWS-R), experiment R19; reported in the Access-2026-50972 revision (author, 2 Dec 2026).

Why a new warm start. The R13 diagnosis (docs/preregistrations/R19_SWSR_PREREGISTRATION.md) showed that DE WS-R returns the
repaired incumbent unchanged in 56-60 % of replans from N = 20: every seed lies within sigma = 0.01 of the anchor, so
DE's difference vectors F (x_r1 - x_r2) are ~1 % of the box and each trial nudges ~70 % of all 3N coordinates by
10-20 m. A good response to a change is the opposite: one to three UAVs jump a few hundred metres. SWS-R searches
that neighbourhood directly.

Objective. F(S) = sum_c w_c max_{u in S} p_u(c) is the coverage of sensor_model.compute_coverage_score (per-cell
maximum, sensor_model.py), a facility-location function, hence monotone submodular. With prev the positions at the
change and a movement price mu >= 0 (coverage units per metre),

    J(S) = F(S) - mu * sum_i || s_i - prev_i ||_2 ,        mu = (lambda / 100) * F(repair(prev)) / 1000,

i.e. lambda is the coverage (in % of the coverage at the change) an operator gives up per team-km, as in R18.

Search. Start at S = repair(prev). A move relocates one UAV i to a candidate point q (the CoverageLattice points,
which are exact for F at any position, or back to prev_i). Its value is

    Delta(i, q) = g(q | S - i) - l_i - mu (||q - prev_i|| - ||s_i - prev_i||),   l_i = F(S) - F(S - i),

with g(q | A) = F(A + q) - F(A). Best-improvement single-UAV relocation is applied while max Delta > eps F0 and every
constraint (check_constraints on the whole team) holds after the move. Exact evaluation is lazy: G(q) = g(q | S) is
kept for every candidate; removing i only lowers the per-cell maximum inside i's footprint, so

    G(q) <= g(q | S - i) <= G(q) + l_i,    with equality on the left when q's footprint box misses i's,

which gives exact values for non-overlapping candidates and an upper bound for the rest. After a move, G is recomputed
only for candidates whose footprint box meets the old or new footprint of the moved UAV.

Polish (optional). CMA-ES on the coordinates of the moved UAVs only (others fixed), started at their lattice points,
maximising J on the search grid; the result is kept only if J (exact, full grid) improves and the team is feasible.

Guarantees (lattice problem, lambda = 0, pairwise constraints ignored): any single-relocation local optimum S of a
monotone submodular F under a uniform matroid satisfies F(S) >= OPT / 2 (Fisher, Nemhauser & Wolsey 1978). For
lambda > 0, J is submodular minus modular and no constant-factor guarantee is claimed. Every accepted move increases
J by more than eps F0, so the search terminates.
"""
import copy
import heapq
import time

import numpy as np

from .baselines_ras import _admissible_points, _pair_ok, assign_goals
from .sensor_model import check_constraints, compute_coverage_score


def _box(lat, q):
    i0, i1, j0, j1, p = lat.patch(q)
    return i0, i1, j0, j1, p


def _overlap(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def _seg_dist(P, a, b):
    """Distances (m,) of points P (m, 3) to the segment a-b."""
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0) if L2 > 1e-12 else np.zeros(len(P))
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def tracks_clear(prev, goal, clear):
    """True iff every moving UAV's straight track prev_i -> goal_i keeps `clear` metres (3D) from every other
    UAV's start and goal point. Delays cannot resolve a track that passes a UAV which stays put, so such a plan is
    rejected by the transit scheduler (deconfliction.schedule_departures)."""
    n = len(prev)
    for i in range(n):
        if np.linalg.norm(goal[i] - prev[i]) < 1e-6:
            continue
        m = np.arange(n) != i
        if _seg_dist(np.vstack([prev[m], goal[m]]), prev[i], goal[i]).min() < clear:
            return False
    return True


class _State:
    """Current deployment with per-UAV footprint patches, the max-detection map and the coverage F."""

    def __init__(self, lat, S):
        self.lat, self.S = lat, np.array(S, float)
        self.w = lat.c.survivor_weighted
        self.P = [_box(lat, q) for q in self.S]
        self.det = lat.detection_map(self.S)
        self.F = float((self.det * self.w).sum())

    def det_without(self, i):
        """Detection map with UAV i removed (only i's footprint region differs from det)."""
        i0, i1, j0, j1, p = self.P[i]
        d = self.det.copy()
        if p.size:
            reg = np.zeros((i1 - i0, j1 - j0))
            for k, (a0, a1, b0, b1, pk) in enumerate(self.P):
                if k == i or not pk.size or not _overlap((a0, a1, b0, b1), (i0, i1, j0, j1)):
                    continue
                r0, r1, c0, c1 = max(a0, i0), min(a1, i1), max(b0, j0), min(b1, j1)
                np.maximum(reg[r0 - i0:r1 - i0, c0 - j0:c1 - j0], pk[r0 - a0:r1 - a0, c0 - b0:c1 - b0],
                           out=reg[r0 - i0:r1 - i0, c0 - j0:c1 - j0])
            d[i0:i1, j0:j1] = reg
        return d

    def loss(self, i, d_minus=None):
        i0, i1, j0, j1, p = self.P[i]
        if not p.size:
            return 0.0
        d_minus = self.det_without(i) if d_minus is None else d_minus
        return float((self.w[i0:i1, j0:j1] * (self.det[i0:i1, j0:j1] - d_minus[i0:i1, j0:j1])).sum())

    def move(self, i, q):
        self.S[i] = q
        self.P[i] = _box(self.lat, q)
        self.det = self.lat.detection_map(self.S)
        self.F = float((self.det * self.w).sum())


def sparse_warm_start(lat, prev, scenario, lam_pct=0.0, eps_rel=1e-4, max_moves=None, polish_evals=0,
                      polish_sigma=0.02, seed=0, repair=True, transit_clear_m=12.0):
    """SWS-R. `lat` is a CoverageLattice of `scenario` (the changed scenario); `prev` (n, 3) the positions of the
    surviving UAVs at the change. Returns (goal (n, 3) aligned with prev, stats)."""
    from .solvers import repair_incumbent
    t0 = time.perf_counter()
    s = scenario
    prev = np.asarray(prev, float).reshape(-1, 3)
    n = len(prev)
    S0 = repair_incumbent(prev, s) if repair else prev.copy()
    st = _State(lat, S0)
    F0 = max(st.F, 1e-12)
    mu = lam_pct / 100.0 * F0 / 1000.0
    eps = eps_rel * F0
    cand = lat.cand
    L = len(cand)
    ok_c = _admissible_points(cand, s)
    PC = [lat.patch(q) for q in cand]                        # candidate footprints, computed once
    boxes = np.array([pc[:4] for pc in PC])                  # (L, 4) i0, i1, j0, j1
    W = st.w

    def gain_k(k, det):                                      # g(cand_k | det), = lat.gain(cand_k, det)
        i0, i1, j0, j1, p = PC[k]
        return float((W[i0:i1, j0:j1] * np.maximum(p - det[i0:i1, j0:j1], 0)).sum()) if p.size else 0.0
    G = np.array([gain_k(k, st.det) for k in range(L)])
    evals = L
    max_moves = 3 * n if max_moves is None else max_moves
    dprev = np.linalg.norm(cand[None, :, :] - prev[:, None, :], axis=-1)   # (n, L) metres
    stats = {'moves': 0, 'forced': 0, 'moved_uavs': set(), 'evals': 0, 'track_rejects': 0}
    # 'back' option per UAV: its repaired pre-change position, admissibility, stand-alone coverage (>= any gain)
    backs = np.array([repair_incumbent(prev[i:i + 1], s)[0] for i in range(n)]).reshape(n, 3)
    ok_back = _admissible_points(backs, s)
    cov_back = np.zeros(n)
    for i in range(n):
        b0, b1, c0, c1, pb = _box(lat, backs[i])
        cov_back[i] = float((st.w[b0:b1, c0:c1] * pb).sum()) if pb.size else 0.0
    d_back = np.linalg.norm(backs - prev, axis=1)

    relay = getattr(s, 'relay_range_m', None) is not None
    pen = [check_constraints(st.S, s)[1]]                  # current team penalty (0 iff feasible)

    def team_ok(i, q):
        """Move i -> q accepted iff q keeps i's pairwise constraints (O(N)) and the team penalty does not grow;
        strictly falls when the team is infeasible (forced phase: several UAVs may violate at once)."""
        others = np.delete(st.S, i, axis=0)
        if not _pair_ok(q, others, s):
            return False
        if transit_clear_m > 0 and np.linalg.norm(q - prev[i]) > 1e-6:
            m = np.arange(n) != i
            # (a) i's track prev_i -> q clears every other UAV's start and current goal
            if _seg_dist(np.vstack([prev[m], others]), prev[i], q).min() < transit_clear_m:
                stats['track_rejects'] += 1
                return False
            # (b) q clears the track of every other UAV that moves
            for k in np.nonzero(m & (np.linalg.norm(st.S - prev, axis=1) > 1e-6))[0]:
                if _seg_dist(q[None], prev[k], st.S[k])[0] < transit_clear_m:
                    stats['track_rejects'] += 1
                    return False
        if pen[0] == 0.0 and not relay:
            return True                                     # q admissible (ok_c) + pairwise ok => team feasible
        T = st.S.copy()
        T[i] = q
        p_new = check_constraints(T, s)[1]
        return p_new == 0.0 if pen[0] == 0.0 else p_new < pen[0]

    def best_move_for(i, forced=False):
        """Best feasible relocation of UAV i: (value, q) or (None, None)."""
        nonlocal evals
        i0, i1, j0, j1, p = st.P[i]
        dm = st.det_without(i)
        li = st.loss(i, dm)
        d_cur = float(np.linalg.norm(st.S[i] - prev[i]))
        base = G - li - mu * (dprev[i] - d_cur)
        if p.size:
            ov = (boxes[:, 0] < i1) & (i0 < boxes[:, 1]) & (boxes[:, 2] < j1) & (j0 < boxes[:, 3])
        else:
            ov = np.zeros(L, bool)
        ub = base + li * ov
        floor = -np.inf if forced else eps
        idx = np.nonzero(ok_c & (ub > floor))[0]
        order = idx[np.argsort(-ub[idx], kind='stable')]      # candidates by upper bound, best first
        # exact-value heap (-value, index); index L = return to prev_i (repaired). Walk `order` lazily: a candidate is
        # evaluated only while its bound can still beat the best exact value not yet rejected (same result as a full
        # lazy heap, without building one over all L candidates).
        ready = []
        back = backs[i]
        if ok_back[i]:
            ib0, ib1, jb0, jb1, pb = _box(lat, back)
            g_back = float((st.w[ib0:ib1, jb0:jb1] * np.maximum(pb - dm[ib0:ib1, jb0:jb1], 0)).sum()) if pb.size else 0.0
            val = g_back - li - mu * (d_back[i] - d_cur)
            evals += 1
            if val > floor:
                ready.append((-val, L))
        pos = 0
        while True:
            nxt = ub[order[pos]] if pos < len(order) else -np.inf
            if ready and -ready[0][0] >= nxt:
                negv, k = heapq.heappop(ready)
                q = back if k == L else cand[k]
                if np.allclose(q, st.S[i]):
                    continue
                if team_ok(i, q):
                    return -negv, q
                continue
            if pos >= len(order):
                break
            k = int(order[pos])
            pos += 1
            if ov[k]:
                g = gain_k(k, dm)
                evals += 1
                v = g - li - mu * (dprev[i, k] - d_cur)
            else:
                v = ub[k]                                      # exact: boxes disjoint
            if v > floor:
                heapq.heappush(ready, (-v, k))
        return None, None

    def refresh_gains(old_box, new_box):
        nonlocal evals
        hit = np.zeros(L, bool)
        for b in (old_box, new_box):
            i0, i1, j0, j1 = b
            if i0 < i1 and j0 < j1:
                hit |= (boxes[:, 0] < i1) & (i0 < boxes[:, 1]) & (boxes[:, 2] < j1) & (j0 < boxes[:, 3])
        for k in np.nonzero(hit)[0]:
            G[k] = gain_k(k, st.det)
        evals += int(hit.sum())

    def apply(i, q):
        old = st.P[i][:4]
        st.move(i, q)
        refresh_gains(old, st.P[i][:4])
        stats['moved_uavs'].add(i)
        stats['moves'] += 1
        pen[0] = check_constraints(st.S, s)[1]

    # 1. forced moves: make the repaired incumbent feasible (UAV that violates a constraint, least loss first)
    for _ in range(n):
        if pen[0] == 0.0:
            break
        bad = ~_admissible_points(st.S, s)
        if not bad.any():                                    # pairwise violation: the members of violating pairs
            sep = getattr(s, 'min_separation_m', 0.0)
            D3 = np.linalg.norm(st.S[:, None] - st.S[None], axis=-1) + np.eye(n) * 1e9
            bad = (D3 < sep).any(1) if sep > 0 else np.zeros(n, bool)
            if not bad.any():
                bad = np.ones(n, bool)                       # connectivity / relay: any UAV may move
        order = sorted(np.nonzero(bad)[0], key=lambda k: st.loss(k))
        moved = False
        for i in order:
            v, q = best_move_for(int(i), forced=True)
            if q is not None:
                apply(int(i), q)
                stats['forced'] += 1
                moved = True
                break
        if not moved:
            break
    # 2. best-improvement sparse relocation
    while stats['moves'] < max_moves:
        best = (eps, None, None)
        # UAV pruning: Delta(i, q) <= G(q) - mu (d(q, prev_i) - d_i) - l_i [boxes disjoint] or + 0 [overlap],
        # so max over q bounds UAV i; UAVs are tried in bound order until the bound cannot beat the best.
        Gm = np.where(ok_c, G, -np.inf)
        ub_i = np.empty(n)
        for i in range(n):
            i0, i1, j0, j1, p = st.P[i]
            li = st.loss(i) if p.size else 0.0
            ov = (boxes[:, 0] < i1) & (i0 < boxes[:, 1]) & (boxes[:, 2] < j1) & (j0 < boxes[:, 3]) if p.size \
                else np.zeros(L, bool)
            v = Gm - mu * dprev[i] - li * ~ov
            d_cur = float(np.linalg.norm(st.S[i] - prev[i]))
            ub_back = cov_back[i] - li - mu * (d_back[i] - d_cur) if ok_back[i] else -np.inf
            ub_i[i] = max(v.max() + mu * d_cur, ub_back)
        for i in np.argsort(-ub_i):
            if ub_i[i] <= best[0]:
                break
            v, q = best_move_for(int(i))
            if q is not None and v > best[0]:
                best = (v, int(i), q)
        if best[1] is None:
            break
        apply(best[1], best[2])
    t_ls = time.perf_counter()
    # 3. optional continuous polish of the moved UAVs (CMA-ES, others fixed)
    polished = False
    moved = sorted(stats['moved_uavs'])
    if polish_evals > 0 and moved:
        from .solvers import solve
        fixed_idx = [k for k in range(n) if k not in moved]
        sub = copy.copy(s)
        sub.n_uavs = len(moved)
        pm = prev[moved]

        def J_search(pos, cache):
            return compute_coverage_score(pos, s, cache=cache) - mu * float(
                np.linalg.norm(pos[:len(moved)] - pm, axis=1).sum())
        r = solve(sub, 'cmaes', 'ws', budget=polish_evals, prev_positions=st.S[moved],
                  fixed_positions=st.S[fixed_idx] if fixed_idx else None, seed=seed, repair=False,
                  params={'sigma0': polish_sigma}, objective_fn=J_search)
        T = st.S.copy()
        T[moved] = r.positions

        def J_exact(X):
            return lat.score(X) - mu * float(np.linalg.norm(X - prev, axis=1).sum())
        if check_constraints(T, s)[0] and J_exact(T) > J_exact(st.S) + 1e-9 and (
                transit_clear_m <= 0 or tracks_clear(prev, T, transit_clear_m)):
            st.S = T
            polished = True
        evals += int(r.evals_used)
    goal = assign_goals(prev, st.S)                          # same set, least total transit
    if transit_clear_m > 0 and not tracks_clear(prev, goal, transit_clear_m):
        goal = st.S.copy()                                   # keep the assignment whose tracks were checked
    stats['tracks_clear'] = bool(transit_clear_m <= 0 or tracks_clear(prev, goal, transit_clear_m))
    stats.update({'moved_uavs': len(stats['moved_uavs']), 'evals': evals, 'polished': polished,
                  'ls_ms': (t_ls - t0) * 1000.0, 'F0': F0, 'mu': mu})
    return goal, stats
