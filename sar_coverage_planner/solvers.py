#!/usr/bin/env python3
"""
Unified, budget-matched deployment solvers (the mission agent's optimisation tools).

One entry point, ``solve``, runs any of four population-based optimisers in one of
three modes under the same fitness-evaluation budget:

  algo: 'de' (SciPy differential evolution, best1bin), 'cmaes' (pycma),
        'pso' and 'ga' (``baselines_extended.PSO`` / ``GA``)
  mode: 'cold' - fine grid, space-filling (Sobol) start
        'cf'   - coarse-to-fine: a share of the budget on the coarse grid, the
                 rest on the fine grid seeded from the coarse best
        'ws'   - warm start: fine grid seeded from a previous deployment

Fairness rules (the main objection to an earlier version of this work):
  * every method gets the same budget of objective evaluations (default
    accounting 'count': a coarse evaluation costs as much as a fine one, because
    measured wall time per evaluation barely depends on the grid);
  * every method searches the same normalised box, mapped to
    ``search_bounds(scenario)``, and uses the same penalty for constraints;
  * warm/coarse seeding uses the same recipe for every algorithm;
  * all randomness is seeded; the reported score is re-evaluated on the
    full-resolution grid, independent of the grid a method optimised on;
  * population sizes are each algorithm's standard default (``default_pop``),
    so no method is tuned against another.
"""

import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from .baselines_extended import GA, PSO
from .sensor_model import (
    check_constraints, compute_coverage_score, position_bounds, precompute_scenario,
    search_bounds,
)

try:
    import cma
except ImportError:  # pragma: no cover - reported at call time
    cma = None

ALGOS = ('de', 'cmaes', 'pso', 'ga')
EXTRA_ALGOS = ('lshade', 'psoc', 'ipop', 'bipop', 'es11')   # RAS revision baselines
CMA_ALGOS = ('cmaes', 'sepcma')                              # sepcma: diagonal covariance
MODES = ('cold', 'cf', 'ws', 'rs')                           # rs: restart without re-seeding

COARSE_DS = 4          # legacy fixed factors (25x25 / 50x50 cells on a 100x100 grid); used only
FINE_DS = 2            # when search_cell_m is None
SEARCH_CELL_M = 20.0   # search-grid cell size: at most ~0.7 x the smallest footprint radius
                       # (28.9 m at 50 m AGL), so the objective the optimisers search is not
                       # distorted by footprints smaller than the search cells


def fine_ds(scenario, search_cell_m=SEARCH_CELL_M) -> int:
    """Downsample factor of the search (fine) grid: cells of about ``search_cell_m`` metres."""
    if search_cell_m is None:
        return FINE_DS
    return max(1, int(round(search_cell_m / scenario.grid_resolution)))
WARM_FRACTION = 0.6    # share of the initial population seeded near the incumbent
WARM_SIGMA = 0.03      # seed perturbation, fraction of each bound's range
PENALTY_SCALE = 1e6


def default_pop(algo: str, dim: int) -> int:
    """Standard population size per algorithm for a ``dim``-dimensional problem."""
    if algo in ('cmaes', 'sepcma', 'ipop', 'bipop'):
        return 4 + int(3 * np.log(dim))          # Hansen's default
    if algo == 'de':
        return int(np.clip(2 * dim, 20, 100))
    return 40                                    # PSO swarm / GA population


@dataclass
class ToolResult:
    """Outcome of one solver call."""
    algo: str
    mode: str
    positions: np.ndarray
    score: float                  # full-resolution coverage fitness
    feasible: bool
    penalty: float
    evals_used: float             # fine-grid-equivalent evaluations
    budget: float
    solve_time_ms: float
    stage_evals: Dict[str, int] = field(default_factory=dict)
    trace: List = field(default_factory=list)   # (evals, seconds, best admissible search-grid score)

    def as_dict(self) -> Dict:
        return {
            'algo': self.algo, 'mode': self.mode,
            'positions': self.positions.tolist(), 'score': self.score,
            'feasible': self.feasible, 'penalty': self.penalty,
            'evals_used': self.evals_used, 'budget': self.budget,
            'solve_time_ms': self.solve_time_ms, 'stage_evals': self.stage_evals,
        }


class _BudgetExhausted(Exception):
    pass


class _Objective:
    """Penalised coverage objective on the unit cube with a shared budget.

    Minimised by every optimiser. Tracks the best point seen so that a run cut
    off by the budget still returns its incumbent.
    """

    def __init__(self, scenario, lb, ub, ledger, extra_penalty=None, fixed=None, objective_fn=None):
        self.scenario = scenario
        self.extra_penalty = extra_penalty
        # Optional replacement for the coverage score of an admissible point:
        # objective_fn(positions, cache) -> value to maximise (e.g. coverage minus a movement cost).
        self.objective_fn = objective_fn
        # UAVs planned by someone else (e.g. another ground station): held fixed but
        # counted in coverage, constraints and penalties.
        self.fixed = None if fixed is None or len(fixed) == 0 else \
            np.asarray(fixed, dtype=np.float64).reshape(-1, 3)
        self.lb, self.span = lb, ub - lb
        self.n = scenario.n_uavs
        self.ledger = ledger
        self.fine_ds = None
        self.cache = None
        self.cost = 1.0
        self.count = 0
        self.best_u = None
        self.best_f = np.inf
        self.decoder = None            # optional f(positions) -> positions (e.g. repair_incumbent)
        self.trace = None              # list -> record anytime improvements of admissible points
        self.t0 = time.perf_counter()
        self._trace_best = -np.inf

    def use_grid(self, downsample: int, accounting: str = 'count'):
        self.cache = precompute_scenario(self.scenario, downsample=downsample)
        # 'count': every evaluation costs one unit, whatever the grid (wall time per
        # evaluation is dominated by per-UAV overhead, not by the cell count, in this
        # implementation); 'cells': an evaluation costs its share of the fine grid's cells.
        self.cost = 1.0 if accounting == 'count' else \
            (self.cache.grid_h * self.cache.grid_w) / _fine_cells(self.scenario, self.fine_ds)
        self.count = 0

    def to_positions(self, u):
        pos = (self.lb + np.clip(u, 0.0, 1.0) * self.span).reshape(self.n, 3)
        return pos if self.decoder is None else self.decoder(pos)

    def __call__(self, u):
        u = np.asarray(u, dtype=np.float64)
        if self.ledger.used + self.cost > self.ledger.budget + 1e-9:
            raise _BudgetExhausted
        self.ledger.used += self.cost
        self.count += 1
        pos = self.to_positions(u)
        if self.fixed is not None:
            pos = np.vstack([pos, self.fixed])
        _, penalty = check_constraints(pos, self.scenario)
        if self.extra_penalty is not None:
            penalty += self.extra_penalty(pos)
        if penalty > 0:
            f = PENALTY_SCALE * penalty
        elif self.objective_fn is not None:
            f = -float(self.objective_fn(pos, self.cache))
        else:
            f = -compute_coverage_score(pos, self.scenario, cache=self.cache)
        if f < self.best_f:
            self.best_f, self.best_u = f, u.copy()
        if self.trace is not None and penalty <= 0 and -f > self._trace_best:
            self._trace_best = -f
            self.trace.append((float(self.ledger.used), time.perf_counter() - self.t0, -f))
        return f


@dataclass
class _Ledger:
    budget: float
    used: float = 0.0


def _fine_cells(scenario, ds=None) -> int:
    h, w = scenario.grid_size
    ds = ds or fine_ds(scenario)
    return int(np.ceil(h / ds)) * int(np.ceil(w / ds))


def _seed_population(rng, dim, size, anchor=None, warm_fraction=WARM_FRACTION,
                     warm_sigma=WARM_SIGMA):
    """Sobol start, or ``warm_fraction`` of the population perturbed around ``anchor``."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')      # Sobol balance warning for non-power-of-2 sizes
        sobol = qmc.Sobol(d=dim, scramble=True, seed=rng).random(size)
    if anchor is None:
        return sobol
    n_warm = max(1, int(round(warm_fraction * size)))
    pop = sobol.copy()
    pop[0] = anchor
    pop[1:n_warm] = np.clip(anchor + rng.normal(0.0, warm_sigma, (n_warm - 1, dim)), 0.0, 1.0)
    return pop


def repair_incumbent(prev, scenario, margin_frac: float = 0.02, rng=None):
    """Project a previous deployment onto the admissible box of a changed scenario.

    UAVs standing inside a no-fly zone (or within ``margin_frac`` of the area size
    of its edge) are pushed radially to just outside it; positions are then clipped
    to the search bounds. Separation, energy and connectivity are left to the
    optimiser. Used by the feasibility-repairing warm start (``solve(..., repair=True)``).
    """
    pos = np.asarray(prev, dtype=np.float64).reshape(-1, 3).copy()
    rng = np.random.default_rng(0) if rng is None else rng
    w, h = position_bounds(scenario)
    margin = margin_frac * max(w, h)
    for _ in range(3):                       # a push may land in a neighbouring zone
        moved = False
        for cx, cy, r in scenario.no_fly_zones:
            d = np.hypot(pos[:, 0] - cx, pos[:, 1] - cy)
            inside = d < r + margin
            if not inside.any():
                continue
            u = np.stack([pos[inside, 0] - cx, pos[inside, 1] - cy], axis=1)
            norm = np.linalg.norm(u, axis=1, keepdims=True)
            rand = rng.normal(size=u.shape)
            u = np.where(norm > 1e-6, u / np.maximum(norm, 1e-9),
                         rand / np.linalg.norm(rand, axis=1, keepdims=True))
            pos[inside, :2] = np.array([cx, cy]) + u * (r + margin)
            moved = True
        if not moved:
            break
    lb = np.array([b[0] for b in search_bounds(scenario)[:3]])
    ub = np.array([b[1] for b in search_bounds(scenario)[:3]])
    return np.clip(pos, lb, ub)


def _adapt_previous(prev, n_uavs, lb, ub, rng):
    """Map a previous deployment to the current team size (failures / additions)."""
    prev = np.asarray(prev, dtype=np.float64).reshape(-1, 3)
    if len(prev) >= n_uavs:
        prev = prev[:n_uavs]
    else:
        extra = rng.uniform(lb[:3], ub[:3], (n_uavs - len(prev), 3))
        prev = np.vstack([prev, extra])
    return np.clip((prev.ravel() - lb) / (ub - lb), 0.0, 1.0)


def _run(algo, obj, rng, seed, pop_size, anchor, warm_fraction=WARM_FRACTION,
         warm_sigma=WARM_SIGMA, params=None):
    """Run one optimiser on ``obj`` until it converges or the budget runs out."""
    params = params or {}
    dim = len(obj.lb)
    init = _seed_population(rng, dim, pop_size, anchor, warm_fraction, warm_sigma)
    remaining = int(max((obj.ledger.budget - obj.ledger.used) / max(obj.cost, 1e-12), 1))
    try:
        if algo in EXTRA_ALGOS:
            from .baselines_ras import lshade, one_plus_one
            if algo == 'lshade':
                lshade(obj, dim, remaining, rng, init=init if anchor is not None else None,
                       **{k: params[k] for k in ('np_init_mult', 'h_mem', 'p_best') if k in params})
            elif algo == 'es11':
                one_plus_one(obj, anchor if anchor is not None else np.full(dim, 0.5), rng,
                             sigma=params.get('sigma0', 0.01))
            elif algo == 'psoc':
                opt = PSO(seed=seed, n_particles=pop_size, max_iter=max(1, remaining // pop_size),
                          w_start=0.7298, w_end=0.7298, c1=1.49618, c2=1.49618)
                opt.optimize(obj, [(0.0, 1.0)] * dim, warm_start=anchor,
                             warm_start_fraction=warm_fraction)
            else:                                   # ipop / bipop CMA-ES (pycma restarts)
                x0 = init[0] if anchor is not None else np.full(dim, 0.5)
                sigma0 = params.get('sigma0', 0.05 if anchor is not None else 0.3)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    opts = {'bounds': [0.0, 1.0], 'popsize': pop_size, 'seed': seed + 1,
                            'verbose': -9, 'maxfevals': remaining + 10}
                    if params.get('run_iters'):          # budget-aware per-run cap -> restarts trigger
                        opts['maxiter'] = int(params['run_iters'])
                    cma.fmin2(obj, x0, sigma0, restarts=50, bipop=(algo == 'bipop'), options=opts)
            raise _BudgetExhausted
        if algo == 'de':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                differential_evolution(
                    obj, bounds=[(0.0, 1.0)] * dim, init=init, strategy='best1bin',
                    mutation=tuple(params['F']) if isinstance(params.get('F'), (list, tuple)) else params.get('F', (0.5, 1.0)),
                    recombination=params.get('CR', 0.7), maxiter=100000,
                    tol=0.0, polish=False, seed=seed, updating='immediate')
        elif algo in CMA_ALGOS:
            if cma is None:
                raise ImportError("algo='cmaes' requires the 'cma' package")
            x0 = init[0] if anchor is not None else np.full(dim, 0.5)
            sigma0 = params.get('sigma0', 0.05 if anchor is not None else 0.3)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                es = cma.CMAEvolutionStrategy(x0, sigma0, {
                    'bounds': [0.0, 1.0], 'popsize': pop_size, 'seed': seed + 1,
                    'verbose': -9, 'maxfevals': np.inf, 'tolfun': 0, 'tolx': 0,
                    'tolfunhist': 0, 'tolstagnation': int(1e9),
                    'tolflatfitness': int(1e9), 'CMA_diagonal': algo == 'sepcma'})
                es.optimize(obj)
        elif algo in ('pso', 'ga'):
            cls = PSO if algo == 'pso' else GA
            # Iterations the remaining budget allows, so that iteration-indexed schedules
            # (PSO's linear inertia decay 0.9 -> 0.4) run to completion within the budget.
            n_iter = max(1, int(np.ceil((obj.ledger.budget - obj.ledger.used)
                                        / max(obj.cost, 1e-12) / pop_size)) - 1)
            kwargs = {'n_particles': pop_size, 'max_iter': n_iter} if algo == 'pso' \
                else {'pop_size': pop_size, 'max_generations': n_iter}
            if algo == 'ga' and 'mutation_sigma' in params:
                kwargs['mutation_sigma'] = params['mutation_sigma']
            opt = cls(seed=seed, **kwargs)
            opt.optimize(obj, [(0.0, 1.0)] * dim,
                         warm_start=anchor, warm_start_fraction=warm_fraction)
        else:
            raise ValueError(f"unknown algo {algo!r}; expected one of {ALGOS}")
    except _BudgetExhausted:
        pass
    return obj.best_u


STRUCTURED_ALGOS = ('greedy', 'greedyls', 'rcg')   # lattice greedy (+ block-coordinate LS); reach-constrained greedy


def _solve_structured(scenario, algo, prev, params):
    """Lattice greedy placement ('greedy', goals matched to prev if given) or reach-constrained
    greedy replanning from prev ('rcg', params: reach_m, ls_rounds, ls_radius_m)."""
    from .baselines_ras import CoverageLattice, assign_goals
    t0 = time.perf_counter()
    lat = CoverageLattice(scenario, step=int(params.get('step', 2)), nz=int(params.get('nz', 16)))
    n = scenario.n_uavs
    prev = None if prev is None else np.asarray(prev, float).reshape(-1, 3)
    if algo == 'rcg' and prev is not None and len(prev) == n:
        pos, ev, _ = lat.reach_greedy(prev, float(params.get('reach_m', 360.0)),
                                      local_rounds=int(params.get('ls_rounds', 1)),
                                      ls_radius_m=float(params.get('ls_radius_m', 150.0)))
    else:
        pos, ev = lat.greedy(n)
        if prev is not None and len(prev) == n:
            pos = assign_goals(prev, pos)
        if algo == 'greedyls':
            from .baselines_ras import block_ls
            pos = block_ls(lat, pos, rounds=int(params.get('ls_rounds', 3 if prev is None else 1)),
                           radius_m=float(params.get('ls_radius_m', 150.0)))
    feasible, penalty = check_constraints(pos, scenario)
    return ToolResult(algo=algo, mode='lattice', positions=pos,
                      score=float(compute_coverage_score(pos, scenario)), feasible=bool(feasible),
                      penalty=float(penalty), evals_used=float(ev), budget=0.0,
                      solve_time_ms=(time.perf_counter() - t0) * 1000.0)


def solve(scenario, algo: str = 'de', mode: str = 'cf', budget: float = 2000,
          prev_positions: Optional[np.ndarray] = None, seed: int = 0,
          coarse_share: float = 0.3, pop_size: Optional[int] = None,
          extra_penalty: Optional[Callable[[np.ndarray], float]] = None,
          fixed_positions: Optional[np.ndarray] = None, repair: bool = False,
          coarse_ds: Optional[int] = None, warm_fraction: float = WARM_FRACTION,
          warm_sigma: float = WARM_SIGMA, accounting: str = 'count',
          params: Optional[Dict] = None,
          search_cell_m: Optional[float] = SEARCH_CELL_M,
          objective_fn: Optional[Callable] = None) -> ToolResult:
    """Optimise UAV positions for ``scenario``.

    Args:
        scenario: SARScenario.
        algo: one of ALGOS.
        mode: one of MODES; 'ws' requires ``prev_positions``.
        budget: fitness evaluations, fine-grid equivalent.
        prev_positions: (m, 3) previous deployment for warm start; m may differ
            from ``scenario.n_uavs`` (failed or added UAVs).
        seed: random seed.
        coarse_share: budget fraction spent on the coarse grid in 'cf' mode.
        pop_size: population size; default ``default_pop(algo, dimension)``.
        extra_penalty: optional f(positions) >= 0 added to the constraint
            penalty (e.g. comms.ConnectivityPenalty for route-to-GCS).
        objective_fn: optional f(positions, cache) -> value to maximise for admissible
            points, replacing the coverage score (R18: coverage minus a movement cost,
            or coverage integrated over the transit). None keeps the coverage score.
        fixed_positions: (m, 3) UAVs held fixed (planned elsewhere); the scenario's
            n_uavs counts only the UAVs being optimised. Scores and constraints
            are evaluated on the combined team; ``positions`` returns only the
            optimised UAVs.
        repair: in 'ws' mode, project ``prev_positions`` out of the scenario's
            no-fly zones (``repair_incumbent``) before seeding.
        coarse_ds: first-stage downsample factor for 'cf' mode (default: twice the search
            grid's factor; equal to it = two-stage search without a fidelity change).
        search_cell_m: search-grid cell size in metres (default SEARCH_CELL_M); None reproduces
            the legacy fixed 50x50 search grid.
        warm_fraction, warm_sigma: share of the population seeded around the
            anchor and the perturbation (fraction of the unit box).
        accounting: 'count' (default; one unit per objective evaluation on any grid)
            or 'cells' (a coarse evaluation costs its share of fine-grid cells).
        params: optimiser settings for tuning: 'pop' (population size), 'sigma0' (CMA-ES family
            and (1+1)-ES initial step), 'mutation_sigma' (GA).

    Returns:
        ToolResult with the best feasible-or-least-penalised deployment found.
    """
    params = dict(params or {})
    if algo in STRUCTURED_ALGOS:
        return _solve_structured(scenario, algo, prev_positions, params)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if mode == 'ws' and prev_positions is None:
        raise ValueError("mode='ws' requires prev_positions")

    bounds = search_bounds(scenario)
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    dim = len(bounds)
    pop_size = pop_size or params.get('pop') or default_pop(algo, dim)
    rng = np.random.default_rng(seed)
    ledger = _Ledger(budget=float(budget))
    obj = _Objective(scenario, lb, ub, ledger, extra_penalty, fixed_positions, objective_fn)
    if params.pop('repair_decode', False):      # same NFZ projection as the repair, inside decoding
        obj.decoder = lambda pos: repair_incumbent(pos, scenario)
    if params.pop('trace', False):
        obj.trace = []
    fds = fine_ds(scenario, search_cell_m)
    obj.fine_ds = fds
    if coarse_ds is None:
        coarse_ds = 2 * fds if search_cell_m is not None else COARSE_DS
    stage_evals = {}

    start = time.perf_counter()
    anchor = None
    if mode == 'ws':
        if repair:
            prev_positions = repair_incumbent(prev_positions, scenario, rng=rng)
        anchor = _adapt_previous(prev_positions, scenario.n_uavs, lb, ub, rng)
    elif mode == 'cf':
        ledger.budget = coarse_share * budget
        obj.use_grid(coarse_ds, accounting)
        anchor = _run(algo, obj, rng, seed, pop_size, None, params=params)
        stage_evals['coarse'] = obj.count
        stage_evals['coarse_ds'] = int(coarse_ds)
        ledger.budget = float(budget)
        obj.best_f = np.inf       # coarse and fine fitness values are not comparable
        if obj.trace is not None:
            obj._trace_best = -np.inf     # trace the second stage on its own scale (recording only)
    elif mode == 'rs':            # control: two independent cold runs, the second NOT re-seeded
        ledger.budget = coarse_share * budget
        obj.use_grid(fds, accounting)
        _run(algo, obj, rng, seed, pop_size, None, params=params)
        stage_evals['first'] = obj.count
        ledger.budget = float(budget)            # best_f kept: same grid, comparable

    if mode != 'rs':
        obj.use_grid(fds, accounting)
    else:
        obj.count = 0
    best_u = _run(algo, obj, rng, seed + (7919 if mode == 'rs' else 0), pop_size, anchor,
                  warm_fraction, warm_sigma, params=params)
    stage_evals['fine'] = obj.count
    stage_evals['fine_ds'] = int(fds)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if best_u is None:            # budget too small to evaluate anything on the fine grid
        best_u = anchor if anchor is not None else np.full(dim, 0.5)
    positions = obj.to_positions(best_u)
    team = positions if obj.fixed is None else np.vstack([positions, obj.fixed])
    feasible, penalty = check_constraints(team, scenario)
    if extra_penalty is not None:
        penalty += extra_penalty(team)
        feasible = penalty == 0.0
    score = float(compute_coverage_score(team, scenario))
    return ToolResult(algo=algo, mode=mode, positions=positions, score=score,
                      feasible=bool(feasible), penalty=float(penalty),
                      evals_used=ledger.used, budget=float(budget),
                      solve_time_ms=elapsed_ms, stage_evals=stage_evals, trace=obj.trace or [])
