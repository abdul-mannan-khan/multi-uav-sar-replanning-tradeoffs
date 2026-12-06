#!/usr/bin/env python3
"""
Extended Baselines for SAR Coverage Optimization

This module implements additional baselines to address reviewer concerns:
1. PSO-WS: Particle Swarm Optimization with Warm-Start
2. GA-WS: Genetic Algorithm with Warm-Start
3. CF-PSO: Coarse-to-Fine Particle Swarm Optimization
4. CF-CMA-ES: Coarse-to-Fine CMA-ES
5. CMA-ES-WS: CMA-ES with Warm-Start (already in paper, improved here)

These baselines demonstrate that:
- Warm-start benefits are algorithm-agnostic
- Coarse-to-fine decomposition is applicable to multiple metaheuristics
- DE's advantage comes from its mutation operator efficiency
"""

import numpy as np
from scipy.optimize import differential_evolution, minimize
from typing import Dict, List, Tuple, Optional, Callable
import time
import warnings

# Suppress CMA-ES warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        import cma
        CMA_AVAILABLE = True
    except ImportError:
        CMA_AVAILABLE = False

from .sensor_model import (
    compute_coverage_score, check_constraints, precompute_scenario,
    ALT_MIN, ALT_MAX,
)


# ============================================================================
# Particle Swarm Optimization (PSO)
# ============================================================================

class PSO:
    """Standard Particle Swarm Optimizer with warm-start support."""

    def __init__(self, n_particles: int = 40, max_iter: int = 100,
                 w_start: float = 0.9, w_end: float = 0.4,
                 c1: float = 2.0, c2: float = 2.0,
                 seed: int = 42):
        """
        Initialize PSO.

        Args:
            n_particles: Swarm size
            max_iter: Maximum iterations
            w_start: Initial inertia weight
            w_end: Final inertia weight (linear decay)
            c1: Cognitive coefficient
            c2: Social coefficient
            seed: Random seed
        """
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w_start = w_start
        self.w_end = w_end
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)

    def optimize(self, objective: Callable, bounds: List[Tuple[float, float]],
                 warm_start: Optional[np.ndarray] = None,
                 warm_start_fraction: float = 0.5) -> Dict:
        """
        Run PSO optimization.

        Args:
            objective: Function to minimize
            bounds: List of (min, max) for each dimension
            warm_start: Optional initial solution for warm-starting
            warm_start_fraction: Fraction of particles to initialize from warm_start

        Returns:
            Dict with best_x, best_f, n_evals
        """
        n_dim = len(bounds)
        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])

        # Initialize positions
        if warm_start is not None:
            # Warm-start: fraction of particles near warm_start
            n_warm = int(self.n_particles * warm_start_fraction)
            n_random = self.n_particles - n_warm

            positions = np.zeros((self.n_particles, n_dim))

            # Warm particles: small perturbations
            sigma = 0.03 * (ub - lb)
            for i in range(n_warm):
                positions[i] = warm_start + self.rng.normal(0, sigma)
                positions[i] = np.clip(positions[i], lb, ub)

            # Random particles
            for i in range(n_warm, self.n_particles):
                positions[i] = self.rng.uniform(lb, ub)
        else:
            positions = self.rng.uniform(lb, ub, (self.n_particles, n_dim))

        # Initialize velocities
        v_max = 0.2 * (ub - lb)
        velocities = self.rng.uniform(-v_max, v_max, (self.n_particles, n_dim))

        # Evaluate initial positions
        n_evals = 0
        fitness = np.array([objective(p) for p in positions])
        n_evals += self.n_particles

        # Personal best
        p_best = positions.copy()
        p_best_f = fitness.copy()

        # Global best
        g_best_idx = np.argmin(fitness)
        g_best = positions[g_best_idx].copy()
        g_best_f = fitness[g_best_idx]

        # Main loop
        for t in range(self.max_iter):
            # Linear inertia decay
            w = self.w_start - (self.w_start - self.w_end) * t / self.max_iter

            for i in range(self.n_particles):
                r1 = self.rng.random(n_dim)
                r2 = self.rng.random(n_dim)

                # Update velocity
                velocities[i] = (w * velocities[i] +
                                 self.c1 * r1 * (p_best[i] - positions[i]) +
                                 self.c2 * r2 * (g_best - positions[i]))

                # Clamp velocity
                velocities[i] = np.clip(velocities[i], -v_max, v_max)

                # Update position
                positions[i] += velocities[i]
                positions[i] = np.clip(positions[i], lb, ub)

                # Evaluate
                f = objective(positions[i])
                n_evals += 1

                # Update personal best
                if f < p_best_f[i]:
                    p_best[i] = positions[i].copy()
                    p_best_f[i] = f

                    # Update global best
                    if f < g_best_f:
                        g_best = positions[i].copy()
                        g_best_f = f

        return {
            'best_x': g_best,
            'best_f': g_best_f,
            'n_evals': n_evals,
        }


# ============================================================================
# Genetic Algorithm (GA)
# ============================================================================

class GA:
    """Standard Genetic Algorithm with warm-start support."""

    def __init__(self, pop_size: int = 40, max_generations: int = 100,
                 crossover_rate: float = 0.9, mutation_rate: float = 0.1,
                 mutation_sigma: float = 0.1, tournament_size: int = 3,
                 elitism: int = 2, seed: int = 42):
        """
        Initialize GA.

        Args:
            pop_size: Population size
            max_generations: Maximum generations
            crossover_rate: Probability of crossover
            mutation_rate: Probability of mutation per gene
            mutation_sigma: Gaussian mutation standard deviation (fraction of range)
            tournament_size: Tournament selection size
            elitism: Number of best individuals to preserve
            seed: Random seed
        """
        self.pop_size = pop_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.rng = np.random.default_rng(seed)

    def optimize(self, objective: Callable, bounds: List[Tuple[float, float]],
                 warm_start: Optional[np.ndarray] = None,
                 warm_start_fraction: float = 0.5) -> Dict:
        """Run GA optimization."""
        n_dim = len(bounds)
        lb = np.array([b[0] for b in bounds])
        ub = np.array([b[1] for b in bounds])
        ranges = ub - lb

        # Initialize population
        if warm_start is not None:
            n_warm = int(self.pop_size * warm_start_fraction)
            n_random = self.pop_size - n_warm

            population = np.zeros((self.pop_size, n_dim))

            # Warm individuals
            sigma = 0.03 * ranges
            for i in range(n_warm):
                population[i] = warm_start + self.rng.normal(0, sigma)
                population[i] = np.clip(population[i], lb, ub)

            # Random individuals
            for i in range(n_warm, self.pop_size):
                population[i] = self.rng.uniform(lb, ub)
        else:
            population = self.rng.uniform(lb, ub, (self.pop_size, n_dim))

        # Evaluate
        n_evals = 0
        fitness = np.array([objective(ind) for ind in population])
        n_evals += self.pop_size

        # Track best
        best_idx = np.argmin(fitness)
        best_x = population[best_idx].copy()
        best_f = fitness[best_idx]

        # Main loop
        for gen in range(self.max_generations):
            # Sort by fitness
            sorted_idx = np.argsort(fitness)

            # New population with elitism
            new_pop = np.zeros_like(population)
            new_pop[:self.elitism] = population[sorted_idx[:self.elitism]]

            # Generate rest of population
            for i in range(self.elitism, self.pop_size, 2):
                # Tournament selection
                p1 = self._tournament_select(population, fitness)
                p2 = self._tournament_select(population, fitness)

                # Crossover
                if self.rng.random() < self.crossover_rate:
                    c1, c2 = self._sbx_crossover(p1, p2, lb, ub)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                # Mutation
                c1 = self._gaussian_mutation(c1, lb, ub, ranges)
                c2 = self._gaussian_mutation(c2, lb, ub, ranges)

                new_pop[i] = c1
                if i + 1 < self.pop_size:
                    new_pop[i + 1] = c2

            population = new_pop

            # Evaluate
            fitness = np.array([objective(ind) for ind in population])
            n_evals += self.pop_size

            # Update best
            gen_best_idx = np.argmin(fitness)
            if fitness[gen_best_idx] < best_f:
                best_x = population[gen_best_idx].copy()
                best_f = fitness[gen_best_idx]

        return {
            'best_x': best_x,
            'best_f': best_f,
            'n_evals': n_evals,
        }

    def _tournament_select(self, population, fitness):
        """Tournament selection."""
        indices = self.rng.choice(len(population), self.tournament_size, replace=False)
        best_idx = indices[np.argmin(fitness[indices])]
        return population[best_idx].copy()

    def _sbx_crossover(self, p1, p2, lb, ub, eta=15):
        """Simulated Binary Crossover."""
        c1, c2 = p1.copy(), p2.copy()
        for i in range(len(p1)):
            if self.rng.random() < 0.5:
                if abs(p1[i] - p2[i]) > 1e-14:
                    y1 = min(p1[i], p2[i])
                    y2 = max(p1[i], p2[i])
                    yl = lb[i]
                    yu = ub[i]

                    rand = self.rng.random()
                    beta = 1.0 + (2.0 * (y1 - yl) / (y2 - y1))
                    alpha = 2.0 - beta ** (-(eta + 1))
                    if rand <= 1.0 / alpha:
                        betaq = (rand * alpha) ** (1.0 / (eta + 1))
                    else:
                        betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1))

                    c1[i] = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
                    c2[i] = 0.5 * ((y1 + y2) + betaq * (y2 - y1))

                    c1[i] = np.clip(c1[i], yl, yu)
                    c2[i] = np.clip(c2[i], yl, yu)

        return c1, c2

    def _gaussian_mutation(self, ind, lb, ub, ranges):
        """Gaussian mutation."""
        for i in range(len(ind)):
            if self.rng.random() < self.mutation_rate:
                sigma = self.mutation_sigma * ranges[i]
                ind[i] += self.rng.normal(0, sigma)
                ind[i] = np.clip(ind[i], lb[i], ub[i])
        return ind


# ============================================================================
# Coarse-to-Fine Optimizers
# ============================================================================

def optimize_cfde(scenario, coarse_iter: int = 50, fine_iter: int = 20,
                  seed: int = 42) -> Dict:
    """
    Coarse-to-Fine Differential Evolution (CFDE).

    Stage 1: Coarse grid (25x25) for global search
    Stage 2: Fine grid (50x50) with warm-start from coarse solution

    Args:
        scenario: SARScenario instance
        coarse_iter: Iterations for coarse stage
        fine_iter: Iterations for fine stage
        seed: Random seed

    Returns:
        Dict with positions, score, solve_time_ms, stage_times
    """
    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds = []
    for _ in range(n_uavs):
        bounds.extend([
            (0.0, float(grid_w)),
            (0.0, float(grid_h)),
            (ALT_MIN, ALT_MAX),
        ])

    start_time = time.time()
    n_evals = [0]

    # Stage 1: Coarse grid (downsample=4 -> 25x25)
    cache_coarse = precompute_scenario(scenario, downsample=4)

    def objective_coarse(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_coarse)
        return -score

    result_coarse = differential_evolution(
        objective_coarse,
        bounds=bounds,
        seed=seed,
        popsize=10,
        maxiter=coarse_iter,
        init='sobol',
        polish=False,
    )
    coarse_solution = result_coarse.x
    coarse_time = time.time() - start_time

    # Stage 2: Fine grid (downsample=2 -> 50x50) with warm-start
    cache_fine = precompute_scenario(scenario, downsample=2)

    def objective_fine(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_fine)
        return -score

    # Warm-start population
    pop_size = 15
    n_dim = len(bounds)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])

    init_pop = np.zeros((pop_size, n_dim))
    init_pop[0] = coarse_solution
    sigma = 0.03 * (ub - lb)

    for i in range(1, pop_size // 2):
        init_pop[i] = coarse_solution + np.random.normal(0, sigma)
        init_pop[i] = np.clip(init_pop[i], lb, ub)

    for i in range(pop_size // 2, pop_size):
        init_pop[i] = np.random.uniform(lb, ub)

    result_fine = differential_evolution(
        objective_fine,
        bounds=bounds,
        seed=seed,
        popsize=pop_size,
        maxiter=fine_iter,
        init=init_pop,
        polish=True,
    )

    solve_time_ms = (time.time() - start_time) * 1000
    fine_time = solve_time_ms - coarse_time * 1000

    optimal_positions = np.array(result_fine.x).reshape(n_uavs, 3)
    score = -result_fine.fun

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'coarse_time_ms': coarse_time * 1000,
        'fine_time_ms': fine_time,
        'n_evals': n_evals[0],
        'converged': result_fine.success,
    }


def optimize_cf_pso(scenario, coarse_iter: int = 50, fine_iter: int = 50,
                    seed: int = 42) -> Dict:
    """
    Coarse-to-Fine Particle Swarm Optimization (CF-PSO).

    Same two-stage approach as CFDE but using PSO.
    """
    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds = []
    for _ in range(n_uavs):
        bounds.extend([
            (0.0, float(grid_w)),
            (0.0, float(grid_h)),
            (ALT_MIN, ALT_MAX),
        ])

    start_time = time.time()

    # Stage 1: Coarse grid
    cache_coarse = precompute_scenario(scenario, downsample=4)

    def objective_coarse(params):
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_coarse)
        return -score

    pso_coarse = PSO(n_particles=30, max_iter=coarse_iter, seed=seed)
    result_coarse = pso_coarse.optimize(objective_coarse, bounds)
    coarse_solution = result_coarse['best_x']
    coarse_time = time.time() - start_time

    # Stage 2: Fine grid with warm-start
    cache_fine = precompute_scenario(scenario, downsample=2)

    def objective_fine(params):
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_fine)
        return -score

    pso_fine = PSO(n_particles=30, max_iter=fine_iter, seed=seed)
    result_fine = pso_fine.optimize(objective_fine, bounds, warm_start=coarse_solution)

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(result_fine['best_x']).reshape(n_uavs, 3)
    score = -result_fine['best_f']

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'coarse_time_ms': coarse_time * 1000,
        'n_evals': result_coarse['n_evals'] + result_fine['n_evals'],
    }


def optimize_cf_cmaes(scenario, coarse_iter: int = 50, fine_iter: int = 50,
                      seed: int = 42) -> Dict:
    """
    Coarse-to-Fine CMA-ES (CF-CMA-ES).

    Same two-stage approach but using CMA-ES.
    """
    if not CMA_AVAILABLE:
        raise ImportError("CMA-ES requires the 'cma' package: pip install cma")

    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds_lower = []
    bounds_upper = []
    for _ in range(n_uavs):
        bounds_lower.extend([0.0, 0.0, ALT_MIN])
        bounds_upper.extend([float(grid_w), float(grid_h), ALT_MAX])

    bounds = [bounds_lower, bounds_upper]

    start_time = time.time()
    n_evals = [0]

    # Stage 1: Coarse grid
    cache_coarse = precompute_scenario(scenario, downsample=4)

    def objective_coarse(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_coarse)
        return -score

    # Initial guess at center
    x0 = [(bounds_lower[i] + bounds_upper[i]) / 2 for i in range(len(bounds_lower))]
    sigma0 = 20.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es_coarse = cma.CMAEvolutionStrategy(x0, sigma0, {
            'bounds': bounds,
            'maxiter': coarse_iter,
            'seed': seed,
            'verbose': -9,
        })
        es_coarse.optimize(objective_coarse)

    coarse_solution = es_coarse.result.xbest
    coarse_time = time.time() - start_time

    # Stage 2: Fine grid with warm-start
    cache_fine = precompute_scenario(scenario, downsample=2)

    def objective_fine(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache_fine)
        return -score

    # Warm-start with smaller sigma
    sigma_fine = 5.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es_fine = cma.CMAEvolutionStrategy(coarse_solution, sigma_fine, {
            'bounds': bounds,
            'maxiter': fine_iter,
            'seed': seed,
            'verbose': -9,
        })
        es_fine.optimize(objective_fine)

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(es_fine.result.xbest).reshape(n_uavs, 3)
    score = -es_fine.result.fbest

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'coarse_time_ms': coarse_time * 1000,
        'n_evals': n_evals[0],
    }


# ============================================================================
# Warm-Start Replanning
# ============================================================================

def warm_start_replan_pso(scenario, prev_positions: np.ndarray,
                          max_iter: int = 50, seed: int = 42) -> Dict:
    """
    PSO with Warm-Start Replanning (PSO-WS).

    Args:
        scenario: Updated SARScenario
        prev_positions: Previous UAV positions (N, 3)
        max_iter: PSO iterations
        seed: Random seed

    Returns:
        Dict with new positions, score, latency
    """
    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds = []
    for _ in range(n_uavs):
        bounds.extend([
            (0.0, float(grid_w)),
            (0.0, float(grid_h)),
            (ALT_MIN, ALT_MAX),
        ])

    cache = precompute_scenario(scenario, downsample=2)

    def objective(params):
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache)
        return -score

    start_time = time.time()

    warm_start = prev_positions.flatten()
    pso = PSO(n_particles=30, max_iter=max_iter, seed=seed)
    result = pso.optimize(objective, bounds, warm_start=warm_start,
                          warm_start_fraction=0.6)

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(result['best_x']).reshape(n_uavs, 3)
    score = -result['best_f']

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'n_evals': result['n_evals'],
    }


def warm_start_replan_ga(scenario, prev_positions: np.ndarray,
                         max_generations: int = 50, seed: int = 42) -> Dict:
    """
    GA with Warm-Start Replanning (GA-WS).
    """
    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds = []
    for _ in range(n_uavs):
        bounds.extend([
            (0.0, float(grid_w)),
            (0.0, float(grid_h)),
            (ALT_MIN, ALT_MAX),
        ])

    cache = precompute_scenario(scenario, downsample=2)

    def objective(params):
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache)
        return -score

    start_time = time.time()

    warm_start = prev_positions.flatten()
    ga = GA(pop_size=40, max_generations=max_generations, seed=seed)
    result = ga.optimize(objective, bounds, warm_start=warm_start,
                         warm_start_fraction=0.6)

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(result['best_x']).reshape(n_uavs, 3)
    score = -result['best_f']

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'n_evals': result['n_evals'],
    }


def warm_start_replan_cmaes(scenario, prev_positions: np.ndarray,
                            max_iter: int = 50, seed: int = 42) -> Dict:
    """
    CMA-ES with Warm-Start Replanning (CMA-ES-WS).
    """
    if not CMA_AVAILABLE:
        raise ImportError("CMA-ES requires the 'cma' package: pip install cma")

    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds_lower = []
    bounds_upper = []
    for _ in range(n_uavs):
        bounds_lower.extend([0.0, 0.0, ALT_MIN])
        bounds_upper.extend([float(grid_w), float(grid_h), ALT_MAX])

    bounds = [bounds_lower, bounds_upper]

    cache = precompute_scenario(scenario, downsample=2)
    n_evals = [0]

    def objective(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache)
        return -score

    start_time = time.time()

    # Warm-start from previous positions with tightened step size
    x0 = prev_positions.flatten().tolist()
    sigma0 = 5.0  # Smaller sigma for warm-start (vs 20.0 for cold-start)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(x0, sigma0, {
            'bounds': bounds,
            'maxiter': max_iter,
            'seed': seed,
            'verbose': -9,
        })
        es.optimize(objective)

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(es.result.xbest).reshape(n_uavs, 3)
    score = -es.result.fbest

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'n_evals': n_evals[0],
    }


def warm_start_replan_de(scenario, prev_positions: np.ndarray,
                         max_iter: int = 20, seed: int = 42) -> Dict:
    """
    DE with Warm-Start Replanning (WS-Replan from paper).
    """
    n_uavs = scenario.n_uavs
    grid_w, grid_h = scenario.grid_size

    bounds = []
    for _ in range(n_uavs):
        bounds.extend([
            (0.0, float(grid_w)),
            (0.0, float(grid_h)),
            (ALT_MIN, ALT_MAX),
        ])

    cache = precompute_scenario(scenario, downsample=2)
    n_evals = [0]

    def objective(params):
        n_evals[0] += 1
        positions = np.array(params).reshape(n_uavs, 3)
        _, penalty = check_constraints(positions, scenario)
        if penalty > 0:
            return penalty * 1e6
        score = compute_coverage_score(positions, scenario, cache=cache)
        return -score

    start_time = time.time()

    # Warm-start population
    pop_size = 15
    n_dim = len(bounds)
    lb = np.array([b[0] for b in bounds])
    ub = np.array([b[1] for b in bounds])
    prev_flat = prev_positions.flatten()

    init_pop = np.zeros((pop_size, n_dim))
    sigma = 0.03 * (ub - lb)

    # 60% perturbations of previous solution
    for i in range(int(0.6 * pop_size)):
        init_pop[i] = prev_flat + np.random.normal(0, sigma)
        init_pop[i] = np.clip(init_pop[i], lb, ub)

    # 40% random for diversity
    for i in range(int(0.6 * pop_size), pop_size):
        init_pop[i] = np.random.uniform(lb, ub)

    result = differential_evolution(
        objective,
        bounds=bounds,
        seed=seed,
        popsize=pop_size,
        maxiter=max_iter,
        init=init_pop,
        polish=True,
    )

    solve_time_ms = (time.time() - start_time) * 1000

    optimal_positions = np.array(result.x).reshape(n_uavs, 3)
    score = -result.fun

    return {
        'positions': optimal_positions,
        'score': score,
        'solve_time_ms': solve_time_ms,
        'n_evals': n_evals[0],
        'converged': result.success,
    }


# ============================================================================
# Convenience functions
# ============================================================================

def run_all_baselines(scenario, prev_positions: Optional[np.ndarray] = None,
                      seed: int = 42) -> Dict[str, Dict]:
    """
    Run all baseline methods on a scenario.

    Args:
        scenario: SARScenario instance
        prev_positions: Optional previous positions for warm-start methods
        seed: Random seed

    Returns:
        Dict mapping method name to results
    """
    results = {}

    # Initial deployment methods
    results['CFDE'] = optimize_cfde(scenario, seed=seed)
    results['CF-PSO'] = optimize_cf_pso(scenario, seed=seed)

    if CMA_AVAILABLE:
        results['CF-CMA-ES'] = optimize_cf_cmaes(scenario, seed=seed)

    # Replanning methods (if previous positions provided)
    if prev_positions is not None:
        results['WS-Replan (DE)'] = warm_start_replan_de(
            scenario, prev_positions, seed=seed)
        results['PSO-WS'] = warm_start_replan_pso(
            scenario, prev_positions, seed=seed)
        results['GA-WS'] = warm_start_replan_ga(
            scenario, prev_positions, seed=seed)

        if CMA_AVAILABLE:
            results['CMA-ES-WS'] = warm_start_replan_cmaes(
                scenario, prev_positions, seed=seed)

    return results
