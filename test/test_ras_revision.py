"""Tests for the RAS revision baselines (run on a Vast.ai instance, not locally)."""
import numpy as np
import pytest

from sar_coverage_planner.baselines_ras import CoverageLattice
from sar_coverage_planner.scenario import generate_area_scenario
from sar_coverage_planner.sensor_model import check_constraints, compute_coverage_score
from sar_coverage_planner.solvers import EXTRA_ALGOS, solve


@pytest.fixture(scope='module')
def scen():
    return generate_area_scenario(3, area_m=1000.0, n_uavs=4, terrain_type='hilly', seed=11)


@pytest.mark.parametrize('algo', ['lshade', 'psoc', 'ipop', 'bipop'])
def test_extra_algos_respect_budget(scen, algo):
    r = solve(scen, algo, 'cold', budget=400, seed=2)
    assert r.positions.shape == (4, 3) and r.evals_used <= 400 + 1e-6 and np.isfinite(r.score)


def test_es11_local_search_and_modes(scen):
    prev = solve(scen, 'de', 'cold', budget=200, seed=1).positions
    r = solve(scen, 'es11', 'ws', budget=300, prev_positions=prev, seed=3, repair=True)
    assert r.evals_used <= 300 + 1e-6
    r2 = solve(scen, 'de', 'rs', budget=400, seed=4)
    assert r2.evals_used <= 400 + 1e-6 and 'first' in r2.stage_evals


def test_params_override(scen):
    r = solve(scen, 'cmaes', 'cold', budget=300, seed=1, params={'sigma0': 0.1, 'pop': 12})
    assert r.evals_used <= 300 + 1e-6


def test_lattice_score_matches_objective(scen):
    lat = CoverageLattice(scen, step=4, nz=6)
    q = solve(scen, 'de', 'cf', budget=300, seed=5).positions
    assert abs(lat.score(q) - compute_coverage_score(q, scen)) < 1e-6 * max(1.0, lat.score(q))


def test_bound_dominates_and_greedy_admissible(scen):
    lat = CoverageLattice(scen, step=4, nz=6)
    g, evals = lat.greedy(scen.n_uavs)
    assert check_constraints(g, scen)[0]
    ub, f = lat.upper_bound(g, scen.n_uavs)
    best = solve(scen, 'de', 'cf', budget=2000, seed=0).positions
    assert ub >= f and ub >= lat.score(best) - 1e-9
