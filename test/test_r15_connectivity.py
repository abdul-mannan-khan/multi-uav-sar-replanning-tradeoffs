"""R15 relay-connectivity helpers: MST penalty, connected greedy, connected coverage (tiny cases)."""
import copy

import numpy as np
import pytest

from sar_coverage_planner.baselines_ras import (CoverageLattice, connected_block_ls, connected_coverage,
                                                connected_greedy, relay_connected)
from sar_coverage_planner.scenario import generate_area_scenario
from sar_coverage_planner.sensor_model import (check_constraints, compute_coverage_score, mst_edge_lengths,
                                               relay_mst_excess)

RC = 150.0


@pytest.fixture(scope='module')
def scen():
    s = generate_area_scenario(3, area_m=1000.0, n_uavs=3, terrain_type='hilly', seed=11,
                               alt_range=(50.0, 200.0))
    s.no_fly_zones = []                     # isolate the relay term
    s.connectivity_required = False
    return s


def _chain(scen, step):
    lx, ly = scen.launch_position
    return np.array([[lx + step * (k + 1), ly + 5.0 * k, 60.0 + 12 * k] for k in range(3)])


def test_mst_lengths_simple():
    e = mst_edge_lengths(np.array([[0, 0], [3, 4], [3, 14]]))
    assert sorted(e.tolist()) == [5.0, 10.0]


def test_relay_penalty_zero_iff_connected(scen):
    s_r = copy.deepcopy(scen)
    s_r.relay_range_m = RC
    near, far = _chain(scen, 100.0), _chain(scen, 200.0)
    lx, ly = scen.launch_position
    assert relay_mst_excess(np.vstack([[lx, ly], near[:, :2]]), RC) == 0.0
    _, p_plain = check_constraints(near, scen)
    _, p_near = check_constraints(near, s_r)
    _, p_far = check_constraints(far, s_r)
    _, p_far_plain = check_constraints(far, scen)
    assert p_near == p_plain                 # connected chain: no relay penalty
    assert p_far > p_far_plain               # links of ~200 m > R_c: positive penalty
    assert relay_connected(near, (lx, ly), RC).all()
    assert not relay_connected(far, (lx, ly), RC).all()


def test_none_is_unchanged(scen):
    s_n = copy.deepcopy(scen)
    s_n.relay_range_m = None
    q = _chain(scen, 200.0)
    assert check_constraints(q, s_n) == check_constraints(q, scen)


def test_connected_greedy_and_ls(scen):
    lat = CoverageLattice(scen, step=6, nz=4)
    g, ev, placed = connected_greedy(lat, 3, RC, scen.launch_position)
    assert g.shape == (3, 3) and placed == 3 and ev > 0
    assert relay_connected(g, scen.launch_position, RC).all()
    gl, _, _ = connected_block_ls(lat, g, RC, scen.launch_position, rounds=2, radius_m=150.0)
    assert relay_connected(gl, scen.launch_position, RC).all()
    assert lat.score(gl) >= lat.score(g) - 1e-9
    cc, mask = connected_coverage(scen, g, RC)
    assert mask.all() and abs(cc - compute_coverage_score(g, scen)) < 1e-9


def test_connected_coverage_le_coverage(scen):
    q = _chain(scen, 200.0)
    cc, mask = connected_coverage(scen, q, RC)
    assert not mask.all() and cc <= compute_coverage_score(q, scen) + 1e-9
