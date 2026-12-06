#!/usr/bin/env python3
"""
Sensor Detection Model for SAR Coverage Planning

Models conical FOV cameras on UAVs with detection probability that depends
on altitude, weather, time of day, and atmospheric attenuation.
"""

import numpy as np
from typing import List, Tuple


# Sensor parameters
HALF_ANGLE_DEG = 30.0         # Conical FOV half-angle
HALF_ANGLE_RAD = np.radians(HALF_ANGLE_DEG)
PIXEL_PITCH = 3.45e-6         # meters (typical CMOS)
FOCAL_LENGTH = 4.0e-3         # meters (4mm lens)

# Detection model parameters
P_BASE = 0.95                 # Base detection probability (clear day)
ALPHA_ATTENUATION = 0.015     # Beer-Lambert atmospheric attenuation per meter

# Weather visibility multipliers
WEATHER_VISIBILITY = {
    'clear': 1.0,
    'foggy': 0.4,
    'rainy': 0.7,
    'windy': 0.9,
}

# Time-of-day multipliers
TIME_MULTIPLIER = {
    'day': 1.0,
    'dusk': 0.7,
    'night': 0.3,
}

# Altitude limits
ALT_MIN = 10.0
ALT_MAX = 80.0


def footprint_radius(altitude: float) -> float:
    """Calculate ground footprint radius for conical FOV at given altitude."""
    return altitude * np.tan(HALF_ANGLE_RAD)


def ground_sampling_distance(altitude: float) -> float:
    """Calculate GSD (ground sampling distance) in meters/pixel."""
    return altitude * PIXEL_PITCH / FOCAL_LENGTH


def detection_probability(altitude: float, weather: str, time_of_day: str,
                          overlap_count: int = 1) -> float:
    """Calculate detection probability for a single cell from one UAV.

    Args:
        altitude: UAV altitude in meters.
        weather: One of 'clear', 'foggy', 'rainy', 'windy'.
        time_of_day: One of 'day', 'dusk', 'night'.
        overlap_count: Number of UAVs covering this cell (for overlap bonus).

    Returns:
        Detection probability in [0, 1].
    """
    vis = WEATHER_VISIBILITY.get(weather, 1.0)
    time_mult = TIME_MULTIPLIER.get(time_of_day, 1.0)
    attenuation = np.exp(-ALPHA_ATTENUATION * altitude)

    p = P_BASE * attenuation * vis * time_mult

    # Overlap bonus: diminishing returns from multiple UAVs
    if overlap_count > 1:
        p = 1.0 - (1.0 - p) ** overlap_count

    return float(np.clip(p, 0.0, 1.0))


class ScenarioCache:
    """Pre-computed grid arrays for a scenario to avoid recomputation in DE."""

    __slots__ = ['cell_x', 'cell_y', 'survivor_weighted', 'grid_h', 'grid_w',
                 'vis', 'time_mult']

    def __init__(self, scenario, downsample: int = 1):
        grid_h, grid_w = scenario.grid_size

        # Cell coordinates (computed once)
        yy, xx = np.mgrid[0:grid_h, 0:grid_w]
        cell_x_full = xx.astype(np.float64) * scenario.grid_resolution
        cell_y_full = yy.astype(np.float64) * scenario.grid_resolution

        # Pre-combine survivor_map * priority_weight * nfz_mask at full res
        nfz_mask = np.ones((grid_h, grid_w), dtype=np.float64)
        for cx, cy, r in scenario.no_fly_zones:
            dist_nfz = np.sqrt((cell_x_full - cx) ** 2 + (cell_y_full - cy) ** 2)
            nfz_mask[dist_nfz <= r] = 0.0

        priority_weight = np.ones((grid_h, grid_w), dtype=np.float64)
        for cx, cy, r, w in scenario.priority_zones:
            in_pz = np.sqrt((cell_x_full - cx) ** 2 + (cell_y_full - cy) ** 2) <= r
            priority_weight[in_pz] = np.maximum(priority_weight[in_pz], w)

        sw_full = scenario.survivor_map * priority_weight * nfz_mask

        # Downsample for faster DE (positions stay in original coordinate space)
        if downsample > 1:
            self.cell_x = cell_x_full[::downsample, ::downsample].copy()
            self.cell_y = cell_y_full[::downsample, ::downsample].copy()
            # Scale weights to compensate for fewer cells
            self.survivor_weighted = sw_full[::downsample, ::downsample].copy() * (downsample ** 2)
        else:
            self.cell_x = cell_x_full
            self.cell_y = cell_y_full
            self.survivor_weighted = sw_full

        self.grid_h, self.grid_w = self.cell_x.shape

        # Cache weather/time multipliers
        self.vis = WEATHER_VISIBILITY.get(scenario.weather, 1.0)
        self.time_mult = TIME_MULTIPLIER.get(scenario.time_of_day, 1.0)


def precompute_scenario(scenario, downsample: int = 1):
    """Pre-compute and cache grid arrays for a scenario. Call before DE."""
    return ScenarioCache(scenario, downsample=downsample)


def compute_coverage_score(uav_positions: np.ndarray,
                           scenario,
                           return_map: bool = False,
                           cache=None):
    """Compute the weighted coverage score for a set of UAV positions.

    Args:
        uav_positions: Array of shape (N, 3) with (x, y, z) per UAV.
        scenario: SARScenario instance.
        return_map: If True, also return the per-cell detection map.
        cache: Optional ScenarioCache for fast path.

    Returns:
        score: Scalar coverage fitness value.
        detection_map: (optional) 100x100 array of effective detection probs.
    """
    # Fast path: use cached arrays
    if cache is not None:
        return _compute_fast(uav_positions, cache, return_map)

    # Fallback: no cache (original implementation)
    return _compute_uncached(uav_positions, scenario, return_map)


def _compute_fast(uav_positions, cache, return_map):
    """Fast coverage computation using pre-cached scenario data.

    Each UAV only touches the cells inside its footprint's bounding box; cells
    outside the footprint contribute exactly zero, so the result equals the
    full-grid evaluation.
    """
    cell_x = cache.cell_x
    cell_y = cache.cell_y
    p_base_env = P_BASE * cache.vis * cache.time_mult
    gh, gw = cache.grid_h, cache.grid_w
    x0 = cell_x[0, 0]
    y0 = cell_y[0, 0]
    sx = (cell_x[0, 1] - x0) if gw > 1 else 1.0
    sy = (cell_y[1, 0] - y0) if gh > 1 else 1.0

    max_detect = np.zeros((gh, gw), dtype=np.float64)

    for uav in uav_positions:
        ux, uy, uz = uav[0], uav[1], uav[2]

        # Footprint
        radius = uz * _TAN_HALF_ANGLE
        radius_sq = radius * radius
        j0 = max(int(np.ceil((ux - radius - x0) / sx)), 0)
        j1 = min(int(np.floor((ux + radius - x0) / sx)) + 1, gw)
        i0 = max(int(np.ceil((uy - radius - y0) / sy)), 0)
        i1 = min(int(np.floor((uy + radius - y0) / sy)) + 1, gh)
        if j0 >= j1 or i0 >= i1:
            continue

        # Distance from UAV ground projection to each cell in the box
        dx = cell_x[i0:i1, j0:j1] - ux
        dy = cell_y[i0:i1, j0:j1] - uy
        dist_sq = dx * dx + dy * dy
        in_fov = dist_sq <= radius_sq

        # Detection with Gaussian falloff (avoid sqrt for dist_2d)
        p_det = p_base_env * np.exp(-ALPHA_ATTENUATION * uz)
        sigma_sq = 2.0 * (0.6 * radius) ** 2
        cell_detect = np.where(in_fov, p_det * np.exp(-dist_sq / sigma_sq), 0.0)

        view = max_detect[i0:i1, j0:j1]
        np.maximum(view, cell_detect, out=view)

    score = float((max_detect * cache.survivor_weighted).sum())

    if return_map:
        return score, max_detect
    return score


def _compute_uncached(uav_positions, scenario, return_map):
    """Original uncached implementation for compatibility."""
    grid_h, grid_w = scenario.grid_size
    survivor_map = scenario.survivor_map
    max_detect = np.zeros((grid_h, grid_w), dtype=np.float64)

    yy, xx = np.mgrid[0:grid_h, 0:grid_w]
    cell_x = xx.astype(np.float64) * scenario.grid_resolution
    cell_y = yy.astype(np.float64) * scenario.grid_resolution

    for uav in uav_positions:
        ux, uy, uz = uav[0], uav[1], uav[2]
        dx = cell_x - ux
        dy = cell_y - uy
        dist_2d = np.sqrt(dx ** 2 + dy ** 2)
        radius = footprint_radius(uz)
        in_fov = dist_2d <= radius
        p_det = detection_probability(uz, scenario.weather, scenario.time_of_day)
        falloff = np.exp(-0.5 * (dist_2d / (radius * 0.6)) ** 2)
        cell_detect = p_det * falloff * in_fov
        max_detect = np.maximum(max_detect, cell_detect)

    nfz_mask = np.ones((grid_h, grid_w), dtype=np.float64)
    for cx, cy, r in scenario.no_fly_zones:
        dist_nfz = np.sqrt((cell_x - cx) ** 2 + (cell_y - cy) ** 2)
        nfz_mask[dist_nfz <= r] = 0.0

    priority_weight = np.ones((grid_h, grid_w), dtype=np.float64)
    for cx, cy, r, w in scenario.priority_zones:
        in_pz = np.sqrt((cell_x - cx) ** 2 + (cell_y - cy) ** 2) <= r
        priority_weight[in_pz] = np.maximum(priority_weight[in_pz], w)

    effective = max_detect * survivor_map * priority_weight * nfz_mask
    score = float(effective.sum())

    if return_map:
        return score, max_detect * nfz_mask
    return score


# Pre-computed constant
_TAN_HALF_ANGLE = np.tan(HALF_ANGLE_RAD)


def compute_transit_energy(uav_pos, launch_pos, cruise_power, speed):
    """Compute energy (Wh) to transit from launch to position and back."""
    dx = uav_pos[0] - launch_pos[0]
    dy = uav_pos[1] - launch_pos[1]
    dz = uav_pos[2]  # altitude from ground
    dist_2d = np.sqrt(dx**2 + dy**2)
    # 3D transit distance (ascent included)
    dist_3d = np.sqrt(dist_2d**2 + dz**2)
    # Round trip
    transit_time_s = 2.0 * dist_3d / max(speed, 1.0)
    return cruise_power * transit_time_s / 3600.0  # Convert to Wh


def check_constraints(uav_positions: np.ndarray, scenario) -> Tuple[bool, float]:
    """Check if UAV positions satisfy all constraints (vectorised).

    Returns:
        (feasible, penalty): feasible=True if all constraints met,
                             penalty=sum of constraint violations.
    """
    p = np.asarray(uav_positions, dtype=np.float64).reshape(-1, 3)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    grid_w, grid_h = position_bounds(scenario)
    alt_min, alt_max = altitude_bounds(scenario)

    # Bounds
    penalty = 100.0 * float(np.sum(np.maximum(-x, 0) + np.maximum(x - grid_w, 0)
                                   + np.maximum(-y, 0) + np.maximum(y - grid_h, 0)
                                   + np.maximum(alt_min - z, 0) + np.maximum(z - alt_max, 0)))

    # No-fly zone violations
    if scenario.no_fly_zones:
        nfz = np.asarray(scenario.no_fly_zones, dtype=np.float64).reshape(-1, 3)
        dist = np.hypot(x[:, None] - nfz[None, :, 0], y[:, None] - nfz[None, :, 1])
        penalty += 200.0 * float(np.sum(np.maximum(nfz[None, :, 2] - dist, 0)))

    # Energy constraint: round-trip transit must leave a 15 % battery reserve
    lx, ly = scenario.launch_position
    transit_wh = (scenario.cruise_power_w * 2.0 * np.sqrt((x - lx) ** 2 + (y - ly) ** 2 + z ** 2)
                  / (max(scenario.transit_speed_ms, 1.0) * 3600.0))
    remaining_wh = scenario.battery_wh - transit_wh
    penalty += 50.0 * float(np.sum(np.maximum(scenario.battery_wh * 0.15 - remaining_wh, 0)))

    n = len(p)
    if n > 1:
        iu = np.triu_indices(n, 1)
        # Connectivity constraint: max horizontal separation between UAV pairs
        if scenario.connectivity_required:
            d2 = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])[iu]
            penalty += 100.0 * float(np.sum(np.maximum(d2 - scenario.max_separation_m, 0)))
        # Spatial separation: minimum 3D distance between any UAV pair
        min_sep = getattr(scenario, 'min_separation_m', 0.0)
        if min_sep > 0:
            d3 = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)[iu]
            penalty += 100.0 * float(np.sum(np.maximum(min_sep - d3, 0)))

    # Relay connectivity (R15): UAVs + base station must form a connected graph with horizontal
    # links <= relay_range_m. Penalty = sum over MST edges of the excess length (0 iff connected).
    relay = getattr(scenario, 'relay_range_m', None)
    if relay is not None and n > 0:
        lx, ly = scenario.launch_position
        penalty += 100.0 * relay_mst_excess(np.column_stack([np.r_[lx, x], np.r_[ly, y]]), relay)

    feasible = penalty == 0.0
    return feasible, penalty


def mst_edge_lengths(xy: np.ndarray) -> np.ndarray:
    """Edge lengths of the Euclidean minimum spanning tree of the points `xy` (m, 2), by Prim's
    algorithm on the complete graph (O(m^2), vectorised)."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    m = len(xy)
    if m < 2:
        return np.zeros(0)
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    in_tree = np.zeros(m, dtype=bool)
    in_tree[0] = True
    best = d[0].copy()
    best[0] = np.inf
    out = np.empty(m - 1)
    for k in range(m - 1):
        j = int(np.argmin(np.where(in_tree, np.inf, best)))
        out[k] = best[j]
        in_tree[j] = True
        best = np.minimum(best, d[j])
    return out


def relay_mst_excess(xy: np.ndarray, relay_range_m: float) -> float:
    """Sum over MST edges of max(0, length - relay_range_m); zero iff the relay graph is connected."""
    return float(np.sum(np.maximum(mst_edge_lengths(xy) - relay_range_m, 0.0)))


def position_bounds(scenario) -> Tuple[float, float]:
    """Horizontal extent (x_max, y_max) of the operational area in metres."""
    return (scenario.grid_size[0] * scenario.grid_resolution,
            scenario.grid_size[1] * scenario.grid_resolution)


def altitude_bounds(scenario) -> Tuple[float, float]:
    """Altitude limits (m AGL); scenarios without their own use ALT_MIN/ALT_MAX."""
    return (getattr(scenario, 'alt_min', ALT_MIN), getattr(scenario, 'alt_max', ALT_MAX))


def search_bounds(scenario) -> List[Tuple[float, float]]:
    """DE search bounds: (x, y, z) per UAV, x/y in metres, z in m AGL."""
    x_max, y_max = position_bounds(scenario)
    alt_min, alt_max = altitude_bounds(scenario)
    return [(0.0, float(x_max)), (0.0, float(y_max)), (alt_min, alt_max)] * scenario.n_uavs
