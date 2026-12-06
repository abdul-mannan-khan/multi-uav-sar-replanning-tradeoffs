#!/usr/bin/env python3
"""
SAR Scenario Generation

Generates diverse search-and-rescue scenarios with terrain, survivor probability
maps, no-fly zones, priority zones, and varying environmental conditions.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class SARScenario:
    """A single SAR scenario for multi-UAV coverage planning."""
    id: int
    grid_size: Tuple[int, int] = (100, 100)
    grid_resolution: float = 1.0  # meters per cell
    terrain_type: str = 'flat'
    elevation_map: np.ndarray = field(default_factory=lambda: np.zeros((100, 100)))
    survivor_map: np.ndarray = field(default_factory=lambda: np.zeros((100, 100)))
    n_uavs: int = 3
    no_fly_zones: List[Tuple[float, float, float]] = field(default_factory=list)
    weather: str = 'clear'
    priority_zones: List[Tuple[float, float, float, float]] = field(default_factory=list)
    time_of_day: str = 'day'

    # Derived metadata (populated during generation)
    survivor_clusters: List[dict] = field(default_factory=list)
    elevation_range: Tuple[float, float] = (0.0, 0.0)
    elevation_mean: float = 0.0

    # Energy / endurance model (extension)
    launch_position: Tuple[float, float] = (0.0, 0.0)  # (x, y) launch site
    battery_wh: float = 150.0            # Battery capacity in Wh
    cruise_power_w: float = 120.0        # Cruise power consumption in W
    hover_power_w: float = 180.0         # Hover power consumption in W
    max_flight_time_min: float = 45.0    # Max endurance in minutes
    transit_speed_ms: float = 12.0       # Transit speed in m/s

    # Connectivity constraint (extension)
    connectivity_required: bool = False
    max_separation_m: float = 200.0      # Max distance between any UAV pair

    # Altitude bounds (m AGL) and minimum 3D inter-UAV separation (m, 0 = off).
    # Defaults reproduce the L=100 m setup; area scenarios override them.
    alt_min: float = 10.0
    alt_max: float = 80.0
    min_separation_m: float = 0.0

    @property
    def area_size(self) -> Tuple[float, float]:
        """Operational area (width, height) in metres."""
        return (self.grid_size[0] * self.grid_resolution,
                self.grid_size[1] * self.grid_resolution)


def _perlin_noise_2d(shape, scale=20.0, seed=None):
    """Generate 2D Perlin-like noise using interpolated random gradients."""
    rng = np.random.RandomState(seed)
    # Grid of gradient vectors
    grid_h = shape[0] // scale + 2
    grid_w = shape[1] // scale + 2
    angles = rng.uniform(0, 2 * np.pi, (int(grid_h), int(grid_w)))
    gradients = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

    # Sample points
    y_coords = np.linspace(0, (shape[0] - 1) / scale, shape[0])
    x_coords = np.linspace(0, (shape[1] - 1) / scale, shape[1])
    yy, xx = np.meshgrid(y_coords, x_coords, indexing='ij')

    # Integer and fractional parts
    y0 = np.floor(yy).astype(int)
    x0 = np.floor(xx).astype(int)
    y1 = y0 + 1
    x1 = x0 + 1
    fy = yy - y0
    fx = xx - x0

    # Smoothstep
    uy = fy * fy * (3 - 2 * fy)
    ux = fx * fx * (3 - 2 * fx)

    # Dot products with gradient vectors
    def dot_grid(iy, ix):
        g = gradients[iy, ix]
        dy = yy - iy
        dx = xx - ix
        return g[..., 0] * dx + g[..., 1] * dy

    n00 = dot_grid(y0, x0)
    n10 = dot_grid(y1, x0)
    n01 = dot_grid(y0, x1)
    n11 = dot_grid(y1, x1)

    # Bilinear interpolation
    nx0 = n00 * (1 - ux) + n01 * ux
    nx1 = n10 * (1 - ux) + n11 * ux
    noise = nx0 * (1 - uy) + nx1 * uy

    # Normalize to [0, 1]
    noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-10)
    return noise


def _generate_elevation(terrain_type: str, shape: Tuple[int, int],
                        seed: int) -> np.ndarray:
    """Generate elevation map based on terrain type."""
    noise = _perlin_noise_2d(shape, scale=15.0, seed=seed)

    if terrain_type == 'flat':
        elevation = noise * 5.0  # 0-5m variation
    elif terrain_type == 'hilly':
        elevation = noise * 45.0  # 0-45m
    elif terrain_type == 'mountainous':
        noise2 = _perlin_noise_2d(shape, scale=8.0, seed=seed + 1000)
        elevation = (0.6 * noise + 0.4 * noise2) * 120.0  # 0-120m
    elif terrain_type == 'urban':
        # Flat base with building-like blocks
        elevation = noise * 3.0
        rng = np.random.RandomState(seed + 2000)
        n_buildings = rng.randint(8, 20)
        for _ in range(n_buildings):
            bx = rng.randint(5, shape[1] - 15)
            by = rng.randint(5, shape[0] - 15)
            bw = rng.randint(3, 10)
            bh = rng.randint(3, 10)
            height = rng.uniform(10, 40)
            elevation[by:by + bh, bx:bx + bw] = height
    else:
        elevation = noise * 10.0

    return elevation


def _generate_survivor_clusters(shape: Tuple[int, int], seed: int,
                                n_clusters: int = None):
    """Generate survivor probability map from Gaussian clusters."""
    rng = np.random.RandomState(seed)
    if n_clusters is None:
        n_clusters = rng.randint(1, 5)

    survivor_map = np.zeros(shape, dtype=np.float64)
    clusters = []

    for _ in range(n_clusters):
        cx = rng.uniform(10, shape[1] - 10)
        cy = rng.uniform(10, shape[0] - 10)
        spread = rng.uniform(5, 20)
        weight = rng.uniform(0.3, 1.0)

        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        gaussian = weight * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * spread ** 2))
        survivor_map += gaussian

        clusters.append({
            'cx': float(cx), 'cy': float(cy),
            'spread': float(spread), 'weight': float(weight),
        })

    # Normalize to [0, 1]
    if survivor_map.max() > 0:
        survivor_map = survivor_map / survivor_map.max()

    return survivor_map, clusters


def _generate_no_fly_zones(shape: Tuple[int, int], seed: int,
                           n_zones: int = None):
    """Generate circular no-fly zones."""
    rng = np.random.RandomState(seed)
    if n_zones is None:
        n_zones = rng.choice([0, 0, 1, 1, 2], p=[0.3, 0.2, 0.2, 0.2, 0.1])

    zones = []
    for _ in range(n_zones):
        cx = rng.uniform(15, shape[1] - 15)
        cy = rng.uniform(15, shape[0] - 15)
        radius = rng.uniform(5, 15)
        zones.append((float(cx), float(cy), float(radius)))

    return zones


def _generate_priority_zones(survivor_clusters: List[dict], seed: int):
    """Generate priority zones (often co-located with survivor clusters)."""
    rng = np.random.RandomState(seed)
    zones = []
    for cl in survivor_clusters:
        if rng.random() < 0.5:
            radius = cl['spread'] * rng.uniform(0.8, 1.5)
            weight = rng.uniform(1.5, 3.0)
            zones.append((cl['cx'], cl['cy'], float(radius), float(weight)))
    return zones


def generate_scenario(scenario_id: int, n_uavs: int = None,
                      terrain_type: str = None, weather: str = None,
                      time_of_day: str = None, seed: int = None) -> SARScenario:
    """Generate a single SAR scenario with deterministic randomness."""
    if seed is None:
        seed = scenario_id * 7919  # large prime for spread

    rng = np.random.RandomState(seed)
    shape = (100, 100)

    if n_uavs is None:
        n_uavs = rng.choice([2, 3, 4, 5], p=[0.2, 0.35, 0.3, 0.15])
    if terrain_type is None:
        terrain_type = rng.choice(['flat', 'hilly', 'mountainous', 'urban'])
    if weather is None:
        weather = rng.choice(['clear', 'foggy', 'rainy', 'windy'],
                             p=[0.4, 0.2, 0.2, 0.2])
    if time_of_day is None:
        time_of_day = rng.choice(['day', 'night', 'dusk'], p=[0.5, 0.25, 0.25])

    elevation = _generate_elevation(terrain_type, shape, seed)
    survivor_map, clusters = _generate_survivor_clusters(shape, seed + 100)
    no_fly_zones = _generate_no_fly_zones(shape, seed + 200)
    priority_zones = _generate_priority_zones(clusters, seed + 300)

    # Energy / endurance parameters
    launch_x = rng.uniform(0, 15)  # Launch near edge of area
    launch_y = rng.uniform(0, 15)
    battery_wh = rng.uniform(100, 200)         # 100-200 Wh range
    max_flight_min = battery_wh / 180.0 * 60   # Based on hover power

    # Connectivity: 40% of scenarios require mesh connectivity
    connectivity_required = rng.random() < 0.4
    max_sep = rng.uniform(120, 250) if connectivity_required else 200.0

    return SARScenario(
        id=scenario_id,
        grid_size=shape,
        grid_resolution=1.0,
        terrain_type=terrain_type,
        elevation_map=elevation,
        survivor_map=survivor_map,
        n_uavs=int(n_uavs),
        no_fly_zones=no_fly_zones,
        weather=weather,
        priority_zones=priority_zones,
        time_of_day=time_of_day,
        survivor_clusters=clusters,
        elevation_range=(float(elevation.min()), float(elevation.max())),
        elevation_mean=float(elevation.mean()),
        launch_position=(float(launch_x), float(launch_y)),
        battery_wh=float(battery_wh),
        max_flight_time_min=float(max_flight_min),
        connectivity_required=connectivity_required,
        max_separation_m=float(max_sep),
    )


def scenario_to_text(scenario: SARScenario) -> str:
    """Convert a scenario to the text prompt input format for the LM."""
    lines = []
    lines.append(f"Terrain: {scenario.terrain_type}, "
                 f"{scenario.grid_size[0]}x{scenario.grid_size[1]}m grid")
    lines.append(f"UAVs: {scenario.n_uavs}")

    # Survivor clusters
    cluster_strs = []
    for cl in scenario.survivor_clusters:
        cluster_strs.append(
            f"center=({cl['cx']:.0f},{cl['cy']:.0f}) "
            f"spread={cl['spread']:.0f} weight={cl['weight']:.1f}")
    lines.append(f"Survivor clusters: {'; '.join(cluster_strs)}")

    # No-fly zones
    if scenario.no_fly_zones:
        nfz_strs = [f"center=({z[0]:.0f},{z[1]:.0f}) radius={z[2]:.0f}"
                     for z in scenario.no_fly_zones]
        lines.append(f"No-fly zones: {'; '.join(nfz_strs)}")
    else:
        lines.append("No-fly zones: none")

    # Priority zones
    if scenario.priority_zones:
        pz_strs = [f"center=({z[0]:.0f},{z[1]:.0f}) radius={z[2]:.0f} weight={z[3]:.1f}"
                    for z in scenario.priority_zones]
        lines.append(f"Priority zones: {'; '.join(pz_strs)}")
    else:
        lines.append("Priority zones: none")

    lines.append(f"Weather: {scenario.weather}")
    lines.append(f"Time: {scenario.time_of_day}")
    lines.append(f"Elevation range: {scenario.elevation_range[0]:.0f}-"
                 f"{scenario.elevation_range[1]:.0f}m, "
                 f"mean={scenario.elevation_mean:.0f}m")

    # Energy / endurance
    lines.append(f"Launch site: ({scenario.launch_position[0]:.0f},"
                 f"{scenario.launch_position[1]:.0f})")
    lines.append(f"Battery: {scenario.battery_wh:.0f}Wh, "
                 f"endurance={scenario.max_flight_time_min:.0f}min")

    # Connectivity
    if scenario.connectivity_required:
        lines.append(f"Connectivity: mesh network, "
                     f"max separation {scenario.max_separation_m:.0f}m")
    else:
        lines.append("Connectivity: none required")

    return '\n'.join(lines)


INSTRUCTION_PROMPT = (
    "You are a search-and-rescue UAV coverage planner. Given a terrain description, "
    "survivor probability map summary, weather conditions, and mission constraints, "
    "output optimal positions for N UAVs to maximize survivor detection coverage."
)


def generate_large_scenario(scenario_id: int, n_uavs: int = None,
                            terrain_type: str = None, weather: str = None,
                            time_of_day: str = None, seed: int = None) -> SARScenario:
    """Generate a large-scale SAR scenario (L=500m, G=100).

    Same grid dimensions (100x100) but grid_resolution=5.0 m/cell,
    giving a 500m x 500m operational area. Survivor clusters, NFZ radii,
    energy parameters, and launch positions are scaled accordingly.
    """
    if seed is None:
        seed = scenario_id * 7919

    rng = np.random.RandomState(seed)
    shape = (100, 100)

    if n_uavs is None:
        n_uavs = rng.choice([2, 3, 4, 5], p=[0.2, 0.35, 0.3, 0.15])
    if terrain_type is None:
        terrain_type = rng.choice(['flat', 'hilly', 'mountainous', 'urban'])
    if weather is None:
        weather = rng.choice(['clear', 'foggy', 'rainy', 'windy'],
                             p=[0.4, 0.2, 0.2, 0.2])
    if time_of_day is None:
        time_of_day = rng.choice(['day', 'night', 'dusk'], p=[0.5, 0.25, 0.25])

    elevation = _generate_elevation(terrain_type, shape, seed)

    # Generate survivor clusters with scaled spread for 500m area
    survivor_map, clusters = _generate_survivor_clusters(shape, seed + 100)
    for cl in clusters:
        cl['spread'] = cl['spread'] * 5.0  # Scale to 500m
    # Regenerate map with scaled spreads
    survivor_map = np.zeros(shape, dtype=np.float64)
    for cl in clusters:
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        gaussian = cl['weight'] * np.exp(
            -((xx - cl['cx']) ** 2 + (yy - cl['cy']) ** 2) /
            (2 * cl['spread'] ** 2))
        survivor_map += gaussian
    if survivor_map.max() > 0:
        survivor_map = survivor_map / survivor_map.max()

    # NFZ with scaled radii
    no_fly_zones = _generate_no_fly_zones(shape, seed + 200)
    no_fly_zones = [(cx, cy, r * 5.0) for cx, cy, r in no_fly_zones]

    # Priority zones (co-located with scaled clusters)
    priority_zones = _generate_priority_zones(clusters, seed + 300)

    # Scaled energy parameters for 500m area
    launch_x = rng.uniform(0, 75)   # Edge of 500m area (in grid cells)
    launch_y = rng.uniform(0, 75)
    battery_wh = 400.0               # Larger battery for longer range
    transit_speed = 15.0              # Faster transit for operational scale
    max_flight_min = battery_wh / 180.0 * 60

    connectivity_required = rng.random() < 0.4
    max_sep = rng.uniform(600, 1250) if connectivity_required else 1000.0

    return SARScenario(
        id=scenario_id,
        grid_size=shape,
        grid_resolution=5.0,          # 5 m/cell → 500m total
        terrain_type=terrain_type,
        elevation_map=elevation,
        survivor_map=survivor_map,
        n_uavs=int(n_uavs),
        no_fly_zones=no_fly_zones,
        weather=weather,
        priority_zones=priority_zones,
        time_of_day=time_of_day,
        survivor_clusters=clusters,
        elevation_range=(float(elevation.min()), float(elevation.max())),
        elevation_mean=float(elevation.mean()),
        launch_position=(float(launch_x), float(launch_y)),
        battery_wh=float(battery_wh),
        cruise_power_w=120.0,
        hover_power_w=180.0,
        transit_speed_ms=float(transit_speed),
        max_flight_time_min=float(max_flight_min),
        connectivity_required=connectivity_required,
        max_separation_m=float(max_sep),
    )


def generate_area_scenario(scenario_id: int, area_m: float = 500.0,
                           n_uavs: int = 3, terrain_type: str = 'mountainous',
                           weather: str = 'clear', time_of_day: str = 'day',
                           seed: int = None, alt_range: Tuple[float, float] = (50.0, 200.0),
                           min_separation_m: float = 10.0) -> SARScenario:
    """Large operational-area scenario with all geometry in metres.

    The grid stays 100x100 cells (grid_resolution = area_m / 100), so the
    survivor map, cluster spreads, NFZ and priority radii scale physically
    with the area. Cluster, NFZ, priority-zone and launch coordinates are
    stored in metres, matching the cell coordinates used by the fitness.
    """
    if seed is None:
        seed = scenario_id * 7919
    rng = np.random.RandomState(seed)
    shape = (100, 100)
    res = area_m / shape[0]

    elevation = _generate_elevation(terrain_type, shape, seed)
    survivor_map, clusters = _generate_survivor_clusters(shape, seed + 100)
    clusters = [{'cx': c['cx'] * res, 'cy': c['cy'] * res,
                 'spread': c['spread'] * res, 'weight': c['weight']} for c in clusters]
    no_fly_zones = [(cx * res, cy * res, r * res)
                    for cx, cy, r in _generate_no_fly_zones(shape, seed + 200)]
    priority_zones = _generate_priority_zones(clusters, seed + 300)

    launch = (float(rng.uniform(0.02, 0.08) * area_m), float(rng.uniform(0.02, 0.08) * area_m))
    battery_wh = 400.0
    connectivity_required = rng.random() < 0.4
    max_sep = (rng.uniform(1.2, 2.5) * area_m) if connectivity_required else 2.0 * area_m

    return SARScenario(
        id=scenario_id, grid_size=shape, grid_resolution=float(res),
        terrain_type=terrain_type, elevation_map=elevation, survivor_map=survivor_map,
        n_uavs=int(n_uavs), no_fly_zones=no_fly_zones, weather=weather,
        priority_zones=priority_zones, time_of_day=time_of_day,
        survivor_clusters=clusters,
        elevation_range=(float(elevation.min()), float(elevation.max())),
        elevation_mean=float(elevation.mean()),
        launch_position=launch, battery_wh=battery_wh,
        cruise_power_w=120.0, hover_power_w=180.0, transit_speed_ms=15.0,
        max_flight_time_min=battery_wh / 180.0 * 60,
        connectivity_required=connectivity_required, max_separation_m=float(max_sep),
        alt_min=float(alt_range[0]), alt_max=float(alt_range[1]),
        min_separation_m=float(min_separation_m),
    )


def generate_batch(n_scenarios: int, seed_offset: int = 0,
                   **overrides) -> List[SARScenario]:
    """Generate a batch of scenarios with optional overrides."""
    return [generate_scenario(i, seed=((i + seed_offset) * 7919), **overrides)
            for i in range(n_scenarios)]
