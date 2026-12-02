"""Reproducible forest generation and compact NumPy-based tree data."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import config

HEALTHY = 0
BURNING = 1
BURNED = 2

TREE_DTYPE = np.dtype(
    [
        ("id", np.int32),
        ("x", np.float64),
        ("y", np.float64),
        ("z", np.float64),
        ("height", np.float64),
        ("state", np.int8),
    ]
)


def _is_finite_number(value: object) -> bool:
    """Return whether a value is a finite real number, excluding booleans."""
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and bool(np.isfinite(value))
    )


@dataclass
class ForestData:
    """Common metric environment data consumed by simulation and visualization."""

    trees: np.ndarray
    terrain_x: np.ndarray
    terrain_y: np.ndarray
    terrain_height: np.ndarray
    forest_size: float
    random_seed: int
    environment_mode: str = "SYNTHETIC"
    forest_width: Optional[float] = None
    forest_depth: Optional[float] = None
    location_name: Optional[str] = None
    data_source: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    geographic_bounds: Optional[Tuple[float, float, float, float]] = None
    tree_latitude: Optional[np.ndarray] = None
    tree_longitude: Optional[np.ndarray] = None

    @property
    def width(self) -> float:
        """East-west environment extent in simulation meters."""
        return float(self.forest_size if self.forest_width is None else self.forest_width)

    @property
    def depth(self) -> float:
        """North-south environment extent in simulation meters."""
        return float(self.forest_size if self.forest_depth is None else self.forest_depth)


def _validate_settings(
    num_trees: int,
    forest_size: float,
    random_seed: int,
    min_tree_spacing: float,
    min_tree_height: float,
    max_tree_height: float,
    terrain_resolution: int,
    terrain_noise_grid_size: int,
) -> None:
    """Reject invalid inputs before doing any random generation."""
    if isinstance(num_trees, bool) or not isinstance(num_trees, (int, np.integer)):
        raise ValueError("NUM_TREES must be a positive integer.")
    if num_trees <= 0:
        raise ValueError("NUM_TREES must be a positive integer.")
    if isinstance(random_seed, bool) or not isinstance(
        random_seed, (int, np.integer)
    ):
        raise ValueError("RANDOM_SEED must be a non-negative integer.")
    if random_seed < 0:
        raise ValueError("RANDOM_SEED must be a non-negative integer.")
    if not _is_finite_number(forest_size) or forest_size <= 0:
        raise ValueError("FOREST_SIZE must be a positive finite number.")
    if (
        not _is_finite_number(min_tree_spacing)
        or min_tree_spacing < 0
    ):
        raise ValueError("MIN_TREE_SPACING must be a non-negative finite number.")
    if (
        not _is_finite_number(min_tree_height)
        or not _is_finite_number(max_tree_height)
        or min_tree_height <= 0
        or min_tree_height >= max_tree_height
    ):
        raise ValueError(
            "Tree heights must be finite, positive, and MIN_TREE_HEIGHT "
            "must be less than MAX_TREE_HEIGHT."
        )
    if (
        isinstance(terrain_resolution, bool)
        or not isinstance(terrain_resolution, (int, np.integer))
        or terrain_resolution < 2
    ):
        raise ValueError("TERRAIN_RESOLUTION must be an integer of at least 2.")
    if (
        isinstance(terrain_noise_grid_size, bool)
        or not isinstance(terrain_noise_grid_size, (int, np.integer))
        or terrain_noise_grid_size < 2
    ):
        raise ValueError("TERRAIN_NOISE_GRID_SIZE must be an integer of at least 2.")
    if num_trees > 1 and min_tree_spacing >= np.sqrt(2) * forest_size:
        raise ValueError(
            "MIN_TREE_SPACING is too large to place multiple trees in the forest."
        )


def _make_tree_locations(
    rng: np.random.Generator,
    num_trees: int,
    forest_size: float,
    min_tree_spacing: float,
) -> np.ndarray:
    """Sample natural-looking locations while enforcing minimum separation."""
    if min_tree_spacing == 0:
        return rng.uniform(0.0, forest_size, size=(num_trees, 2))

    locations = np.empty((num_trees, 2), dtype=np.float64)
    accepted_count = 0
    attempts = 0
    max_attempts = max(10_000, num_trees * 100)
    minimum_distance_squared = min_tree_spacing**2

    while accepted_count < num_trees and attempts < max_attempts:
        candidate = rng.uniform(0.0, forest_size, size=2)
        attempts += 1

        if accepted_count == 0:
            is_far_enough = True
        else:
            difference = locations[:accepted_count] - candidate
            distances_squared = np.sum(difference * difference, axis=1)
            is_far_enough = bool(np.all(distances_squared >= minimum_distance_squared))

        if is_far_enough:
            locations[accepted_count] = candidate
            accepted_count += 1

    if accepted_count < num_trees:
        raise ValueError(
            "Could not place all trees with the requested minimum spacing. "
            "Reduce MIN_TREE_SPACING or NUM_TREES, or increase FOREST_SIZE."
        )
    return locations


def _interpolate_heights(
    x: np.ndarray,
    y: np.ndarray,
    axis: np.ndarray,
    heights: np.ndarray,
) -> np.ndarray:
    """Bilinearly sample the terrain grid at tree coordinates."""
    cell_size = axis[1] - axis[0]
    x_index = np.minimum((x / cell_size).astype(int), len(axis) - 2)
    y_index = np.minimum((y / cell_size).astype(int), len(axis) - 2)
    x_fraction = (x - axis[x_index]) / cell_size
    y_fraction = (y - axis[y_index]) / cell_size

    lower = (
        heights[y_index, x_index] * (1 - x_fraction)
        + heights[y_index, x_index + 1] * x_fraction
    )
    upper = (
        heights[y_index + 1, x_index] * (1 - x_fraction)
        + heights[y_index + 1, x_index + 1] * x_fraction
    )
    return lower * (1 - y_fraction) + upper * y_fraction


def create_forest(
    num_trees: int = config.NUM_TREES,
    forest_size: float = config.FOREST_SIZE,
    random_seed: int = config.RANDOM_SEED,
    min_tree_spacing: float = config.MIN_TREE_SPACING,
    min_tree_height: float = config.MIN_TREE_HEIGHT,
    max_tree_height: float = config.MAX_TREE_HEIGHT,
    terrain_resolution: int = config.TERRAIN_RESOLUTION,
    terrain_base_elevation: float = config.TERRAIN_BASE_ELEVATION,
    terrain_wave_amplitude: float = config.TERRAIN_WAVE_AMPLITUDE,
    terrain_noise_amplitude: float = config.TERRAIN_NOISE_AMPLITUDE,
    terrain_noise_grid_size: int = config.TERRAIN_NOISE_GRID_SIZE,
) -> ForestData:
    """Generate uneven terrain and healthy trees positioned on its surface.

    A local NumPy generator makes the complete forest reproducible for a seed.
    Tree records use a structured array so later calculations can work on
    columns such as ``x``, ``height``, and ``state`` without Python tree objects.
    """
    _validate_settings(
        num_trees,
        forest_size,
        random_seed,
        min_tree_spacing,
        min_tree_height,
        max_tree_height,
        terrain_resolution,
        terrain_noise_grid_size,
    )
    if (
        not _is_finite_number(terrain_base_elevation)
        or not _is_finite_number(terrain_wave_amplitude)
        or terrain_wave_amplitude < 0
        or not _is_finite_number(terrain_noise_amplitude)
        or terrain_noise_amplitude < 0
    ):
        raise ValueError(
            "Terrain elevation must be finite and terrain variation amplitudes "
            "must be finite and non-negative."
        )

    rng = np.random.default_rng(int(random_seed))
    axis = np.linspace(0.0, forest_size, terrain_resolution)
    terrain_x, terrain_y = np.meshgrid(axis, axis)

    # Broad sine waves make hills; interpolated low-resolution noise adds gentle detail.
    phase_x = 2.0 * np.pi * terrain_x / forest_size
    phase_y = 2.0 * np.pi * terrain_y / forest_size
    terrain_height = terrain_base_elevation + terrain_wave_amplitude * (
        np.sin(phase_x) * np.cos(phase_y) + 0.5 * np.sin(2.0 * phase_y)
    )

    noise_axis = np.linspace(0.0, forest_size, terrain_noise_grid_size)
    coarse_noise = rng.uniform(
        -terrain_noise_amplitude,
        terrain_noise_amplitude,
        size=(terrain_noise_grid_size, terrain_noise_grid_size),
    )
    noise_rows = np.array(
        [np.interp(axis, noise_axis, row) for row in coarse_noise]
    )
    smooth_noise = np.array(
        [
            np.interp(axis, noise_axis, noise_rows[:, column])
            for column in range(terrain_resolution)
        ]
    ).T
    terrain_height += smooth_noise

    locations = _make_tree_locations(
        rng,
        num_trees,
        forest_size,
        min_tree_spacing,
    )
    tree_x = locations[:, 0]
    tree_y = locations[:, 1]
    tree_z = _interpolate_heights(tree_x, tree_y, axis, terrain_height)
    tree_heights = rng.uniform(min_tree_height, max_tree_height, size=num_trees)

    trees = np.empty(num_trees, dtype=TREE_DTYPE)
    trees["id"] = np.arange(1, num_trees + 1, dtype=np.int32)
    trees["x"] = tree_x
    trees["y"] = tree_y
    trees["z"] = tree_z
    trees["height"] = tree_heights
    trees["state"] = HEALTHY

    return ForestData(
        trees=trees,
        terrain_x=terrain_x,
        terrain_y=terrain_y,
        terrain_height=terrain_height,
        forest_size=float(forest_size),
        random_seed=int(random_seed),
    )
