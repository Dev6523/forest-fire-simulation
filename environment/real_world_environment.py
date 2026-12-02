"""Load a local elevation grid and add a seeded, explicitly simulated forest."""

import csv
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

import config
from forest import HEALTHY, TREE_DTYPE, ForestData

EARTH_RADIUS_METERS = 6_371_008.8
DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / config.REAL_WORLD_DATASET
)
DATA_SOURCE_NAME = "USGS 3DEP Elevation Point Query Service (EPQS)"
DEMO_LOCATION_NAME = "Mount Hood National Forest, near Government Camp, Oregon"


def _validate_tree_settings(
    num_trees: int,
    random_seed: int,
    min_tree_spacing: float,
    min_tree_height: float,
    max_tree_height: float,
) -> None:
    if isinstance(num_trees, bool) or not isinstance(num_trees, (int, np.integer)):
        raise ValueError("NUM_TREES must be a positive integer.")
    if num_trees <= 0:
        raise ValueError("NUM_TREES must be a positive integer.")
    if (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, (int, np.integer))
        or random_seed < 0
    ):
        raise ValueError("RANDOM_SEED must be a non-negative integer.")
    numeric_heights = (min_tree_height, max_tree_height)
    if (
        isinstance(min_tree_spacing, (bool, np.bool_))
        or not isinstance(min_tree_spacing, (int, float, np.integer, np.floating))
        or not np.isfinite(min_tree_spacing)
        or min_tree_spacing < 0.0
    ):
        raise ValueError("MIN_TREE_SPACING must be a non-negative finite number.")
    if (
        any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            for value in numeric_heights
        )
        or min_tree_height <= 0.0
        or min_tree_height >= max_tree_height
    ):
        raise ValueError(
            "Tree heights must be finite, positive, and minimum less than maximum."
        )


def _sample_tree_locations(
    rng: np.random.Generator,
    num_trees: int,
    width: float,
    depth: float,
    minimum_spacing: float,
) -> np.ndarray:
    """Place simulated trees in a metric rectangle with a minimum separation."""
    if minimum_spacing == 0.0:
        return rng.uniform((0.0, 0.0), (width, depth), size=(num_trees, 2))
    if num_trees > 1 and minimum_spacing >= np.hypot(width, depth):
        raise ValueError(
            "MIN_TREE_SPACING is too large for the selected geographic region."
        )

    positions = np.empty((num_trees, 2), dtype=np.float64)
    accepted = 0
    attempts = 0
    maximum_attempts = max(10_000, num_trees * 100)
    spacing_squared = minimum_spacing**2
    while accepted < num_trees and attempts < maximum_attempts:
        candidate = rng.uniform((0.0, 0.0), (width, depth))
        attempts += 1
        if accepted == 0:
            is_separated = True
        else:
            offsets = positions[:accepted] - candidate
            is_separated = bool(
                np.all(np.sum(offsets * offsets, axis=1) >= spacing_squared)
            )
        if is_separated:
            positions[accepted] = candidate
            accepted += 1

    if accepted != num_trees:
        raise ValueError(
            "Could not place all simulated trees in the geographic region. "
            "Reduce NUM_TREES or MIN_TREE_SPACING."
        )
    return positions


def _interpolate_grid(
    x: np.ndarray,
    y: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    elevation: np.ndarray,
) -> np.ndarray:
    """Bilinearly interpolate a possibly rectangular elevation grid."""
    x_indices = np.clip(np.searchsorted(x_axis, x, side="right") - 1, 0, len(x_axis) - 2)
    y_indices = np.clip(np.searchsorted(y_axis, y, side="right") - 1, 0, len(y_axis) - 2)
    x_fraction = (x - x_axis[x_indices]) / (
        x_axis[x_indices + 1] - x_axis[x_indices]
    )
    y_fraction = (y - y_axis[y_indices]) / (
        y_axis[y_indices + 1] - y_axis[y_indices]
    )
    lower = (
        elevation[y_indices, x_indices] * (1.0 - x_fraction)
        + elevation[y_indices, x_indices + 1] * x_fraction
    )
    upper = (
        elevation[y_indices + 1, x_indices] * (1.0 - x_fraction)
        + elevation[y_indices + 1, x_indices + 1] * x_fraction
    )
    return lower * (1.0 - y_fraction) + upper * y_fraction


class RealWorldEnvironment:
    """Build the shared environment format from a locally stored elevation CSV.

    The CSV contains a regular latitude/longitude grid and elevation in meters.
    Tree placement and heights are generated simulation assumptions, not a
    survey of individual real-world trees.
    """

    def __init__(
        self,
        dataset_path: Optional[Path] = None,
        num_trees: int = config.NUM_TREES,
        random_seed: int = config.RANDOM_SEED,
        min_tree_spacing: float = config.MIN_TREE_SPACING,
        min_tree_height: float = config.MIN_TREE_HEIGHT,
        max_tree_height: float = config.MAX_TREE_HEIGHT,
    ) -> None:
        self.dataset_path = (
            DEFAULT_DATASET_PATH
            if dataset_path is None
            else Path(dataset_path)
        )
        if not self.dataset_path.is_absolute():
            self.dataset_path = Path(__file__).resolve().parents[1] / self.dataset_path
        self.num_trees = num_trees
        self.random_seed = random_seed
        self.min_tree_spacing = min_tree_spacing
        self.min_tree_height = min_tree_height
        self.max_tree_height = max_tree_height

    def _load_grid(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.dataset_path.is_file():
            raise FileNotFoundError(
                f"Real-world elevation data not found: {self.dataset_path}. "
                "Restore the bundled data/sample/mount_hood_demo.csv file or "
                "run prepare_real_world_data.py."
            )

        required_columns = {"latitude", "longitude", "elevation_m"}
        points = []
        with self.dataset_path.open("r", newline="", encoding="utf-8") as data_file:
            reader = csv.DictReader(data_file)
            if reader.fieldnames is None or not required_columns.issubset(
                reader.fieldnames
            ):
                raise ValueError(
                    "Elevation CSV must contain latitude, longitude, and elevation_m."
                )
            for row_number, row in enumerate(reader, start=2):
                try:
                    latitude = float(row["latitude"])
                    longitude = float(row["longitude"])
                    elevation = float(row["elevation_m"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid geographic sample at CSV row {row_number}."
                    ) from error
                if (
                    not np.all(np.isfinite((latitude, longitude, elevation)))
                    or not -90.0 <= latitude <= 90.0
                    or not -180.0 <= longitude <= 180.0
                ):
                    raise ValueError(
                        f"Invalid geographic sample at CSV row {row_number}."
                    )
                points.append((latitude, longitude, elevation))

        if not points:
            raise ValueError("Elevation CSV contains no grid samples.")
        values = np.asarray(points, dtype=np.float64)
        latitudes = np.unique(values[:, 0])
        longitudes = np.unique(values[:, 1])
        if len(latitudes) < 2 or len(longitudes) < 2:
            raise ValueError("Elevation CSV must describe a grid with at least 2x2 points.")

        elevation_grid = np.full(
            (len(latitudes), len(longitudes)),
            np.nan,
            dtype=np.float64,
        )
        for latitude, longitude, elevation in values:
            row = int(np.searchsorted(latitudes, latitude))
            column = int(np.searchsorted(longitudes, longitude))
            if np.isfinite(elevation_grid[row, column]):
                raise ValueError("Elevation CSV contains duplicate grid coordinates.")
            elevation_grid[row, column] = elevation
        if not np.all(np.isfinite(elevation_grid)):
            raise ValueError("Elevation CSV must contain a complete rectangular grid.")

        center_latitude = float(np.mean(latitudes))
        center_longitude = float(np.mean(longitudes))
        x_axis = EARTH_RADIUS_METERS * np.cos(
            np.radians(center_latitude)
        ) * np.radians(longitudes - longitudes[0])
        y_axis = EARTH_RADIUS_METERS * np.radians(latitudes - latitudes[0])
        if np.any(np.diff(x_axis) <= 0.0) or np.any(np.diff(y_axis) <= 0.0):
            raise ValueError("Latitude and longitude coordinates must increase.")
        return (
            latitudes,
            longitudes,
            x_axis,
            y_axis,
            elevation_grid,
        )

    def generate(self) -> ForestData:
        """Load terrain and create reproducible synthetic vegetation on it."""
        latitudes, longitudes, x_axis, y_axis, elevation = self._load_grid()
        width = float(x_axis[-1])
        depth = float(y_axis[-1])
        if max(width, depth) > 20_000.0:
            raise ValueError(
                "This local tangent-plane approximation is limited to small regions."
            )
        _validate_tree_settings(
            self.num_trees,
            self.random_seed,
            self.min_tree_spacing,
            self.min_tree_height,
            self.max_tree_height,
        )

        rng = np.random.default_rng(int(self.random_seed))
        positions = _sample_tree_locations(
            rng,
            int(self.num_trees),
            width,
            depth,
            float(self.min_tree_spacing),
        )
        tree_x = positions[:, 0]
        tree_y = positions[:, 1]
        tree_z = _interpolate_grid(
            tree_x,
            tree_y,
            x_axis,
            y_axis,
            elevation,
        )
        tree_heights = rng.uniform(
            self.min_tree_height,
            self.max_tree_height,
            size=self.num_trees,
        )
        trees = np.empty(self.num_trees, dtype=TREE_DTYPE)
        trees["id"] = np.arange(1, self.num_trees + 1, dtype=np.int32)
        trees["x"] = tree_x
        trees["y"] = tree_y
        trees["z"] = tree_z
        trees["height"] = tree_heights
        trees["state"] = HEALTHY

        center_latitude = float(np.mean(latitudes))
        center_longitude = float(np.mean(longitudes))
        tree_latitude = latitudes[0] + np.degrees(tree_y / EARTH_RADIUS_METERS)
        tree_longitude = longitudes[0] + np.degrees(
            tree_x
            / (EARTH_RADIUS_METERS * np.cos(np.radians(center_latitude)))
        )
        raster_ids = set()
        with self.dataset_path.open("r", newline="", encoding="utf-8") as data_file:
            for row in csv.DictReader(data_file):
                if row.get("raster_id"):
                    raster_ids.add(row["raster_id"])
        raster_description = (
            ", raster " + ", ".join(sorted(raster_ids)) if raster_ids else ""
        )
        terrain_x, terrain_y = np.meshgrid(x_axis, y_axis)
        return ForestData(
            trees=trees,
            terrain_x=terrain_x,
            terrain_y=terrain_y,
            terrain_height=elevation,
            forest_size=max(width, depth),
            random_seed=int(self.random_seed),
            environment_mode="REAL_WORLD",
            forest_width=width,
            forest_depth=depth,
            location_name=DEMO_LOCATION_NAME,
            data_source=DATA_SOURCE_NAME + raster_description,
            latitude=center_latitude,
            longitude=center_longitude,
            geographic_bounds=(
                float(latitudes[0]),
                float(latitudes[-1]),
                float(longitudes[0]),
                float(longitudes[-1]),
            ),
            tree_latitude=tree_latitude,
            tree_longitude=tree_longitude,
        )
