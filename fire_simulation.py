"""Reproducible, discrete-time fire spread across the forest tree array."""

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

import config
from forest import BURNED, BURNING, HEALTHY, ForestData

Number = Union[int, float, np.integer, np.floating]
WEATHER_PROFILE_FIELDS = ("temp", "RH", "wind", "rain")


@dataclass
class SimulationResult:
    """Final tree records and per-step counts from one simulation run."""

    final_trees: np.ndarray
    num_steps: int
    statistics: List[Dict[str, Union[int, float]]]
    initial_fire_tree_id: int
    random_seed: int
    parameters: Dict[str, Union[int, float, None]]
    termination_reason: str
    environment_mode: str = "SYNTHETIC"
    location_name: Optional[str] = None
    data_source: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None


def _is_finite_number(value: object) -> bool:
    """Return whether a value is a finite real number, excluding booleans."""
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and bool(np.isfinite(value))
    )


def _calculate_weather_multiplier(
    weather_profile: Optional[Mapping[str, Number]],
) -> float:
    """Validate a fixed weather profile and calculate its bounded multiplier."""
    if weather_profile is None:
        return 1.0
    if not isinstance(weather_profile, Mapping) or set(weather_profile) != set(
        WEATHER_PROFILE_FIELDS
    ):
        raise ValueError(
            "weather_profile must contain exactly temp, RH, wind, and rain."
        )
    values = {}
    for field in WEATHER_PROFILE_FIELDS:
        value = weather_profile[field]
        if not _is_finite_number(value):
            raise ValueError(f"weather_profile[{field!r}] must be a finite number.")
        values[field] = float(value)

    multiplier = (
        1.0
        + 0.01 * (values["temp"] - 20.0)
        - 0.005 * (values["RH"] - 50.0)
        + 0.04 * (values["wind"] - 4.0)
        - 0.1 * values["rain"]
    )
    return float(np.clip(multiplier, 0.5, 1.5))


def _validate_simulation_settings(
    base_spread_probability: Number,
    max_spread_distance: Number,
    burning_duration: int,
    wind_direction: Number,
    wind_strength: Number,
    random_seed: int,
    max_steps: int,
) -> None:
    """Validate all model settings before initializing the random generator."""
    if (
        not _is_finite_number(base_spread_probability)
        or not 0.0 <= base_spread_probability <= 1.0
    ):
        raise ValueError("BASE_SPREAD_PROBABILITY must be between 0 and 1.")
    if (
        not _is_finite_number(max_spread_distance)
        or max_spread_distance <= 0.0
    ):
        raise ValueError("MAX_SPREAD_DISTANCE must be a positive finite number.")
    if (
        isinstance(burning_duration, (bool, np.bool_))
        or not isinstance(burning_duration, (int, np.integer))
        or burning_duration <= 0
    ):
        raise ValueError("BURNING_DURATION must be a positive integer.")
    if (
        not _is_finite_number(wind_direction)
        or not 0.0 <= wind_direction < 360.0
    ):
        raise ValueError("WIND_DIRECTION must be in the range [0, 360) degrees.")
    if (
        not _is_finite_number(wind_strength)
        or not 0.0 <= wind_strength <= 1.0
    ):
        raise ValueError("WIND_STRENGTH must be between 0 and 1.")
    if (
        isinstance(random_seed, (bool, np.bool_))
        or not isinstance(random_seed, (int, np.integer))
        or random_seed < 0
    ):
        raise ValueError("RANDOM_SEED must be a non-negative integer.")
    if (
        isinstance(max_steps, (bool, np.bool_))
        or not isinstance(max_steps, (int, np.integer))
        or max_steps <= 0
    ):
        raise ValueError("MAX_STEPS must be a positive integer.")


def _validate_forest(forest: ForestData) -> None:
    """Ensure the forest has the structured fields used by the fire model."""
    required_fields = {"id", "x", "y", "z", "state"}
    if forest.trees.dtype.names is None or not required_fields.issubset(
        forest.trees.dtype.names
    ):
        raise ValueError(
            "forest.trees must be a structured array with id, x, y, z, and state fields."
        )
    if len(forest.trees) == 0:
        raise ValueError("Cannot simulate a forest with no trees.")
    coordinates = np.column_stack(
        (forest.trees["x"], forest.trees["y"], forest.trees["z"])
    )
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Tree coordinates must all be finite.")


def initialize_fire(
    forest: ForestData,
    initial_fire_tree: Optional[int] = config.INITIAL_FIRE_TREE,
) -> Tuple[np.ndarray, int]:
    """Copy the tree records and ignite one selected tree.

    ``initial_fire_tree`` is a zero-based array index. If it is ``None``, the
    tree nearest the center of the square forest is selected.
    """
    _validate_forest(forest)
    tree_count = len(forest.trees)

    if initial_fire_tree is None:
        center_x = forest.width / 2.0
        center_y = forest.depth / 2.0
        distances_squared = (
            (forest.trees["x"] - center_x) ** 2
            + (forest.trees["y"] - center_y) ** 2
        )
        selected_index = int(np.argmin(distances_squared))
    else:
        if (
            isinstance(initial_fire_tree, (bool, np.bool_))
            or not isinstance(initial_fire_tree, (int, np.integer))
        ):
            raise ValueError("INITIAL_FIRE_TREE must be a valid zero-based tree index.")
        if not 0 <= initial_fire_tree < tree_count:
            raise ValueError(
                f"INITIAL_FIRE_TREE must be between 0 and {tree_count - 1}."
            )
        selected_index = int(initial_fire_tree)

    trees = forest.trees.copy()
    trees["state"] = HEALTHY
    trees["state"][selected_index] = BURNING
    return trees, selected_index


class FireSimulation:
    """Run a stochastic fire model without mutating the source forest."""

    def __init__(
        self,
        forest: ForestData,
        base_spread_probability: Number = config.BASE_SPREAD_PROBABILITY,
        max_spread_distance: Number = config.MAX_SPREAD_DISTANCE,
        burning_duration: int = config.BURNING_DURATION,
        wind_direction: Number = config.WIND_DIRECTION,
        wind_strength: Number = config.WIND_STRENGTH,
        initial_fire_tree: Optional[int] = config.INITIAL_FIRE_TREE,
        random_seed: int = config.RANDOM_SEED,
        max_steps: int = config.MAX_STEPS,
        weather_profile: Optional[Mapping[str, Number]] = None,
    ) -> None:
        _validate_simulation_settings(
            base_spread_probability,
            max_spread_distance,
            burning_duration,
            wind_direction,
            wind_strength,
            random_seed,
            max_steps,
        )
        self.trees, self.initial_tree_index = initialize_fire(
            forest,
            initial_fire_tree,
        )
        self._source_forest = forest
        self.initial_fire_tree = initial_fire_tree
        self.base_spread_probability = float(base_spread_probability)
        self.max_spread_distance = float(max_spread_distance)
        self.burning_duration = int(burning_duration)
        self.wind_direction = float(wind_direction)
        self.wind_strength = float(wind_strength)
        self.random_seed = int(random_seed)
        self.max_steps = int(max_steps)
        self._weather_multiplier = _calculate_weather_multiplier(weather_profile)

        self._random = np.random.default_rng(self.random_seed)
        self._burning_steps = np.zeros(len(self.trees), dtype=np.int32)
        self._step_count = 0
        self._coordinates = np.column_stack(
            (self.trees["x"], self.trees["y"], self.trees["z"])
        )
        angle_radians = np.deg2rad(self.wind_direction)
        self._wind_vector = np.array(
            [np.cos(angle_radians), np.sin(angle_radians)],
            dtype=np.float64,
        )
        self._history: List[Dict[str, Union[int, float]]] = [
            self._statistics()
        ]
        self.environment_mode = forest.environment_mode
        self.location_name = forest.location_name
        self.data_source = forest.data_source
        self.latitude = forest.latitude
        self.longitude = forest.longitude

    @property
    def step_count(self) -> int:
        """Number of discrete steps completed so far."""
        return self._step_count

    @property
    def history(self) -> List[Dict[str, Union[int, float]]]:
        """Return a copy of the recorded initial state and completed steps."""
        return [record.copy() for record in self._history]

    def reset(self) -> None:
        """Restore the initial ignition and random stream for a reproducible restart."""
        self.trees, self.initial_tree_index = initialize_fire(
            self._source_forest,
            self.initial_fire_tree,
        )
        self._random = np.random.default_rng(self.random_seed)
        self._burning_steps = np.zeros(len(self.trees), dtype=np.int32)
        self._step_count = 0
        self._coordinates = np.column_stack(
            (self.trees["x"], self.trees["y"], self.trees["z"])
        )
        self._history = [self._statistics()]

    def _pairwise_probabilities(
        self,
        source_indices: np.ndarray,
        candidate_indices: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return probabilities and the source/candidate range mask."""
        if len(source_indices) == 0 or len(candidate_indices) == 0:
            shape = (len(source_indices), len(candidate_indices))
            return (
                np.zeros(shape, dtype=np.float64),
                np.zeros(shape, dtype=bool),
            )

        # 3D distance controls proximity; horizontal direction controls wind alignment.
        displacement = (
            self._coordinates[candidate_indices][np.newaxis, :, :]
            - self._coordinates[source_indices][:, np.newaxis, :]
        )
        distance = np.linalg.norm(displacement, axis=2)
        within_range = distance <= self.max_spread_distance
        distance_factor = np.maximum(0.0, 1.0 - distance / self.max_spread_distance)

        horizontal_displacement = displacement[:, :, :2]
        horizontal_distance = np.linalg.norm(horizontal_displacement, axis=2)
        wind_dot_product = np.sum(
            horizontal_displacement * self._wind_vector,
            axis=2,
        )
        wind_alignment = np.divide(
            wind_dot_product,
            horizontal_distance,
            out=np.zeros_like(wind_dot_product),
            where=horizontal_distance > 0.0,
        )
        wind_alignment = np.clip(wind_alignment, -1.0, 1.0)

        # Clip the distance, wind, and fixed experimental weather factors together.
        wind_factor = np.maximum(0.0, 1.0 + self.wind_strength * wind_alignment)
        probability = np.clip(
            self.base_spread_probability
            * distance_factor
            * wind_factor
            * self._weather_multiplier,
            0.0,
            1.0,
        )
        probability[~within_range] = 0.0
        return probability, within_range

    def calculate_spread_probabilities(
        self,
        source_index: int,
        candidate_indices: np.ndarray,
    ) -> np.ndarray:
        """Return probabilities from one source to the given candidate indices."""
        if (
            isinstance(source_index, (bool, np.bool_))
            or not isinstance(source_index, (int, np.integer))
            or not 0 <= source_index < len(self.trees)
        ):
            raise ValueError("source_index must be a valid zero-based tree index.")

        candidates = np.asarray(candidate_indices)
        if candidates.size == 0:
            candidates = np.empty(0, dtype=np.intp)
        if candidates.ndim != 1 or not np.issubdtype(candidates.dtype, np.integer):
            raise ValueError("candidate_indices must be a one-dimensional integer array.")
        if np.any(candidates < 0) or np.any(candidates >= len(self.trees)):
            raise ValueError("candidate_indices contains an invalid tree index.")

        probabilities, _ = self._pairwise_probabilities(
            np.array([source_index], dtype=np.intp),
            candidates.astype(np.intp, copy=False),
        )
        return probabilities[0]

    def _statistics(self) -> Dict[str, Union[int, float]]:
        """Count trees in each state for the current completed time step."""
        states = self.trees["state"]
        burned_count = int(np.count_nonzero(states == BURNED))
        return {
            "step": self._step_count,
            "healthy_count": int(np.count_nonzero(states == HEALTHY)),
            "burning_count": int(np.count_nonzero(states == BURNING)),
            "burned_count": burned_count,
            "burned_percentage": 100.0 * burned_count / len(states),
        }

    def step(self) -> Dict[str, Union[int, float]]:
        """Advance one discrete step and return state counts after the update.

        Only trees burning at the start of this step can spread fire. Trees
        ignited during this step first spread on the next call to ``step``.
        """
        burning_indices = np.flatnonzero(self.trees["state"] == BURNING)
        healthy_indices = np.flatnonzero(self.trees["state"] == HEALTHY)

        if len(burning_indices) and len(healthy_indices):
            probabilities, within_range = self._pairwise_probabilities(
                burning_indices,
                healthy_indices,
            )
            # Only in-range pairs draw random values; each burning source gets an attempt.
            ignition_attempts = np.zeros(probabilities.shape, dtype=bool)
            ignition_attempts[within_range] = (
                self._random.random(np.count_nonzero(within_range))
                < probabilities[within_range]
            )
            newly_ignited = healthy_indices[np.any(ignition_attempts, axis=0)]
        else:
            newly_ignited = np.empty(0, dtype=np.intp)

        # Update states only after all probabilities use the start-of-step snapshot.
        self.trees["state"][newly_ignited] = BURNING
        self._burning_steps[burning_indices] += 1
        expired_indices = burning_indices[
            self._burning_steps[burning_indices] >= self.burning_duration
        ]
        self.trees["state"][expired_indices] = BURNED

        self._step_count += 1
        statistics = self._statistics()
        self._history.append(statistics)
        return statistics.copy()

    def run(self) -> SimulationResult:
        """Run until no trees are burning or ``MAX_STEPS`` has been reached.

        Statistics include step zero, which records the initially ignited
        forest before any fire-spread updates.
        """
        while (
            self._step_count < self.max_steps
            and np.any(self.trees["state"] == BURNING)
        ):
            self.step()

        if np.any(self.trees["state"] == BURNING):
            termination_reason = "MAX_STEPS_REACHED"
        else:
            termination_reason = "FIRE_EXTINGUISHED"

        parameters: Dict[str, Union[int, float, None]] = {
            "base_spread_probability": self.base_spread_probability,
            "max_spread_distance": self.max_spread_distance,
            "burning_duration": self.burning_duration,
            "wind_direction": self.wind_direction,
            "wind_strength": self.wind_strength,
            "initial_fire_tree_index": self.initial_tree_index,
            "max_steps": self.max_steps,
        }
        return SimulationResult(
            final_trees=self.trees.copy(),
            num_steps=self._step_count,
            statistics=self.history,
            initial_fire_tree_id=int(self.trees["id"][self.initial_tree_index]),
            random_seed=self.random_seed,
            parameters=parameters,
            termination_reason=termination_reason,
            environment_mode=self.environment_mode,
            location_name=self.location_name,
            data_source=self.data_source,
            latitude=self.latitude,
            longitude=self.longitude,
        )


def run_simulation(
    forest: ForestData,
    base_spread_probability: Number = config.BASE_SPREAD_PROBABILITY,
    max_spread_distance: Number = config.MAX_SPREAD_DISTANCE,
    burning_duration: int = config.BURNING_DURATION,
    wind_direction: Number = config.WIND_DIRECTION,
    wind_strength: Number = config.WIND_STRENGTH,
    initial_fire_tree: Optional[int] = config.INITIAL_FIRE_TREE,
    random_seed: int = config.RANDOM_SEED,
    max_steps: int = config.MAX_STEPS,
    weather_profile: Optional[Mapping[str, Number]] = None,
) -> SimulationResult:
    """Convenience function to construct and run a fire simulation."""
    simulation = FireSimulation(
        forest=forest,
        base_spread_probability=base_spread_probability,
        max_spread_distance=max_spread_distance,
        burning_duration=burning_duration,
        wind_direction=wind_direction,
        wind_strength=wind_strength,
        initial_fire_tree=initial_fire_tree,
        random_seed=random_seed,
        max_steps=max_steps,
        weather_profile=weather_profile,
    )
    return simulation.run()
