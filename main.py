"""Select an environment, run the common fire model, and export analysis."""

from pathlib import Path
from typing import Optional

import config
import pandas as pd
from analysis import AnalysisReport, analyze_simulation, print_analysis_summary
from environment import RealWorldEnvironment, SyntheticEnvironment
from fire_simulation import FireSimulation
from forest import ForestData
from visualization import plot_forest, run_animation, select_environment_mode

WEATHER_COLUMNS = ("temp", "RH", "wind", "rain")
WEATHER_DATASET_PATH = (
    Path(__file__).resolve().parent / "data" / "raw" / "forestfires.csv"
)


def _load_weather_profile() -> dict[str, float]:
    """Load the four weather values from the first CSV row."""
    weather_data = pd.read_csv(
        WEATHER_DATASET_PATH,
        usecols=list(WEATHER_COLUMNS),
    )
    if 0 not in weather_data.index:
        raise ValueError("Weather CSV contains no row at index 0.")
    try:
        return {
            column: float(weather_data.loc[0, column])
            for column in WEATHER_COLUMNS
        }
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Weather CSV row 0 must contain numeric temp, RH, wind, and rain values."
        ) from error


def _create_environment(mode: str) -> ForestData:
    """Create either environment through the same shared data representation."""
    if mode == "SYNTHETIC":
        return SyntheticEnvironment().generate()
    if mode == "REAL_WORLD":
        return RealWorldEnvironment(
            dataset_path=config.REAL_WORLD_DATASET,
            num_trees=config.NUM_TREES,
            random_seed=config.RANDOM_SEED,
            min_tree_spacing=config.MIN_TREE_SPACING,
            min_tree_height=config.MIN_TREE_HEIGHT,
            max_tree_height=config.MAX_TREE_HEIGHT,
        ).generate()
    raise ValueError("Environment mode must be SYNTHETIC or REAL_WORLD.")


def main(environment_mode: Optional[str] = None) -> AnalysisReport:
    """Build either environment, run the common fire model, and export analysis."""
    if environment_mode is None:
        if config.SHOW_START_SCREEN:
            environment_mode = select_environment_mode(config.ENVIRONMENT_MODE)
        else:
            environment_mode = config.ENVIRONMENT_MODE
    if not isinstance(environment_mode, str):
        raise ValueError("Environment mode must be SYNTHETIC or REAL_WORLD.")
    environment_mode = environment_mode.upper()
    if environment_mode not in ("SYNTHETIC", "REAL_WORLD"):
        raise ValueError("Environment mode must be SYNTHETIC or REAL_WORLD.")

    weather_profile = _load_weather_profile()
    forest = _create_environment(environment_mode)
    tree_heights = forest.trees["height"]
    print("3D Forest Fire Spread Simulation")
    print("---------------------------------")
    print("Forest initialized successfully")
    print(
        "Weather profile (CSV row 0): "
        + ", ".join(
            f"{column}={weather_profile[column]:g}"
            for column in WEATHER_COLUMNS
        )
    )
    print(f"Environment: {forest.environment_mode.replace('_', ' ').title()}")
    print(f"Number of trees: {len(forest.trees)}")
    print(f"Forest size: {forest.width:g} x {forest.depth:g} m")
    print(f"Minimum tree spacing: {config.MIN_TREE_SPACING:g} m")
    print(
        "Tree height range: "
        f"{config.MIN_TREE_HEIGHT:g}-{config.MAX_TREE_HEIGHT:g} m"
    )
    print(f"Random seed: {forest.random_seed}")
    print(f"Average tree height: {tree_heights.mean():.2f} m")
    print(f"Minimum elevation: {forest.terrain_height.min():.2f} m")
    print(f"Maximum elevation: {forest.terrain_height.max():.2f} m")
    if forest.environment_mode == "REAL_WORLD":
        print(f"Location: {forest.location_name}")
        print(
            f"Geographic center: {forest.latitude:.5f}, "
            f"{forest.longitude:.5f}"
        )
        print(f"Elevation data: {forest.data_source}")
    max_spread_distance = config.MAX_SPREAD_DISTANCE
    burning_duration = config.BURNING_DURATION
    if forest.environment_mode == "REAL_WORLD":
        max_spread_distance = config.REAL_WORLD_MAX_SPREAD_DISTANCE
        burning_duration = config.REAL_WORLD_BURNING_DURATION

    simulation = FireSimulation(
        forest,
        base_spread_probability=config.BASE_SPREAD_PROBABILITY,
        max_spread_distance=max_spread_distance,
        burning_duration=burning_duration,
        wind_direction=config.WIND_DIRECTION,
        wind_strength=config.WIND_STRENGTH,
        initial_fire_tree=config.INITIAL_FIRE_TREE,
        random_seed=config.RANDOM_SEED,
        max_steps=config.MAX_STEPS,
        weather_profile=weather_profile,
    )
    print(
        f"Wind: {simulation.wind_direction:g} degrees "
        f"(strength {simulation.wind_strength:.2f})"
    )
    print(
        "Fire settings: "
        f"base probability {simulation.base_spread_probability:.2f}, "
        f"maximum spread distance {simulation.max_spread_distance:g} m, "
        f"burning duration {simulation.burning_duration} steps, "
        f"maximum {simulation.max_steps} steps"
    )
    if config.ENABLE_ANIMATION:
        print("Simulation started. Starting the 3D animation.")
        run_animation(
            forest,
            simulation,
            interval_ms=config.ANIMATION_INTERVAL_MS,
        )
    else:
        print("Simulation started in static mode.")

    # In animated mode, this is a no-op after normal completion; if the user
    # closes early, it still completes the run so exported results are complete.
    result = simulation.run()
    report = analyze_simulation(result, output_dir=config.RESULTS_DIR)
    print_analysis_summary(report.summary)
    print(f"Results saved in: {config.RESULTS_DIR}")

    if not config.ENABLE_ANIMATION:
        plot_forest(
            forest,
            trees=result.final_trees,
            step=result.num_steps,
            complete=True,
            wind_direction=simulation.wind_direction,
            wind_strength=simulation.wind_strength,
        )
    return report


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Could not start the simulation: {error}") from None
