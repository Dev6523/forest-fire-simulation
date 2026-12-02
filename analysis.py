"""Pandas summaries, CSV export, and scientific plots for simulation results."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

import config
from fire_simulation import BURNED, BURNING, HEALTHY, SimulationResult

HISTORY_COLUMNS = [
    "step",
    "healthy_count",
    "burning_count",
    "burned_count",
    "burned_percentage",
]
COUNT_COLUMNS = ["healthy_count", "burning_count", "burned_count"]

SummaryValue = Union[int, float, str]


@dataclass
class AnalysisReport:
    """Validated history, final metrics, and paths to the generated files."""

    history: pd.DataFrame
    summary: Dict[str, SummaryValue]
    output_files: Dict[str, Path]


def results_to_dataframe(result: SimulationResult) -> pd.DataFrame:
    """Create and validate a DataFrame from the simulation's recorded history."""
    if not result.statistics:
        raise ValueError("Simulation result does not contain any history rows.")
    if result.final_trees.dtype.names is None or "state" not in result.final_trees.dtype.names:
        raise ValueError("Final tree records must contain a state field.")

    history = pd.DataFrame.from_records(result.statistics)
    missing_columns = set(HISTORY_COLUMNS).difference(history.columns)
    if missing_columns:
        raise ValueError(
            "Simulation history is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    history = history.loc[:, HISTORY_COLUMNS].copy()

    total_trees = len(result.final_trees)
    if total_trees == 0:
        raise ValueError("Cannot analyze a simulation with no trees.")
    numeric_values = history.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(numeric_values)):
        raise ValueError("Simulation history must contain only finite numbers.")

    steps = history["step"].to_numpy(dtype=np.float64)
    counts = history[COUNT_COLUMNS].to_numpy(dtype=np.float64)
    percentages = history["burned_percentage"].to_numpy(dtype=np.float64)
    if np.any(steps < 0) or not np.all(steps == np.floor(steps)):
        raise ValueError("Simulation steps must be non-negative integers.")
    if np.any(counts < 0) or not np.all(counts == np.floor(counts)):
        raise ValueError("Tree counts must be non-negative integers.")
    if not np.array_equal(steps, np.arange(result.num_steps + 1, dtype=np.float64)):
        raise ValueError("History must contain continuous steps from 0 to num_steps.")
    if not np.all(counts.sum(axis=1) == total_trees):
        raise ValueError("Healthy, burning, and burned counts must sum to total trees.")
    if np.any((percentages < 0.0) | (percentages > 100.0)):
        raise ValueError("Burned percentages must be between 0 and 100.")

    expected_percentages = 100.0 * history["burned_count"].to_numpy() / total_trees
    if not np.allclose(percentages, expected_percentages, rtol=0.0, atol=1e-10):
        raise ValueError("Burned percentages do not match burned_count / total_trees.")
    if not history["burned_count"].is_monotonic_increasing:
        raise ValueError("The cumulative burned count cannot decrease.")

    final_states = result.final_trees["state"]
    final_counts = {
        "healthy_count": int(np.count_nonzero(final_states == HEALTHY)),
        "burning_count": int(np.count_nonzero(final_states == BURNING)),
        "burned_count": int(np.count_nonzero(final_states == BURNED)),
    }
    final_row = history.iloc[-1]
    if int(final_row["step"]) != result.num_steps or any(
        int(final_row[column]) != count for column, count in final_counts.items()
    ):
        raise ValueError("Final history row does not match the final tree states.")
    return history


def summarize_simulation(
    result: SimulationResult,
    history: Optional[pd.DataFrame] = None,
) -> Dict[str, SummaryValue]:
    """Calculate final quantitative metrics from the validated history and states."""
    data = results_to_dataframe(result) if history is None else history
    final_row = data.iloc[-1]
    total_trees = len(result.final_trees)
    total_burned = int(final_row["burned_count"])
    total_surviving = total_trees - total_burned

    if result.termination_reason not in ("FIRE_EXTINGUISHED", "MAX_STEPS_REACHED"):
        raise ValueError(f"Unknown termination reason: {result.termination_reason}")

    summary: Dict[str, SummaryValue] = {
        "total_trees": total_trees,
        "total_burned": total_burned,
        "total_surviving": total_surviving,
        "burned_percentage": 100.0 * total_burned / total_trees,
        "maximum_burning_at_once": int(data["burning_count"].max()),
        "total_steps": int(result.num_steps),
        "termination_reason": result.termination_reason,
        "wind_direction": float(result.parameters["wind_direction"]),
        "wind_strength": float(result.parameters["wind_strength"]),
        "random_seed": int(result.random_seed),
        "healthy_at_end": int(final_row["healthy_count"]),
        "burning_at_end": int(final_row["burning_count"]),
        "initial_fire_tree_id": int(result.initial_fire_tree_id),
        "environment_mode": result.environment_mode,
    }
    if result.environment_mode == "REAL_WORLD":
        if (
            result.location_name is None
            or result.data_source is None
            or result.latitude is None
            or result.longitude is None
        ):
            raise ValueError(
                "Real-world results must include location, coordinates, and data source."
            )
        summary.update(
            {
                "latitude": float(result.latitude),
                "longitude": float(result.longitude),
                "location_name": result.location_name,
                "data_source": result.data_source,
            }
        )
    return summary


def _style_axis(axis: Axes, title: str, y_label: str) -> None:
    """Apply consistent styling and scientific labels to a time-series axis."""
    axis.set_title(title)
    axis.set_xlabel("Simulation Step")
    axis.set_ylabel(y_label)
    axis.grid(True, linestyle="--", linewidth=0.7, alpha=0.4)
    axis.set_axisbelow(True)
    axis.set_xlim(left=0)


def _draw_series(
    axis: Axes,
    history: pd.DataFrame,
    column: str,
    title: str,
    y_label: str,
    color: str,
) -> None:
    """Draw one styled simulation metric."""
    marker = "o" if len(history) <= 40 else None
    markevery = max(1, len(history) // 20)
    axis.plot(
        history["step"],
        history[column],
        color=color,
        linewidth=2.0,
        marker=marker,
        markersize=4,
        markevery=markevery,
        label=y_label,
    )
    _style_axis(axis, title, y_label)
    axis.legend(frameon=False)
    if column == "burned_percentage":
        axis.set_ylim(0.0, 100.0)
    else:
        axis.set_ylim(bottom=0.0)


def _save_single_plot(
    history: pd.DataFrame,
    output_path: Path,
    column: str,
    title: str,
    y_label: str,
    color: str,
) -> None:
    """Create and save an individual time-series graph."""
    figure, axis = plt.subplots(figsize=(8, 5))
    try:
        _draw_series(axis, history, column, title, y_label, color)
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def _save_combined_plot(history: pd.DataFrame, output_path: Path) -> None:
    """Save a readable 2-by-2 figure containing all primary time series."""
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    series = (
        ("burning_count", "Burning Trees vs Time", "Burning Trees", "#e76f51"),
        ("burned_count", "Burned Trees vs Time", "Burned Trees", "#343a40"),
        ("healthy_count", "Healthy Trees vs Time", "Healthy Trees", "#2a9d8f"),
        ("burned_percentage", "Burned Percentage vs Time", "Burned (%)", "#6a4c93"),
    )
    try:
        for axis, (column, title, label, color) in zip(axes.flat, series):
            _draw_series(axis, history, column, title, label, color)
        figure.suptitle("Forest Fire Simulation Analysis", fontsize=15, y=1.02)
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def analyze_simulation(
    result: SimulationResult,
    output_dir: Union[str, Path] = config.RESULTS_DIR,
) -> AnalysisReport:
    """Validate a run, export its history and summary, and save scientific plots."""
    history = results_to_dataframe(result)
    summary = summarize_simulation(result, history)
    results_directory = Path(output_dir)
    results_directory.mkdir(parents=True, exist_ok=True)

    output_files = {
        "history_csv": results_directory / "fire_simulation_history.csv",
        "summary_csv": results_directory / "fire_simulation_summary.csv",
        "burning_plot": results_directory / "burning_trees_vs_time.png",
        "burned_plot": results_directory / "burned_trees_vs_time.png",
        "healthy_plot": results_directory / "healthy_trees_vs_time.png",
        "percentage_plot": results_directory / "burned_percentage_vs_time.png",
        "combined_plot": results_directory / "fire_simulation_analysis.png",
    }
    history.to_csv(output_files["history_csv"], index=False)
    pd.DataFrame([summary]).to_csv(output_files["summary_csv"], index=False)

    _save_single_plot(
        history,
        output_files["burning_plot"],
        "burning_count",
        "Burning Trees vs Time",
        "Number of Burning Trees",
        "#e76f51",
    )
    _save_single_plot(
        history,
        output_files["burned_plot"],
        "burned_count",
        "Burned Trees vs Time",
        "Cumulative Burned Trees",
        "#343a40",
    )
    _save_single_plot(
        history,
        output_files["healthy_plot"],
        "healthy_count",
        "Healthy Trees vs Time",
        "Number of Healthy Trees",
        "#2a9d8f",
    )
    _save_single_plot(
        history,
        output_files["percentage_plot"],
        "burned_percentage",
        "Burned Percentage vs Time",
        "Burned Trees (%)",
        "#6a4c93",
    )
    _save_combined_plot(history, output_files["combined_plot"])
    return AnalysisReport(
        history=history,
        summary=summary,
        output_files=output_files,
    )


def print_analysis_summary(summary: Dict[str, SummaryValue]) -> None:
    """Print the key final metrics in a concise, readable block."""
    print("\nSimulation Analysis")
    print("-------------------")
    print(f"Total trees: {summary['total_trees']}")
    print(f"Total burned: {summary['total_burned']}")
    print(f"Total surviving: {summary['total_surviving']}")
    print(f"Burn percentage: {summary['burned_percentage']:.2f}%")
    print(f"Maximum burning at once: {summary['maximum_burning_at_once']}")
    print(f"Total simulation steps: {summary['total_steps']}")
    print(f"Termination reason: {summary['termination_reason']}")
    print(f"Environment: {summary['environment_mode']}")
    if summary["environment_mode"] == "REAL_WORLD":
        print(f"Location: {summary['location_name']}")
        print(
            f"Coordinates: {summary['latitude']:.5f}, "
            f"{summary['longitude']:.5f}"
        )
    print(
        f"Wind direction: {summary['wind_direction']:g} degrees "
        f"(strength {summary['wind_strength']:.2f})"
    )
    print(f"Random seed: {summary['random_seed']}")
