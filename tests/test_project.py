"""Focused tests for forest generation, simulation, visualization, and analysis."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import config
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import HISTORY_COLUMNS, analyze_simulation, results_to_dataframe
from environment import RealWorldEnvironment, SyntheticEnvironment
from fire_simulation import FireSimulation, run_simulation
import prepare_real_world_data
from forest import (
    BURNED,
    BURNING,
    HEALTHY,
    _interpolate_heights,
    create_forest,
)
import main
from visualization import (
    _set_camera_preset,
    create_3d_scene,
    create_animation,
    run_animation,
    update_scene,
)


class ForestGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forest = create_forest()

    def test_seeded_forest_geometry_and_tree_data(self):
        forest_again = create_forest()
        np.testing.assert_array_equal(self.forest.trees, forest_again.trees)
        np.testing.assert_array_equal(
            self.forest.terrain_height,
            forest_again.terrain_height,
        )

        locations = np.column_stack(
            (self.forest.trees["x"], self.forest.trees["y"])
        )
        differences = locations[:, np.newaxis, :] - locations[np.newaxis, :, :]
        distances = np.linalg.norm(differences, axis=2)
        upper_triangle = distances[np.triu_indices(len(locations), k=1)]
        self.assertTrue(np.all(upper_triangle >= 4.0))

        axis = np.linspace(0.0, self.forest.forest_size, 101)
        interpolated = _interpolate_heights(
            self.forest.trees["x"],
            self.forest.trees["y"],
            axis,
            self.forest.terrain_height,
        )
        np.testing.assert_allclose(self.forest.trees["z"], interpolated)
        self.assertTrue(np.all(self.forest.trees["height"] >= 8.0))
        self.assertTrue(np.all(self.forest.trees["height"] < 18.0))
        self.assertTrue(np.all(self.forest.trees["state"] == HEALTHY))
        self.assertGreater(float(np.ptp(self.forest.terrain_height)), 0.0)

    def test_invalid_forest_settings_raise_clear_errors(self):
        invalid_settings = (
            ({"num_trees": -1}, "NUM_TREES"),
            ({"random_seed": -1}, "RANDOM_SEED"),
            ({"min_tree_spacing": -1.0}, "MIN_TREE_SPACING"),
        )
        for settings, message in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, message):
                    create_forest(**settings)


class FireSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forest = create_forest()

    @staticmethod
    def small_forest():
        forest = create_forest(
            num_trees=3,
            forest_size=20.0,
            random_seed=7,
            min_tree_spacing=0.0,
            terrain_resolution=9,
            terrain_noise_grid_size=3,
        )
        forest.trees["x"] = [10.0, 10.1, 15.0]
        forest.trees["y"] = [10.0, 10.0, 10.0]
        forest.trees["z"] = [8.0, 8.0, 8.0]
        return forest

    def test_initial_ignition_transitions_and_irreversible_burned_state(self):
        forest = self.small_forest()
        simulation = FireSimulation(
            forest,
            base_spread_probability=1.0,
            max_spread_distance=1.0,
            burning_duration=1,
            wind_strength=0.0,
            initial_fire_tree=0,
            random_seed=42,
        )
        self.assertEqual(np.count_nonzero(simulation.trees["state"] == BURNING), 1)
        self.assertEqual(simulation.trees["state"][0], BURNING)

        first_step = simulation.step()
        self.assertEqual(simulation.trees["state"][0], BURNED)
        self.assertEqual(simulation.trees["state"][1], BURNING)
        self.assertEqual(first_step["burning_count"], 1)

        simulation.step()
        self.assertEqual(simulation.trees["state"][0], BURNED)
        self.assertEqual(simulation.trees["state"][1], BURNED)
        self.assertEqual(simulation.trees["state"][2], HEALTHY)
        simulation.step()
        self.assertTrue(np.all(simulation.trees["state"][[0, 1]] == BURNED))

    def test_probability_uses_3d_distance_and_directional_wind(self):
        forest = self.small_forest()
        forest.trees["x"] = [10.0, 12.0, 8.0]
        forest.trees["y"] = [10.0, 10.0, 10.0]
        forest.trees["z"] = [8.0, 8.0, 8.0]
        windy = FireSimulation(
            forest,
            base_spread_probability=0.5,
            max_spread_distance=5.0,
            wind_direction=0.0,
            wind_strength=1.0,
            initial_fire_tree=0,
        )
        east, west = windy.calculate_spread_probabilities(
            0,
            np.array([1, 2], dtype=np.intp),
        )
        self.assertGreater(east, west)
        self.assertAlmostEqual(east, 0.6)
        self.assertAlmostEqual(west, 0.0)
        self.assertTrue(0.0 <= east <= 1.0)
        self.assertTrue(0.0 <= west <= 1.0)

        calm = FireSimulation(
            forest,
            base_spread_probability=0.5,
            max_spread_distance=5.0,
            wind_direction=0.0,
            wind_strength=0.0,
            initial_fire_tree=0,
        )
        calm_probabilities = calm.calculate_spread_probabilities(
            0,
            np.array([1, 2], dtype=np.intp),
        )
        self.assertAlmostEqual(calm_probabilities[0], calm_probabilities[1])

        forest.trees["x"][2] = 15.0
        at_distance_limit = FireSimulation(
            forest,
            max_spread_distance=5.0,
            initial_fire_tree=0,
        )
        self.assertEqual(
            at_distance_limit.calculate_spread_probabilities(
                0,
                np.array([2], dtype=np.intp),
            )[0],
            0.0,
        )

        forest.trees["z"][1] = 14.0
        vertical_distance = FireSimulation(
            forest,
            max_spread_distance=5.0,
            initial_fire_tree=0,
        )
        vertical_probability = vertical_distance.calculate_spread_probabilities(
            0,
            np.array([1], dtype=np.intp),
        )[0]
        self.assertEqual(vertical_probability, 0.0)

    def test_weather_profile_modulates_probability_and_is_fixed(self):
        forest = self.small_forest()
        weather_profile = {"temp": 30.0, "RH": 40.0, "wind": 6.0, "rain": 0.2}
        simulation = FireSimulation(
            forest,
            base_spread_probability=0.5,
            max_spread_distance=1.0,
            wind_strength=0.0,
            initial_fire_tree=0,
            weather_profile=weather_profile,
        )
        probability = simulation.calculate_spread_probabilities(
            0,
            np.array([1], dtype=np.intp),
        )[0]
        self.assertAlmostEqual(probability, 0.45 * 1.21)

        weather_profile["temp"] = 100.0
        self.assertAlmostEqual(
            simulation.calculate_spread_probabilities(
                0,
                np.array([1], dtype=np.intp),
            )[0],
            probability,
        )

    def test_missing_weather_profile_preserves_existing_probability(self):
        simulation = FireSimulation(
            self.small_forest(),
            base_spread_probability=0.5,
            max_spread_distance=1.0,
            wind_strength=0.0,
            initial_fire_tree=0,
        )
        probability = simulation.calculate_spread_probabilities(
            0,
            np.array([1], dtype=np.intp),
        )[0]
        self.assertAlmostEqual(probability, 0.45)

    def test_reproducibility_termination_and_step_limit(self):
        first = run_simulation(self.forest, random_seed=42)
        second = run_simulation(self.forest, random_seed=42)
        different_seed = run_simulation(self.forest, random_seed=43)
        np.testing.assert_array_equal(first.final_trees, second.final_trees)
        self.assertEqual(first.statistics, second.statistics)
        self.assertFalse(np.array_equal(first.final_trees, different_seed.final_trees))
        self.assertEqual(first.termination_reason, "FIRE_EXTINGUISHED")
        self.assertGreater(first.num_steps, 0)

        limited = FireSimulation(
            self.small_forest(),
            base_spread_probability=0.0,
            burning_duration=10,
            max_steps=1,
        ).run()
        self.assertEqual(limited.num_steps, 1)
        self.assertEqual(limited.termination_reason, "MAX_STEPS_REACHED")

    def test_reset_restores_initial_state_and_random_sequence(self):
        forest = self.small_forest()
        simulation = FireSimulation(
            forest,
            base_spread_probability=1.0,
            max_spread_distance=1.0,
            burning_duration=1,
            wind_strength=0.0,
            random_seed=42,
        )
        initial_states = simulation.trees["state"].copy()
        simulation.step()
        simulation.reset()
        self.assertEqual(simulation.step_count, 0)
        np.testing.assert_array_equal(simulation.trees["state"], initial_states)
        replay = simulation.step()
        comparison = FireSimulation(
            forest,
            base_spread_probability=1.0,
            max_spread_distance=1.0,
            burning_duration=1,
            wind_strength=0.0,
            random_seed=42,
        ).step()
        self.assertEqual(replay, comparison)

    def test_invalid_simulation_settings_raise_clear_errors(self):
        invalid_settings = (
            ({"base_spread_probability": 1.1}, "BASE_SPREAD_PROBABILITY"),
            ({"wind_direction": 360.0}, "WIND_DIRECTION"),
            ({"wind_strength": -0.1}, "WIND_STRENGTH"),
            ({"burning_duration": 0}, "BURNING_DURATION"),
            ({"initial_fire_tree": len(self.forest.trees)}, "INITIAL_FIRE_TREE"),
            ({"random_seed": -1}, "RANDOM_SEED"),
            ({"max_steps": 0}, "MAX_STEPS"),
        )
        for settings, message in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, message):
                    FireSimulation(self.forest, **settings)


class EnvironmentTests(unittest.TestCase):
    def test_environment_chooser_uses_the_configured_mode_headlessly(self):
        from visualization import select_environment_mode

        self.assertEqual(select_environment_mode("REAL_WORLD"), "REAL_WORLD")

    def test_synthetic_environment_uses_the_shared_reproducible_model(self):
        first = SyntheticEnvironment().generate()
        second = SyntheticEnvironment().generate()
        self.assertEqual(first.environment_mode, "SYNTHETIC")
        np.testing.assert_array_equal(first.trees, second.trees)
        result = FireSimulation(first, random_seed=42).run()
        self.assertEqual(result.environment_mode, "SYNTHETIC")

    def test_real_world_sample_coordinates_and_fire_engine(self):
        first = RealWorldEnvironment().generate()
        second = RealWorldEnvironment().generate()
        self.assertEqual(first.environment_mode, "REAL_WORLD")
        self.assertEqual(first.location_name, second.location_name)
        np.testing.assert_array_equal(first.trees, second.trees)
        np.testing.assert_array_equal(first.terrain_height, second.terrain_height)
        self.assertEqual(len(first.trees), config.NUM_TREES)
        self.assertEqual(first.terrain_height.shape, (9, 9))
        self.assertTrue(np.all(np.isfinite(first.terrain_height)))
        self.assertTrue(np.all(first.tree_latitude >= 45.0))
        self.assertTrue(np.all(first.tree_latitude <= 46.0))
        self.assertTrue(np.all(first.tree_longitude <= -121.0))
        self.assertGreater(float(np.ptp(first.terrain_height)), 0.0)
        longitude_origin = float(first.geographic_bounds[2])
        latitude_origin = float(first.geographic_bounds[0])
        expected_x = 6_371_008.8 * np.cos(np.radians(first.latitude)) * np.radians(
            first.tree_longitude - longitude_origin
        )
        expected_y = 6_371_008.8 * np.radians(
            first.tree_latitude - latitude_origin
        )
        np.testing.assert_allclose(first.trees["x"], expected_x, atol=1e-6)
        np.testing.assert_allclose(first.trees["y"], expected_y, atol=1e-6)

        result = FireSimulation(first, random_seed=42).run()
        repeated_result = FireSimulation(second, random_seed=42).run()
        self.assertEqual(result.environment_mode, "REAL_WORLD")
        self.assertEqual(result.statistics, repeated_result.statistics)
        np.testing.assert_array_equal(result.final_trees, repeated_result.final_trees)
        with tempfile.TemporaryDirectory() as temporary_directory:
            report = analyze_simulation(result, output_dir=temporary_directory)
        self.assertEqual(report.summary["environment_mode"], "REAL_WORLD")
        self.assertEqual(report.summary["location_name"], first.location_name)
        self.assertIn("USGS 3DEP", report.summary["data_source"])

    def test_missing_real_world_dataset_fails_clearly(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.csv"
            with self.assertRaisesRegex(FileNotFoundError, "Real-world elevation data"):
                RealWorldEnvironment(dataset_path=missing_path).generate()


class VisualizationAndAnalysisTests(unittest.TestCase):
    @staticmethod
    def small_forest():
        forest = FireSimulationTests.small_forest()
        forest.trees["x"] = [10.0, 10.1, 15.0]
        return forest

    def test_animation_advances_live_simulation_and_renders_final_state(self):
        forest = self.small_forest()
        simulation = FireSimulation(
            forest,
            base_spread_probability=1.0,
            max_spread_distance=1.0,
            burning_duration=1,
            wind_strength=0.0,
            initial_fire_tree=0,
            random_seed=42,
        )
        with self.assertRaisesRegex(ValueError, "interval_ms"):
            create_animation(forest, simulation, interval_ms=0)
        animation = create_animation(forest, simulation, interval_ms=100)
        try:
            animation._func(0)
            self.assertEqual(simulation.step_count, 0)
            animation._func(1)
            animation._fig.canvas.draw()
            self.assertEqual(simulation.step_count, 1)
            self.assertEqual(simulation.trees["state"][1], BURNING)
            animation._func(2)
            animation._fig.canvas.draw()
            self.assertEqual(simulation.step_count, 2)
            self.assertEqual(simulation.trees["state"][1], BURNED)
            self.assertIn(
                "SIMULATION COMPLETE",
                animation._fig.axes[1].texts[-1].get_text(),
            )
        finally:
            plt.close(animation._fig)

    def test_run_animation_renders_and_closes_headlessly(self):
        forest = self.small_forest()
        simulation = FireSimulation(
            forest,
            base_spread_probability=1.0,
            max_spread_distance=1.0,
            burning_duration=1,
            wind_strength=0.0,
            initial_fire_tree=0,
            random_seed=42,
        )
        figures_before = set(plt.get_fignums())
        animation = run_animation(forest, simulation, interval_ms=100)
        self.assertEqual(simulation.step_count, 2)
        self.assertEqual(simulation.trees["state"][0], BURNED)
        self.assertEqual(simulation.trees["state"][1], BURNED)
        self.assertIsNone(animation)
        self.assertEqual(set(plt.get_fignums()), figures_before)

    def test_scene_controls_smoke_and_camera_presets(self):
        forest = self.small_forest()
        simulation = FireSimulation(
            forest,
            max_spread_distance=1.0,
            initial_fire_tree=0,
        )
        scene = create_3d_scene(
            forest,
            trees=simulation.trees,
            show_controls=True,
        )
        try:
            self.assertEqual(len(scene.buttons), 7)
            self.assertEqual(len(scene.tree_artists.smoke.get_sizes()), 5)
            self.assertEqual(len(scene.tree_artists.flame_glow.get_sizes()), 1)
            self.assertEqual(len(scene.tree_artists.middle_flames.get_sizes()), 1)
            smoke_colors = scene.tree_artists.smoke.get_facecolors()
            self.assertGreater(float(np.mean(smoke_colors[:, :3])), 0.65)
            self.assertGreater(float(np.ptp(smoke_colors[:, 3])), 0.2)
            self.assertFalse(scene.axes.axison)
            self.assertGreaterEqual(
                scene.axes.get_position(original=True).width,
                0.575,
            )
            self.assertAlmostEqual(scene.sidebar.get_position().x0, 0.58)
            self.assertGreater(scene.sidebar.get_position().width, 0.40)
            self.assertLessEqual(
                scene.axes.get_position().x1,
                scene.sidebar.get_position().x0,
            )
            self.assertIn("SPACE Pause", scene.keyboard_guide.get_text())
            self.assertIn("BURNING", scene.metric_displays["burning"].get_text())
            for button in scene.buttons.values():
                bounds = button.ax.get_position()
                self.assertGreaterEqual(bounds.x0, scene.sidebar.get_position().x0)
                self.assertLessEqual(bounds.x1, scene.sidebar.get_position().x1)
                self.assertGreaterEqual(bounds.y0, 0.0)
                self.assertLessEqual(bounds.y1, 1.0)
            initial_flame_sizes = scene.tree_artists.outer_flames.get_sizes().copy()
            initial_artist_count = len(scene.axes.collections)
            initial_states = simulation.trees["state"].copy()
            update_scene(
                scene,
                simulation.trees,
                step=1,
                frame=4,
                wind_direction=90.0,
                wind_strength=1.0,
            )
            self.assertFalse(
                np.array_equal(
                    initial_flame_sizes,
                    scene.tree_artists.outer_flames.get_sizes(),
                )
            )
            self.assertGreater(
                float(np.mean(scene.tree_artists.smoke._offsets3d[1])),
                float(simulation.trees["y"][0]),
            )
            self.assertEqual(len(scene.axes.collections), initial_artist_count)
            np.testing.assert_array_equal(
                simulation.trees["state"],
                initial_states,
            )
            self.assertIn("WIND  ↑ N  ·  90°", scene.wind_display.get_text())
            _set_camera_preset(scene, simulation, "top")
            self.assertEqual(scene.axes.elev, 90)
            _set_camera_preset(scene, simulation, "side")
            self.assertEqual(scene.axes.elev, 5)
            _set_camera_preset(scene, simulation, "follow")
            self.assertTrue(scene.follow_fire)
            _set_camera_preset(scene, simulation, "reset")
            self.assertFalse(scene.follow_fire)
            self.assertEqual(scene.axes.elev, 31)
        finally:
            plt.close(scene.figure)

    def test_main_static_and_animated_modes_export_the_same_run(self):
        reports = []
        with tempfile.TemporaryDirectory() as temporary_directory:
            for enabled in (False, True):
                output_directory = Path(temporary_directory) / str(enabled)
                with patch.object(config, "ENABLE_ANIMATION", enabled), \
                        patch.object(
                            config,
                            "RESULTS_DIR",
                            str(output_directory),
                        ), \
                        patch.object(main, "plot_forest") as static_plot, \
                        patch.object(
                            main,
                            "run_animation",
                        ) as animation_runner:
                    if enabled:
                        def drive_animation(forest, simulation, interval_ms):
                            animation = create_animation(
                                forest,
                                simulation,
                                interval_ms=interval_ms,
                            )
                            try:
                                for frame in animation.new_frame_seq():
                                    animation._func(frame)
                                    animation._fig.canvas.draw()
                            finally:
                                plt.close(animation._fig)

                        animation_runner.side_effect = drive_animation

                    report = main.main()
                    reports.append(report)

                    if enabled:
                        animation_runner.assert_called_once()
                        static_plot.assert_not_called()
                    else:
                        static_plot.assert_called_once()
                        animation_runner.assert_not_called()

                self.assertTrue(
                    (output_directory / "fire_simulation_history.csv").is_file()
                )
                self.assertTrue(
                    (output_directory / "fire_simulation_analysis.png").is_file()
                )

        pd.testing.assert_frame_equal(reports[0].history, reports[1].history)
        self.assertEqual(reports[0].summary, reports[1].summary)

    def test_main_runs_real_world_mode_through_exports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            with patch.object(config, "ENABLE_ANIMATION", False), \
                    patch.object(
                        config,
                        "RESULTS_DIR",
                        str(output_directory),
                    ), \
                    patch.object(main, "plot_forest"):
                report = main.main("REAL_WORLD")

            self.assertEqual(report.summary["environment_mode"], "REAL_WORLD")
            self.assertEqual(
                report.summary["location_name"],
                "Mount Hood National Forest, near Government Camp, Oregon",
            )
            self.assertEqual(list(report.history.columns), HISTORY_COLUMNS)
            self.assertEqual(report.summary["total_burned"], 12)
            self.assertEqual(report.summary["maximum_burning_at_once"], 7)
            self.assertEqual(report.summary["total_steps"], 19)
            self.assertEqual(report.summary["termination_reason"], "FIRE_EXTINGUISHED")
            summary_csv = pd.read_csv(
                output_directory / "fire_simulation_summary.csv"
            )
            self.assertEqual(summary_csv.loc[0, "environment_mode"], "REAL_WORLD")
            self.assertTrue(
                summary_csv.loc[0, "data_source"].startswith("USGS 3DEP"),
            )

    def test_analysis_history_summary_and_exports(self):
        result = run_simulation(create_forest(), random_seed=42)
        history = results_to_dataframe(result)
        self.assertEqual(list(history.columns), HISTORY_COLUMNS)
        self.assertEqual(int(history.iloc[0]["step"]), 0)
        self.assertEqual(int(history.iloc[-1]["step"]), result.num_steps)
        self.assertTrue(
            np.all(
                history[
                    ["healthy_count", "burning_count", "burned_count"]
                ].sum(axis=1)
                == len(result.final_trees)
            )
        )
        np.testing.assert_allclose(
            history["burned_percentage"],
            100.0 * history["burned_count"] / len(result.final_trees),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            report = analyze_simulation(result, output_dir=temporary_directory)
            self.assertEqual(report.summary["total_trees"], len(result.final_trees))
            self.assertEqual(
                report.summary["total_burned"],
                int(history.iloc[-1]["burned_count"]),
            )
            self.assertEqual(
                report.summary["maximum_burning_at_once"],
                int(history["burning_count"].max()),
            )
            self.assertEqual(
                report.summary["termination_reason"],
                result.termination_reason,
            )
            self.assertEqual(len(report.output_files), 7)
            self.assertTrue(
                all(path.is_file() and path.stat().st_size > 0
                    for path in report.output_files.values())
            )
            exported_history = pd.read_csv(
                Path(temporary_directory) / "fire_simulation_history.csv"
            )
            self.assertEqual(list(exported_history.columns), HISTORY_COLUMNS)


class RealWorldDataPreparationTests(unittest.TestCase):
    def test_preparation_writes_an_offline_grid_without_network_access(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "elevation.csv"
            with patch.object(
                prepare_real_world_data,
                "_fetch_elevation",
                return_value=(1200.0, "10968", 0.00003),
            ) as fetch_elevation:
                point_count = prepare_real_world_data.prepare_sample(
                    45.0,
                    -121.0,
                    100.0,
                    3,
                    output_path,
                )

            self.assertEqual(point_count, 9)
            self.assertEqual(fetch_elevation.call_count, 9)
            prepared_forest = RealWorldEnvironment(
                dataset_path=output_path,
                num_trees=10,
                min_tree_spacing=0.0,
            ).generate()
            self.assertEqual(len(prepared_forest.trees), 10)
            np.testing.assert_array_equal(
                prepared_forest.terrain_height,
                np.full((3, 3), 1200.0),
            )

    def test_preparation_rejects_invalid_settings_before_fetching(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "elevation.csv"
            with patch.object(prepare_real_world_data, "_fetch_elevation") as fetch:
                with self.assertRaisesRegex(ValueError, "Latitude"):
                    prepare_real_world_data.prepare_sample(
                        float("nan"),
                        -121.0,
                        100.0,
                        3,
                        output_path,
                    )
            fetch.assert_not_called()


class WeatherIntegrationTests(unittest.TestCase):
    def test_weather_loader_selects_row_zero_and_only_required_columns(self):
        weather_data = pd.DataFrame(
            {
                "temp": [8.2, 20.0],
                "RH": [51, 40],
                "wind": [6.7, 4.0],
                "rain": [0.0, 0.2],
                "area": [0.0, 1.0],
            }
        )
        with patch.object(main.pd, "read_csv", return_value=weather_data) as reader:
            profile = main._load_weather_profile()

        reader.assert_called_once_with(
            main.WEATHER_DATASET_PATH,
            usecols=["temp", "RH", "wind", "rain"],
        )
        self.assertEqual(
            profile,
            {"temp": 8.2, "RH": 51.0, "wind": 6.7, "rain": 0.0},
        )

    def test_main_prints_and_passes_weather_profile(self):
        weather_profile = {
            "temp": 30.0,
            "RH": 40.0,
            "wind": 6.0,
            "rain": 0.2,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(config, "ENABLE_ANIMATION", False), \
                    patch.object(config, "RESULTS_DIR", temporary_directory), \
                    patch.object(
                        main,
                        "_load_weather_profile",
                        return_value=weather_profile,
                    ), \
                    patch.object(
                        main,
                        "FireSimulation",
                        wraps=FireSimulation,
                    ) as factory, \
                    patch.object(main, "plot_forest"), \
                    patch("builtins.print") as printed:
                main.main("SYNTHETIC")

        self.assertEqual(factory.call_args.kwargs["weather_profile"], weather_profile)
        printed.assert_any_call(
            "Weather profile (CSV row 0): temp=30, RH=40, wind=6, rain=0.2"
        )


if __name__ == "__main__":
    unittest.main()
