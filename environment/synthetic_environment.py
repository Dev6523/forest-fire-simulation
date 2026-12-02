"""Procedural terrain and tree environment."""

import config
from forest import ForestData, create_forest


class SyntheticEnvironment:
    """Build the existing reproducible forest from project configuration."""

    def generate(self) -> ForestData:
        """Create a synthetic ForestData instance using the shared model format."""
        return create_forest(
            num_trees=config.NUM_TREES,
            forest_size=config.FOREST_SIZE,
            random_seed=config.RANDOM_SEED,
            min_tree_spacing=config.MIN_TREE_SPACING,
            min_tree_height=config.MIN_TREE_HEIGHT,
            max_tree_height=config.MAX_TREE_HEIGHT,
            terrain_resolution=config.TERRAIN_RESOLUTION,
            terrain_base_elevation=config.TERRAIN_BASE_ELEVATION,
            terrain_wave_amplitude=config.TERRAIN_WAVE_AMPLITUDE,
            terrain_noise_amplitude=config.TERRAIN_NOISE_AMPLITUDE,
            terrain_noise_grid_size=config.TERRAIN_NOISE_GRID_SIZE,
        )
