"""User-adjustable settings for the forest and fire-spread models."""

# Forest size and tree population.
NUM_TREES = 300
FOREST_SIZE = 100.0
MIN_TREE_SPACING = 4.0
MIN_TREE_HEIGHT = 8.0
MAX_TREE_HEIGHT = 18.0
RANDOM_SEED = 42

# Selectable environment: SYNTHETIC or REAL_WORLD.
ENVIRONMENT_MODE = "SYNTHETIC"
SHOW_START_SCREEN = True
REAL_WORLD_DATASET = "data/sample/mount_hood_demo.csv"

# Terrain appearance and sampling.
TERRAIN_RESOLUTION = 101
TERRAIN_BASE_ELEVATION = 8.0
TERRAIN_WAVE_AMPLITUDE = 2.0
TERRAIN_NOISE_AMPLITUDE = 0.45
TERRAIN_NOISE_GRID_SIZE = 12

# Discrete fire-spread model.
BASE_SPREAD_PROBABILITY = 0.5
MAX_SPREAD_DISTANCE = 8.0
BURNING_DURATION = 3
# Real-world trees cover a larger area than the synthetic forest population.
REAL_WORLD_MAX_SPREAD_DISTANCE = 30.0
REAL_WORLD_BURNING_DURATION = 7
# Direction the wind carries fire toward: 0° is east, 90° is north.
WIND_DIRECTION = 0.0
# Relative wind influence, where 0 disables direction and 1 is strongest.
WIND_STRENGTH = 0.5
INITIAL_FIRE_TREE = None
MAX_STEPS = 100
ENABLE_ANIMATION = True
ANIMATION_INTERVAL_MS = 250
FULL_SCREEN = True
RESULTS_DIR = "results"
