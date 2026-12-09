# 3D Forest Fire Spread Simulation

## Project overview

This educational Scientific Computing with Python project compares two
environment choices in one model:

- **Synthetic forest:** reproducible, gently uneven procedural terrain.
- **Real-world terrain:** a bundled, offline USGS elevation sample near
  Government Camp in Oregon, with a reproducibly generated simulated forest
  placed over the terrain.

Both choices use the same tree data structure and fire-spread simulation.
NumPy performs the numerical calculations, Matplotlib draws the 3D scene and
live animation, and Pandas validates and exports the simulation results. The
project does not use AI, machine learning, or a game engine. It is an
educational model, not a wildfire forecasting or safety tool.

## Project structure

```text
forest fire simulation/
├── main.py
├── config.py
├── forest.py
├── fire_simulation.py
├── visualization.py
├── analysis.py
├── environment/
│   ├── synthetic_environment.py
│   └── real_world_environment.py
├── data/
│   ├── README.md
│   └── sample/mount_hood_demo.csv
├── prepare_real_world_data.py
├── requirements.txt
├── tests/test_project.py
└── results/                 # Generated output; ignored by Git
```

## Install and run

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

On macOS or Linux, activate the environment with
`source .venv/bin/activate`.

The start screen lets you select **Synthetic Forest** or **Real-World Terrain**.
The default selection is controlled by `ENVIRONMENT_MODE` in `config.py`.
When no interactive Matplotlib window is available, the configured environment
is selected automatically. The real-world mode uses the bundled CSV and does
not need an internet connection.

The main program defaults to the live animation. Set `ENABLE_ANIMATION = False`
in `config.py` to run the simulation and show its static final state instead.
Both modes automatically export the same scientific analysis.

Run the automated tests with:

```powershell
python -m unittest discover -s tests -v
```

## Environment data

The bundled `data/sample/mount_hood_demo.csv` contains a 9-by-9 elevation grid
covering approximately 400 m by 400 m near Government Camp, Mount Hood National
Forest, Oregon. Its elevation samples come from the U.S. Geological Survey
(USGS) 3D Elevation Program (3DEP), retrieved through the public Elevation
Point Query Service (EPQS). See [data/README.md](data/README.md) for attribution
and details.

The program converts latitude/longitude into local east/north meter
coordinates using an equirectangular approximation around the sample center.
This simple projection is intended only for small regions (up to 20 km across).
Elevation is bilinearly interpolated from the supplied grid for each tree's
ground position.

**Only the elevation terrain and the selected weather row are source data.**
Individual tree locations, tree heights, vegetation density, fire, flames,
and smoke remain simulated. The weather profile is read from row 0 of
`data/raw/forestfires.csv`.

The optional preparation script can create another local elevation grid. It
needs internet access only while querying USGS; the resulting CSV can then be
used offline:

```powershell
python prepare_real_world_data.py --latitude 45.304 --longitude -121.754 --half-width-m 200 --grid-points 9 --output data/sample/custom_elevation.csv
```

Set `REAL_WORLD_DATASET` in `config.py` to the project-relative path of the new
CSV. The file must contain a complete rectangular grid with the columns
`latitude`, `longitude`, and `elevation_m`.

## Fire model

Tree states follow one-way transitions:

```text
HEALTHY (0) -> BURNING (1) -> BURNED (2)
```

At each discrete step, trees that were already burning may ignite healthy
trees within the configured maximum **3D Euclidean distance**. A newly ignited
tree first spreads fire on the next step. Burning trees change to burned after
`BURNING_DURATION` steps; burned trees never ignite again.

For each eligible source/candidate pair, the model uses:

```text
distance_factor = max(0, 1 - distance_3d / MAX_SPREAD_DISTANCE)
wind_alignment = dot(wind_direction, horizontal_direction_to_candidate)
wind_factor = max(0, 1 + WIND_STRENGTH * wind_alignment)
weather_multiplier = clip(
    1 + 0.01*(temp - 20) - 0.005*(RH - 50)
      + 0.04*(wind - 4) - 0.1*rain,
    0.5,
    1.5
)

spread_probability = clip(
    BASE_SPREAD_PROBABILITY * distance_factor * wind_factor
      * weather_multiplier,
    0,
    1
)
```

The two wind direction vectors in the dot product are normalized. Alignment is
`+1` directly downwind, `0` perpendicular, and `-1` directly upwind. The
configured direction describes where the wind carries fire: `0°` East, `90°`
North, `180°` West, and `270°` South. A seeded NumPy random generator decides
whether each candidate ignites. The selected weather profile is fixed for the
entire run. Its multiplier is an experimental heuristic, not scientifically
calibrated; the model does not include atmospheric physics, fuel moisture,
slope-driven spread, or real-time weather updates.

## 3D visualization and controls

The application-style view uses a large axis-free 3D terrain viewport and a
compact dark dashboard. Smooth-shaded terrain, layered tree crowns, bright
flickering flames, rising wind-drifted smoke, and an animated wind indicator
are rendered with reusable Matplotlib artists. The dashboard shows live
metrics, status, controls, and a legend. Real-world mode labels elevation and
coordinates as real data and vegetation/fire as simulated. The view opens
full-screen when supported; the camera remains still unless the user changes
it.

Available controls in an interactive window:

| Action | Button | Keyboard |
| --- | --- | --- |
| Pause or resume | Pause | Space |
| Restart with the same seed | Restart | `R` |
| Top view | Top | `1` |
| Side view | Side | `2` |
| Isometric view | 3D | `3` |
| Follow active fire | Follow Fire | `F` |
| Reset camera | Reset Cam | `C` |
| Close the window | — | Escape |

The dashboard also shows these shortcuts. Use the mouse to rotate or zoom the
3D scene where the Matplotlib backend supports it. Flame flicker and smoke
motion are deterministic and separate from the fire model's random generator,
so they do not affect reproducibility.

## Configuration

Edit `config.py` to adjust the environment, tree count and spacing, terrain
generation, tree-height range, spread probability and distance, burning
duration, wind direction and strength, initial ignition, random seed, maximum
steps, animation, full-screen preference, and output directory.

The synthetic forest uses `MAX_SPREAD_DISTANCE` and `BURNING_DURATION`.
Real-world mode uses the separately configured
`REAL_WORLD_MAX_SPREAD_DISTANCE` (30 m) and
`REAL_WORLD_BURNING_DURATION` (7 steps) because its simulated trees are spread
over a larger terrain area. The base probability, wind, central initial
ignition, and maximum step limit remain shared.

## Analysis and generated output

The simulation records the initial state at step 0 and the actual tree counts
after each step. The analysis layer validates the history, creates a Pandas
DataFrame, calculates metrics from the final simulation state, exports CSV
files, and saves individual and combined Matplotlib plots. All output is
written to `results/`, created automatically:

- `fire_simulation_history.csv` — step, healthy, burning, and burned counts,
  plus burned percentage.
- `fire_simulation_summary.csv` — total trees, burned and surviving trees,
  burned percentage, maximum simultaneous burning, step count, termination
  reason, wind, seed, and environment metadata.
- `burning_trees_vs_time.png`
- `burned_trees_vs_time.png`
- `healthy_trees_vs_time.png`
- `burned_percentage_vs_time.png`
- `fire_simulation_analysis.png` — combined four-panel figure.

The simulation terminates with `FIRE_EXTINGUISHED` or `MAX_STEPS_REACHED`.
“Surviving” trees are those not in the `BURNED` state at termination; this
includes any trees still burning if the step limit is reached.

## Limitations

The fire model, procedural tree population, and weather settings are
simplifications for a college scientific-computing project. Real-world mode
uses real elevation only; it does not contain real vegetation, observed wind,
or real fire data. Results are not validated for real-world prediction and
must not be used for wildfire forecasting or safety decisions.
