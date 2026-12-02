# Geographic Sample Data

`sample/mount_hood_demo.csv` contains a small, regularly spaced elevation
sample near Government Camp in the Mount Hood National Forest, Oregon
(centered near 45.304° N, 121.754° W). Elevation values were queried from the
United States Geological Survey (USGS) Elevation Point Query Service (EPQS),
which serves public 3D Elevation Program (3DEP) data.

The sample is a 9-by-9 grid covering roughly 400 m by 400 m. It contains
latitude, longitude, elevation in meters, and the source raster identifier
and reported resolution returned by EPQS. It is bundled so real-terrain mode
works offline after installation.

Source:

- USGS EPQS: <https://epqs.nationalmap.gov/>
- USGS The National Map / 3DEP: <https://www.usgs.gov/3d-elevation-program>

U.S. federal government data are generally in the public domain. USGS
requests appropriate credit; cite "U.S. Geological Survey, 3D Elevation
Program (3DEP), retrieved through the Elevation Point Query Service" when
reusing the sample. The included `prepare_real_world_data.py` script can
refresh or create another compact grid; it requires internet only while
preparing that data, not while running the simulation.

The sample contains elevation only. It does not contain a land-cover or
individual-tree survey. Tree locations, tree heights, vegetation density,
fire states, flames, smoke, and wind settings are simulation assumptions.
