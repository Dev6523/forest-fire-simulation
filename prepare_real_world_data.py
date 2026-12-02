"""Download a small elevation grid from the USGS EPQS for offline use."""

import argparse
import csv
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

EARTH_RADIUS_METERS = 6_371_008.8
EPQS_URL = "https://epqs.nationalmap.gov/v1/json"
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "sample" / "mount_hood_demo.csv"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a compact, offline terrain sample from the public USGS "
            "Elevation Point Query Service."
        )
    )
    parser.add_argument("--latitude", type=float, default=45.304)
    parser.add_argument("--longitude", type=float, default=-121.754)
    parser.add_argument("--half-width-m", type=float, default=200.0)
    parser.add_argument("--grid-points", type=int, default=9)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _fetch_elevation(latitude: float, longitude: float) -> tuple[float, str, float]:
    query = urlencode(
        {
            "x": f"{longitude:.8f}",
            "y": f"{latitude:.8f}",
            "units": "Meters",
            "output": "json",
        }
    )
    request = Request(
        f"{EPQS_URL}?{query}",
        headers={"User-Agent": "EducationalForestFireSimulation/1.0"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            break
        except (URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)

    try:
        value = float(payload["value"])
        raster_id = str(payload.get("rasterId", ""))
        resolution = float(payload.get("resolution", 0.0))
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"USGS EPQS returned an invalid response for "
            f"{latitude:.6f}, {longitude:.6f}."
        ) from error
    if not math.isfinite(value) or value <= -100_000:
        raise ValueError(
            f"USGS EPQS returned no elevation for {latitude:.6f}, {longitude:.6f}."
        )
    if not math.isfinite(resolution):
        raise ValueError(
            f"USGS EPQS returned invalid resolution for "
            f"{latitude:.6f}, {longitude:.6f}."
        )
    return value, raster_id, resolution


def prepare_sample(
    latitude: float,
    longitude: float,
    half_width_m: float,
    grid_points: int,
    output_path: Path,
) -> int:
    """Fetch a square grid and save geographic coordinates with elevations."""
    if (
        isinstance(latitude, bool)
        or not isinstance(latitude, (int, float))
        or not math.isfinite(latitude)
        or not -90.0 <= latitude <= 90.0
    ):
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if (
        isinstance(longitude, bool)
        or not isinstance(longitude, (int, float))
        or not math.isfinite(longitude)
        or not -180.0 <= longitude <= 180.0
    ):
        raise ValueError("Longitude must be between -180 and 180 degrees.")
    if (
        isinstance(half_width_m, bool)
        or not isinstance(half_width_m, (int, float))
        or not math.isfinite(half_width_m)
        or half_width_m <= 0.0
    ):
        raise ValueError("half_width_m must be a positive finite number.")
    if (
        isinstance(grid_points, bool)
        or not isinstance(grid_points, int)
        or not 3 <= grid_points <= 21
    ):
        raise ValueError("grid_points must be an integer from 3 through 21.")
    if abs(latitude) >= 89.0:
        raise ValueError("The local coordinate approximation is unsuitable here.")

    offsets = [
        -half_width_m + 2.0 * half_width_m * index / (grid_points - 1)
        for index in range(grid_points)
    ]
    coordinates = []
    for northing in offsets:
        point_latitude = latitude + math.degrees(
            northing / EARTH_RADIUS_METERS
        )
        for easting in offsets:
            point_longitude = longitude + math.degrees(
                easting
                / (EARTH_RADIUS_METERS * math.cos(math.radians(latitude)))
            )
            coordinates.append((point_latitude, point_longitude))

    def fetch_point(coordinate: tuple[float, float]):
        point_latitude, point_longitude = coordinate
        try:
            elevation, raster_id, resolution = _fetch_elevation(
                point_latitude,
                point_longitude,
            )
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(
                "Could not retrieve USGS elevation at "
                f"{point_latitude:.6f}, {point_longitude:.6f}: {error}"
            ) from error
        time.sleep(0.1)
        return (
            point_latitude,
            point_longitude,
            elevation,
            raster_id,
            resolution,
        )

    print(f"Querying {len(coordinates)} elevation points from USGS EPQS...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(fetch_point, coordinates))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            (
                "latitude",
                "longitude",
                "elevation_m",
                "raster_id",
                "source_resolution_degrees",
            )
        )
        writer.writerows(
            (
                f"{point_latitude:.8f}",
                f"{point_longitude:.8f}",
                f"{elevation:.3f}",
                raster_id,
                f"{resolution:.12g}",
            )
            for (
                point_latitude,
                point_longitude,
                elevation,
                raster_id,
                resolution,
            ) in rows
        )
    return len(rows)


def main() -> None:
    args = _arguments()
    try:
        count = prepare_sample(
            args.latitude,
            args.longitude,
            args.half_width_m,
            args.grid_points,
            args.output,
        )
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"Data preparation failed: {error}") from error
    print(f"Saved {count} USGS elevation samples to {args.output}")
    print("The resulting CSV can be used offline.")


if __name__ == "__main__":
    main()
