"""Static and animated Matplotlib visualization of the 3D forest fire model."""

from dataclasses import dataclass
from textwrap import wrap
from typing import Any, Iterator, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LightSource, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import config
from fire_simulation import BURNED, BURNING, HEALTHY, FireSimulation
from forest import ForestData

Polygon = list[tuple[float, float, float]]
_TRUNK_SIDES = 8
_FOLIAGE_TIERS = 3

_TRUNK_PALETTE = np.array(
    [
        to_rgba("#795548"),
        to_rgba("#d04a24"),
        to_rgba("#292522"),
    ]
)
_FOLIAGE_PALETTE = np.array(
    [
        to_rgba("#2e8b3c"),
        to_rgba("#ed5b25", alpha=0.68),
        to_rgba("#302b28", alpha=0.0),
    ]
)


@dataclass
class TreeArtists:
    """Reusable tree, flame, and smoke artists."""

    trunks: Poly3DCollection
    foliage: Poly3DCollection
    flame_glow: Any
    outer_flames: Any
    middle_flames: Any
    inner_flames: Any
    smoke: Any


@dataclass
class ForestScene:
    """Figure, axes, HUD, controls, and artists reused during a run."""

    figure: plt.Figure
    axes: Any
    tree_artists: TreeArtists
    information_panel: Any
    step_display: Any
    metric_displays: dict[str, Any]
    wind_display: Any
    keyboard_guide: Any
    sidebar: Any
    forest: ForestData
    buttons: dict[str, Button]
    follow_fire: bool = False
    paused: bool = False
    status: str = "READY"


def _make_tree_shapes(trees: np.ndarray) -> Tuple[list[Polygon], list[Polygon]]:
    """Create batched, varied trunks and layered conifer crowns."""
    trunk_faces: list[Polygon] = []
    foliage_faces: list[Polygon] = []
    angles = np.linspace(0.0, 2.0 * np.pi, _TRUNK_SIDES, endpoint=False)

    for tree in trees:
        x = float(tree["x"])
        y = float(tree["y"])
        ground_z = float(tree["z"])
        height = float(tree["height"])
        width_variation = 0.88 + 0.24 * ((int(tree["id"]) * 37) % 101) / 100.0

        trunk_radius = height * 0.022
        # Longer trunks remain visible after burned trees lose their foliage.
        trunk_top = ground_z + height * 0.92
        trunk_x = x + trunk_radius * np.cos(angles)
        trunk_y = y + trunk_radius * np.sin(angles)
        for side in range(_TRUNK_SIDES):
            next_side = (side + 1) % _TRUNK_SIDES
            trunk_faces.append(
                [
                    (float(trunk_x[side]), float(trunk_y[side]), ground_z),
                    (float(trunk_x[next_side]), float(trunk_y[next_side]), ground_z),
                    (
                        float(trunk_x[next_side]),
                        float(trunk_y[next_side]),
                        trunk_top,
                    ),
                    (float(trunk_x[side]), float(trunk_y[side]), trunk_top),
                ]
            )

        foliage_tiers = (
            (0.18, 0.72, 0.19),
            (0.39, 0.87, 0.155),
            (0.59, 0.99, 0.12),
        )
        for base_fraction, tip_fraction, radius_fraction in foliage_tiers:
            radius = height * radius_fraction * width_variation
            base_z = ground_z + height * base_fraction
            tip_z = ground_z + height * tip_fraction
            foliage_x = x + radius * np.cos(angles)
            foliage_y = y + radius * np.sin(angles)

            for side in range(_TRUNK_SIDES):
                next_side = (side + 1) % _TRUNK_SIDES
                foliage_faces.append(
                    [
                        (float(foliage_x[side]), float(foliage_y[side]), base_z),
                        (
                            float(foliage_x[next_side]),
                            float(foliage_y[next_side]),
                            base_z,
                        ),
                        (x, y, tip_z),
                    ]
                )

    return trunk_faces, foliage_faces


def _facecolors_for_states(
    states: np.ndarray,
    palette: np.ndarray,
    faces_per_tree: int,
) -> np.ndarray:
    """Expand one RGBA color per tree to one color for each polygon face."""
    if not np.all(np.isin(states, (HEALTHY, BURNING, BURNED))):
        raise ValueError("Tree states must be HEALTHY, BURNING, or BURNED.")
    tree_colors = palette[states.astype(np.intp, copy=False)]
    face_colors = np.repeat(tree_colors, faces_per_tree, axis=0)
    face_shading = np.tile(
        np.linspace(0.78, 1.08, faces_per_tree, dtype=np.float64),
        len(states),
    )
    face_colors[:, :3] *= face_shading[:, np.newaxis]
    face_colors[:, :3] = np.clip(face_colors[:, :3], 0.0, 1.0)
    return face_colors


def _set_3d_offsets(artist: Any, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
    """Update an existing 3D scatter artist without creating new artists."""
    artist._offsets3d = (x, y, z)


def _update_tree_artists(
    artists: TreeArtists,
    trees: np.ndarray,
    frame: int,
    wind_direction: float,
    wind_strength: float,
) -> None:
    """Update reusable tree colors, layered flames, and wind-drifted smoke."""
    states = trees["state"]
    artists.trunks.set_facecolors(
        _facecolors_for_states(states, _TRUNK_PALETTE, _TRUNK_SIDES)
    )
    artists.foliage.set_facecolors(
        _facecolors_for_states(
            states,
            _FOLIAGE_PALETTE,
            _TRUNK_SIDES * _FOLIAGE_TIERS,
        )
    )

    burning = trees[states == BURNING]
    if len(burning) == 0:
        empty = np.empty(0, dtype=np.float64)
        _set_3d_offsets(artists.flame_glow, empty, empty, empty)
        _set_3d_offsets(artists.outer_flames, empty, empty, empty)
        _set_3d_offsets(artists.middle_flames, empty, empty, empty)
        _set_3d_offsets(artists.inner_flames, empty, empty, empty)
        _set_3d_offsets(artists.smoke, empty, empty, empty)
        artists.flame_glow.set_sizes(empty)
        artists.outer_flames.set_sizes(empty)
        artists.middle_flames.set_sizes(empty)
        artists.inner_flames.set_sizes(empty)
        artists.smoke.set_sizes(empty)
        return

    # Deterministic phase changes affect only the visualization.
    phase = frame * 1.7 + burning["id"] * 0.73
    flicker = 0.82 + 0.30 * (0.5 + 0.5 * np.sin(phase))
    flame_x = burning["x"]
    flame_y = burning["y"]
    flame_z = burning["z"] + burning["height"] * (
        0.98 + 0.12 * np.sin(phase * 0.8)
    )
    _set_3d_offsets(artists.flame_glow, flame_x, flame_y, flame_z)
    _set_3d_offsets(artists.outer_flames, flame_x, flame_y, flame_z)
    _set_3d_offsets(
        artists.middle_flames,
        flame_x,
        flame_y,
        flame_z + burning["height"] * 0.018,
    )
    _set_3d_offsets(
        artists.inner_flames,
        flame_x,
        flame_y,
        flame_z + burning["height"] * 0.036,
    )
    artists.flame_glow.set_sizes(850.0 * flicker)
    artists.outer_flames.set_sizes(420.0 * flicker)
    artists.middle_flames.set_sizes(235.0 * flicker)
    artists.inner_flames.set_sizes(105.0 * flicker)

    puff_layers = np.arange(5, dtype=np.float64)
    puff_phase = (frame * 0.32 + burning["id"] * 0.17) % 1.0
    layer_offsets = puff_layers[np.newaxis, :]
    heights = burning["height"][:, np.newaxis]
    x = burning["x"][:, np.newaxis]
    y = burning["y"][:, np.newaxis]
    z = burning["z"][:, np.newaxis]
    angle = np.deg2rad(wind_direction)
    drift = wind_strength * (0.15 + layer_offsets * 0.52 + puff_phase[:, np.newaxis])
    sway = np.sin(phase[:, np.newaxis] + layer_offsets * 1.2) * 0.45
    plume_x = x + np.cos(angle) * drift + np.cos(angle + np.pi / 2.0) * sway
    plume_y = y + np.sin(angle) * drift + np.sin(angle + np.pi / 2.0) * sway
    plume_z = (
        z
        + heights * 1.03
        + layer_offsets * (1.3 + heights * 0.045)
        + puff_phase[:, np.newaxis] * (1.5 + heights * 0.04)
    )
    smoke_sizes = np.tile([130.0, 190.0, 260.0, 340.0, 430.0], len(burning))
    smoke_alphas = np.tile([0.48, 0.40, 0.32, 0.24, 0.17], len(burning))
    smoke_colors = np.tile(
        np.array([0.70, 0.74, 0.77, 1.0]),
        (len(smoke_sizes), 1),
    )
    smoke_colors[:, 3] = smoke_alphas
    artists.smoke.set_sizes(smoke_sizes)
    artists.smoke.set_facecolors(smoke_colors)
    _set_3d_offsets(
        artists.smoke,
        plume_x.reshape(-1),
        plume_y.reshape(-1),
        plume_z.reshape(-1),
    )


def create_tree_artists(
    axes: Any,
    trees: np.ndarray,
    wind_direction: float = config.WIND_DIRECTION,
    wind_strength: float = config.WIND_STRENGTH,
) -> TreeArtists:
    """Add batched tree collections and reusable flame scatters to 3D axes."""
    trunk_faces, foliage_faces = _make_tree_shapes(trees)
    trunks = Poly3DCollection(
        trunk_faces,
        edgecolors="#4e382f",
        linewidths=0.06,
        zsort="average",
    )
    foliage = Poly3DCollection(
        foliage_faces,
        edgecolors="none",
        linewidths=0.0,
        zsort="average",
    )
    axes.add_collection3d(trunks)
    axes.add_collection3d(foliage)

    flame_glow = axes.scatter(
        [],
        [],
        [],
        marker="o",
        s=[],
        c=[to_rgba("#ff3a18", 0.22)],
        edgecolors="none",
        depthshade=False,
        zorder=10,
    )
    outer_flames = axes.scatter(
        [],
        [],
        [],
        marker="^",
        s=[],
        c="#ed2e16",
        edgecolors="#a8180b",
        linewidths=0.7,
        depthshade=False,
        zorder=11,
    )
    middle_flames = axes.scatter(
        [],
        [],
        [],
        marker="^",
        s=[],
        c="#ff8a24",
        edgecolors="#e54b12",
        linewidths=0.35,
        depthshade=False,
        zorder=12,
    )
    inner_flames = axes.scatter(
        [],
        [],
        [],
        marker="^",
        s=[],
        c="#ffe675",
        edgecolors="#ffba35",
        linewidths=0.25,
        depthshade=False,
        zorder=13,
    )
    smoke = axes.scatter(
        [],
        [],
        [],
        marker="o",
        s=[],
        c="#69737d",
        edgecolors="none",
        alpha=None,
        depthshade=False,
        zorder=9,
    )
    artists = TreeArtists(
        trunks=trunks,
        foliage=foliage,
        flame_glow=flame_glow,
        outer_flames=outer_flames,
        middle_flames=middle_flames,
        inner_flames=inner_flames,
        smoke=smoke,
    )
    _update_tree_artists(
        artists,
        trees,
        frame=0,
        wind_direction=wind_direction,
        wind_strength=wind_strength,
    )
    return artists


def _wind_arrow(direction: float) -> str:
    """Return a compass arrow matching the model's toward-direction convention."""
    arrows = ("→", "↗", "↑", "↖", "←", "↙", "↓", "↘")
    return arrows[int(round(direction / 45.0)) % len(arrows)]


def _wind_cardinal(direction: float) -> str:
    """Return a short compass label for the direction that carries the fire."""
    labels = ("E", "NE", "N", "NW", "W", "SW", "S", "SE")
    return labels[int(round(direction / 45.0)) % len(labels)]


def _information_text(
    trees: np.ndarray,
    step: int,
    complete: bool,
    status: str,
) -> str:
    """Format a compact live status card and final run metrics."""
    states = trees["state"]
    burned_count = int(np.count_nonzero(states == BURNED))
    total_trees = len(trees)
    if not complete:
        return f"STATUS  {status}"

    burned_percentage = 100.0 * burned_count / total_trees
    lines = [
        "SIMULATION COMPLETE",
        status,
        (
            f"Steps {step} · Burned {burned_count} · "
            f"Surviving {total_trees - burned_count} · {burned_percentage:.1f}%"
        ),
    ]
    return "\n".join(lines)


def _has_interactive_framework(figure: plt.Figure) -> bool:
    """Check whether Matplotlib's selected canvas can show GUI windows."""
    return getattr(type(figure.canvas), "required_interactive_framework", None) is not None


def _maximize_figure(figure: plt.Figure) -> None:
    """Use the desktop's available area when an interactive backend supports it."""
    if not config.FULL_SCREEN or not _has_interactive_framework(figure):
        return
    manager = figure.canvas.manager
    if hasattr(manager, "full_screen_toggle"):
        manager.full_screen_toggle()


def _resampled_terrain(
    forest: ForestData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smoothly upsample coarse elevation samples for display only."""
    heights = forest.terrain_height
    source_x = forest.terrain_x[0, :]
    source_y = forest.terrain_y[:, 0]
    target_columns = min(101, max(61, len(source_x)))
    target_rows = min(101, max(61, len(source_y)))
    target_x = np.linspace(source_x[0], source_x[-1], target_columns)
    target_y = np.linspace(source_y[0], source_y[-1], target_rows)
    along_x = np.asarray(
        [np.interp(target_x, source_x, row) for row in heights],
        dtype=np.float64,
    )
    smooth_heights = np.stack(
        [
            np.interp(target_y, source_y, along_x[:, column])
            for column in range(target_columns)
        ],
        axis=1,
    )
    terrain_x, terrain_y = np.meshgrid(target_x, target_y)

    light = LightSource(azdeg=315, altdeg=42)
    facecolors = light.shade(
        smooth_heights,
        cmap=plt.get_cmap("gist_earth"),
        vert_exag=1.8,
        dx=float(target_x[1] - target_x[0]),
        dy=float(target_y[1] - target_y[0]),
        blend_mode="soft",
    )
    return terrain_x, terrain_y, smooth_heights, facecolors


def select_environment_mode(default_mode: str) -> str:
    """Show a small environment chooser, or use configuration headlessly."""
    valid_modes = {"SYNTHETIC", "REAL_WORLD"}
    selected_mode = default_mode.upper()
    if selected_mode not in valid_modes:
        raise ValueError("ENVIRONMENT_MODE must be SYNTHETIC or REAL_WORLD.")

    figure = plt.figure(figsize=(12, 7), facecolor="#e8eef4")
    if not _has_interactive_framework(figure):
        plt.close(figure)
        return selected_mode

    figure.text(
        0.5,
        0.82,
        "3D FOREST FIRE SIMULATOR",
        ha="center",
        fontsize=23,
        weight="bold",
        color="#17324d",
    )
    figure.text(
        0.5,
        0.72,
        "Select an environment. Real-world terrain uses the bundled USGS elevation sample.",
        ha="center",
        fontsize=11,
        color="#40566b",
    )
    selection_text = figure.text(
        0.5,
        0.31,
        f"Selected: {selected_mode.replace('_', ' ').title()}",
        ha="center",
        fontsize=12,
        weight="bold",
        color="#17324d",
    )
    synthetic_axes = figure.add_axes([0.16, 0.45, 0.29, 0.15])
    real_axes = figure.add_axes([0.55, 0.45, 0.29, 0.15])
    start_axes = figure.add_axes([0.38, 0.15, 0.24, 0.10])
    synthetic_button = Button(
        synthetic_axes,
        "SYNTHETIC FOREST",
        color="#dcebd8",
        hovercolor="#bfdab7",
    )
    real_button = Button(
        real_axes,
        "REAL-WORLD TERRAIN",
        color="#d7e5ef",
        hovercolor="#b8d2e5",
    )
    start_button = Button(
        start_axes,
        "START SIMULATION",
        color="#c8dff0",
        hovercolor="#a9cce4",
    )
    buttons = (synthetic_button, real_button, start_button)

    def choose(mode: str) -> None:
        nonlocal selected_mode
        selected_mode = mode
        selection_text.set_text(
            f"Selected: {selected_mode.replace('_', ' ').title()}"
        )
        figure.canvas.draw_idle()

    synthetic_button.on_clicked(lambda _event: choose("SYNTHETIC"))
    real_button.on_clicked(lambda _event: choose("REAL_WORLD"))
    start_button.on_clicked(lambda _event: plt.close(figure))
    for button in buttons:
        button.label.set_fontsize(11)

    _maximize_figure(figure)
    plt.show(block=True)
    plt.close(figure)
    return selected_mode


def create_3d_scene(
    forest: ForestData,
    trees: Optional[np.ndarray] = None,
    wind_direction: float = config.WIND_DIRECTION,
    wind_strength: float = config.WIND_STRENGTH,
    step: int = 0,
    complete: bool = False,
    show_controls: bool = False,
    status: Optional[str] = None,
) -> ForestScene:
    """Create an immersive terrain view with a compact live-simulation dashboard."""
    tree_records = forest.trees if trees is None else trees
    figure = plt.figure(figsize=(16, 9), facecolor="#0b141b")
    axes = figure.add_axes([0.0, 0.0, 0.58, 1.0], projection="3d")
    sidebar = figure.add_axes(
        [0.58, 0.012, 0.41, 0.976],
        facecolor="#111e28",
    )
    sidebar.set_xticks([])
    sidebar.set_yticks([])
    sidebar.set_xlim(0.0, 1.0)
    sidebar.set_ylim(0.0, 1.0)
    for spine in sidebar.spines.values():
        spine.set_color("#263a47")
        spine.set_linewidth(0.8)
    sidebar.text(
        0.055,
        0.972,
        "3D FOREST FIRE SIMULATOR",
        transform=sidebar.transAxes,
        va="top",
        fontsize=11.2,
        weight="bold",
        color="#f0f5f8",
    )
    sidebar.text(
        0.055,
        0.938,
        "SCIENTIFIC SIMULATION  /  LIVE VIEW",
        transform=sidebar.transAxes,
        va="top",
        fontsize=6.6,
        color="#91a8b7",
    )

    def add_label(
        x: float,
        y: float,
        text: str,
        fontsize: float = 7.0,
        color: str = "#a9becb",
        weight: str = "normal",
    ) -> Any:
        return sidebar.text(
            x,
            y,
            text,
            transform=sidebar.transAxes,
            ha="left",
            va="top",
            family="sans-serif",
            fontsize=fontsize,
            color=color,
            weight=weight,
        )

    add_label(0.055, 0.895, "ENVIRONMENT", fontsize=6.6, color="#7f9aa9")
    environment_label = (
        "REAL-WORLD TERRAIN"
        if forest.environment_mode == "REAL_WORLD"
        else "SYNTHETIC FOREST"
    )
    add_label(
        0.055,
        0.870,
        environment_label,
        fontsize=9.0,
        color="#72d5c5",
        weight="bold",
    )
    if forest.environment_mode == "REAL_WORLD":
        location = forest.location_name or "Unspecified location"
        add_label(0.055, 0.834, "LOCATION", fontsize=6.4, color="#7f9aa9")
        add_label(
            0.055,
            0.812,
            "\n".join(wrap(location, width=35)),
            fontsize=7.1,
            color="#dce6eb",
        )
        if forest.latitude is not None and forest.longitude is not None:
            lat_hemisphere = "N" if forest.latitude >= 0.0 else "S"
            lon_hemisphere = "E" if forest.longitude >= 0.0 else "W"
            coordinate_text = (
                f"{abs(forest.latitude):.4f}°{lat_hemisphere}  "
                f"{abs(forest.longitude):.4f}°{lon_hemisphere}"
            )
            add_label(
                0.055,
                0.765,
                coordinate_text,
                fontsize=7.2,
                color="#dce6eb",
            )
        add_label(
            0.055,
            0.735,
            "REAL DATA  ·  USGS 3DEP ELEVATION",
            fontsize=6.5,
            color="#72d5c5",
        )
        add_label(
            0.055,
            0.711,
            "SIMULATED  ·  TREES / FIRE / SMOKE",
            fontsize=6.3,
            color="#bdcad1",
        )
        area_y = 0.681
        dashboard_shift = 0.0
    else:
        add_label(
            0.055,
            0.834,
            "SIMULATED  ·  TERRAIN / TREES / FIRE",
            fontsize=6.4,
            color="#bdcad1",
        )
        add_label(
            0.055,
            0.807,
            f"POPULATION  {len(tree_records)}  ·  SEED  {forest.random_seed}",
            fontsize=6.3,
            color="#bdcad1",
        )
        area_y = 0.777
        dashboard_shift = 0.07
    add_label(
        0.055,
        area_y,
        (
            f"AREA  {forest.width:.0f} × {forest.depth:.0f} m"
            f"   ·   ELEV  {forest.terrain_height.min():.0f}–"
            f"{forest.terrain_height.max():.0f} m"
        ),
        fontsize=6.1,
        color="#9fb4c0",
    )
    sidebar.plot(
        [0.055, 0.945],
        [0.651 + dashboard_shift, 0.651 + dashboard_shift],
        transform=sidebar.transAxes,
        color="#263a47",
        linewidth=0.8,
        clip_on=False,
    )

    # Keep flame and smoke markers in front of the terrain and tree collections.
    axes.computed_zorder = False
    terrain_x, terrain_y, terrain_height, terrain_colors = _resampled_terrain(forest)
    axes.plot_surface(
        terrain_x,
        terrain_y,
        terrain_height,
        facecolors=terrain_colors,
        alpha=0.98,
        linewidth=0,
        edgecolor="none",
        antialiased=False,
        shade=False,
        rcount=min(81, terrain_height.shape[0]),
        ccount=min(81, terrain_height.shape[1]),
    )

    tree_artists = create_tree_artists(
        axes,
        tree_records,
        wind_direction=wind_direction,
        wind_strength=wind_strength,
    )
    axes.set_xlim(0.0, forest.width)
    axes.set_ylim(0.0, forest.depth)
    lowest_elevation = float(forest.terrain_height.min())
    highest_tree_top = float(
        np.max(tree_records["z"] + tree_records["height"])
    )
    z_limit = max(highest_tree_top, float(forest.terrain_height.max())) + 12.0
    axes.set_zlim(lowest_elevation - 1.0, z_limit)
    axes.view_init(elev=31, azim=-54)
    axes.set_axis_off()
    axes.set_anchor("W")
    axes.set_box_aspect(
        (
            forest.width,
            forest.depth,
            max(
                0.30 * min(forest.width, forest.depth),
                1.15 * (z_limit - lowest_elevation),
            ),
        ),
        zoom=1.32,
    )
    axes.set_facecolor("#b8cbd0")

    # Wind vectors use the same toward-direction convention as the fire model.
    angle = np.deg2rad(wind_direction)
    arrow_length = min(forest.width, forest.depth) * 0.18
    arrow_x = arrow_length * np.cos(angle)
    arrow_y = arrow_length * np.sin(angle)
    arrow_start_x = forest.width * 0.23
    arrow_start_y = forest.depth * 0.23
    arrow_z = z_limit - 5.0
    axes.quiver(
        arrow_start_x,
        arrow_start_y,
        arrow_z,
        arrow_x,
        arrow_y,
        0.0,
        color="#12364a",
        linewidth=4.2,
        arrow_length_ratio=0.24,
        zorder=8,
    )
    perpendicular_x = -np.sin(angle) * forest.depth * 0.035
    perpendicular_y = np.cos(angle) * forest.width * 0.035
    for offset in (-1.0, 1.0):
        axes.quiver(
            arrow_start_x + offset * perpendicular_x,
            arrow_start_y + offset * perpendicular_y,
            arrow_z - 1.5,
            arrow_x * 0.58,
            arrow_y * 0.58,
            0.0,
            color="#426d7f",
            alpha=0.38,
            linewidth=1.5,
            arrow_length_ratio=0.25,
            zorder=7,
        )
    axes.text(
        arrow_start_x,
        arrow_start_y,
        arrow_z + 1.0,
        f"WIND {_wind_arrow(wind_direction)} {_wind_cardinal(wind_direction)}",
        color="#153447",
        fontsize=9,
        weight="bold",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#e6eef0",
            "edgecolor": "none",
            "alpha": 0.88,
        },
        zorder=9,
    )

    legend_handles = [
        Patch(facecolor="#37884e", label="Healthy"),
        Patch(facecolor="#f04b22", label="Burning"),
        Patch(facecolor="#282725", label="Burned"),
        Patch(facecolor="#a99b70", label="Terrain"),
        Line2D(
            [0],
            [0],
            color="#d4e1e6",
            marker=">",
            linewidth=2,
            label="Wind",
        ),
    ]
    sidebar.legend(
        handles=legend_handles,
        title="SCENE KEY",
        loc="center",
        bbox_to_anchor=(0.5, 0.385 + dashboard_shift),
        fontsize=6.8,
        title_fontsize=6.5,
        frameon=False,
        ncol=2,
        columnspacing=1.0,
        handlelength=1.2,
        labelcolor="#d6e0e5",
    )
    step_display = sidebar.text(
        0.055,
        0.625 + dashboard_shift,
        "",
        transform=sidebar.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        weight="bold",
        color="#eaf1f4",
    )
    metric_specs = {
        "healthy": (0.035, 0.585 + dashboard_shift, "HEALTHY", "#d9eee0", "#1a3028"),
        "burning": (0.275, 0.585 + dashboard_shift, "BURNING", "#ffb08d", "#48251f"),
        "burned": (0.515, 0.585 + dashboard_shift, "BURNED", "#d5d0ca", "#302d2a"),
        "burned_percentage": (
            0.755,
            0.585 + dashboard_shift,
            "BURNED %",
            "#f0d99c",
            "#393322",
        ),
    }
    metric_displays: dict[str, Any] = {}
    for key, (x, y, label, text_color, card_color) in metric_specs.items():
        metric_displays[key] = sidebar.text(
            x,
            y,
            f"{label}\n0",
            transform=sidebar.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            weight="bold",
            color=text_color,
            bbox={
                "boxstyle": "round,pad=0.48",
                "facecolor": card_color,
                "edgecolor": "#3a4b54",
                "linewidth": 0.5,
                "alpha": 0.96,
            },
        )
    wind_display = sidebar.text(
        0.055,
        0.460 + dashboard_shift,
        "",
        transform=sidebar.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
        weight="bold",
        color="#d9e7ed",
    )
    keyboard_text = (
        "SPACE Pause   R Restart   1 Top View   2 Side View   3 3D View\n"
        "F Follow Fire   C Reset Camera   ESC Exit   ·   Drag rotate / wheel zoom"
        if show_controls
        else "Mouse drag: rotate   ·   Wheel: zoom"
    )
    keyboard_guide = sidebar.text(
        0.055,
        0.205,
        keyboard_text,
        transform=sidebar.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        family="monospace",
        color="#8fa6b3",
        linespacing=1.35,
    )
    initial_status = status or ("SIMULATION COMPLETE" if complete else "READY")
    information_panel = sidebar.text(
        0.055,
        0.305 + dashboard_shift,
        "",
        transform=sidebar.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        family="sans-serif",
        weight="bold",
        color="#ffbd9f",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#30211f",
            "edgecolor": "#754138",
            "alpha": 0.98,
        },
    )
    buttons: dict[str, Button] = {}
    if show_controls:
        button_layout = (
            ("pause", "PAUSE", 0.133, 0.0),
            ("restart", "RESTART", 0.133, 1.0),
            ("top", "TOP", 0.087, 0.0),
            ("side", "SIDE", 0.087, 1.0),
            ("isometric", "3D", 0.041, 0.0),
            ("follow", "FOLLOW FIRE", 0.041, 1.0),
            ("reset", "RESET CAM", 0.002, 0.0),
        )
        for name, label, y_position, column in button_layout:
            x_position = 0.595 + column * 0.195
            button_axes = figure.add_axes(
                [x_position, y_position, 0.19, 0.036]
            )
            button = Button(
                button_axes,
                label,
                color="#203542",
                hovercolor="#315466",
            )
            button.label.set_fontsize(9.0)
            button.label.set_color("#eaf1f4")
            button.label.set_weight("bold")
            for spine in button_axes.spines.values():
                spine.set_color("#49616e")
            buttons[name] = button

    scene = ForestScene(
        figure=figure,
        axes=axes,
        tree_artists=tree_artists,
        information_panel=information_panel,
        step_display=step_display,
        metric_displays=metric_displays,
        wind_display=wind_display,
        keyboard_guide=keyboard_guide,
        sidebar=sidebar,
        forest=forest,
        buttons=buttons,
        status=initial_status,
    )
    _update_information_panel(
        scene,
        tree_records,
        step=step,
        wind_direction=wind_direction,
        wind_strength=wind_strength,
        complete=complete,
        status=initial_status,
    )
    return scene


def _update_information_panel(
    scene: ForestScene,
    trees: np.ndarray,
    step: int,
    wind_direction: float,
    wind_strength: float,
    complete: bool,
    status: str,
) -> None:
    """Refresh the step, color-coded metrics, wind, and final status cards."""
    states = trees["state"]
    total_trees = len(trees)
    counts = {
        "healthy": int(np.count_nonzero(states == HEALTHY)),
        "burning": int(np.count_nonzero(states == BURNING)),
        "burned": int(np.count_nonzero(states == BURNED)),
    }
    scene.step_display.set_text(f"STEP  {step:03d}")
    scene.metric_displays["healthy"].set_text(f"HEALTHY\n{counts['healthy']}")
    scene.metric_displays["burning"].set_text(f"BURNING\n{counts['burning']}")
    scene.metric_displays["burned"].set_text(f"BURNED\n{counts['burned']}")
    burned_percentage = 100.0 * counts["burned"] / total_trees
    scene.metric_displays["burned_percentage"].set_text(
        f"BURNED %\n{burned_percentage:.1f}%"
    )
    scene.wind_display.set_text(
        f"WIND  {_wind_arrow(wind_direction)} {_wind_cardinal(wind_direction)}"
        f"  ·  {wind_direction:g}°\n"
        f"STRENGTH  {wind_strength:.2f}     SEED  {scene.forest.random_seed}"
    )
    scene.information_panel.set_text(
        _information_text(trees, step, complete, status)
    )
    if complete:
        extinguished = status == "FIRE EXTINGUISHED"
        panel = scene.information_panel.get_bbox_patch()
        panel.set_facecolor("#26352d" if extinguished else "#3a3020")
        panel.set_edgecolor("#3e7454" if extinguished else "#8a6935")
        scene.information_panel.set_color(
            "#b9f1ce" if extinguished else "#ffe0a6"
        )
    else:
        scene.information_panel.set_color(
            "#f2d58a" if status == "PAUSED" else "#ffbd9f"
        )


def update_scene(
    scene: ForestScene,
    trees: np.ndarray,
    step: int,
    frame: int,
    wind_direction: float,
    wind_strength: float,
    complete: bool = False,
    status: Optional[str] = None,
) -> Tuple[Any, ...]:
    """Update existing artists for one current simulation state."""
    _update_tree_artists(
        scene.tree_artists,
        trees,
        frame,
        wind_direction,
        wind_strength,
    )
    if status is None:
        if complete and not np.any(trees["state"] == BURNING):
            status = "FIRE EXTINGUISHED"
        elif complete:
            status = "MAX STEPS REACHED"
        else:
            status = scene.status
    scene.status = status
    _update_information_panel(
        scene,
        trees,
        step,
        wind_direction,
        wind_strength,
        complete,
        status,
    )
    return (
        scene.tree_artists.trunks,
        scene.tree_artists.foliage,
        scene.tree_artists.flame_glow,
        scene.tree_artists.outer_flames,
        scene.tree_artists.middle_flames,
        scene.tree_artists.inner_flames,
        scene.tree_artists.smoke,
        scene.step_display,
        *scene.metric_displays.values(),
        scene.wind_display,
        scene.information_panel,
    )


def plot_forest(
    forest: ForestData,
    trees: Optional[np.ndarray] = None,
    step: int = 0,
    complete: bool = False,
    wind_direction: float = config.WIND_DIRECTION,
    wind_strength: float = config.WIND_STRENGTH,
) -> None:
    """Display a static forest or final fire state with its summary panel."""
    scene = create_3d_scene(
        forest,
        trees=trees,
        wind_direction=wind_direction,
        wind_strength=wind_strength,
        step=step,
        complete=complete,
        status=(
            "MAX STEPS REACHED"
            if complete and trees is not None and np.any(trees["state"] == BURNING)
            else "FIRE EXTINGUISHED"
            if complete
            else "READY"
        ),
    )
    _maximize_figure(scene.figure)
    plt.show()


def _validate_animation_inputs(
    forest: ForestData,
    simulation: FireSimulation,
    interval_ms: int,
) -> None:
    """Validate the animation timing and forest/simulation pairing."""
    if (
        isinstance(interval_ms, (bool, np.bool_))
        or not isinstance(interval_ms, (int, np.integer))
        or interval_ms <= 0
    ):
        raise ValueError("interval_ms must be a positive integer.")
    if len(forest.trees) != len(simulation.trees) or not np.array_equal(
        forest.trees["id"],
        simulation.trees["id"],
    ):
        raise ValueError("The simulation and forest must contain the same trees.")


def _animation_frame_sequence(simulation: FireSimulation) -> Iterator[int]:
    """Yield the initial state and successive steps while fire is active."""
    yield simulation.step_count
    while (
        simulation.step_count < simulation.max_steps
        and np.any(simulation.trees["state"] == BURNING)
    ):
        yield simulation.step_count + 1


def _reset_camera(scene: ForestScene, clear_follow: bool = True) -> None:
    """Restore full-environment bounds and the stable isometric view."""
    scene.axes.set_xlim(0.0, scene.forest.width)
    scene.axes.set_ylim(0.0, scene.forest.depth)
    scene.axes.view_init(elev=31, azim=-54)
    if clear_follow:
        scene.follow_fire = False


def _follow_fire_camera(scene: ForestScene, simulation: FireSimulation) -> None:
    """Center the view on active trees, or fall back to the full forest."""
    burning = simulation.trees[simulation.trees["state"] == BURNING]
    if len(burning) == 0:
        _reset_camera(scene, clear_follow=False)
        return
    center_x = float(np.mean(burning["x"]))
    center_y = float(np.mean(burning["y"]))
    half_width = scene.forest.width * 0.22
    half_depth = scene.forest.depth * 0.22
    scene.axes.set_xlim(
        max(0.0, center_x - half_width),
        min(scene.forest.width, center_x + half_width),
    )
    scene.axes.set_ylim(
        max(0.0, center_y - half_depth),
        min(scene.forest.depth, center_y + half_depth),
    )


def _set_camera_preset(
    scene: ForestScene,
    simulation: FireSimulation,
    preset: str,
) -> None:
    """Change only the view, never the numerical simulation state."""
    if preset == "top":
        _reset_camera(scene)
        scene.axes.view_init(elev=90, azim=-90)
    elif preset == "side":
        _reset_camera(scene)
        scene.axes.view_init(elev=5, azim=-90)
    elif preset in ("isometric", "reset"):
        _reset_camera(scene)
    elif preset == "follow":
        scene.follow_fire = not scene.follow_fire
        if scene.follow_fire:
            _follow_fire_camera(scene, simulation)
        else:
            _reset_camera(scene)
    if "follow" in scene.buttons:
        scene.buttons["follow"].label.set_text(
            "FOLLOW ON" if scene.follow_fire else "FOLLOW FIRE"
        )
    scene.figure.canvas.draw_idle()


def _update_animation_frame(
    scene: ForestScene,
    simulation: FireSimulation,
    frame_number: int,
) -> Tuple[Any, ...]:
    """Advance the actual simulation once when needed and refresh its scene."""
    current_step = simulation.step_count
    if (
        frame_number > current_step
        and current_step < simulation.max_steps
        and not scene.paused
        and np.any(simulation.trees["state"] == BURNING)
    ):
        simulation.step()
        current_step = simulation.step_count

    burning = np.any(simulation.trees["state"] == BURNING)
    complete = current_step >= simulation.max_steps or not burning
    if complete:
        status = "MAX STEPS REACHED" if burning else "FIRE EXTINGUISHED"
    else:
        status = "PAUSED" if scene.paused else "SIMULATING"
    artists = update_scene(
        scene,
        simulation.trees,
        step=current_step,
        frame=frame_number,
        wind_direction=simulation.wind_direction,
        wind_strength=simulation.wind_strength,
        complete=complete,
        status=status,
    )
    if scene.follow_fire:
        _follow_fire_camera(scene, simulation)
    return artists


def _create_simulation_scene(
    forest: ForestData,
    simulation: FireSimulation,
    show_controls: bool = False,
) -> ForestScene:
    """Create an initial scene using the simulation's live tree states."""
    step = simulation.step_count
    return create_3d_scene(
        forest,
        trees=simulation.trees,
        wind_direction=simulation.wind_direction,
        wind_strength=simulation.wind_strength,
        step=step,
        complete=(
            step >= simulation.max_steps
            or not np.any(simulation.trees["state"] == BURNING)
        ),
        show_controls=show_controls,
        status=(
            "MAX STEPS REACHED"
            if step >= simulation.max_steps
            else "FIRE EXTINGUISHED"
            if not np.any(simulation.trees["state"] == BURNING)
            else "SIMULATING"
        ),
    )


def _create_animation_for_scene(
    scene: ForestScene,
    simulation: FireSimulation,
    interval_ms: int,
) -> FuncAnimation:
    """Bind the shared simulation-frame update to Matplotlib's animation loop."""

    def update(frame_number: int) -> Tuple[Any, ...]:
        return _update_animation_frame(scene, simulation, frame_number)

    def initialize() -> Tuple[Any, ...]:
        return _update_animation_frame(scene, simulation, simulation.step_count)

    return FuncAnimation(
        scene.figure,
        update,
        frames=lambda: _animation_frame_sequence(simulation),
        init_func=initialize,
        interval=interval_ms,
        repeat=False,
        blit=False,
        cache_frame_data=False,
    )


def _connect_scene_controls(
    scene: ForestScene,
    simulation: FireSimulation,
    animation: FuncAnimation,
    interval_ms: int,
) -> None:
    """Bind buttons and keyboard shortcuts to camera and run-state controls."""
    current_animation = [animation]

    def redraw_status() -> None:
        _update_information_panel(
            scene,
            simulation.trees,
            simulation.step_count,
            simulation.wind_direction,
            simulation.wind_strength,
            complete=False,
            status=scene.status,
        )
        scene.figure.canvas.draw_idle()

    def toggle_pause(_event: Any = None) -> None:
        if scene.status in ("FIRE EXTINGUISHED", "MAX STEPS REACHED"):
            return
        scene.paused = not scene.paused
        active_animation = current_animation[0]
        if active_animation.event_source is not None:
            if scene.paused:
                active_animation.event_source.stop()
            else:
                active_animation.event_source.start()
        scene.status = "PAUSED" if scene.paused else "SIMULATING"
        if "pause" in scene.buttons:
            scene.buttons["pause"].label.set_text(
                "RESUME" if scene.paused else "PAUSE"
            )
        redraw_status()

    def restart(_event: Any = None) -> None:
        active_animation = current_animation[0]
        if active_animation.event_source is not None:
            active_animation.event_source.stop()
        simulation.reset()
        scene.paused = False
        scene.status = "SIMULATING"
        _reset_camera(scene)
        if "pause" in scene.buttons:
            scene.buttons["pause"].label.set_text("PAUSE")
        _update_animation_frame(scene, simulation, simulation.step_count)
        current_animation[0] = _create_animation_for_scene(
            scene,
            simulation,
            interval_ms,
        )
        scene.figure.canvas.draw_idle()

    if "pause" in scene.buttons:
        scene.buttons["pause"].on_clicked(toggle_pause)
        scene.buttons["restart"].on_clicked(restart)
        scene.buttons["top"].on_clicked(
            lambda _event: _set_camera_preset(scene, simulation, "top")
        )
        scene.buttons["side"].on_clicked(
            lambda _event: _set_camera_preset(scene, simulation, "side")
        )
        scene.buttons["isometric"].on_clicked(
            lambda _event: _set_camera_preset(scene, simulation, "isometric")
        )
        scene.buttons["follow"].on_clicked(
            lambda _event: _set_camera_preset(scene, simulation, "follow")
        )
        scene.buttons["reset"].on_clicked(
            lambda _event: _set_camera_preset(scene, simulation, "reset")
        )

    def handle_key(event: Any) -> None:
        key = event.key.lower() if event.key else ""
        if key in (" ", "space"):
            toggle_pause()
        elif key == "r":
            restart()
        elif key == "1":
            _set_camera_preset(scene, simulation, "top")
        elif key == "2":
            _set_camera_preset(scene, simulation, "side")
        elif key == "3":
            _set_camera_preset(scene, simulation, "isometric")
        elif key == "f":
            _set_camera_preset(scene, simulation, "follow")
        elif key == "c":
            _set_camera_preset(scene, simulation, "reset")
        elif key in ("escape", "esc"):
            plt.close(scene.figure)

    scene.figure.canvas.mpl_connect("key_press_event", handle_key)


def create_animation(
    forest: ForestData,
    simulation: FireSimulation,
    interval_ms: int = config.ANIMATION_INTERVAL_MS,
) -> FuncAnimation:
    """Create a live animation that advances the supplied simulation one step/frame."""
    _validate_animation_inputs(forest, simulation, interval_ms)
    probe = plt.figure()
    show_controls = _has_interactive_framework(probe)
    plt.close(probe)
    scene = _create_simulation_scene(forest, simulation, show_controls)
    animation = _create_animation_for_scene(scene, simulation, interval_ms)
    if show_controls:
        _connect_scene_controls(scene, simulation, animation, interval_ms)
    return animation


def run_animation(
    forest: ForestData,
    simulation: FireSimulation,
    interval_ms: int = config.ANIMATION_INTERVAL_MS,
) -> Optional[FuncAnimation]:
    """Display the live animation or render actual frames on a headless backend."""
    _validate_animation_inputs(forest, simulation, interval_ms)
    probe = plt.figure()
    interactive = _has_interactive_framework(probe)
    plt.close(probe)
    scene = _create_simulation_scene(forest, simulation, interactive)
    canvas = scene.figure.canvas
    if not interactive:
        print(
            "No interactive Matplotlib window is available; "
            "rendering the live simulation frames headlessly."
        )
        for frame_number in _animation_frame_sequence(simulation):
            _update_animation_frame(scene, simulation, frame_number)
            canvas.draw()
        plt.close(scene.figure)
        return None

    animation = _create_animation_for_scene(scene, simulation, interval_ms)
    _connect_scene_controls(scene, simulation, animation, interval_ms)
    _maximize_figure(scene.figure)
    plt.show(block=True)
    return animation
