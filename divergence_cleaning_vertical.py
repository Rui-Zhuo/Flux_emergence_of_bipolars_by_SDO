"""Full-volume cleaning metrics and two vertical raw/clean comparison figures."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
import numpy as np

from plot_divergence_cleaning import INTERIOR, divergence, load_grid, save
from reconstruction_files import result_name, result_path


def choose_y_index(field, y, z, y_mm, y_index, auto_z_range_mm):
    """Choose an interior x-z plane through strong subsurface raw field."""
    if y_index is not None:
        index = int(y_index)
    elif y_mm is not None:
        if not y.min() / 1000 <= y_mm <= y.max() / 1000:
            raise ValueError("Y_MM is outside the saved volume")
        index = int(np.argmin(np.abs(y / 1000 - y_mm)))
    else:
        lower, upper = auto_z_range_mm
        if lower >= upper:
            raise ValueError("AUTO_Z_RANGE_MM must be ordered from lower to upper z")
        underground = (z[1:-1] / 1000 >= lower) & (z[1:-1] / 1000 <= upper)
        if not np.any(underground):
            raise ValueError("AUTO_Z_RANGE_MM contains no interior z layers")
        energy = np.zeros(len(y) - 2, dtype=np.float64)
        for component in field:
            values = component[1:-1, 1:-1, 1:-1][:, :, underground]
            energy += np.sum(np.square(values), axis=(0, 2))
        index = int(np.argmax(energy)) + 1
    if not 1 <= index < len(y) - 1:
        raise ValueError("Select an interior y plane; boundary divergence is undefined")
    return index


def field_correction(raw, clean):
    """Return vector, strength, and Bz integral ratios on interior cells."""
    raw_squared = np.zeros(raw[0][INTERIOR].shape, dtype=np.float64)
    clean_squared = np.zeros_like(raw_squared)
    correction_squared = np.zeros_like(raw_squared)
    for before, after in zip(raw, clean):
        raw_squared += np.square(before[INTERIOR])
        clean_squared += np.square(after[INTERIOR])
        correction_squared += np.square(after[INTERIOR] - before[INTERIOR])
    raw_strength = np.sqrt(raw_squared)
    clean_strength = np.sqrt(clean_squared)
    mean_raw = float(np.mean(raw_strength))
    mean_correction = float(np.mean(np.sqrt(correction_squared)))
    mean_abs_strength_change = float(np.mean(np.abs(clean_strength - raw_strength)))
    raw_bz = raw[2][INTERIOR]
    clean_bz = clean[2][INTERIOR]
    mean_abs_raw_bz = float(np.mean(np.abs(raw_bz)))
    mean_abs_correction_bz = float(np.mean(np.abs(clean_bz - raw_bz)))
    if mean_raw <= 0 or mean_abs_raw_bz <= 0:
        raise ValueError("The original field has a zero correction denominator")
    return {
        "epsilon_b": mean_correction / mean_raw,
        "mean_correction": mean_correction,
        "mean_raw": mean_raw,
        "epsilon_strength": mean_abs_strength_change / mean_raw,
        "mean_abs_strength_change": mean_abs_strength_change,
        "epsilon_bz": mean_abs_correction_bz / mean_abs_raw_bz,
        "mean_abs_correction_bz": mean_abs_correction_bz,
        "mean_abs_raw_bz": mean_abs_raw_bz,
        "count": raw_squared.size,
    }


def direction_change(raw, clean, field_floor_g):
    """Angular separation between vectors where both magnitudes are reliable."""
    before = [component[INTERIOR] for component in raw]
    after = [component[INTERIOR] for component in clean]
    raw_strength = np.sqrt(sum(np.square(component) for component in before))
    clean_strength = np.sqrt(sum(np.square(component) for component in after))
    valid = (raw_strength > field_floor_g) & (clean_strength > field_floor_g)
    count = int(np.count_nonzero(valid))
    if count == 0:
        raise ValueError("No vectors exceed ANGLE_FIELD_FLOOR_G in both fields")
    dot = sum(old[valid] * new[valid] for old, new in zip(before, after))
    cosine = dot / (raw_strength[valid] * clean_strength[valid])
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return {
        "valid_count": count,
        "valid_fraction": count / raw_strength.size,
        "mean_deg": float(np.mean(angles)),
        "median_deg": float(np.median(angles)),
        "p90_deg": float(np.percentile(angles, 90)),
    }


def divergence_metrics(before, after):
    """Use the unchanged project divergence operator for both fields."""
    before_rms = float(np.sqrt(np.mean(np.square(before))))
    after_rms = float(np.sqrt(np.mean(np.square(after))))
    before_mean_abs = float(np.mean(np.abs(before)))
    after_mean_abs = float(np.mean(np.abs(after)))
    if before_rms <= 0 or before_mean_abs <= 0:
        raise ValueError("The original field has zero divergence by this operator")
    return {
        "before_rms": before_rms,
        "after_rms": after_rms,
        "rms_remaining_fraction": after_rms / before_rms,
        "rms_reduction_fraction": 1 - after_rms / before_rms,
        "before_mean_abs": before_mean_abs,
        "after_mean_abs": after_mean_abs,
        "mean_abs_remaining_fraction": after_mean_abs / before_mean_abs,
        "mean_abs_reduction_fraction": 1 - after_mean_abs / before_mean_abs,
    }


def slice_values(raw, clean, raw_div, clean_div, index, kind, field_floor_g):
    """Build two rows of field components or strength and direction angles."""
    before = [component[1:-1, index, 1:-1] for component in raw]
    after = [component[1:-1, index, 1:-1] for component in clean]
    if kind == "components":
        titles = (r"$B_x$", r"$B_y$", r"$B_z$", r"$\nabla\cdot\mathbf{B}$")
        units = ("G", "G", "G", "G km$^{-1}$")
        cmaps = ("RdBu_r", "RdBu_r", "RdBu_r", "RdBu_r")
    elif kind == "orientation":
        raw_horizontal = np.hypot(before[0], before[1])
        clean_horizontal = np.hypot(after[0], after[1])
        raw_strength = np.hypot(raw_horizontal, before[2])
        clean_strength = np.hypot(clean_horizontal, after[2])
        direction_valid = (raw_strength > field_floor_g) & (clean_strength > field_floor_g)
        azimuth_valid = direction_valid & (raw_horizontal > field_floor_g) & (clean_horizontal > field_floor_g)
        raw_zenith = np.degrees(np.arccos(np.clip(before[2] / np.maximum(raw_strength, 1e-300), -1, 1)))
        clean_zenith = np.degrees(np.arccos(np.clip(after[2] / np.maximum(clean_strength, 1e-300), -1, 1)))
        raw_azimuth = np.degrees(np.arctan2(before[1], before[0]))
        clean_azimuth = np.degrees(np.arctan2(after[1], after[0]))
        before = [raw_strength, np.where(direction_valid, raw_zenith, np.nan),
                  np.where(azimuth_valid, raw_azimuth, np.nan)]
        after = [clean_strength, np.where(direction_valid, clean_zenith, np.nan),
                 np.where(azimuth_valid, clean_azimuth, np.nan)]
        titles = (r"$|\mathbf{B}|$", r"$\theta$", r"$\phi$", r"$\nabla\cdot\mathbf{B}$")
        units = ("G", "degree", "degree", "G km$^{-1}$")
        cmaps = ("viridis", "RdBu_r", "twilight_shifted", "RdBu_r")
    else:
        raise ValueError(f"Unknown comparison kind: {kind}")
    before.append(raw_div[:, index - 1, :])
    after.append(clean_div[:, index - 1, :])
    return before, after, titles, units, cmaps


def draw_orientation_comparison(before, after, titles, units, cmaps, x, y, z,
                                index, color_percentile, div_symlog_linthresh,
                                correction, divergence_ratio, figure_size,
                                figure_dpi, font_scale, line_scale,
                                colorbar_width, output, name):
    """Use one top colorbar per column and show shared-axis labels only once."""
    differences = [np.abs(after[column] - before[column]) for column in range(2)]
    azimuth_change = (after[2] - before[2] + 180) % 360 - 180
    differences.append(np.abs(azimuth_change))

    strength_values = np.concatenate((before[0].ravel(), after[0].ravel(),
                                      differences[0].ravel()))
    strength_limit = max(float(np.nanpercentile(strength_values, color_percentile)), 1e-14)
    div_values = np.concatenate((np.abs(before[3]).ravel(), np.abs(after[3]).ravel()))
    div_limit = max(float(np.percentile(div_values, color_percentile)),
                    div_symlog_linthresh)
    norms = [Normalize(vmin=0, vmax=strength_limit),
             Normalize(vmin=0, vmax=180), Normalize(vmin=-180, vmax=180),
             SymLogNorm(linthresh=div_symlog_linthresh, linscale=1,
                        vmin=-div_limit, vmax=div_limit, base=10)]
    row_labels = ("Raw stacked field", "Cleaned field", "Absolute change")

    with plt.rc_context({
        "font.size": 10 * font_scale,
        "axes.titlesize": 10 * font_scale,
        "axes.labelsize": 10 * font_scale,
        "xtick.labelsize": 10 * font_scale,
        "ytick.labelsize": 10 * font_scale,
        "axes.linewidth": 0.8 * line_scale,
        "pdf.fonttype": 42,
    }):
        figure = plt.figure(figsize=figure_size, layout="constrained")
        grid = figure.add_gridspec(4, 4, height_ratios=[0.17, 1, 1, 1],
                                   hspace=0.03, wspace=0.04)
        axes = [
            [figure.add_subplot(grid[row + 1, column])
             for column in range(4 if row < 2 else 3)]
            for row in range(3)
        ]
        x_mm = x[1:-1] / 1000
        z_mm = z[1:-1] / 1000
        for column in range(4):
            image = None
            values_by_row = ([before[column], after[column], differences[column]]
                             if column < 3 else [before[column], after[column]])
            for row, values in enumerate(values_by_row):
                axis = axes[row][column]
                image = axis.pcolormesh(x_mm, z_mm, values.T, shading="auto",
                                        cmap=cmaps[column], norm=norms[column],
                                        rasterized=True)
                axis.set_ylim(z[-2] / 1000, z[1] / 1000)
                axis.set_aspect("equal", adjustable="box")
                axis.tick_params(axis="both", which="major", direction="out",
                                 width=0.8 * line_scale, length=3.5 * line_scale)
                axis.tick_params(axis="x", labelbottom=(row == 2))
                axis.tick_params(axis="y", labelleft=(column == 0))
                if row == 2:
                    axis.set_xlabel("x (Mm)")
                if column == 0:
                    axis.set_ylabel(f"{row_labels[row]}\nz (Mm)")

            holder = figure.add_subplot(grid[0, column])
            holder.set_axis_off()
            left = (1 - colorbar_width) / 2
            colorbar_axis = holder.inset_axes([left, 0.14, colorbar_width, 0.30])
            colorbar = figure.colorbar(image, cax=colorbar_axis,
                                       orientation="horizontal", extend="both",
                                       extendfrac=0.035)
            colorbar.ax.tick_params(labelsize=10 * font_scale,
                                    width=0.8 * line_scale,
                                    length=3.5 * line_scale)
            colorbar.outline.set_linewidth(0.8 * line_scale)
            if column == 2:
                colorbar.set_ticks([-180, -90, 0, 90, 180])
            elif column == 3:
                decade = 10 ** np.floor(np.log10(div_limit))
                colorbar.set_ticks([-decade, 0, decade])
                colorbar.set_ticklabels([f"-{decade:g}", "0", f"{decade:g}"])
            unit = units[column].replace("degree", r"$^\circ$")
            colorbar.ax.set_title(f"{titles[column]} ({unit})",
                                  fontsize=10 * font_scale, pad=7)

        figure.suptitle(
            f"Mixed-boundary cleaning; $y={y[index] / 1000:.2f}$ Mm  |  "
            f"$\\epsilon_B={100 * correction['epsilon_b']:.2f}\\%$, "
            f"$\\epsilon_{{B_z}}={100 * correction['epsilon_bz']:.2f}\\%$  |  "
            f"divergence RMS ratio $={divergence_ratio:.2e}$",
            fontsize=12 * font_scale,
        )
        save(figure, output, name, dpi=figure_dpi)


def draw_comparison(raw, clean, raw_div, clean_div, x, y, z, index, kind,
                    color_percentile, div_symlog_linthresh, field_floor_g,
                    correction, divergence_ratio, figure_size, figure_dpi,
                    orientation_font_scale, orientation_line_scale,
                    orientation_colorbar_width, output, name):
    """Draw raw, clean, and first-three-column differences on one x-z plane."""
    before, after, titles, units, cmaps = slice_values(
        raw, clean, raw_div, clean_div, index, kind, field_floor_g
    )
    if kind == "orientation":
        return draw_orientation_comparison(
            before, after, titles, units, cmaps, x, y, z, index,
            color_percentile, div_symlog_linthresh, correction, divergence_ratio,
            figure_size, figure_dpi, orientation_font_scale,
            orientation_line_scale, orientation_colorbar_width, output, name
        )
    difference_titles = (
        (r"$\Delta B_x$", r"$\Delta B_y$", r"$\Delta B_z$")
        if kind == "components" else
        (r"$\left|\Delta|\mathbf{B}|\right|$", r"$|\Delta\theta|$", r"$|\Delta\phi|$")
    )
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    figure = plt.figure(figsize=figure_size, layout="constrained")
    grid = figure.add_gridspec(3, 8, width_ratios=[1, 0.055] * 4)
    axes = [
        [figure.add_subplot(grid[row, 2 * column])
         for column in range(4 if row < 2 else 3)]
        for row in range(3)
    ]
    for column in range(4):
        difference = None
        if column < 3:
            difference = after[column] - before[column]
            if kind == "orientation":
                if column == 2:
                    difference = (difference + 180) % 360 - 180
                difference = np.abs(difference)
        if column == 3:
            pair = np.concatenate((np.abs(before[column]).ravel(),
                                   np.abs(after[column]).ravel()))
            limit = max(float(np.percentile(pair, color_percentile)), div_symlog_linthresh)
            norm = SymLogNorm(linthresh=div_symlog_linthresh, linscale=1,
                              vmin=-limit, vmax=limit, base=10)
        elif kind == "orientation" and column == 2:
            norm = Normalize(vmin=-180, vmax=180)
        elif kind == "orientation" and column == 1:
            norm = Normalize(vmin=0, vmax=180)
        elif kind == "orientation" and column == 0:
            pair = np.concatenate((before[column].ravel(), after[column].ravel(),
                                   difference.ravel()))
            limit = max(float(np.nanpercentile(pair, color_percentile)), 1e-14)
            norm = Normalize(vmin=0, vmax=limit)
        else:
            pair = np.concatenate((np.abs(before[column]).ravel(),
                                   np.abs(after[column]).ravel(),
                                   np.abs(difference).ravel()))
            limit = max(float(np.nanpercentile(pair, color_percentile)), 1e-14)
            norm = Normalize(vmin=-limit, vmax=limit)
        for row, values in enumerate((before[column], after[column])):
            axis = axes[row][column]
            image = axis.pcolormesh(
                x[1:-1] / 1000, z[1:-1] / 1000, values.T,
                shading="auto", cmap=cmaps[column], norm=norm, rasterized=True,
            )
            axis.set_title(titles[column])
            axis.set_ylim(z[-2] / 1000, z[1] / 1000)
            axis.set_aspect("equal", adjustable="box")
            if row == 1 and column == 3:
                axis.set_xlabel("x (Mm)")
            if column == 0:
                label = "Raw stacked field" if row == 0 else "Cleaned field"
                axis.set_ylabel(f"{label}\nz (Mm)")
        colorbar_axis = figure.add_subplot(
            grid[0:(2 if column == 3 else 3), 2 * column + 1]
        )
        colorbar = figure.colorbar(image, cax=colorbar_axis, label=units[column])
        if kind == "orientation" and column == 2:
            colorbar.set_ticks([-180, -90, 0, 90, 180])
        if column == 3:
            continue
        difference_axis = axes[2][column]
        difference_axis.pcolormesh(
            x[1:-1] / 1000, z[1:-1] / 1000, difference.T,
            shading="auto", cmap=cmaps[column], norm=norm, rasterized=True,
        )
        difference_axis.set_title(difference_titles[column])
        difference_axis.set_ylim(z[-2] / 1000, z[1] / 1000)
        difference_axis.set_aspect("equal", adjustable="box")
        difference_axis.set_xlabel("x (Mm)")
        if column == 0:
            row_label = "Absolute change" if kind == "orientation" else "Cleaned − raw"
            difference_axis.set_ylabel(f"{row_label}\nz (Mm)")
    bottom_row_description = (
        "Bottom row = absolute change (shortest wrapped angle for phi). "
        if kind == "orientation" else "Bottom row = cleaned - raw. "
    )
    figure.suptitle(
        f"Mixed-boundary cleaning; vertical plane y = {y[index] / 1000:.2f} Mm "
        f"(index {index})\n"
        f"$\\epsilon_B$ = {100 * correction['epsilon_b']:.2f}%, "
        f"$\\epsilon_{{B_z}}$ = {100 * correction['epsilon_bz']:.2f}% "
        f"(interior volume); divergence RMS after/before = {divergence_ratio:.2e}. "
        f"{bottom_row_description}Each column shares one colorbar. "
        "Divergence uses a symlog scale.",
        fontsize=12,
    )
    save(figure, output, name, dpi=figure_dpi)


def report_text(raw_path, clean_path, index, y, auto_selected, correction,
                direction, divergence_result, color_percentile,
                div_symlog_linthresh, field_floor_g):
    d = divergence_result
    return "\n".join([
        "Solution: mixed_bc",
        f"Original field: {raw_path}",
        f"Cleaned field: {clean_path}",
        "Domain: common strictly interior grid; uniform cell volume",
        f"Interior cells: {correction['count']}",
        "Correction definition: epsilon_B = integral(|B_clean-B_raw|) dV / integral(|B_raw|) dV",
        "Uniform-grid equivalent: mean(|B_clean-B_raw|) / mean(|B_raw|)",
        "Strength definition: epsilon_|B| = integral(||B_clean|-|B_raw||) dV / integral(|B_raw|) dV",
        "Uniform-grid equivalent: mean(||B_clean|-|B_raw||) / mean(|B_raw|)",
        "Bz definition: epsilon_Bz = integral(|Bz_clean-Bz_raw|) dV / integral(|Bz_raw|) dV",
        "Uniform-grid equivalent: mean(|Bz_clean-Bz_raw|) / mean(|Bz_raw|)",
        "No pointwise relative changes are averaged.",
        f"Mean raw field magnitude (G): {correction['mean_raw']:.12g}",
        f"Mean correction magnitude (G): {correction['mean_correction']:.12g}",
        f"epsilon_B: {correction['epsilon_b']:.12g}",
        f"epsilon_B (%): {100 * correction['epsilon_b']:.10g}",
        f"Mean absolute strength change (G): {correction['mean_abs_strength_change']:.12g}",
        f"epsilon_|B|: {correction['epsilon_strength']:.12g}",
        f"epsilon_|B| (%): {100 * correction['epsilon_strength']:.10g}",
        f"Mean absolute raw Bz (G): {correction['mean_abs_raw_bz']:.12g}",
        f"Mean absolute Bz correction (G): {correction['mean_abs_correction_bz']:.12g}",
        f"epsilon_Bz: {correction['epsilon_bz']:.12g}",
        f"epsilon_Bz (%): {100 * correction['epsilon_bz']:.10g}",
        "Direction change: arccos[(B_raw dot B_clean) / (|B_raw| |B_clean|)], degrees",
        f"Direction mask: both field strengths > {field_floor_g:g} G",
        f"Direction valid cells: {direction['valid_count']}",
        f"Direction valid fraction: {direction['valid_fraction']:.12g}",
        f"Direction angle mean (deg): {direction['mean_deg']:.12g}",
        f"Direction angle median (deg): {direction['median_deg']:.12g}",
        f"Direction angle 90th percentile (deg): {direction['p90_deg']:.12g}",
        "Divergence definition: existing backward differences; z denominator = abs(delta_z)",
        "Divergence units: G/km",
        f"RMS divergence before: {d['before_rms']:.12g}",
        f"RMS divergence after: {d['after_rms']:.12g}",
        f"RMS divergence remaining fraction: {d['rms_remaining_fraction']:.12g}",
        f"RMS divergence reduction fraction: {d['rms_reduction_fraction']:.17g}",
        f"RMS divergence reduction (%): {100 * d['rms_reduction_fraction']:.17g}",
        f"Mean absolute divergence before: {d['before_mean_abs']:.12g}",
        f"Mean absolute divergence after: {d['after_mean_abs']:.12g}",
        f"Mean absolute divergence remaining fraction: {d['mean_abs_remaining_fraction']:.12g}",
        f"Mean absolute divergence reduction fraction: {d['mean_abs_reduction_fraction']:.17g}",
        "Figures: raw and cleaned rows; third row is signed for components and absolute for strength and angles.",
        "The first three columns share one color scale across all three rows.",
        "Azimuth absolute difference is the shortest wrapped angle in [0, 180] degrees.",
        "Azimuth uses twilight_shifted: light near 0 degrees and matching dark colors at -180 and +180 degrees.",
        "No difference panel is drawn for divergence.",
        "Zenith angle = arccos(Bz/|B|), degrees from +z, range [0, 180]",
        "Azimuth = atan2(By, Bx), degrees from +x toward +y, range [-180, 180]",
        "Angle maps mask both weak field vectors; azimuth also masks weak horizontal fields.",
        f"y index: {index}",
        f"y coordinate (Mm): {y[index] / 1000:.12g}",
        f"Plane selection: {'maximum subsurface raw-field energy' if auto_selected else 'manual'}",
        f"Color scale percentile: {color_percentile:g}",
        f"Divergence symlog linear threshold (G/km): {div_symlog_linthresh:.12g}",
        "",
    ])


def run(*, data_dir, input_file=None, clean_file=None, velocity="0.5", sparse=3,
        y_mm=None, y_index=None, auto_z_range_mm=(-100.0, -10.0),
        color_percentile=99.5, div_symlog_linthresh=1e-14,
        angle_field_floor_g=10.0, figure_size=(19.0, 9.2), figure_dpi=180,
        orientation_font_scale=2.0, orientation_line_scale=2.0,
        orientation_colorbar_width=0.82,
        output_dir=None, overwrite_output=False,
        figure_kinds=("components", "orientation"), write_metrics=True):
    if not 0 < color_percentile <= 100:
        raise ValueError("COLOR_PERCENTILE must be in (0, 100]")
    if div_symlog_linthresh <= 0 or angle_field_floor_g < 0:
        raise ValueError("DIV_SYMLOG_LINTHRESH must be positive and ANGLE_FIELD_FLOOR_G nonnegative")
    if any(length <= 0 for length in figure_size) or figure_dpi <= 0:
        raise ValueError("FIGURE_SIZE and FIGURE_DPI must be positive")
    if orientation_font_scale <= 0 or orientation_line_scale <= 0:
        raise ValueError("Orientation font and line scales must be positive")
    if not 0 < orientation_colorbar_width <= 1:
        raise ValueError("ORIENTATION_COLORBAR_WIDTH must be in (0, 1]")
    if len(set(figure_kinds)) != len(figure_kinds) or any(
        kind not in ("components", "orientation") for kind in figure_kinds
    ):
        raise ValueError("FIGURE_KINDS must contain unique components/orientation selections")
    if not figure_kinds and not write_metrics:
        raise ValueError("Select at least one figure or enable WRITE_METRICS")
    folder = Path(data_dir)
    output = Path(output_dir) if output_dir is not None else folder / "slices" / "cleaning_comparison"
    contents = {"components": "vertical_field_divergence",
                "orientation": "vertical_strength_angles"}
    figure_names = {
        kind: result_name(contents[kind], velocity, sparse, "png")[:-4]
        for kind in figure_kinds
    }
    metrics_name = result_name("cleaning_metrics", velocity, sparse, "txt")
    targets = [output / f"{name}.{suffix}"
               for name in figure_names.values() for suffix in ("png", "pdf")]
    if write_metrics:
        targets.append(output / metrics_name)
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite_output:
        raise FileExistsError(
            f"Final output already exists: {existing[0]}. "
            "Set OVERWRITE_OUTPUT = True at the top of plot_divergence_cleaning.py to replace it."
        )
    metadata_path = folder / result_name("solver_metrics", velocity, sparse, "json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    shape = tuple(metadata["shape"])
    original = Path(input_file) if input_file else result_path("dirichlet_bc", "field_raw", velocity, sparse)
    cleaned = Path(clean_file) if clean_file else folder / result_name("field_clean", velocity, sparse)
    raw, coordinates = load_grid(original, ("Bx_cut", "By_cut", "Bz_cut"), shape)
    clean, _ = load_grid(cleaned, ("Bx", "By", "Bz"), shape, coordinates)
    x, y, z = coordinates
    if not all(np.all(np.isfinite(component[INTERIOR])) for component in raw + clean):
        raise ValueError("Nonfinite interior magnetic field")
    index = choose_y_index(raw, y, z, y_mm, y_index, auto_z_range_mm)
    spacing = (x[1] - x[0], y[1] - y[0], abs(z[1] - z[0]))
    raw_div = divergence(raw, spacing)
    clean_div = divergence(clean, spacing)
    correction = field_correction(raw, clean)
    direction = direction_change(raw, clean, angle_field_floor_g)
    div_result = divergence_metrics(raw_div, clean_div)
    output.mkdir(parents=True, exist_ok=True)
    for kind, figure_name in figure_names.items():
        draw_comparison(raw, clean, raw_div, clean_div, x, y, z, index, kind,
                        color_percentile, div_symlog_linthresh, angle_field_floor_g,
                        correction, div_result["rms_remaining_fraction"],
                        figure_size, figure_dpi, orientation_font_scale,
                        orientation_line_scale, orientation_colorbar_width,
                        output, figure_name)
    text = report_text(original, cleaned, index, y, y_mm is None and y_index is None,
                       correction, direction, div_result, color_percentile,
                       div_symlog_linthresh, angle_field_floor_g)
    if write_metrics:
        (output / metrics_name).write_text(text, encoding="utf-8")
        print(text, flush=True)
    output_kind = "metrics" if not figure_names else "selected figures and optional metrics"
    print(f"Saved {output_kind} in {output}", flush=True)
