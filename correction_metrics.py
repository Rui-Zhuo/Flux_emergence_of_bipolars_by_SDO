"""Write correction-error tables separately for the two saved solutions."""

import json
from pathlib import Path

import numpy as np

from plot_divergence_cleaning import INTERIOR, load_grid
from reconstruction_files import result_path, solution_dir

# Local settings
VELOCITY = "0.5"
SPARSE = 3
SOLUTION_TYPES = ("dirichlet_bc", "mixed_bc")
STRENGTH_THRESHOLDS_G = (300.0, 500.0, 1000.0)
FIELD_FLOOR_G = 10.0  # Used only for the earlier vector-angle statistics.
OUTPUT_ROOT = None  # None writes each TXT directly inside its solution directory.
OVERWRITE_SUMMARY = False


def field_quantities(field):
    """Use the same spherical-component and elevation conventions as the plots."""
    bx, by, bz = [component[INTERIOR] for component in field]
    horizontal = np.hypot(bx, by)
    strength = np.hypot(horizontal, bz)
    values = {
        "Br": bz,
        "Btheta": -by,
        "Bphi": bx,
        "strength": strength,
        "inclination": np.degrees(np.arctan2(bz, horizontal)),
        "azimuth": np.degrees(np.arctan2(by, bx)),
    }
    return values, horizontal


def error_row(before, after, mask, circular=False):
    original = before[mask]
    corrected = after[mask]
    count = original.size
    if count == 0:
        return count, None, None
    difference = corrected - original
    if circular:
        difference = (difference + 180.0) % 360.0 - 180.0
    mean_absolute_error = float(np.mean(np.abs(difference)))
    mean_absolute_original = float(np.mean(np.abs(original)))
    relative_percent = (
        100.0 * mean_absolute_error / mean_absolute_original
        if mean_absolute_original > 0 else None
    )
    return count, mean_absolute_error, relative_percent


def region_rows(original, corrected, raw_horizontal, clean_horizontal, thresholds):
    raw_strength = original["strength"]
    clean_strength = corrected["strength"]
    regions = [("all", np.ones(raw_strength.shape, dtype=bool))]
    regions.extend(
        (f">{threshold:g} G", raw_strength > threshold)
        for threshold in thresholds
    )
    quantities = ("Br", "Btheta", "Bphi", "strength", "inclination", "azimuth")
    rows = []
    for region_name, region_mask in regions:
        for quantity in quantities:
            mask = region_mask
            if quantity in {"inclination", "azimuth"}:
                mask = mask & (raw_strength > 0) & (clean_strength > 0)
            if quantity == "azimuth":
                mask = mask & (raw_horizontal > 0) & (clean_horizontal > 0)
            count, absolute, relative = error_row(
                original[quantity], corrected[quantity], mask,
                circular=quantity == "azimuth",
            )
            rows.append((region_name, quantity, count, absolute, relative))
    return rows


def vector_stats(original, cleaned):
    """Retain the earlier RMS and mean vector-correction measures."""
    raw = [component[INTERIOR] for component in original]
    final = [component[INTERIOR] for component in cleaned]
    raw_strength = np.sqrt(sum(component**2 for component in raw))
    final_strength = np.sqrt(sum(component**2 for component in final))
    delta = [new - old for old, new in zip(raw, final)]
    correction = np.sqrt(sum(component**2 for component in delta))
    valid = (raw_strength > FIELD_FLOOR_G) & (final_strength > FIELD_FLOOR_G)
    cosine = sum(old[valid] * new[valid] for old, new in zip(raw, final)) / (
        raw_strength[valid] * final_strength[valid]
    )
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    strength_change = final_strength - raw_strength
    result = {
        "interior_points": raw_strength.size,
        "original_vector_rms_G": np.sqrt(np.mean(raw_strength**2)),
        "original_mean_strength_G": np.mean(raw_strength),
        "correction_vector_rms_G": np.sqrt(np.mean(correction**2)),
        "correction_mean_magnitude_G": np.mean(correction),
        "vector_rms_ratio": np.sqrt(np.mean(correction**2) / np.mean(raw_strength**2)),
        "mean_correction_ratio": np.mean(correction) / np.mean(raw_strength),
        "mean_absolute_strength_change_G": np.mean(np.abs(strength_change)),
        "mean_absolute_strength_change_ratio": np.mean(np.abs(strength_change)) / np.mean(raw_strength),
        "angle_valid_fraction": np.mean(valid),
        "angle_mean_deg": np.mean(angles),
        "angle_median_deg": np.median(angles),
        "angle_p90_deg": np.percentile(angles, 90),
    }
    for name, values in zip(("Bx", "By", "Bz"), delta):
        result[f"{name}_mean_absolute_change_G"] = np.mean(np.abs(values))
        result[f"{name}_rms_change_G"] = np.sqrt(np.mean(values**2))
    return result


def format_value(value):
    return "NA" if value is None else f"{value:.8g}"


def render_table(boundary, raw_path, clean_path, rows):
    lines = [
        f"Solution: {boundary}",
        f"Original field: {raw_path}",
        f"Cleaned field: {clean_path}",
        "Domain: common strictly interior grid; uniform-volume averages",
        "Region thresholds use original |B| (strictly greater than the stated G value).",
        "Br = Bz, Btheta = -By, Bphi = Bx.",
        "Inclination = atan2(Br, horizontal strength), degrees from horizontal.",
        "Azimuth = atan2(By, Bx), degrees; differences wrap into [-180, 180).",
        "Absolute error = mean(|cleaned - original|), in G or degrees.",
        "Relative error (%) = 100 * sum(|cleaned - original|) / sum(|original|).",
        "Angle rows exclude zero-strength vectors; azimuth also excludes zero horizontal field.",
        "An undefined relative error is printed as NA when the original denominator is zero.",
        "Angular relative percentages depend on the chosen angle zero; use degree errors for physical interpretation.",
        "",
        f"{'Region':<12} {'Quantity':<12} {'N':>10} {'Abs error':>16} {'Rel error %':>16} {'Unit':>5}",
        "-" * 78,
    ]
    for region, quantity, count, absolute, relative in rows:
        unit = "deg" if quantity in {"inclination", "azimuth"} else "G"
        lines.append(
            f"{region:<12} {quantity:<12} {count:>10d} "
            f"{format_value(absolute):>16} {format_value(relative):>16} {unit:>5}"
        )
    return "\n".join(lines) + "\n"


def write_earlier_stats_if_missing(boundary, raw_path, clean_path, original, final):
    target = result_path(boundary, "correction_stats", VELOCITY, SPARSE, "txt")
    if target.exists():
        return
    values = vector_stats(original, final)
    lines = [
        f"Solution: {boundary}",
        f"Original field: {raw_path}",
        f"Cleaned field: {clean_path}",
        "Domain: common strictly interior grid; uniform-volume averages",
        f"Angle mask: both field strengths > {FIELD_FLOOR_G:g} G",
        "",
        "Definitions:",
        "  vector_rms_ratio = RMS(|B_clean - B_raw|) / RMS(|B_raw|)",
        "  mean_correction_ratio = mean(|B_clean - B_raw|) / mean(|B_raw|)",
        "  mean_absolute_strength_change_ratio = mean(||B_clean| - |B_raw||) / mean(|B_raw|)",
        "", "Results:",
    ]
    lines.extend(f"  {key}: {float(value):.10g}" for key, value in values.items())
    with target.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(f"Saved {target}", flush=True)


def summary_path(boundary):
    folder = (Path(OUTPUT_ROOT) / boundary / f"sp{SPARSE}"
              if OUTPUT_ROOT else solution_dir(boundary, SPARSE))
    return folder / result_path(boundary, "error_summary", VELOCITY, SPARSE, "txt").name


def main():
    targets = {boundary: summary_path(boundary) for boundary in SOLUTION_TYPES}
    if not OVERWRITE_SUMMARY:
        existing = [path for path in targets.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "Summary already exists; set OUTPUT_ROOT to a new directory or "
                f"OVERWRITE_SUMMARY=True: {existing}"
            )
    raw_path = result_path("dirichlet_bc", "field_raw", VELOCITY, SPARSE)
    metadata_path = result_path("mixed_bc", "solver_metrics", VELOCITY, SPARSE, "json")
    shape = tuple(json.loads(metadata_path.read_text(encoding="utf-8"))["shape"])
    original, coordinates = load_grid(raw_path, ("Bx_cut", "By_cut", "Bz_cut"), shape)
    if not all(np.all(np.isfinite(component[INTERIOR])) for component in original):
        raise ValueError("The original field has nonfinite interior values")
    original_values, raw_horizontal = field_quantities(original)

    for boundary in SOLUTION_TYPES:
        clean_path = result_path(boundary, "field_clean", VELOCITY, SPARSE)
        final, _ = load_grid(clean_path, ("Bx", "By", "Bz"), shape, coordinates)
        if not all(np.all(np.isfinite(component[INTERIOR])) for component in final):
            raise ValueError(f"The cleaned field has nonfinite interior values: {clean_path}")
        clean_values, clean_horizontal = field_quantities(final)
        rows = region_rows(
            original_values, clean_values, raw_horizontal, clean_horizontal,
            STRENGTH_THRESHOLDS_G,
        )
        target = targets[boundary]
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w" if OVERWRITE_SUMMARY else "x", encoding="utf-8") as stream:
            stream.write(render_table(boundary, raw_path, clean_path, rows))
        print(f"Saved {target}", flush=True)
        write_earlier_stats_if_missing(boundary, raw_path, clean_path, original, final)


if __name__ == "__main__":
    main()
