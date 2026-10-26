"""Requested two-row diagnostics using the original abs(dz) operator only."""
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_divergence_cleaning import INTERIOR, divergence, load_grid, save
from reconstruction_files import result_path, velocity_label


def scalar_stats(before, after, mask=None, circular=False):
    if mask is None:
        mask = np.isfinite(before) & np.isfinite(after)
    delta = after[mask] - before[mask]
    if circular:
        delta = (delta + 180) % 360 - 180
    if not delta.size:
        return {"count": 0}
    absolute = np.abs(delta)
    return {
        "count": int(delta.size),
        "mean_signed_change": float(delta.mean()),
        "mean_absolute_change": float(absolute.mean()),
        "rms_change": float(np.sqrt(np.mean(delta**2))),
        "median_absolute_change": float(np.median(absolute)),
        "p90_absolute_change": float(np.percentile(absolute, 90)),
    }


def derived(field):
    bx, by, bz = field
    horizontal = np.hypot(bx, by)
    strength = np.hypot(horizontal, bz)
    elevation = np.degrees(np.arctan2(bz, horizontal))
    azimuth = np.degrees(np.arctan2(by, bx))
    return strength, elevation, azimuth, horizontal


def summarize(before, after, floor):
    raw_strength, raw_elevation, raw_azimuth, raw_horizontal = derived(before)
    clean_strength, clean_elevation, clean_azimuth, clean_horizontal = derived(after)
    valid = (raw_strength > floor) & (clean_strength > floor)
    azimuth_valid = valid & (raw_horizontal > floor) & (clean_horizontal > floor)
    correction_squared = sum((clean - raw) ** 2 for raw, clean in zip(before, after))
    result = {
        "component_changes_G": {
            name: scalar_stats(raw, clean)
            for name, raw, clean in zip(
                ("Br", "Btheta", "Bphi"),
                (before[2], -before[1], before[0]),
                (after[2], -after[1], after[0]),
            )
        },
        "strength_changes_G": scalar_stats(raw_strength, clean_strength),
        "rms_vector_correction_ratio": float(
            np.sqrt(np.mean(correction_squared) / np.mean(raw_strength**2))
        ),
        "mean_vector_correction_ratio": float(
            np.mean(np.sqrt(correction_squared)) / np.mean(raw_strength)
        ),
        "mean_absolute_strength_change_ratio": float(
            np.mean(np.abs(clean_strength - raw_strength)) / np.mean(raw_strength)
        ),
        "elevation_change_deg": scalar_stats(raw_elevation, clean_elevation, valid),
        "azimuth_wrapped_change_deg": scalar_stats(
            raw_azimuth, clean_azimuth, azimuth_valid, circular=True
        ),
        "angle_valid_fraction": float(valid.mean()),
        "azimuth_valid_fraction": float(azimuth_valid.mean()),
    }
    if np.any(valid):
        dot = sum(raw[valid] * clean[valid] for raw, clean in zip(before, after))
        cosine = dot / (raw_strength[valid] * clean_strength[valid])
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        result["vector_angle_deg"] = {
            "mean": float(angles.mean()),
            "median": float(np.median(angles)),
            "p90": float(np.percentile(angles, 90)),
        }
    else:
        result["vector_angle_deg"] = None
    return result


def divergence_stats(before, after):
    return {
        f"{stage}_{metric}": float(function(values))
        for stage, values in (("before", before), ("after", after))
        for metric, function in (
            ("rms", lambda x: np.sqrt(np.mean(x**2))),
            ("max_abs", lambda x: np.max(np.abs(x))),
            ("mean_abs", lambda x: np.mean(np.abs(x))),
        )
    }


def plot_rows(pairs, x, y, titles, units, cmaps, limits, output, name, heading):
    columns = len(pairs)
    figure, axes = plt.subplots(
        2, columns, figsize=(5.3 * columns, 7.8), squeeze=False, layout='constrained'
    )
    for column, ((before, after), title, unit, cmap, limit) in enumerate(
        zip(pairs, titles, units, cmaps, limits)
    ):
        if limit is None:
            scale = max(
                float(np.nanmax(np.abs(before))),
                float(np.nanmax(np.abs(after))),
                1e-14,
            )
            limit = (-scale, scale)
        for row, values in enumerate((before, after)):
            axis = axes[row, column]
            image = axis.pcolormesh(
                x / 1000, y / 1000, values.T, cmap=cmap,
                vmin=limit[0], vmax=limit[1], shading='auto', rasterized=True,
            )
            axis.set(
                title=f'{"Before" if row == 0 else "After"}: {title}',
                xlabel='x (Mm)', ylabel='y (Mm)',
            )
            axis.set_aspect('equal')
        figure.colorbar(image, ax=axes[:, column].tolist(), label=unit, shrink=0.85, pad=0.02)
    figure.suptitle(heading + '\nShared before/after scale in each column', fontsize=12)
    save(figure, output, name)


def run(*, data_dir, input_file=None, velocity="0.5", sparse=3, height_mm=-50.0,
        z_index=None, field_floor=10.0, output_dir=None):
    if field_floor <= 0:
        raise ValueError("FIELD_FLOOR_G must be positive")
    folder = Path(data_dir).resolve()
    metadata_path = result_path('mixed_bc', 'solver_metrics', velocity, sparse, 'json')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    shape = tuple(metadata['shape'])
    original = Path(input_file) if input_file else result_path('dirichlet_bc', 'field_raw', velocity, sparse)
    cleaned = result_path('mixed_bc', 'field_clean', velocity, sparse)
    before, coordinates = load_grid(original, ('Bx_cut', 'By_cut', 'Bz_cut'), shape)
    after, _ = load_grid(cleaned, ('Bx', 'By', 'Bz'), shape, coordinates)
    z = coordinates[2]
    index = z_index if z_index is not None else int(np.argmin(np.abs(z - height_mm * 1000)))
    if not 1 <= index < shape[2] - 1:
        raise ValueError('Select an interior z layer; boundary divergence is undefined')
    if z_index is None and not min(z) <= height_mm * 1000 <= max(z):
        raise ValueError('Requested height is outside the saved volume')
    output = (Path(output_dir) if output_dir else
              folder / f'slice_z{index:03d}_{datetime.now():%Y%m%d_%H%M%S_%f}')
    output.mkdir(parents=True, exist_ok=False)
    spacing = (
        coordinates[0][1] - coordinates[0][0],
        coordinates[1][1] - coordinates[1][0],
        abs(z[1] - z[0]),
    )
    raw_volume = [component[INTERIOR] for component in before]
    clean_volume = [component[INTERIOR] for component in after]
    if not all(np.all(np.isfinite(component)) for component in raw_volume + clean_volume):
        raise ValueError('Nonfinite interior magnetic field')
    raw_divergence = divergence(before, spacing)
    clean_divergence = divergence(after, spacing)
    raw_slice = [component[:, :, index - 1] for component in raw_volume]
    clean_slice = [component[:, :, index - 1] for component in clean_volume]
    raw_div_slice = raw_divergence[:, :, index - 1]
    clean_div_slice = clean_divergence[:, :, index - 1]
    result = {
        'solution': 'mixed_bc',
        'original_field': str(original),
        'after_field': str(cleaned),
        'z_index': index,
        'actual_height_Mm': float(z[index] / 1000),
        'field_floor_G': field_floor,
        'definitions': {
            'divergence': 'backward differences, z denominator = abs(delta_z)',
            'components': 'Br=Bz, Btheta=-By, Bphi=Bx',
            'elevation': 'atan2(Br, sqrt(Bphi^2+Btheta^2)), degrees from horizontal',
            'azimuth': 'atan2(By,Bx), degrees from +x toward +y, [-180,180]',
            'angle_masks': 'both strengths > floor; azimuth also requires both horizontal magnitudes > floor',
            'domain': 'common strictly interior, uniform-volume averages',
        },
        'volume': summarize(raw_volume, clean_volume, field_floor),
        'slice': summarize(raw_slice, clean_slice, field_floor),
    }
    result['volume']['divergence_G_per_km'] = divergence_stats(raw_divergence, clean_divergence)
    result['slice']['divergence_G_per_km'] = divergence_stats(raw_div_slice, clean_div_slice)
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'pdf.fonttype': 42})
    x, y = coordinates[0][1:-1], coordinates[1][1:-1]
    heading = f'Original-formula mixed boundary, z = {z[index] / 1000:.2f} Mm (index {index})'
    depth = f'{abs(z[index] / 1000):.2f}'.replace('.', 'p') + 'Mm'
    label = f'vel.{velocity_label(velocity)}.depth.{depth}'
    plot_rows(
        [(raw_div_slice, clean_div_slice)], x, y,
        ['Divergence'], ['G / km'], ['RdBu_r'], [None],
        output, f'divergence_{label}', heading,
    )
    plot_rows(
        [(raw_slice[2], clean_slice[2]), (-raw_slice[1], -clean_slice[1]),
         (raw_slice[0], clean_slice[0])],
        x, y, ['Br', 'Btheta', 'Bphi'], ['G'] * 3,
        ['RdBu_r'] * 3, [None] * 3, output, f'field_components_{label}', heading,
    )
    raw_strength, raw_elevation, raw_azimuth, raw_horizontal = derived(raw_slice)
    clean_strength, clean_elevation, clean_azimuth, clean_horizontal = derived(clean_slice)
    valid = (raw_strength > field_floor) & (clean_strength > field_floor)
    azimuth_valid = valid & (raw_horizontal > field_floor) & (clean_horizontal > field_floor)
    plot_rows(
        [(raw_strength, clean_strength),
         (np.where(valid, raw_elevation, np.nan), np.where(valid, clean_elevation, np.nan)),
         (np.where(azimuth_valid, raw_azimuth, np.nan),
          np.where(azimuth_valid, clean_azimuth, np.nan))],
        x, y, ['|B|', 'Elevation', 'Azimuth'], ['G', 'deg', 'deg'],
        ['viridis', 'RdBu_r', 'twilight'],
        [(0, max(raw_strength.max(), clean_strength.max())), (-90, 90), (-180, 180)],
        output, f'strength_angles_{label}',
        heading + f'; angles masked below {field_floor:g} G',
    )
    with (output / f'slice_metrics_{label}.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f'Saved: {output}', flush=True)
