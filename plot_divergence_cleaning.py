"""Report full-volume cleaning metrics or plot one underground vertical slice.

Run this file directly after editing the settings below. The full-volume
correction metric uses a ratio of integrals, never a mean of pointwise ratios.
The original backward-difference divergence with abs(dz) is retained.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reconstruction_files import solution_dir

# Local settings: edit these values and run this file directly.
VELOCITY = "0.5"
SPARSE = 3
DATA_DIR = solution_dir("mixed_bc", SPARSE)
INPUT_FILE = None  # None uses the matching Dirichlet raw field.
CLEAN_FILE = None  # None uses the mixed-boundary cleaned field.
Y_MM = None  # Set a y coordinate in Mm; None selects the strongest underground x-z plane.
Y_INDEX = None  # An interior integer y index takes precedence over Y_MM.
AUTO_Z_RANGE_MM = (-100.0, -10.0)  # Underground range used only for automatic plane selection.
COLOR_PERCENTILE = 99.5  # Shared symmetric limit for raw, clean, and difference panels.
DIV_SYMLOG_LINTHRESH = 1e-2  # G/km; linear zone around zero in both divergence panels.
ANGLE_FIELD_FLOOR_G = 10.0  # Exclude weak vectors from direction statistics and angle maps.
FIGURE_SIZE = (19.0, 9.2)  # Width and height of each three-row figure, in inches.
FIGURE_DPI = 180  # Resolution of the PNG outputs.
ORIENTATION_FONT_SCALE = 2.0  # Scale all text in the strength/angle figure relative to its old layout.
ORIENTATION_LINE_SCALE = 2.0  # Scale axis, tick, and colorbar outline widths in that figure.
ORIENTATION_COLORBAR_WIDTH = 0.82  # Fraction of each column used by its top colorbar.
OUTPUT_DIR = DATA_DIR / "slices" / "cleaning_comparison"  # Fixed final output directory.
FIGURE_KINDS = ()  # Use ("components", "orientation") to draw figures; empty updates metrics only.
WRITE_METRICS = True  # Update the full-volume metrics text file.
OVERWRITE_OUTPUT = True  # Replace only the selected fixed final outputs.

INTERIOR = (slice(1, -1),) * 3


def divergence(field, spacing):
    """Backward divergence only on the common strictly interior domain."""
    out = np.zeros(tuple(n - 2 for n in field[0].shape), dtype=np.float64)
    for axis, (component, step) in enumerate(zip(field, spacing)):
        previous = list(INTERIOR)
        previous[axis] = slice(0, -2)
        out += (component[INTERIOR] - component[tuple(previous)]) / step
    return out


def load_grid(path, columns, shape, coordinates=None, coord_names=("xx", "yy", "zz")):
    print(f"Reading {path.name}", flush=True)
    frame = pd.read_csv(path, usecols=[*coord_names, *columns])
    if len(frame) != np.prod(shape):
        raise ValueError(f"Incorrect row count in {path}: expected {shape}")
    axes = []
    for dimension, name in enumerate(coord_names):
        grid = frame[name].to_numpy().reshape(shape)
        selector = [0, 0, 0]
        selector[dimension] = slice(None)
        axis = grid[tuple(selector)].copy()
        broadcast_shape = [1, 1, 1]
        broadcast_shape[dimension] = shape[dimension]
        if not np.allclose(grid, axis.reshape(broadcast_shape), rtol=0, atol=1e-7):
            raise ValueError(f"Nonrectilinear or incorrectly ordered coordinates: {path}")
        if coordinates is not None and not np.allclose(axis, coordinates[dimension], rtol=0, atol=1e-7):
            raise ValueError(f"Coordinate mismatch: {path}")
        delta = np.diff(axis)
        if not np.all(np.isfinite(axis)) or delta[0] == 0 or not np.allclose(delta, delta[0]):
            raise ValueError(f"Nonuniform/invalid coordinates: {name}")
        axes.append(axis)
    return [frame[c].to_numpy(copy=True).reshape(shape) for c in columns], axes


def save(fig, directory, name, dpi=180):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=dpi)
    plt.close(fig)



def main():
    from divergence_cleaning_vertical import run
    run(data_dir=DATA_DIR, input_file=INPUT_FILE, velocity=VELOCITY, sparse=SPARSE,
        clean_file=CLEAN_FILE, y_mm=Y_MM, y_index=Y_INDEX,
        auto_z_range_mm=AUTO_Z_RANGE_MM, color_percentile=COLOR_PERCENTILE,
        div_symlog_linthresh=DIV_SYMLOG_LINTHRESH,
        angle_field_floor_g=ANGLE_FIELD_FLOOR_G,
        figure_size=FIGURE_SIZE, figure_dpi=FIGURE_DPI,
        orientation_font_scale=ORIENTATION_FONT_SCALE,
        orientation_line_scale=ORIENTATION_LINE_SCALE,
        orientation_colorbar_width=ORIENTATION_COLORBAR_WIDTH,
        output_dir=OUTPUT_DIR, overwrite_output=OVERWRITE_OUTPUT,
        figure_kinds=FIGURE_KINDS, write_metrics=WRITE_METRICS)


if __name__ == "__main__":
    main()
