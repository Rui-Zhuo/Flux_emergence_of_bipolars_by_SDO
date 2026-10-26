"""Optional field-line plots for a separately generated signed-z experiment."""

import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from reconstruction_files import DATA_ROOT, velocity_label

# Local settings. Set SIGNED_RUN to a completed signed-z solver output folder.
SIGNED_RUN = DATA_ROOT.parent / 'signed_z_experiment' / 'run_YYYYMMDD_HHMMSS'
VELOCITY = '0.5'
SPARSE = 3
GRID_SHAPE = (257, 171, 149)
COLOR_MODE = 'Btot'  # Btot, zmax, height, Br
LAYER = 'both'  # both, lower, upper
SEED_ID = None  # None previews every candidate.
PNG_ONLY = False
RUN_SELECTED = True
RUN_CANDIDATES = True
OUTPUT_DIR = None  # Create a new directory under SIGNED_RUN when None.


def load_signed_field(path):
    frame = pd.read_csv(path)
    if len(frame) != np.prod(GRID_SHAPE):
        raise ValueError(f'Unexpected field shape: {path}')
    arrays = {
        name: frame[name].to_numpy().reshape(GRID_SHAPE)
        for name in ('xx', 'yy', 'zz')
    }
    arrays.update({
        name: np.nan_to_num(frame[name].to_numpy().reshape(GRID_SHAPE), nan=0.0)
        for name in ('Bx', 'By', 'Bz')
    })
    return SimpleNamespace(**arrays)


def main():
    label = f'vel.{velocity_label(VELOCITY)}.sparse.{SPARSE}'
    field_path = SIGNED_RUN / f'field_clean_{label}.csv'
    if not field_path.is_file():
        raise FileNotFoundError(f'Set SIGNED_RUN to a completed solver output: {field_path}')
    source_seeds = DATA_ROOT / 'mixed_bc' / f'sp{SPARSE}' / 'seed_points'
    output = Path(OUTPUT_DIR) if OUTPUT_DIR else SIGNED_RUN / f'field_views_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir(parents=True, exist_ok=False)
    seed_dir = output / 'seed_points'
    seed_dir.mkdir()
    selected_seed = seed_dir / f'seed_table_set.selected.sparse.{SPARSE}.csv'
    all_seeds = seed_dir / f'seed_table_set.all.sparse.{SPARSE}.csv'
    shutil.copy2(source_seeds / selected_seed.name, selected_seed)
    shutil.copy2(source_seeds / all_seeds.name, all_seeds)

    # Configure shared settings before importing the plotting entry points.
    import combined_field_common as common
    common.SEED_DIR = seed_dir
    common.SEED_CSV = selected_seed
    common.SEED_TABLE_ALL = all_seeds
    common.load_under_field = lambda: load_signed_field(field_path)

    import plot_selected_field as selected
    import plot_seed_point_candidates as candidates
    selected.SEED_DIR = seed_dir
    selected.SEED_CSV = selected_seed
    selected.COLOR_MODE = COLOR_MODE
    selected.OUTPUT_DIR = output / 'selected_view'
    candidates.SEED_DIR = seed_dir
    candidates.SEED_TABLE_ALL = all_seeds
    candidates.VELOCITY = VELOCITY
    if RUN_SELECTED:
        selected.main()
    if RUN_CANDIDATES:
        lower = load_signed_field(field_path)
        upper = common.load_upper_field()
        if LAYER in ('both', 'lower'):
            candidates.preview_layer('lower', lower, lower, upper, SEED_ID, PNG_ONLY, False)
        if LAYER in ('both', 'upper'):
            candidates.preview_layer('upper', upper, lower, upper, SEED_ID, PNG_ONLY, False)
    print(f'Saved signed-z plots in {output}')


if __name__ == '__main__':
    main()
