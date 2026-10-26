"""Generate an editable seed CSV and HTML/PNG previews for each seed.

Dependencies: numpy 1.26.4, pandas 2.1.4, PyVista 0.46.3, pyfits.
Seed: not applicable; seed points are selected deterministically.
"""

import re

import numpy as np
import pyvista as pv

from combined_field_common import (
    CABS, SEED_DIR, SEED_TABLE_ALL, UPPER_FIELD_NORMALIZATION_G, VELOCITY,
    add_scene_context, load_under_field, load_upper_field,
)
from reconstruction_files import velocity_label
from utils_field_visualize import (
    deduplicate_seed_groups, export_plotter_html, get_start_points,
    load_seed_point_table, plot_streamlines, prepare_streamline_grid,
    save_combined_seed_points_csv,
)


# Local settings
REGENERATE_SEED_CSV = False  # True replaces the all-seeds table.
LAYER = 'both'  # both, lower, upper
SEED_ID = None  # None previews every seed.
PNG_ONLY = False
MISSING_ONLY = True  # Skip previews that already exist.


def get_under_seed_groups(under):
    Bmod_under = np.sqrt(under.Bx**2 + under.By**2 + under.Bz**2)
    seeds = get_start_points(
        xx=under.xx, yy=under.yy, zz=under.zz,
        Bmod=Bmod_under,
        start_point_type=1,
        Bc_low=1000,
        Bc_high=2600,
    )
    return deduplicate_seed_groups({'seed_point_1': seeds})


def get_upper_seed_groups(upper):
    Bmod_upper = np.sqrt(upper.Bx**2 + upper.By**2 + upper.Bz**2)
    seeds = get_start_points(
        xx=upper.xx, yy=upper.yy, zz=upper.zz,
        Bmod=Bmod_upper,
        start_point_type=1,
        Bc_low=0.11,
        Bc_high=0.14,
    )
    return deduplicate_seed_groups({'seed_point_1': seeds})


def preview_layer(layer, field, under, upper, only_seed_id=None,
                  png_only=True, missing_only=False):
    table = load_seed_point_table(SEED_TABLE_ALL)
    table = table[table['layer'] == layer]
    if only_seed_id is not None:
        table = table[table['seed_id'] == only_seed_id]
        if table.empty:
            print(f'No {layer} seed with ID {only_seed_id}')
            return
    if table.empty:
        print(f'No {layer} seed points in {SEED_TABLE_ALL}')
        return

    scale_factor = 1e-3 if layer == 'lower' else 1e1  # Original tracing vectors.
    scalar_scale_factor = 1.0 if layer == 'lower' else UPPER_FIELD_NORMALIZATION_G
    thres_factor = 50 if layer == 'lower' else 10000
    linewidth = 40 if layer == 'lower' else 10
    clim = [0, CABS]
    grid = prepare_streamline_grid(
        field.xx, field.yy, field.zz,
        field.Bx, field.By, field.Bz,
        scale_factor=scale_factor, thres_factor=thres_factor,
        scalar_scale_factor=scalar_scale_factor,
    )

    html_dir = SEED_DIR / 'html'
    png_dir = SEED_DIR / 'png'
    html_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    for row in table.itertuples(index=False):
        seed_id = str(row.seed_id)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', seed_id):
            raise ValueError(f'Unsafe seed ID for a filename: {seed_id}')
        match = re.fullmatch(r'seed_point_(\d+)_(\d+)', seed_id)
        if not match:
            raise ValueError(f'Unexpected seed ID: {seed_id}')
        group, number = match.groups()
        stem = f'seed_{layer}_id.{group}-{number}.vel.{velocity_label(VELOCITY)}'
        html_path = html_dir / f'{stem}.html'
        png_path = png_dir / f'{stem}.png'
        if missing_only and png_path.exists() and (png_only or html_path.exists()):
            continue
        if png_path.exists() or (not png_only and html_path.exists()):
            raise FileExistsError(f'Preview already exists: {stem}')
        point = np.array([[row.x, row.y, row.z]], dtype=float)
        plotter = pv.Plotter(off_screen=True, window_size=[1600, 1200])
        try:
            plotter.set_background('white')
            plotter.enable_anti_aliasing('ssaa')
            plot_streamlines(
                xx=field.xx, yy=field.yy, zz=field.zz,
                Bx=field.Bx, By=field.By, Bz=field.Bz,
                start_points=point,
                label='|B|', scale_factor=scale_factor,
                thres_factor=thres_factor, clim=clim,
                linewidth=linewidth, plot_box=False,
                plotter_existed=plotter, streamline_grid=grid,
            )
            has_line = bool(plotter.actors)
            add_scene_context(plotter, under, upper, include_outline=True)
            plotter.add_text(f'{layer}: {seed_id}', position='upper_left',
                             font_size=14, color='#202020')
            plotter.screenshot(png_path, transparent_background=False, return_img=False)
            if not png_only:
                export_plotter_html(plotter, html_path)
        finally:
            plotter.close()

        status = 'line_drawn' if has_line else 'no_visible_line'
        output_paths = str(png_path) if png_only else f'{html_path}, {png_path}'
        print(f'{layer} {seed_id}: {status} -> {output_paths}')


def main():

    under = load_under_field()
    upper = load_upper_field()
    if REGENERATE_SEED_CSV or not SEED_TABLE_ALL.exists():
        lower_groups = get_under_seed_groups(under)
        upper_groups = get_upper_seed_groups(upper)
        save_combined_seed_points_csv(
            {'lower': lower_groups, 'upper': upper_groups},
            SEED_TABLE_ALL,
        )
    if LAYER in ('both', 'lower'):
        preview_layer('lower', under, under, upper, SEED_ID,
                      PNG_ONLY, MISSING_ONLY)
    if LAYER in ('both', 'upper'):
        preview_layer('upper', upper, under, upper, SEED_ID,
                      PNG_ONLY, MISSING_ONLY)


if __name__ == '__main__':
    main()
