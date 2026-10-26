"""Plot enabled field lines in four color modes and save two projections.

Dependencies: numpy 1.26.4, pandas 2.1.4, Matplotlib 3.10.8,
PyVista 0.46.3, pyfits.
Seed: not applicable; no random sampling is used.
"""

import numpy as np
from pathlib import Path

from combined_field_common import (
    CABS, SEED_CSV, SEED_DIR, UPPER_FIELD_NORMALIZATION_G,
    add_scene_context, load_under_field, load_upper_field,
)
from utils_field_visualize import export_plotter_html, load_seed_points_csv, plot_streamlines
from field_projection_matplotlib import save_field_projections


# Local settings
COLOR_MODE = 'Btot'  # Btot, zmax, height, Br
OUTPUT_DIR = SEED_DIR.parent / 'fieldlines'  # Fixed final output directory.
OVERWRITE_FINAL = True  # Explicitly replace the final figures when rerunning.
PROJECTION_TICK_COUNT = 6  # Approximate number of nice integer coordinate ticks.
PROJECTION_DPI = 300  # Raster output resolution.
PROJECTION_FIGSIZE = (9, 7)  # Figure size in inches.
PROJECTION_COORDINATE_SCALE = 0.001  # Convert km coordinates to Mm.
PROJECTION_COORDINATE_UNIT = 'Mm'  # Unit shown on both coordinate axes.
PROJECTION_BOUNDARY_LIMITS = (-1000, 1000)  # Boundary Br limits in gauss.
PROJECTION_BOUNDARY_ALPHA = 0.9  # Boundary plane opacity.
PROJECTION_FRONT_LINE_WIDTHS = (2.5, 1.4)  # Lower and upper line widths in points.
PROJECTION_TOP_LINE_WIDTHS = (3.6, 2.1)  # Lower and upper top-view lines, 1.5x wider.
PROJECTION_FONT_SIZE = 14  # Coordinate and colorbar font size.
PROJECTION_TOP_FONT_SIZE = 18  # Top-view fonts, 1.5x larger.
PROJECTION_TOP_AXIS_LINE_WIDTH = 1.0  # Top-view axes and ticks, 1.5x wider.
PROJECTION_FRAME_LINE_WIDTH = 1.0  # Front-view boundary frame width in points.
PROJECTION_FRONT_TOP_PADDING = 5.0  # Extra space above the highest front-view line, in Mm.
PROJECTION_X_LIMITS = None  # Optional horizontal limits in the displayed unit.
PROJECTION_FRONT_LIMITS = None  # Optional z limits in the displayed unit.
PROJECTION_TOP_LIMITS = None  # Optional y limits in the displayed unit.


def main():
    if COLOR_MODE not in ('Btot', 'zmax', 'height', 'Br'):
        raise ValueError(f'Unsupported COLOR_MODE: {COLOR_MODE}')
    if not SEED_CSV.exists():
        raise FileNotFoundError(
            f'{SEED_CSV} is missing. Run plot_seed_point_candidates.py first.'
        )

    seeds_under = load_seed_points_csv(SEED_CSV, layer='lower')
    seeds_upper = load_seed_points_csv(SEED_CSV, layer='upper')
    if len(seeds_under) + len(seeds_upper) == 0:
        raise ValueError('No enabled seed points remain in the seed CSV.')
    output = Path(OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    stem = f'selected_field_color.{COLOR_MODE}'
    final_paths = [output / f'{stem}.view.{view}.{extension}'
                   for view, extension in (('interactive', 'html'), ('front', 'png'), ('top', 'png'))]
    if not OVERWRITE_FINAL and any(path.exists() for path in final_paths):
        raise FileExistsError('Final figures already exist; enable OVERWRITE_FINAL to replace them.')

    under = load_under_field()
    upper = load_upper_field()
    z_bottom = min(np.min(under.zz), np.min(upper.zz))
    z_top = max(np.max(under.zz), np.max(upper.zz))
    color_limits = {
        'Btot': [0, CABS],
        'zmax': [z_bottom, z_top],
        'height': [0, z_top-z_bottom],
        'Br': [-CABS, CABS],
    }
    scalar_names = {'Btot': '|B|', 'zmax': 'zmax', 'height': 'height', 'Br': 'Bz'}
    bar_titles = {
        'Btot': '|B| (G)',
        'zmax': 'Apex z (km)',
        'height': 'Height above box bottom (km)',
        'Br': 'Br = Bz (G)',
    }
    clim = color_limits[COLOR_MODE]

    lower_lines, upper_lines = [], []
    sc_factor = 1e-3  # Keep the original tracing vectors.
    plotter = plot_streamlines(
        xx=under.xx, yy=under.yy, zz=under.zz,
        Bx=under.Bx, By=under.By, Bz=under.Bz,
        start_points=seeds_under,
        label='|B|',
        scale_factor=sc_factor,
        scalar_scale_factor=1.0,
        thres_factor=50,
        clim=clim,
        linewidth=40,
        plot_box=True,
        color_mode=COLOR_MODE,
        height_origin_z=z_bottom,
        streamline_records=lower_lines,
    )

    sc_factor = 1e1  # Keep the original tracing vectors.
    plotter = plot_streamlines(
        xx=upper.xx, yy=upper.yy, zz=upper.zz,
        Bx=upper.Bx, By=upper.By, Bz=upper.Bz,
        start_points=seeds_upper,
        label='|B|',
        scale_factor=sc_factor,
        scalar_scale_factor=UPPER_FIELD_NORMALIZATION_G,
        thres_factor=10000,
        clim=clim,
        linewidth=10,
        plot_box=False,
        plotter_existed=plotter,
        color_mode=COLOR_MODE,
        height_origin_z=z_bottom,
        streamline_records=upper_lines,
    )

    scalar_name = scalar_names[COLOR_MODE]
    field_mapper = next(
        (actor.mapper for actor in plotter.actors.values()
         if actor.mapper.scalar_visibility and actor.mapper.array_name == scalar_name),
        None,
    )
    if field_mapper is None:
        raise RuntimeError('No field line was drawn; cannot create the colorbar.')
    plotter.add_scalar_bar(
        title=bar_titles[COLOR_MODE], mapper=field_mapper,
        vertical=False, position_x=0.25, position_y=0.03,
        width=0.50, height=0.08,
        n_labels=5, color='#202020',
        title_font_size=17, label_font_size=13,
        fmt='%.0f',
    )

    add_scene_context(plotter, under, upper)
    html_path = output / f'{stem}.view.interactive.html'
    export_plotter_html(plotter, html_path)
    print(f'Interactive figure saved to: {html_path.resolve()}')

    projection_stem = output / stem
    for view_name, image_path in save_field_projections(
        under, lower_lines, upper_lines, projection_stem,
        scalar_name=scalar_name, color_mode=COLOR_MODE, clim=clim,
        colorbar_title=bar_titles[COLOR_MODE], tick_count=PROJECTION_TICK_COUNT,
        dpi=PROJECTION_DPI, figsize=PROJECTION_FIGSIZE,
        coordinate_scale=PROJECTION_COORDINATE_SCALE, coordinate_unit=PROJECTION_COORDINATE_UNIT,
        boundary_limits=PROJECTION_BOUNDARY_LIMITS, boundary_alpha=PROJECTION_BOUNDARY_ALPHA,
        front_line_widths=PROJECTION_FRONT_LINE_WIDTHS,
        top_line_widths=PROJECTION_TOP_LINE_WIDTHS,
        font_size=PROJECTION_FONT_SIZE, top_font_size=PROJECTION_TOP_FONT_SIZE,
        top_axis_line_width=PROJECTION_TOP_AXIS_LINE_WIDTH,
        frame_line_width=PROJECTION_FRAME_LINE_WIDTH,
        front_top_padding=PROJECTION_FRONT_TOP_PADDING,
        x_limits=PROJECTION_X_LIMITS, front_limits=PROJECTION_FRONT_LIMITS,
        top_limits=PROJECTION_TOP_LIMITS,
    ).items():
        print(f'{view_name.capitalize()} projection saved to: {image_path.resolve()}')
    plotter.close()


if __name__ == '__main__':
    main()
