"""Shared field loading and scene styling for seed previews and final plots.

Dependencies: numpy 1.26.4, pandas 2.1.4, PyVista 0.46.3, pyfits.
Seed: not applicable; no random sampling is used.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from astropy.io import fits as py
import pyvista as pv

from utils_field_visualize import (
    plot_top_boundary_plane,
    plot_bottom_boundary_plane,
    plot_front_boundary_plane,
    plot_back_boundary_plane,
    plot_right_boundary_plane,
    plot_left_boundary_plane,
)
from reconstruction_files import result_path, solution_dir


SCRIPT_DIR = Path(__file__).resolve().parent
# Local settings shared by the two field-line plotting scripts.
VELOCITY = '0.5'
SPARSE = 3
UNDER_FIELD = result_path('mixed_bc', 'field_clean', VELOCITY, SPARSE)
UNDER_SHAPE = (257, 171, 149)
SEED_DIR = solution_dir('mixed_bc', SPARSE) / 'seed_points'
SEED_CSV = SEED_DIR / f'seed_table_set.selected.sparse.{SPARSE}.csv'
SEED_TABLE_ALL = SEED_DIR / f'seed_table_set.all.sparse.{SPARSE}.csv'
UPPER_FIELD = SCRIPT_DIR / 'NLFFF_opti' / 'sparse_factor=10' / 'nonlinearfff.fits'
UPPER_SPACING_KM = 3646.0
CABS = 3000
# G per normalized NLFFF unit, verified against matching photospheric pixels.
UPPER_FIELD_NORMALIZATION_G = 2188.9


def load_under_field():
    """Read the selected subphotospheric solution."""
    data = pd.read_csv(UNDER_FIELD)
    if len(data) != np.prod(UNDER_SHAPE):
        raise ValueError(f'Unexpected field shape: {UNDER_FIELD}')
    xx, yy, zz = (data[column].to_numpy().reshape(UNDER_SHAPE)
                  for column in ('xx', 'yy', 'zz'))
    Bx, By, Bz = (
        np.nan_to_num(data[column].to_numpy().reshape(UNDER_SHAPE), nan=0.0)
        for column in ('Bx', 'By', 'Bz')
    )
    return SimpleNamespace(xx=xx, yy=yy, zz=zz, Bx=Bx, By=By, Bz=Bz)


def load_upper_field():
    """Read the NLFFF field using the existing spatial calibration."""
    with py.open(str(UPPER_FIELD)) as hdu:
        data = hdu[0].data
        bx, by, bz = (np.nan_to_num(data[index], nan=0.0) for index in range(3))

    m, n, k = bx.shape
    dx = dy = dz = UPPER_SPACING_KM
    x_arr = np.linspace(0, dx * (m - 1), m)
    y_arr = np.linspace(0, dy * (n - 1), n)
    z_arr = np.linspace(0, dz * (k - 1), k)
    yy, xx, zz = np.meshgrid(y_arr, x_arr, z_arr)
    return SimpleNamespace(xx=xx, yy=yy, zz=zz, Bx=bx, By=by, Bz=bz, x_arr=x_arr)


def add_scene_context(plotter, under, upper, include_outline=False):
    """Add the original five Bz boundary planes and camera/axis styling."""
    if include_outline:
        bounds = (
            np.min(under.xx), np.max(under.xx),
            np.min(under.yy), np.max(under.yy),
            np.min(under.zz), np.max(under.zz),
        )
        plotter.add_mesh(
            pv.Box(bounds=bounds).outline(),
            color='#30343b',
            line_width=2,
            render_lines_as_tubes=True,
        )

    opacity = 0.9
    clim = [-1000, 1000]
    sc_factor = 1.0
    boundary_actors = {}
    for face_name, boundary_function in (
        ('top', plot_top_boundary_plane),
        ('bottom', plot_bottom_boundary_plane),
        ('front', plot_front_boundary_plane),
        # ('back', plot_back_boundary_plane),
        ('right', plot_right_boundary_plane),
        ('left', plot_left_boundary_plane),
    ):
        actors_before = set(plotter.actors)
        boundary_function(
            under.xx, under.yy, under.zz,
            under.Bx, under.By, under.Bz, plotter,
            opacity=opacity, scale_factor=sc_factor, cmap='bwr', clim=clim,
        )
        new_actors = set(plotter.actors) - actors_before
        if len(new_actors) != 1:
            raise RuntimeError(f'Expected one actor for the {face_name} boundary')
        boundary_actors[face_name] = plotter.actors[new_actors.pop()]

    max_x = np.max(upper.x_arr)
    plotter.camera_position = [
        (max_x * 0.5, -max_x * 2, max_x * 0.7),
        (max_x * 0.5, 0, -max_x * 0.05),
        (0, 0, 1),
    ]
    plotter.add_axes(
        color='#30343b',
        x_color='#c93c3c',
        y_color='#27864a',
        z_color='#315fc4',
        line_width=3,
    )
    return boundary_actors


def save_box_projections(plotter, boundary_actors, under, upper, output_stem):
    """Save front and top orthographic PNGs with one background wall each."""
    output_stem = Path(output_stem)
    x_min = min(np.min(under.xx), np.min(upper.xx))
    x_max = max(np.max(under.xx), np.max(upper.xx))
    y_min = min(np.min(under.yy), np.min(upper.yy))
    y_max = max(np.max(under.yy), np.max(upper.yy))
    z_min = min(np.min(under.zz), np.min(upper.zz))
    z_max = max(np.max(under.zz), np.max(upper.zz))
    x_mid, y_mid, z_mid = (x_min+x_max)/2, (y_min+y_max)/2, (z_min+z_max)/2
    distance = 3 * max(x_max-x_min, y_max-y_min, z_max-z_min)
    aspect = plotter.window_size[0] / plotter.window_size[1]

    original_camera = [tuple(value) for value in plotter.camera_position]
    original_parallel = plotter.camera.parallel_projection
    original_scale = plotter.camera.parallel_scale
    original_visibility = {name: actor.visibility for name, actor in boundary_actors.items()}

    plotter.show(interactive=False, auto_close=False)
    try:
        views = {
            'front': {
                'background': 'front',
                'camera': [(x_mid, y_min-distance, z_mid),
                           (x_mid, y_mid, z_mid), (0, 0, 1)],
                'horizontal_span': x_max-x_min,
                'vertical_span': z_max-z_min,
            },
            'top': {
                'background': 'bottom',
                'camera': [(x_mid, y_mid, z_max+distance),
                           (x_mid, y_mid, z_mid), (0, 1, 0)],
                'horizontal_span': x_max-x_min,
                'vertical_span': y_max-y_min,
            },
        }
        output_paths = {}
        for view_name, view in views.items():
            for face_name, actor in boundary_actors.items():
                actor.visibility = face_name == view['background']
            plotter.camera_position = view['camera']
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = 0.65 * max(
                view['vertical_span'], view['horizontal_span']/aspect
            )
            plotter.render()
            output_path = output_stem.with_name(f'{output_stem.name}.view.{view_name}.png')
            if output_path.exists():
                raise FileExistsError(output_path)
            plotter.screenshot(output_path, transparent_background=False,
                               return_img=False)
            output_paths[view_name] = output_path
    finally:
        for face_name, actor in boundary_actors.items():
            actor.visibility = original_visibility[face_name]
        plotter.camera_position = original_camera
        if original_parallel:
            plotter.enable_parallel_projection()
        else:
            plotter.disable_parallel_projection()
        plotter.camera.parallel_scale = original_scale
        plotter.render()

    return output_paths
