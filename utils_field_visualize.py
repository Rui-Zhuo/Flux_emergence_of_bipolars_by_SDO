import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pyvista as pv
import asyncio
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap


# Remove only the darkest blue end of jet to retain bright blue and cyan.
_STREAMLINE_CMAP = LinearSegmentedColormap.from_list(
    'jet_without_dark_blue',
    plt.get_cmap('jet')(np.linspace(0.18, 1.0, 256)),
)
_BR_CMAP = plt.get_cmap('bwr').resampled(256)
# _STREAMLINE_CMAP = plt.get_cmap('jet').resampled(256)
# _STREAMLINE_CMAP = LinearSegmentedColormap.from_list(
#     'jet_no_blue',
#     plt.get_cmap('jet')(np.linspace(0.50, 1.0, 256)),
# )


def export_plotter_html(plotter, filename):
    """Export an interactive PyVista scene without requiring nest_asyncio."""
    try:
        import nest_asyncio  # noqa: F401
    except ImportError:
        from pyvista.trame.jupyter import launch_server

        async def _export():
            server = launch_server()
            await server.ready
            plotter.export_html(filename)
            await server.stop()

        asyncio.run(_export())
    else:
        plotter.export_html(filename)

def select_start_indices(F, xx, yy, zz, z_ind, thres, save_dir):
    """
    获取三维数组指定z剖面内数值超过阈值的点,并返回其坐标
    
    参数:
        F: 三维数组
        xx, yy, zz: 对应的网格坐标
        z_ind: z方向的剖面序号
        thres: 阈值
    """
    slice_data = F[:, :, z_ind]
    
    x_indices, y_indices = np.where(np.abs(slice_data) > thres)

    indices_data = []
    
    for x_ind, y_ind in zip(x_indices, y_indices):
        indices_data.append([x_ind, y_ind, z_ind, F[x_ind, y_ind, z_ind]])
    
    df = pd.DataFrame(indices_data, columns=['x_ind', 'y_ind', 'z_ind', 'field'])
    df.to_csv(save_dir+'start_indices.csv', index=False)

def load_start_points(xx, yy, zz, save_dir, save_name='start_indices.csv'):
    """
    从保存的索引CSV文件中加载点，并生成对应的坐标点列表
    
    参数:
        xx, yy, zz: 原始网格坐标（三维数组）
        csv_path: 索引CSV文件路径，默认为'start_indices.csv'
        
    返回:
        start_points: 包含坐标的numpy数组列表，与select_start_points返回格式一致
    """
    df = pd.read_csv(save_dir + save_name)
    start_points = []
    
    for _, row in df.iterrows():
        x_ind = int(row['x_ind'])
        y_ind = int(row['y_ind'])
        z_ind = int(row['z_ind'])
        
        x_coord = xx[x_ind, y_ind, z_ind]
        y_coord = yy[x_ind, y_ind, z_ind]
        z_coord = zz[x_ind, y_ind, z_ind]
        
        start_points.append(np.array([x_coord, y_coord, z_coord]))
    
    return start_points


def save_seed_points_csv(seed_groups, csv_path):
    """Save labeled seed-point groups to an editable CSV file."""
    records = []
    for seed_type, points in seed_groups.items():
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            continue
        points = points.reshape(-1, 3)
        for index, (x_coord, y_coord, z_coord) in enumerate(points, start=1):
            records.append({
                'seed_id': f'{seed_type}_{index:05d}',
                'seed_type': seed_type,
                'x': x_coord,
                'y': y_coord,
                'z': z_coord,
                'enabled': 1,
                'note': '',
            })

    columns = ['seed_id', 'seed_type', 'x', 'y', 'z', 'enabled', 'note']
    seed_table = pd.DataFrame(records, columns=columns)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    seed_table.to_csv(csv_path, index=False, encoding='utf-8-sig', float_format='%.17g')
    print(f'Saved {len(seed_table)} seed points to: {csv_path.resolve()}')
    return seed_table


def deduplicate_seed_groups(seed_groups):
    """Keep the first occurrence of each exact coordinate across ordered groups."""
    seen = set()
    unique_groups = {}
    for seed_type, points in seed_groups.items():
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        unique_points = []
        for point in points:
            key = tuple(point)
            if key not in seen:
                seen.add(key)
                unique_points.append(point)
        unique_groups[seed_type] = np.asarray(unique_points, dtype=float).reshape(-1, 3)
        print(f'{seed_type}: {len(points)} candidates, {len(unique_points)} after deduplication')
    return unique_groups


def save_combined_seed_points_csv(layer_groups, csv_path):
    """Save both magnetic domains in one editable seed-point CSV."""
    records = []
    for layer, seed_groups in layer_groups.items():
        for seed_type, points in seed_groups.items():
            points = np.asarray(points, dtype=float).reshape(-1, 3)
            for index, (x_coord, y_coord, z_coord) in enumerate(points, start=1):
                records.append({
                    'layer': layer,
                    'seed_id': f'{seed_type}_{index:05d}',
                    'seed_type': seed_type,
                    'x': x_coord,
                    'y': y_coord,
                    'z': z_coord,
                    'enabled': 1,
                    'note': '',
                })

    columns = ['layer', 'seed_id', 'seed_type', 'x', 'y', 'z', 'enabled', 'note']
    table = pd.DataFrame(records, columns=columns)
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False, encoding='utf-8-sig', float_format='%.17g')
    print(f'Saved {len(table)} seed points to: {csv_path.resolve()}')
    return table


def load_seed_points_csv(csv_path, seed_types=None, layer=None):
    """Load enabled seed points from an editable labeled CSV file."""
    csv_path = Path(csv_path)
    seed_table = pd.read_csv(csv_path, encoding='utf-8-sig')
    required_columns = {'seed_type', 'x', 'y', 'z'}
    missing_columns = required_columns.difference(seed_table.columns)
    if missing_columns:
        missing_text = ', '.join(sorted(missing_columns))
        raise ValueError(f'Missing columns in {csv_path}: {missing_text}')

    if layer is not None:
        if 'layer' not in seed_table.columns:
            raise ValueError(f'Missing layer column in {csv_path}')
        seed_table = seed_table[seed_table['layer'] == layer]

    if seed_types is not None:
        seed_types = np.atleast_1d(seed_types).astype(str)
        seed_table = seed_table[seed_table['seed_type'].astype(str).isin(seed_types)]

    if 'enabled' in seed_table.columns:
        disabled_values = {'0', 'false', 'no', 'off'}
        enabled_text = seed_table['enabled'].fillna(1).astype(str).str.strip().str.lower()
        seed_table = seed_table[~enabled_text.isin(disabled_values)]

    coordinate_columns = ['x', 'y', 'z']
    coordinates = seed_table[coordinate_columns].apply(pd.to_numeric, errors='raise').to_numpy(dtype=float)
    finite_rows = np.all(np.isfinite(coordinates), axis=1)
    coordinates = coordinates[finite_rows]

    type_counts = seed_table.loc[finite_rows, 'seed_type'].value_counts(sort=False)
    count_text = ', '.join(f'{seed_type}: {count}' for seed_type, count in type_counts.items())
    print(f'Loaded {len(coordinates)} seed points from {csv_path.name} ({count_text})')
    return coordinates.reshape(-1, 3)


def load_seed_point_table(csv_path):
    """Read the full seed table, including disabled rows and their IDs."""
    csv_path = Path(csv_path)
    table = pd.read_csv(csv_path, encoding='utf-8-sig')
    required = {'layer', 'seed_id', 'seed_type', 'x', 'y', 'z', 'enabled'}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f'Missing columns in {csv_path}: {", ".join(sorted(missing))}')
    if table['seed_id'].isna().any() or table.duplicated(['layer', 'seed_id']).any():
        raise ValueError(f'Seed IDs must be nonempty and unique within each layer in {csv_path}')
    if not table['layer'].isin(('lower', 'upper')).all():
        raise ValueError(f'Layer must be lower or upper in {csv_path}')
    for column in ('x', 'y', 'z'):
        table[column] = pd.to_numeric(table[column], errors='raise')
    if not np.isfinite(table[['x', 'y', 'z']].to_numpy(dtype=float)).all():
        raise ValueError(f'Seed coordinates must be finite in {csv_path}')
    return table

def get_start_points(xx, yy, zz, Bmod, start_point_type=1, Bc_low=1e3, Bc_high=None, input_start_points=None):
    '''
    Generate seed start points for 3D magnetic field streamlines.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid coordinates
        - Bmod: (m,n,k) array
            Original un-scaled magnetic field magnitude |B|
        - start_point_type: integer
            0 for even distributed;
            1 for magnitude filtered top/bottom planes (iz=5, iz=-5), support Bmod between [Bc_low, Bc_high];
            2 for magnitude filtered full volume;
            3 for magnitude filtered single plane iz=-75;
            4 use externally provided start_points directly
        - Bc_low: float
            Lower threshold of field magnitude for selecting seed points
        - Bc_high: float / None
            Upper threshold of field magnitude; if None, only filter Bmod > Bc_low
        - input_start_points: list/np.ndarray
            Custom input seed points, only valid when start_point_type=4

    OUTPUT:
        - start_points: np.ndarray (N,3)
            Seed point coordinates for streamline integration
    '''
    m, n, k = Bmod.shape
    xx_range = np.max(xx) - np.min(xx)
    yy_range = np.max(yy) - np.min(yy)
    zz_range = np.max(zz) - np.min(zz)

    if start_point_type == 0:  # even distributed
        start_x = np.linspace(np.min(xx)+xx_range/10, np.max(xx)-xx_range/10, 12)
        start_y = np.linspace(np.min(yy)+yy_range/10, np.max(yy)-yy_range/10, 12)
        # start_z = [np.min(zz)+zz_range/10, np.max(zz)-zz_range/10]
        start_z = [np.min(zz)+zz_range/10]
        start_points = np.array([[x, y, z] for x in start_x for y in start_y for z in start_z])

    elif start_point_type == 1:  # by field magnitude in top and bottom planes, with upper & lower bound
        start_points = []
        iz_top, iz_bot = 5, -5
        for ix in range(0, m, 2):
            for iy in range(0, n, 2):
                # Judge top plane point
                val_top = Bmod[ix, iy, iz_top]
                flag_top = val_top > Bc_low
                if Bc_high is not None:
                    flag_top = flag_top and (val_top < Bc_high)
                if flag_top:
                    start_points.append(np.array([xx[ix, iy, iz_top], yy[ix, iy, iz_top], zz[ix, iy, iz_top]]))

                # Judge bottom plane point
                val_bot = Bmod[ix, iy, iz_bot]
                flag_bot = val_bot > Bc_low
                if Bc_high is not None:
                    flag_bot = flag_bot and (val_bot < Bc_high)
                if flag_bot:
                    start_points.append(np.array([xx[ix, iy, iz_bot], yy[ix, iy, iz_bot], zz[ix, iy, iz_bot]]))
        start_points = np.array(start_points)

    elif start_point_type == 2:  # by field magnitude in volume (only use lower bound Bc_low for compatibility)
        start_points = []
        for ix in range(0, m, 2):
            for iy in range(0, n, 2):
                for iz in range(0, k, 2):
                    if Bmod[ix, iy, iz] > Bc_low:
                        start_points.append(np.array([xx[ix, iy, iz], yy[ix, iy, iz], zz[ix, iy, iz]]))
        start_points = np.array(start_points)

    elif start_point_type == 3:  # by field magnitude in specific planes iz=-75 (only use lower bound Bc_low for compatibility)
        start_points = []
        iz = -75
        for ix in range(0, m, 2):
            for iy in range(0, n, 2):
                if Bmod[ix, iy, iz] > Bc_low:
                    start_points.append(np.array([xx[ix, iy, iz], yy[ix, iy, iz], zz[ix, iy, iz]]))
        start_points = np.array(start_points)

    elif start_point_type == 4:
        start_points = np.array(input_start_points)
    else:
        raise ValueError(f"Unsupported start_point_type = {start_point_type}")

    return start_points

def prepare_streamline_grid(xx, yy, zz, Bx, By, Bz, scale_factor=1e-3,
                            thres_factor=20, scalar_scale_factor=None):
    """Keep tracing vectors unchanged while scaling color scalars separately."""
    if scalar_scale_factor is None:
        scalar_scale_factor = scale_factor
    trace_bx = Bx * scale_factor
    trace_by = By * scale_factor
    trace_bz = Bz * scale_factor
    trace_bmod = np.sqrt(trace_bx**2 + trace_by**2 + trace_bz**2)
    thres = np.max(trace_bmod) / thres_factor
    mask = trace_bmod < thres
    trace_bx[mask] = 0
    trace_by[mask] = 0
    trace_bz[mask] = 0

    grid = pv.StructuredGrid(xx, yy, zz)
    grid['Bx'] = np.where(mask, 0, Bx * scalar_scale_factor).ravel(order='F')
    grid['By'] = np.where(mask, 0, By * scalar_scale_factor).ravel(order='F')
    grid['Bz'] = np.where(mask, 0, Bz * scalar_scale_factor).ravel(order='F')
    grid['B'] = np.column_stack((
        trace_bx.ravel(order='F'),
        trace_by.ravel(order='F'),
        trace_bz.ravel(order='F'),
    ))
    grid['|B|'] = (trace_bmod * scalar_scale_factor / scale_factor).ravel(order='F')
    grid.set_active_vectors('B')
    return grid


def plot_streamlines(xx, yy, zz, Bx, By, Bz, start_points, label='|B|', scale_factor=1e-3,
                     thres_factor=20, clim=[-1000, 1000], linewidth=3, plot_box=True,
                     plotter_existed=False, streamline_grid=None, color_mode=None,
                     height_origin_z=None, scalar_scale_factor=None,
                     streamline_records=None):
    '''
    Plot the streamlines of a 3D vector field by pyvista.
    Start points are precomputed and passed as input argument, no internal seed generation logic.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - start_points: np.ndarray (N,3)
            Precomputed seed points from get_start_points()
        - label: str, '|B|' or 'Bz'
            Scalar field used for streamline coloring
        - scale_factor: float
            Scaling factor of the tracing vectors, default to 1e-3
        - scalar_scale_factor: float or None
            Scaling factor for magnetic color scalars; None uses scale_factor
        - thres_factor: float
            Threshold factor to mask weak magnetic field
        - clim: list
            Color limits for the scalar field
        - linewidth: float
            Width of the streamlines
        - plot_box: bool
            Whether to draw structured grid outline box
        - plotter_existed: pv.Plotter or False
            Reuse existing pyvista plotter object if provided
        - color_mode: str or None
            Btot, zmax, height, or Br; None preserves label-based coloring
        - height_origin_z: float or None
            Global box-bottom z coordinate used by height mode
        - streamline_records: list or None
            Append accepted centerlines with point scalars for 2D projection.

    OUTPUT:
        - plotter: pv.Plotter object
            Pyvista object used for plotting
    '''
    grid = streamline_grid
    if grid is None:
        grid = prepare_streamline_grid(
            xx, yy, zz, Bx, By, Bz, scale_factor, thres_factor,
            scalar_scale_factor=scalar_scale_factor,
        )

    # Plotting the streamlines
    if plotter_existed:
        plotter = plotter_existed
    else:
        plotter = pv.Plotter(window_size=[1600, 1200])
        plotter.set_background('white')
        plotter.enable_anti_aliasing('ssaa')

    axis_lines = (xx[:, 0, 0], yy[0, :, 0], zz[0, 0, :])
    grid_spacings = []
    for axis_line in axis_lines:
        axis_diff = np.abs(np.diff(axis_line))
        axis_diff = axis_diff[axis_diff > 0]
        if axis_diff.size > 0:
            grid_spacings.append(np.median(axis_diff))
    tube_radius = np.min(grid_spacings) * linewidth / 50

    edge_thres = 1e2
    for point in start_points:
        try:
            streamline = grid.streamlines(
                vectors='B',
                start_position=point,
                integration_direction='both',
                max_steps=20000000,
            )
            if streamline.points.size > 0:
                plot_flag = True
                end_point = streamline.points[-1]
                # if (np.abs(end_point[0] - np.min(xx)) > edge_thres and np.abs(end_point[0] - np.max(xx)) > edge_thres and \
                #     np.abs(end_point[1] - np.min(yy)) > edge_thres and np.abs(end_point[1] - np.max(yy)) > edge_thres and \
                #     np.abs(end_point[2] - np.min(zz)) > edge_thres and np.abs(end_point[2] - np.max(zz)) > edge_thres):
                #     plot_flag = False
                if (np.abs(end_point[2] - np.min(zz)) > edge_thres and np.abs(end_point[2] - np.max(zz)) > edge_thres):
                    plot_flag = False
                if plot_flag:
                    if color_mode == 'zmax':
                        streamline.point_data['zmax'] = np.full(
                            streamline.n_points, np.max(streamline.points[:, 2])
                        )
                    elif color_mode == 'height':
                        origin_z = np.min(zz) if height_origin_z is None else height_origin_z
                        streamline.point_data['height'] = streamline.points[:, 2] - origin_z

                    if streamline_records is not None:
                        # Preserve centerlines and connectivity before creating display tubes.
                        streamline_records.append(streamline.copy(deep=True))
                    streamline_tube = streamline.tube(
                        radius=tube_radius,
                        n_sides=12,
                        capping=True,
                    )
                    if color_mode is not None:
                        scalar_name = {
                            'Btot': '|B|',
                            'zmax': 'zmax',
                            'height': 'height',
                            'Br': 'Bz',
                        }.get(color_mode)
                        if scalar_name is None:
                            raise ValueError(f'Unsupported color_mode = {color_mode}')
                        plotter.add_mesh(
                            streamline_tube,
                            scalars=scalar_name,
                            cmap=_BR_CMAP if color_mode == 'Br' else _STREAMLINE_CMAP,
                            clim=clim,
                            show_scalar_bar=False,
                            ambient=0.35,
                            diffuse=0.65,
                            specular=0.15,
                            specular_power=15,
                        )
                    elif label == '|B|':
                        plotter.add_mesh(
                            streamline_tube,
                            scalars='|B|',
                            cmap=_STREAMLINE_CMAP,
                            # cmap='jet',
                            clim=clim,
                            show_scalar_bar=False,
                            ambient=0.35,
                            diffuse=0.65,
                            specular=0.15,
                            specular_power=15,
                        )
                                        # scalar_bar_args={'position_x': 0, 'position_y': 0.9, 'width': 0.5, 'height': 0.08}
                    elif label == 'Bz':
                        plotter.add_mesh(
                            streamline_tube,
                            scalars='Bz',
                            cmap='PiYG_r',
                            clim=clim,
                            show_scalar_bar=False,
                            ambient=0.35,
                            diffuse=0.65,
                            specular=0.15,
                            specular_power=15,
                        )
                                        # scalar_bar_args={'position_x': 0, 'position_y': 0.9, 'width': 0.5, 'height': 0.08}
                    # plotter.add_mesh(streamline.tube(radius=0.02), lighting=False)
        except ValueError as e:
            print(f"Encountered an error for start point {point}: {e}")
            continue

    # Plotting outline box
    if plot_box:
        outline = grid.outline()
        plotter.add_mesh(
            outline,
            color='#30343b',
            line_width=2,
            render_lines_as_tubes=True,
        )

    return plotter

def plot_arrows(xx, yy, zz, Bx, By, Bz, step=5, scale_factor=1, offset = 5000):
    '''
    This function is used to plot the arrows of a 3D vector field by pyvista.
    
    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - step: integer
            Sample step for plotting, default to 5
        - scale_factor: float
            Scaling factor of the arrows, default to 1
    
    OUTPUT:
        - plotter: object
            Pyvista object used for plotting
    '''
    # Resampling grid and data
    xx_step = xx[::step, ::step, ::step]
    yy_step = yy[::step, ::step, ::step]
    zz_step = zz[::step, ::step, ::step]
    Bx_step = Bx[::step, ::step, ::step] * scale_factor
    By_step = By[::step, ::step, ::step] * scale_factor
    Bz_step = Bz[::step, ::step, ::step] * scale_factor

    # Creating pyVista grids
    vectors = np.stack((Bx_step.ravel(), By_step.ravel(), Bz_step.ravel()), axis=1)
    points = np.stack((xx_step.ravel(), yy_step.ravel(), zz_step.ravel()), axis=1)

    # Creating arrows
    grid = pv.PolyData(points)
    grid['vectors'] = vectors
    Bz_step_offset = (Bz_step + offset) / np.sqrt(3)
    grid['Bz_value'] = np.stack((Bz_step_offset.ravel(), Bz_step_offset.ravel(), Bz_step_offset.ravel()), axis=1)
    arrows = grid.glyph(orient='vectors', scale=1, factor=8)
        
    # Plotting the arrows
    plotter = pv.Plotter()
    Bz_step_abs_max = np.nanmax(np.abs(Bz_step))
    plotter.add_mesh(arrows, scalars='Bz_value', cmap='PiYG', clim=[offset-Bz_step_abs_max, offset+Bz_step_abs_max], \
        scalar_bar_args={'title': 'Fz', 'position_x': 0, 'position_y': 0.9, 'width': 0.5, 'height': 0.08})
    
    # Plotting outline box
    outline = grid.outline()
    plotter.add_mesh(outline, color='black', line_width=2)
    
    return plotter

def plot_top_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray',clim=[-1000, 1000]):
    '''
    Only plot upper top boundary plane (z slice index 1) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
        - clim_clip: float
            Clipping factor for the color limits, default to 0.6
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for bottom/top plane
    Bz_bot = Bz[:, :, -2].T
    Bz_top = Bz[:, :, 1].T
    Bz_top_abs_max = np.max(np.abs(Bz_top))
    Bz_bot_abs_max = np.max(np.abs(Bz_bot))

    # Build bottom plane grid
    z_min = np.min(zz)
    plane_bot = pv.StructuredGrid(xx[:, :, -2], yy[:, :, -2], np.full_like(xx[:, :, -2], z_min))
    plane_bot['Bz (G)'] = Bz_bot.flatten()

    # Build top plane grid
    z_max = np.max(zz)
    plane_top = pv.StructuredGrid(xx[:, :, 1], yy[:, :, 1], np.full_like(xx[:, :, 1], z_max))
    plane_top['Bz (G)'] = Bz_top.flatten()

    plotter.add_mesh(
        plane_top,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return


def plot_bottom_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray', clim=[-1000, 1000]):
    '''
    Only plot lower bottom boundary plane (z slice index -2) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
        - clim: list
            Color limits for the plot, default to [-1000, 1000]
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for bottom/top plane
    Bz_bot = Bz[:, :, -2].T
    Bz_top = Bz[:, :, 1].T
    Bz_top_abs_max = np.max(np.abs(Bz_top))
    Bz_bot_abs_max = np.max(np.abs(Bz_bot))

    # Build bottom plane grid
    z_min = np.min(zz)
    plane_bot = pv.StructuredGrid(xx[:, :, -2], yy[:, :, -2], np.full_like(xx[:, :, -2], z_min))
    plane_bot['Bz (G)'] = Bz_bot.flatten()

    # Build top plane grid
    z_max = np.max(zz)
    plane_top = pv.StructuredGrid(xx[:, :, 1], yy[:, :, 1], np.full_like(xx[:, :, 1], z_max))
    plane_top['Bz (G)'] = Bz_top.flatten()

    plotter.add_mesh(
        plane_bot,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return


def plot_front_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray', clim=[-1000, 1000]):
    '''
    Only plot front boundary plane (y slice index 1) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for front/back plane
    Bz_front = Bz[:, 1, :].T
    Bz_back = Bz[:, -2, :].T
    Bz_front_abs_max = np.max(np.abs(Bz_front))
    Bz_back_abs_max = np.max(np.abs(Bz_back))

    # Build front plane grid
    y_max = np.max(yy)
    plane_front = pv.StructuredGrid(xx[:, 1, :], np.full_like(xx[:, 1, :], y_max), zz[:, 1, :])
    plane_front['Bz (G)'] = Bz_front.flatten()

    # Build back plane grid
    y_min = np.min(yy)
    plane_back = pv.StructuredGrid(xx[:, -2, :], np.full_like(xx[:, -2, :], y_min), zz[:, -2, :])
    plane_back['Bz (G)'] = Bz_back.flatten()

    plotter.add_mesh(
        plane_front,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return


def plot_back_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray', clim=[-1000, 1000]):
    '''
    Only plot back boundary plane (y slice index -2) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for front/back plane
    Bz_front = Bz[:, 1, :].T
    Bz_back = Bz[:, -2, :].T
    Bz_front_abs_max = np.max(np.abs(Bz_front))
    Bz_back_abs_max = np.max(np.abs(Bz_back))

    # Build front plane grid
    y_max = np.max(yy)
    plane_front = pv.StructuredGrid(xx[:, 1, :], np.full_like(xx[:, 1, :], y_max), zz[:, 1, :])
    plane_front['Bz (G)'] = Bz_front.flatten()

    # Build back plane grid
    y_min = np.min(yy)
    plane_back = pv.StructuredGrid(xx[:, -2, :], np.full_like(xx[:, -2, :], y_min), zz[:, -2, :])
    plane_back['Bz (G)'] = Bz_back.flatten()


    plotter.add_mesh(
        plane_back,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return


def plot_right_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray', clim=[-1000, 1000]):
    '''
    Only plot right boundary plane (x slice index -2) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for left/right plane
    Bz_left = Bz[1, :, :].T
    Bz_right = Bz[-2, :, :].T
    Bz_left_abs_max = np.max(np.abs(Bz_left))
    Bz_right_abs_max = np.max(np.abs(Bz_right))

    # Build left plane grid
    x_min = np.min(xx)
    plane_left = pv.StructuredGrid(np.full_like(xx[1, :, :], x_min), yy[1, :, :], zz[1, :, :])
    plane_left['Bz (G)'] = Bz_left.flatten()

    # Build right plane grid
    x_max = np.max(xx)
    plane_right = pv.StructuredGrid(np.full_like(xx[-2, :, :], x_max), yy[-2, :, :], zz[-2, :, :])
    plane_right['Bz (G)'] = Bz_right.flatten()

    plotter.add_mesh(
        plane_right,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return


def plot_left_boundary_plane(xx, yy, zz, Bx, By, Bz, plotter, opacity=1, scale_factor=1, cmap='gray', clim=[-1000, 1000]):
    '''
    Only plot left boundary plane (x slice index 1) filled Bz contour.

    INPUT:
        - xx, yy, zz: (m,n,k) array
            Three-dimensional grid
        - Bx, By, Bz: (m,n,k) array
            Three components of the vector magnetic field defined on a 3D grid
        - plotter: pv.Plotter object
            Pyvista plotter to add mesh to
        - scale_factor: float
            Scaling factor of the boundary field, default to 1 G per input unit
    '''
    # Scaling the vector fields
    Bx = Bx * scale_factor
    By = By * scale_factor
    Bz = Bz * scale_factor

    # Extract Bz slice for left/right plane
    Bz_left = Bz[1, :, :].T
    Bz_right = Bz[-2, :, :].T
    Bz_left_abs_max = np.max(np.abs(Bz_left))
    Bz_right_abs_max = np.max(np.abs(Bz_right))

    # Build left plane grid
    x_min = np.min(xx)
    plane_left = pv.StructuredGrid(np.full_like(xx[1, :, :], x_min), yy[1, :, :], zz[1, :, :])
    plane_left['Bz (G)'] = Bz_left.flatten()

    # Build right plane grid
    x_max = np.max(xx)
    plane_right = pv.StructuredGrid(np.full_like(xx[-2, :, :], x_max), yy[-2, :, :], zz[-2, :, :])
    plane_right['Bz (G)'] = Bz_right.flatten()

    plotter.add_mesh(
        plane_left,
        scalars='Bz (G)',
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        show_scalar_bar=False
        # scalar_bar_args={
        #     'title': 'Bz (G)',
        #     'position_x': 0,
        #     'position_y': 0.8,
        #     'width': 0.5,
        #     'height': 0.08
        # }
    )
    return
