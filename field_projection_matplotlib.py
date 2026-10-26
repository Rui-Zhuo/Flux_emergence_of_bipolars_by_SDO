"""Project original streamline centerlines onto Matplotlib boundary maps.

All adjustable plotting settings are supplied by plot_selected_field.py.
"""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from utils_field_visualize import _BR_CMAP, _STREAMLINE_CMAP


def _segments(lines, vertical_index, scalar_name, width, coordinate_scale):
    """Respect each VTK polyline, including separate forward/backward branches."""
    segments, values, depths, widths = [], [], [], []
    depth_index = 1 if vertical_index == 2 else 2
    for line in lines:
        connectivity = line.lines
        scalar = np.asarray(line.point_data[scalar_name])
        offset = 0
        while offset < connectivity.size:
            count = int(connectivity[offset])
            ids = connectivity[offset + 1:offset + 1 + count]
            offset += count + 1
            if count < 2:
                continue
            points = line.points[ids]
            projected = points[:, (0, vertical_index)] * coordinate_scale
            segments.extend(np.stack((projected[:-1], projected[1:]), axis=1))
            values.extend((scalar[ids[:-1]] + scalar[ids[1:]]) / 2)
            depths.extend((points[:-1, depth_index] + points[1:, depth_index]) / 2)
            widths.extend([width] * (count - 1))
    return segments, values, depths, widths


def save_field_projections(under, lower_lines, upper_lines, output_stem, *,
                           scalar_name, color_mode, clim, colorbar_title,
                           tick_count, dpi, figsize, coordinate_scale, coordinate_unit,
                           boundary_limits, boundary_alpha, front_line_widths,
                           top_line_widths, font_size, top_font_size,
                           top_axis_line_width, frame_line_width, front_top_padding,
                           x_limits, front_limits, top_limits):
    """Draw boundary samples and colored centerlines in physical coordinates."""
    cmap = _BR_CMAP if color_mode == 'Br' else _STREAMLINE_CMAP
    norm = Normalize(*clim)
    # Use one x interval for both projections, including every visible streamline.
    all_lines = lower_lines + upper_lines
    common_xmin = min(np.min(under.xx), *(np.min(line.points[:, 0]) for line in all_lines))
    common_xmax = max(np.max(under.xx), *(np.max(line.points[:, 0]) for line in all_lines))
    common_x_limits = x_limits if x_limits is not None else (
        common_xmin * coordinate_scale, common_xmax * coordinate_scale
    )
    output_paths = {}
    for view, vertical_index, limits in (('front', 2, front_limits), ('top', 1, top_limits)):
        fig = Figure(figsize=figsize, dpi=dpi, layout='constrained')
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        if view == 'front':
            horizontal, vertical, field = under.xx[:, 1, :], under.zz[:, 1, :], under.Bz[:, 1, :]
        else:
            horizontal, vertical, field = under.xx[:, :, -2], under.yy[:, :, -2], under.Bz[:, :, -2]
        horizontal = horizontal * coordinate_scale
        vertical = vertical * coordinate_scale
        ax.pcolormesh(horizontal, vertical, field, shading='gouraud', cmap='bwr',
                      vmin=boundary_limits[0], vmax=boundary_limits[1], alpha=boundary_alpha,
                      rasterized=True)
        segments, values, depths, widths = [], [], [], []
        line_widths = front_line_widths if view == 'front' else top_line_widths
        for lines, width in zip((lower_lines, upper_lines), line_widths):
            data = _segments(lines, vertical_index, scalar_name, width, coordinate_scale)
            for target, source in zip((segments, values, depths, widths), data):
                target.extend(source)
        if not segments:
            raise ValueError('No streamline segments available for projection.')
        segments = np.asarray(segments)
        order = np.argsort(depths)
        if view == 'front':
            order = order[::-1]
        collection = LineCollection(segments[order], cmap=cmap, norm=norm,
                                    linewidths=np.asarray(widths)[order], antialiased=True)
        collection.set_array(np.asarray(values)[order])
        ax.add_collection(collection)
        # Fit the actual boundary and traced lines, excluding empty reconstruction volume.
        ymin = min(vertical.min(), segments[:, :, 1].min())
        ymax = max(vertical.max(), segments[:, :, 1].max())
        ax.set_xlim(common_x_limits)
        if limits is not None:
            ax.set_ylim(limits)
        else:
            ax.set_ylim(ymin, ymax + front_top_padding if view == 'front' else ymax)
        ax.set_aspect('equal', adjustable='box')
        if view == 'front':
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.hlines(0, *common_x_limits, colors='black', linewidth=frame_line_width,
                      zorder=5)
            # Retain the right edge only for the boundary below the photosphere.
            ax.vlines(common_x_limits[1], ax.get_ylim()[0], 0,
                      colors='black', linewidth=frame_line_width, zorder=5)
        view_font_size = top_font_size if view == 'top' else font_size
        ax.set_xlabel(f'x ({coordinate_unit})', fontsize=view_font_size)
        ax.set_ylabel(f'{"z" if view == "front" else "y"} ({coordinate_unit})', fontsize=view_font_size)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=tick_count, integer=True, steps=[1, 2, 2.5, 5, 10]))
            axis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
        ax.tick_params(labelsize=view_font_size, direction='out',
                       width=top_axis_line_width if view == 'top' else None)
        if view == 'top':
            for spine in ax.spines.values():
                spine.set_linewidth(top_axis_line_width)
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                            orientation='horizontal', fraction=0.055, pad=0.08)
        cbar.set_label(colorbar_title, fontsize=view_font_size)
        cbar.ax.tick_params(labelsize=view_font_size,
                             width=top_axis_line_width if view == 'top' else None)
        if view == 'top':
            cbar.outline.set_linewidth(top_axis_line_width)
        output_path = Path(output_stem).with_name(f'{Path(output_stem).name}.view.{view}.png')
        fig.savefig(output_path, bbox_inches='tight', pad_inches=0.04)
        fig.clear()
        output_paths[view] = output_path
    return output_paths
