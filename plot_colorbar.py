"""Save standalone Br and |B| colorbars with triangular extensions."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Save figures without requiring a desktop GUI backend.
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from utils_field_visualize import _BR_CMAP, _STREAMLINE_CMAP
from combined_field_common import CABS, SEED_DIR

# Local settings
OUTPUT_DIR = SEED_DIR.parent / 'cbar'  # Fixed final output directory.
OVERWRITE_FINAL = True  # Explicitly replace final colorbars when rerunning.
BR_LIMITS = (-CABS, CABS)  # Br range in gauss.
BTOT_LIMITS = (0, CABS)  # Field magnitude range in gauss.
TICK_COUNT = 5  # Number of evenly spaced labeled ticks.
DPI = 300  # PNG resolution.
VERTICAL_SIZE = (1.6, 4.5)  # Canvas size in inches.
HORIZONTAL_SIZE = (4.5, 1.4)  # Canvas size in inches.
BAR_THICKNESS_SCALE = 0.5  # Fraction of the original bar thickness; keep its length.
LABEL_SIZE = 12  # Colorbar label font size.
TICK_SIZE = 10  # Tick label font size.
EXTEND = 'both'  # Add triangular tips at both ends.
OUTPUT_FORMATS = ('png', 'pdf')  # Raster and vector outputs.


def plot_single_colorbar(vmin, vmax, cmap='bwr', label='', vertical=True,
                         figsize=None, tick_num=TICK_COUNT, dpi=DPI):
    """Create a colorbar without a dummy image or unused plot area."""
    if figsize is None:
        figsize = VERTICAL_SIZE if vertical else HORIZONTAL_SIZE
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_axes((0.20, 0.10, 0.25 * BAR_THICKNESS_SCALE, 0.80) if vertical
                      else (0.10, 0.55, 0.80, 0.22 * BAR_THICKNESS_SCALE))
    scalar = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar = fig.colorbar(scalar, cax=ax,
                        orientation='vertical' if vertical else 'horizontal',
                        ticks=np.linspace(vmin, vmax, tick_num),
                        extend=EXTEND, extendrect=False)
    cbar.set_label(label, fontsize=LABEL_SIZE, labelpad=6)
    cbar.ax.tick_params(labelsize=TICK_SIZE)
    return fig, ax, cbar


def main():
    output = Path(OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    final_paths = [output / f'cbar.{name}.{orientation}.{extension}'
                   for name in ('Br', 'Btot') for orientation in ('horizontal', 'vertical')
                   for extension in OUTPUT_FORMATS]
    if not OVERWRITE_FINAL and any(path.exists() for path in final_paths):
        raise FileExistsError('Final colorbars already exist; enable OVERWRITE_FINAL to replace them.')
    for name, limits, cmap, label in (
        ('Br', BR_LIMITS, _BR_CMAP, 'Br (G)'),
        ('Btot', BTOT_LIMITS, _STREAMLINE_CMAP, '|B| (G)'),
    ):
        for vertical in (False, True):
            orientation = 'vertical' if vertical else 'horizontal'
            fig, _, _ = plot_single_colorbar(*limits, cmap=cmap, label=label,
                                             vertical=vertical)
            for extension in OUTPUT_FORMATS:
                path = output / f'cbar.{name}.{orientation}.{extension}'
                fig.savefig(path, bbox_inches='tight', pad_inches=0.05)
                print(f'Colorbar saved to: {path.resolve()}')
            plt.close(fig)


if __name__ == '__main__':
    main()
