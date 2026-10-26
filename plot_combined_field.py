"""Compatibility entry point for the combined subphotospheric/NLFFF view.

The maintained plot is plot_selected_field.py, which reads the edited seed
table and writes each run to a fresh result directory.
"""

from plot_selected_field import main


if __name__ == '__main__':
    main()
