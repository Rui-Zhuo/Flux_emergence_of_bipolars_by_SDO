"""Audit and plot the downloaded mixed-boundary Poisson projection.

Run: python plot_divergence_cleaning.py
Inputs are read-only. Figures (PNG/PDF), metrics and depth profiles go to work.
The signed-z audit is essential: the legacy solver uses abs(dz), although saved
z decreases and the reconstruction notebook defines Bz = Br (outward positive).
Dependencies: numpy, pandas, matplotlib. No random sampling is used.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_DATA = Path("E:/Research/Work/Flux_emergence_of_bipolars_by_SDO/reconstruction/sparse_factor=3")
# ===== 历史审计版本的本地参数（常规三张切面图请运行 plot_divergence_cleaning.py） =====
DATA_DIR = DEFAULT_DATA
INPUT_FILE = None
OUTPUT_DIR = None  # 自动新建输出目录
VELOCITY = "0.5"
SOLUTION = "mixed_top_neumann"  # 或 mixed_top_neumann_signed_z，同时调整 DATA_DIR
DEPTHS_MM = [10, 50, 100]  # 正深度
FIELD_FLOOR_G = 10.0
# ============================================================================

INTERIOR = (slice(1, -1),) * 3
DIV_LABELS = {"signed_z": "Physical signed-z", "solver_abs_dz": "Legacy |dz| audit"}


def rms(a, axis=None):
    return np.sqrt(np.mean(np.square(a), axis=axis))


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


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180)
    plt.close(fig)


def panel(ax, x, y, values, title, limit, unit="G", ylabel="y (Mm)"):
    artist = ax.pcolormesh(x / 1000, y / 1000, values.T, shading="auto",
                           cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
    ax.set(title=title, xlabel="x (Mm)", ylabel=ylabel)
    ax.set_aspect("equal")
    ax.figure.colorbar(artist, ax=ax, pad=0.02, shrink=0.85, label=unit)


def field_figure(before, after, coords, index, output, name, title):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout="constrained")
    for j, component in enumerate(("Bx", "By", "Bz")):
        a, b = before[j][:-1, :-1, index], after[j][:-1, :-1, index]
        delta = b - a
        limit = max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-12)
        for k, (values, label, scale) in enumerate(((a, "Before", limit), (b, "After", limit),
                         (delta, "After - before", max(np.max(np.abs(delta)), 1e-12)))):
            panel(axes[j, k], coords[0][:-1], coords[1][:-1], values,
                  f"{component}: {label}", scale)
    fig.suptitle(title + "\nBefore/after share a scale per component; differences use their own scale", fontsize=13)
    save(fig, output, name)


def divergence_figure(divs, coordinates, index, output, name, vertical=False):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    for row, key in enumerate(divs):
        a, b = divs[key]
        if vertical:
            aa, bb = a[:, index, :], b[:, index, :]
            x, y, ylabel = coordinates[0][1:-1], coordinates[2][1:-1], "z (Mm)"
        else:
            aa, bb = a[:, :, index], b[:, :, index]
            x, y, ylabel = coordinates[0][1:-1], coordinates[1][1:-1], "y (Mm)"
        limit = max(np.max(np.abs(aa)), np.max(np.abs(bb)), 1e-20)
        for col, (v, label, scale) in enumerate(((aa, "Before", limit), (bb, "After: shared scale", limit),
                     (bb, "After: own scale", max(np.max(np.abs(bb)), 1e-20)))):
            prefix = DIV_LABELS[key]
            panel(axes[row, col], x, y, v, f"{prefix}: {label}", scale, "G / km", ylabel)
    location = f"y = {coordinates[1][index+1]/1000:.2f} Mm" if vertical else f"z = {coordinates[2][index+1]/1000:.2f} Mm"
    fig.suptitle(f"Divergence comparison at {location}\nBackward differences; strictly interior grid; Bz retained as saved", fontsize=13)
    save(fig, output, name)


def run():
    from datetime import datetime
    if FIELD_FLOOR_G <= 0:
        raise ValueError("FIELD_FLOOR_G must be positive")
    folder = DATA_DIR.resolve()
    suffix = f"{VELOCITY}_{SOLUTION}"
    metadata = json.loads((folder / f"metrics_{suffix}.json").read_text())
    shape = tuple(metadata["shape"])
    input_path = INPUT_FILE or Path(metadata["input"])
    output = OUTPUT_DIR or folder / f"coordinate_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if output.exists():
        raise FileExistsError(f"Refusing to reuse an existing output directory: {output}")
    before, coordinates = load_grid(input_path, ("Bx_cut", "By_cut", "Bz_cut"), shape)
    after, _ = load_grid(folder / f"result_field_data_{suffix}.csv", ("Bx", "By", "Bz"), shape, coordinates)
    (psi,), _ = load_grid(folder / f"Poisson_solution_{suffix}.csv", ("psi",), shape, coordinates,
                         ("xx_cut", "yy_cut", "zz_cut"))
    signed = tuple(float(a[1] - a[0]) for a in coordinates)
    legacy = (signed[0], signed[1], abs(signed[2]))
    solver_spacing = signed if SOLUTION.endswith("_signed_z") else legacy
    recorded_spacing = tuple(metadata["spacing_km"][name] for name in ("dx", "dy", "dz"))
    if not np.allclose(recorded_spacing, solver_spacing):
        raise ValueError("Metadata spacing does not match the selected solution convention")
    if any(not np.all(np.isfinite(b)) for b in before) or not np.all(np.isfinite(psi)):
        raise ValueError("Nonfinite source field or potential")
    # Each forward gradient leaves only its final component-specific face undefined.
    consistency = []
    for dimension in range(3):
        valid = [slice(None)] * 3
        valid[dimension] = slice(None, -1)
        valid = tuple(valid)
        if not np.all(np.isfinite(after[dimension][valid])):
            raise ValueError("Unexpected nonfinite cleaned field away from its undefined face")
        gradient = np.diff(psi, axis=dimension) / solver_spacing[dimension]
        error = after[dimension][valid] - before[dimension][valid] + gradient
        consistency.append(float(np.max(np.abs(error))))
        if not np.allclose(after[dimension][valid], before[dimension][valid] - gradient, atol=1e-8, rtol=1e-10):
            raise ValueError("Saved cleaned field does not match the selected mixed Poisson potential")
    del psi, gradient, error
    print("Verified saved field = original - gradient(mixed potential)", flush=True)
    output.mkdir(parents=True, exist_ok=False)
    divs = {"signed_z": [divergence(f, signed) for f in (before, after)],
            "solver_abs_dz": [divergence(f, legacy) for f in (before, after)]}
    b2 = sum(b[INTERIOR] ** 2 for b in before)
    c2 = sum(b[INTERIOR] ** 2 for b in after)
    d2 = sum((c[INTERIOR] - b[INTERIOR]) ** 2 for b, c in zip(before, after))
    bmag, dmag = np.sqrt(b2), np.sqrt(d2)
    good = (b2 > FIELD_FLOOR_G ** 2) & (c2 > FIELD_FLOOR_G ** 2)
    dot = sum(b[INTERIOR] * c[INTERIOR] for b, c in zip(before, after))
    angle = np.full_like(b2, np.nan)
    angle[good] = np.degrees(np.arccos(np.clip(dot[good] / np.sqrt(b2[good] * c2[good]), -1, 1)))
    result = {
        "input_directory": str(folder), "solution": suffix, "shape": shape,
        "original_field": str(input_path.resolve()), "solver_spacing_km": solver_spacing,
        "signed_spacing_km": signed, "total_depth_Mm": float(abs(coordinates[2][-1]-coordinates[2][0])/1000),
        "statistics_domain": "common strictly interior [1:-1,1:-1,1:-1], uniform-volume weights",
        "potential_field_consistency_max_abs_G": consistency,
        "rms_vector_correction_over_rms_original": float(np.sqrt(np.mean(d2)/np.mean(b2))),
        "mean_correction_magnitude_over_mean_original_magnitude": float(np.mean(dmag)/np.mean(bmag)),
        "mean_pointwise_relative_correction_above_floor": float(np.mean(dmag[bmag > FIELD_FLOOR_G]/bmag[bmag > FIELD_FLOOR_G])),
        "pointwise_field_floor_G": FIELD_FLOOR_G,
        "angle_valid_fraction": float(np.mean(good)),
        "direction_change_deg_percentiles_50_90_99": np.percentile(angle[good], [50,90,99]).tolist() if np.any(good) else None,
        "sum_B_squared_after_over_before": float(np.sum(c2)/np.sum(b2)),
        "note": "Physical divergence uses signed saved coordinates. Legacy |dz| is shown only as an operator audit, not as the physical divergence. No connectivity invariance is inferred from these diagnostics.",
    }
    for key, (a,b) in divs.items():
        result[key] = {"rms_before_G_per_km": float(rms(a)), "rms_after_G_per_km": float(rms(b)),
                       "max_abs_after_G_per_km": float(np.max(np.abs(b)))}
    result["photosphere"] = {component: {"rms_delta_G": float(rms(c[:-1,:-1,0]-b[:-1,:-1,0])),
                              "max_abs_delta_G": float(np.max(np.abs(c[:-1,:-1,0]-b[:-1,:-1,0])))}
                              for component,b,c in zip(("Bx","By","Bz"),before,after)}
    profiles = {"depth_Mm": -coordinates[2][1:-1]/1000,
                "rms_correction_over_rms_original": np.sqrt(np.mean(d2,axis=(0,1))/np.mean(b2,axis=(0,1))),
                "mean_correction_over_mean_original": np.mean(dmag,axis=(0,1))/np.mean(bmag,axis=(0,1))}
    for key,(a,b) in divs.items():
        profiles[f"{key}_before_G_per_km"] = rms(a, axis=(0,1))
        profiles[f"{key}_after_G_per_km"] = rms(b, axis=(0,1))
    pd.DataFrame(profiles).to_csv(output / "depth_profiles.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "pdf.fonttype": 42})
    indices = sorted({int(np.argmin(np.abs(coordinates[2] + depth*1000))) for depth in DEPTHS_MM})
    for index in indices:
        if not 1 <= index < shape[2]-1:
            raise ValueError("Requested depths must select strictly interior layers")
        field_figure(before,after,coordinates,index,output,f"field_z{index:03d}",
                     f"Mixed-boundary field correction at z = {coordinates[2][index]/1000:.2f} Mm")
        divergence_figure(divs,coordinates,index-1,output,f"divergence_z{index:03d}")
    field_figure(before,after,coordinates,0,output,"photospheric_boundary","Photospheric boundary at z = 0")
    divergence_figure(divs,coordinates,(shape[1]-2)//2,output,"divergence_vertical",vertical=True)
    fig, ax = plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
    depth = profiles["depth_Mm"]
    for axis,key in zip(ax[:2],divs):
        axis.semilogy(depth,profiles[f"{key}_before_G_per_km"],color="#285f90",label="Before")
        axis.semilogy(depth,profiles[f"{key}_after_G_per_km"],color="#b26c20",ls="--",label="After")
        axis.set(title=DIV_LABELS[key],xlabel="Depth (Mm)",ylabel="RMS divergence (G / km)")
        axis.legend()
    ax[2].plot(depth,profiles["rms_correction_over_rms_original"],color="#285f90",label="RMS ratio")
    ax[2].plot(depth,profiles["mean_correction_over_mean_original"],color="#b26c20",ls="--",label="Ratio of mean magnitudes")
    ax[2].set(title="Vector correction magnitude",xlabel="Depth (Mm)",ylabel="Correction / original")
    ax[2].legend()
    fig.suptitle("Depth profiles on the same interior domain",fontsize=13)
    save(fig,output,"depth_profiles")
    print(json.dumps(result,indent=2),flush=True)
    print(f"Saved figures and metrics to {output}",flush=True)



if __name__ == "__main__":
    run()
