"""Signed-coordinate divergence cleaning with a photospheric Neumann boundary.

Separate corrected version: retains signed dz in both first derivatives.
Requires a NEW output directory and never overwrites original results.

Solves
    laplacian(psi) = div(B)
and returns
    B_clean = B - grad(psi).

Boundary conditions:
    top (z index 0): homogeneous Neumann, psi[:, :, 0] = psi[:, :, 1]
    x/y sides and bottom: homogeneous Dirichlet, psi = 0

The finite-difference pair matches the existing project implementation:
forward differences for grad(psi), backward differences for div(B), and a
seven-point second-order Laplacian in the interior.

Dependencies used for this project run:
    Python 3.10
    NumPy 1.26.4
    pandas 2.1.4
    SciPy 1.9.1
No random numbers are used; a seed is not applicable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dst, idst
from scipy.linalg import eigh_tridiagonal


# Local settings for the separate signed-z experiment.
DATA_ROOT = Path("E:/Research/Work/Flux_emergence_of_bipolars_by_SDO/reconstruction/de-divergence")
VELOCITY = "0.5"
SPARSE = 3
SPEED_TAG = VELOCITY.replace(".", "p")
INPUT_FILE = DATA_ROOT / "dirichlet_bc" / f"sp{SPARSE}" / f"field_raw_vel.{SPEED_TAG}.sparse.{SPARSE}.csv"
OUTPUT_PARENT = DATA_ROOT.parent / "signed_z_experiment"
OUTPUT_DIR = None  # None creates a new timestamped directory.
GRID_SHAPE = (257, 171, 149)
CHUNK_SIZE = 250_000


def rms(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    return float(np.sqrt(np.mean(values[finite] ** 2)))


def read_cut_field(path: Path, shape: tuple[int, int, int]):
    columns = ["xx", "yy", "zz", "Bx_cut", "By_cut", "Bz_cut"]
    frame = pd.read_csv(path, usecols=columns)
    expected = int(np.prod(shape))
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} rows for shape {shape}, found {len(frame)}")

    arrays = {
        name: frame[name].to_numpy(dtype=np.float64, copy=False).reshape(shape)
        for name in columns
    }
    return frame, arrays


def backward_divergence(
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> np.ndarray:
    div = np.full_like(bx, np.nan, dtype=np.float64)
    div[1:, 1:, 1:] = (
        (bx[1:, 1:, 1:] - bx[:-1, 1:, 1:]) / dx
        + (by[1:, 1:, 1:] - by[1:, :-1, 1:]) / dy
        + (bz[1:, 1:, 1:] - bz[1:, 1:, :-1]) / dz
    )
    return div


def solve_mixed_poisson(
    rhs: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> np.ndarray:
    """Solve with top Neumann and five-face Dirichlet boundary conditions."""
    nx, ny, nz = rhs.shape
    ni, nj, nk = nx - 2, ny - 2, nz - 2
    if min(ni, nj, nk) < 1:
        raise ValueError("Each grid direction needs at least three points")

    source = np.ascontiguousarray(rhs[1:-1, 1:-1, 1:-1], dtype=np.float64)
    if not np.all(np.isfinite(source)):
        count = int(np.size(source) - np.count_nonzero(np.isfinite(source)))
        raise ValueError(f"Poisson RHS contains {count} non-finite interior values")

    # Dirichlet eigenvalues in x and y.
    px = np.arange(1, ni + 1, dtype=np.float64)
    py = np.arange(1, nj + 1, dtype=np.float64)
    lam_x = -4.0 * np.sin(np.pi * px / (2.0 * (ni + 1))) ** 2 / dx**2
    lam_y = -4.0 * np.sin(np.pi * py / (2.0 * (nj + 1))) ** 2 / dy**2

    # Eliminating psi(z=0)=psi(z=1) gives a first diagonal entry of -1/dz^2.
    diag_z = np.full(nk, -2.0 / dz**2, dtype=np.float64)
    diag_z[0] = -1.0 / dz**2
    off_z = np.full(nk - 1, 1.0 / dz**2, dtype=np.float64)
    lam_z, eig_z = eigh_tridiagonal(diag_z, off_z, check_finite=False)

    transformed = dst(source, type=1, axis=0, norm="ortho", overwrite_x=True)
    transformed = dst(transformed, type=1, axis=1, norm="ortho", overwrite_x=True)
    flat = transformed.reshape(ni * nj, nk)
    flat = flat @ eig_z

    denominator = (
        lam_x[:, None, None]
        + lam_y[None, :, None]
        + lam_z[None, None, :]
    ).reshape(ni * nj, nk)
    flat /= denominator
    flat = flat @ eig_z.T

    solution = flat.reshape(ni, nj, nk)
    solution = idst(solution, type=1, axis=1, norm="ortho", overwrite_x=True)
    solution = idst(solution, type=1, axis=0, norm="ortho", overwrite_x=True)

    psi = np.zeros_like(rhs, dtype=np.float64)
    psi[1:-1, 1:-1, 1:-1] = solution
    psi[1:-1, 1:-1, 0] = psi[1:-1, 1:-1, 1]
    return psi


def forward_gradient(
    psi: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
):
    gx = np.full_like(psi, np.nan, dtype=np.float64)
    gy = np.full_like(psi, np.nan, dtype=np.float64)
    gz = np.full_like(psi, np.nan, dtype=np.float64)
    gx[:-1, :, :] = (psi[1:, :, :] - psi[:-1, :, :]) / dx
    gy[:, :-1, :] = (psi[:, 1:, :] - psi[:, :-1, :]) / dy
    gz[:, :, :-1] = (psi[:, :, 1:] - psi[:, :, :-1]) / dz
    return gx, gy, gz


def poisson_residual(
    psi: np.ndarray,
    rhs: np.ndarray,
    dx: float,
    dy: float,
    dz: float,
) -> np.ndarray:
    lap = (
        (psi[2:, 1:-1, 1:-1] - 2.0 * psi[1:-1, 1:-1, 1:-1] + psi[:-2, 1:-1, 1:-1]) / dx**2
        + (psi[1:-1, 2:, 1:-1] - 2.0 * psi[1:-1, 1:-1, 1:-1] + psi[1:-1, :-2, 1:-1]) / dy**2
        + (psi[1:-1, 1:-1, 2:] - 2.0 * psi[1:-1, 1:-1, 1:-1] + psi[1:-1, 1:-1, :-2]) / dz**2
    )
    return lap - rhs[1:-1, 1:-1, 1:-1]


def write_csv_chunks(path: Path, columns: dict[str, np.ndarray], chunk_size: int):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    flattened = {name: values.reshape(-1) for name, values in columns.items()}
    total = len(next(iter(flattened.values())))
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        chunk = pd.DataFrame({name: values[start:stop] for name, values in flattened.items()})
        chunk.to_csv(path, mode="w" if start == 0 else "a", header=start == 0, index=False)


def run():
    from datetime import datetime
    shape = GRID_SHAPE
    input_path = Path(INPUT_FILE).resolve()
    output_dir = (Path(OUTPUT_DIR) if OUTPUT_DIR is not None else OUTPUT_PARENT / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    label = f"vel.{SPEED_TAG}.sparse.{SPARSE}"
    poisson_path = output_dir / f"potential_{label}.csv"
    result_path = output_dir / f"field_clean_{label}.csv"
    metrics_path = output_dir / f"solver_metrics_{label}.json"
    for path in (poisson_path, result_path, metrics_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    frame, data = read_cut_field(input_path, shape)
    xx, yy, zz = data["xx"], data["yy"], data["zz"]
    bx, by, bz = data["Bx_cut"], data["By_cut"], data["Bz_cut"]
    dx = float(xx[1, 0, 0] - xx[0, 0, 0])
    dy = float(yy[0, 1, 0] - yy[0, 0, 0])
    dz = float(zz[0, 0, 1] - zz[0, 0, 0])
    # Bz is outward-positive; descending saved z requires negative dz.
    for axis, grid in enumerate((xx, yy, zz)):
        steps = np.diff(grid, axis=axis)
        if not np.all(np.isfinite(steps)) or not np.allclose(steps, (dx, dy, dz)[axis]) or (dx, dy, dz)[axis] == 0:
            raise ValueError("Coordinates must have finite, uniform, nonzero signed spacing")
    print(f"Solving on {shape}, signed spacing {(dx, dy, dz)} km", flush=True)

    div_before = backward_divergence(bx, by, bz, dx, dy, dz)
    psi = solve_mixed_poisson(div_before, dx, dy, dz)
    gx, gy, gz = forward_gradient(psi, dx, dy, dz)
    bx_clean, by_clean, bz_clean = bx - gx, by - gy, bz - gz
    div_after = backward_divergence(bx_clean, by_clean, bz_clean, dx, dy, dz)
    residual = poisson_residual(psi, div_before, dx, dy, dz)

    interior = (slice(1, -1),) * 3
    correction = np.stack([g[interior] for g in (gx, gy, gz)])
    original = np.stack([b[interior] for b in (bx, by, bz)])
    top_bz_delta = bz_clean[:, :, 0] - bz[:, :, 0]
    metrics = {
        "input": str(input_path),
        "coordinate_convention": "Bz = Br, outward-positive; signed dx, dy, dz in divergence and gradient",
        "correction_ratio_domain": "common strictly interior [1:-1,1:-1,1:-1]",
        "solver_script": str(Path(__file__).resolve()),
        "shape": list(shape),
        "velocity_km_s": VELOCITY,
        "spacing_km": {"dx": dx, "dy": dy, "dz": dz},
        "boundary_conditions": {
            "top": "homogeneous Neumann: psi[:,:,0] = psi[:,:,1]",
            "x_sides_y_sides_bottom": "homogeneous Dirichlet: psi = 0",
        },
        "divergence_rms_before_G_per_km": rms(div_before[1:-1, 1:-1, 1:-1]),
        "divergence_rms_after_G_per_km": rms(div_after[1:-1, 1:-1, 1:-1]),
        "poisson_residual_rms_G_per_km": rms(residual),
        "poisson_residual_max_abs_G_per_km": float(np.max(np.abs(residual))),
        "correction_to_original_rms_ratio": rms(correction) / rms(original),
        "top_Bz_delta_rms_G": rms(top_bz_delta),
        "top_Bz_delta_max_abs_G": float(np.nanmax(np.abs(top_bz_delta))),
        "psi_boundary_max_abs_G_km": {
            "x_min": float(np.max(np.abs(psi[0, :, :]))),
            "x_max": float(np.max(np.abs(psi[-1, :, :]))),
            "y_min": float(np.max(np.abs(psi[:, 0, :]))),
            "y_max": float(np.max(np.abs(psi[:, -1, :]))),
            "bottom": float(np.max(np.abs(psi[:, :, -1]))),
        },
        "top_neumann_max_abs_G": float(np.max(np.abs(gz[:-1, :-1, 0]))),
    }

    if not np.isfinite(metrics["divergence_rms_after_G_per_km"]) or metrics["divergence_rms_after_G_per_km"] > 1e-10:
        raise RuntimeError("Corrected divergence failed the numerical validation threshold")
    if metrics["top_Bz_delta_max_abs_G"] != 0:
        raise RuntimeError("Photospheric Bz was not preserved")
    print(json.dumps(metrics, indent=2), flush=True)
    print("Writing new potential and corrected field CSVs", flush=True)
    write_csv_chunks(
        poisson_path,
        {"xx_cut": xx, "yy_cut": yy, "zz_cut": zz, "psi": psi},
        CHUNK_SIZE,
    )
    write_csv_chunks(
        result_path,
        {"xx": xx, "yy": yy, "zz": zz, "Bx": bx_clean, "By": by_clean, "Bz": bz_clean},
        CHUNK_SIZE,
    )
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"Saved: {poisson_path}")
    print(f"Saved: {result_path}")
    print(f"Saved: {metrics_path}")



if __name__ == "__main__":
    run()
