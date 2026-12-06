"""Paths and filenames for the two divergence-cleaning solutions."""
from pathlib import Path

WORK_ROOT = Path("E:/Research/Project/Flux_emergence_of_bipolars_by_SDO/RESULT")
DATA_ROOT = WORK_ROOT / "reconstruction" / "de-divergence"


def velocity_label(velocity):
    """Encode the numeric velocity for a filename; units stay in metadata."""
    return f"{float(velocity):g}".replace(".", "p")


def solution_dir(boundary, sparse):
    if boundary not in {"dirichlet_bc", "mixed_bc"}:
        raise ValueError(boundary)
    return DATA_ROOT / boundary / f"sp{sparse}"


def result_name(content, velocity="0.5", sparse=3, extension="csv"):
    """Content_vel.value.sparse.value.extension."""
    return f"{content}_vel.{velocity_label(velocity)}.sparse.{sparse}.{extension}"


def result_path(boundary, content, velocity="0.5", sparse=3, extension="csv"):
    return solution_dir(boundary, sparse) / result_name(content, velocity, sparse, extension)
