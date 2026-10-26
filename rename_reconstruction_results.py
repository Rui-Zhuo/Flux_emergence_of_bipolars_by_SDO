"""One-time, checked migration to descriptive reconstruction filenames."""
import json
import re
from pathlib import Path

from reconstruction_files import DATA_ROOT, velocity_label

# Local settings. Inspect the printed plan before changing DRY_RUN to False.
DRY_RUN = True
ARCHIVE_DIR = DATA_ROOT.parent / "historical_comparison"


def name_for(path):
    rel = path.relative_to(DATA_ROOT)
    parts = rel.parts
    name = path.name
    stem, ext = path.stem, path.suffix
    if any(token in name for token in ("_vel.", ".vel.", "_set.", "_id.", "_color.")):
        return name
    sparse = int(next(p[2:] for p in parts if re.fullmatch(r"sp\d+", p)))
    velocity = "0p5"
    match = re.search(r"_(0\.3|0\.5|1)(?:_mixed)?$", stem)
    if match:
        velocity = velocity_label(match.group(1))

    if len(parts) >= 5 and parts[-3] == "seed_points" and parts[-2] in {"html", "png"}:
        match = re.fullmatch(r"(lower|upper)_seed_point_(\d+)_(\d+)", stem)
        if not match:
            raise ValueError(f"Unknown seed filename: {rel}")
        layer, group, number = match.groups()
        return f"seed_{layer}_id.{group}-{number}.vel.{velocity}{ext}"

    if stem.startswith("seed_points"):
        label = "selected" if "selected" in stem else "all" if stem == "seed_points" else "source"
        return f"seed_table_set.{label}.sparse.{sparse}{ext}"
    if stem.startswith("start_indices"):
        label = stem.removeprefix("start_indices").lstrip("_").lower() or "default"
        label = "manualcopy" if label.startswith("manual -") else label
        label = label.replace("-", "minus") if label.startswith("-") else label
        return f"seed_indices_set.{label}.sparse.{sparse}{ext}"
    if stem in {"01_divergence", "02_components", "03_strength_angles"}:
        content = {"01_divergence": "divergence", "02_components": "field_components",
                   "03_strength_angles": "strength_angles"}[stem]
        return f"{content}_vel.{velocity}.depth.49p68Mm{ext}"
    if stem.startswith("plot_selected_field_"):
        match = re.fullmatch(r"plot_selected_field_(Btot|Br|height|zmax)(?:_(front|top))?", stem)
        if not match:
            raise ValueError(rel)
        color, view = match.groups()
        return f"selected_field_color.{color}.view.{view or 'interactive'}{ext}"
    if stem in {"combined_field", "combine_field"}:
        return f"combined_field_vel.{velocity}.sparse.{sparse}{ext}"
    if stem == "metrics":
        return f"slice_metrics_vel.{velocity}.depth.49p68Mm{ext}"
    if stem.startswith("metrics_"):
        return f"solver_metrics_vel.{velocity}.sparse.{sparse}{ext}"
    for prefix, content in (("origin_field_data_", "field_origin"),
                            ("cut_field_data_", "field_raw"),
                            ("result_field_data_", "field_clean"),
                            ("Poisson_solution_", "potential")):
        if stem.startswith(prefix):
            return f"{content}_vel.{velocity}.sparse.{sparse}{ext}"
    match = re.fullmatch(r"(Bx|By|Bz|divB)_(before|after)_(0\.3|0\.5|1)", stem)
    if match:
        component, stage, speed = match.groups()
        content = f"{component.lower()}_{stage}" if component != "divB" else f"divergence_{stage}"
        return f"{content}_vel.{velocity_label(speed)}.sparse.{sparse}{ext}"
    raise ValueError(f"Unclassified file: {rel}")


def main():
    root = DATA_ROOT.resolve(strict=True)
    files = [p for p in root.rglob("*") if p.is_file()]
    comparison = [p for p in files if p.parent == root]
    changes = [(p, p.with_name(name_for(p))) for p in files if p not in comparison]
    changes = [(src, dst) for src, dst in changes if src != dst]
    destinations = [dst for _, dst in changes]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Two files would receive the same filename")
    for src, dst in changes:
        if not src.resolve(strict=True).is_relative_to(root) or not dst.resolve().is_relative_to(root):
            raise ValueError(f"Path escaped data root: {src}")
        if dst.exists() and src != dst:
            raise FileExistsError(dst)
    if comparison and ARCHIVE_DIR.exists():
        for src in comparison:
            if (ARCHIVE_DIR / src.name).exists():
                raise FileExistsError(ARCHIVE_DIR / src.name)
    print(f"Plan: rename {len(changes)} files; archive {len(comparison)} old comparison files")
    for src, dst in changes[:12]:
        print(f"  {src.relative_to(root)} -> {dst.name}")
    if DRY_RUN:
        return
    # Each move is a single file; all source/destination paths were checked above.
    for src, dst in changes:
        src.rename(dst)
    if comparison:
        ARCHIVE_DIR.mkdir(exist_ok=True)
        for src in comparison:
            src.rename(ARCHIVE_DIR / src.name)
    manifest_path = Path(__file__).parent / "reconstruction_rename_map_partial.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update({str(src.relative_to(root)): str(dst.relative_to(root)) for src, dst in changes})
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Completed checked moves; available rename entries recorded in program.")


if __name__ == "__main__":
    main()
