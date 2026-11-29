"""metadata.json (global and per-domain), size.json, bbox.json and timing JSON.

Dataset-level metadata.json: ``global_value_min/max``, ``global_opacity_unit_distance``,
``global_bounds``, ``global_uniform_grid`` and, for split datasets, ``domains["<id>"]`` with
``core_bounds`` / ``expanded_bounds`` (+ ``load_balance`` for TF-weighted splits). A domain's
metadata.json is the global metadata plus its own domain entry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

from insitu._pyvista import import_pyvista
from insitu.io.volume import find_volume_array, volume_array_values

if TYPE_CHECKING:
    import pyvista as pv


def opacity_unit_distance(dx: float, dy: float, dz: float, max_dim: int = 1024) -> float:
    """Compute opacity unit distance based on extents and grid resolution.

    Args:
        dx, dy, dz: Extents in each dimension
        max_dim: Maximum grid dimension (used to compute spacing)
    """
    mean_extent = (dx + dy + dz) / 3.0
    spacing = mean_extent / max(max_dim, 1)
    return float(max(spacing, 1e-6))


def compute_global_metadata(mesh: pv.DataSet, dimensions: Optional[Tuple[int, int, int]] = None):
    """Compute global metadata from a mesh.

    Args:
        mesh: PyVista dataset
        dimensions: Optional (nx, ny, nz) cell dimensions. If provided, used for OUD calculation.
                   If None, defaults to 1024 for backward compatibility.
    """
    pv = import_pyvista()
    # For ImageData, use bounds directly (avoids copying all points into memory)
    if isinstance(mesh, pv.ImageData):
        bounds = mesh.bounds  # (xmin, xmax, ymin, ymax, zmin, zmax)
        dx = bounds[1] - bounds[0]
        dy = bounds[3] - bounds[2]
        dz = bounds[5] - bounds[4]
        bounds = list(map(float, bounds))
    else:
        # Fallback for unstructured meshes - need to compute from points
        pts = np.asarray(mesh.points, dtype=float)
        if pts.size:
            xmin, ymin, zmin = np.min(pts, axis=0)
            xmax, ymax, zmax = np.max(pts, axis=0)
            dx, dy, dz = float(xmax - xmin), float(ymax - ymin), float(zmax - zmin)
            bounds = [
                float(xmin), float(xmax),
                float(ymin), float(ymax),
                float(zmin), float(zmax),
            ]
        else:
            dx = dy = dz = 0.0
            bounds = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Use actual max dimension if provided, otherwise default to 1024
    max_dim = max(dimensions) if dimensions else 1024
    oud = opacity_unit_distance(dx, dy, dz, max_dim)

    found = find_volume_array(mesh)

    if found is not None:
        # Use nanmin/nanmax to handle NaN without creating a filtered copy
        # This avoids the memory overhead of scalar_flat[np.isfinite(scalar_flat)]
        scalar_view = volume_array_values(mesh, found).ravel()  # View, not copy if contiguous
        vmin = float(np.nanmin(scalar_view))
        vmax = float(np.nanmax(scalar_view))
        # Check for all-NaN case
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            vmin = vmax = None
    else:
        vmin = vmax = None

    return {
        "global_value_min": None if vmin is None else float(vmin),
        "global_value_max": None if vmax is None else float(vmax),
        "global_opacity_unit_distance": float(oud),
        "global_bounds": bounds,
    }


def json_safe(obj):
    """JSON-serializable copy: numpy scalars/arrays -> Python, non-finite floats (e.g. an infinite
    load-balance ratio when a domain has no visible weight) -> None."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    return obj


def dataset_metadata(sampled: pv.ImageData) -> dict:
    """Global metadata of a loaded volume, including ``global_uniform_grid``."""
    dims = sampled.dimensions
    # Pass cell dimensions (dims - 1) for proper OUD calculation
    cell_dims = (dims[0] - 1, dims[1] - 1, dims[2] - 1)
    global_meta = compute_global_metadata(sampled, dimensions=cell_dims)
    global_meta["global_uniform_grid"] = {
        "origin": list(sampled.origin),
        "spacing": list(sampled.spacing),
        "dimensions": list(dims)
    }
    return global_meta


def write_metadata_if_absent(meta_path: Path, global_meta: dict) -> None:
    """Write a dataset's metadata.json only if it does not exist yet (an existing one is kept as is)."""
    if not meta_path.is_file():
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(global_meta), f, indent=2, allow_nan=False)
        print(f"Wrote {meta_path}")


def write_domain_files(
    subdir: Path,
    global_meta: dict,
    dom_meta: dict,
    max_points: int,
    num_domains: int,
    base_points: int,
) -> None:
    """A domain's metadata.json (global metadata + ``dom_meta``) and size.json."""
    part_meta = dict(global_meta)
    part_meta.update(dom_meta)

    meta_path = subdir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(part_meta), f, indent=2, allow_nan=False)

    size_path = subdir / "size.json"
    size_data = {
        "max_points": max_points,
        "num_domains": num_domains,
        "base_points": base_points,
    }
    with open(size_path, "w", encoding="utf-8") as f:
        json.dump(size_data, f, indent=2)


def write_split_metadata(
    out_root: Path,
    global_meta: dict,
    domains_meta: Dict[str, dict],
    balance_stats: Optional[Dict[str, Any]] = None,
) -> None:
    """Dataset-level metadata.json of a split dataset (``<name>-N/metadata.json``)."""
    ds_meta = dict(global_meta)
    ds_meta["domains"] = json_safe(domains_meta)
    if balance_stats is not None:
        ds_meta["load_balance"] = json_safe(balance_stats)

    ds_meta_path = out_root / "metadata.json"
    with open(ds_meta_path, "w", encoding="utf-8") as f:
        json.dump(ds_meta, f, indent=2, allow_nan=False)


def read_render_metadata(meta_path: Path):
    """(vmin, vmax, opacity_unit_distance, global_bounds, global_uniform_grid, core_bounds) from a
    metadata.json; every entry is None if missing, and all are None if the file cannot be read."""
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        vmin = meta.get("global_value_min", None)
        vmax = meta.get("global_value_max", None)
        oud = meta.get("global_opacity_unit_distance", None)
        gb = meta.get("global_bounds", None)
        ggrid = meta.get("global_uniform_grid", None)
        cb = meta.get("core_bounds", None)

        vmin = float(vmin) if vmin is not None else None
        vmax = float(vmax) if vmax is not None else None
        oud = float(oud) if oud is not None else None
        gb_tuple = tuple(gb) if gb is not None and len(gb) == 6 else None
        cb_tuple = tuple(cb) if cb is not None and len(cb) == 6 else None
        return vmin, vmax, oud, gb_tuple, ggrid, cb_tuple
    except Exception:
        return None, None, None, None, None, None


def opacity_unit_distance_from_bounds(bounds: Tuple[float, float, float, float, float, float]) -> float:
    """Fallback opacity unit distance of the GT renderer: mean extent / 1024."""
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    return opacity_unit_distance(float(xmax - xmin), float(ymax - ymin), float(zmax - zmin))


_BBOX_KEYS = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def write_bbox_json(out_root: Path, core_bounds) -> None:
    """bbox.json of a domain: its core bounds as xmin..zmax."""
    bbox = dict(zip(_BBOX_KEYS, (float(x) for x in core_bounds)))
    with open(out_root / "bbox.json", "w", encoding="utf-8") as f:
        json.dump(bbox, f, indent=4)


def _read_json_object(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return obj


def _six_floats(value, source: str) -> Tuple[float, float, float, float, float, float]:
    try:
        bounds = tuple(float(x) for x in value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{source}: core bounds are not numbers: {value!r}") from e
    if len(bounds) != 6:
        raise ValueError(f"{source}: expected 6 core bounds (xmin, xmax, ymin, ymax, zmin, zmax), got {value!r}")
    return bounds  # type: ignore[return-value]


def read_domain_core_bounds(domain_dir: Path) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Core bounds ``(xmin, xmax, ymin, ymax, zmin, zmax)`` of a domain directory: the box its renders are clipped to.

    The single lookup used by ``threedgrut.render.Renderer.from_ply``, ``scripts/compute_composited_metrics.py`` and
    ``experiments/benchmarks/benchmark_culling.py``. Sources, first match wins:

    1. ``<domain_dir>/bbox.json`` (``{xmin, xmax, ..., zmax}``, written by the GT renderer);
    2. ``<domain_dir>/metadata.json``, top-level ``core_bounds`` (written by the decomposition);
    3. for a directory named ``domain_<i>``: ``<domain_dir>/../metadata.json``, ``domains["<i>"]["core_bounds"]``
       (the split-level metadata).

    Returns None if none of them records the bounds (e.g. a full, undecomposed dataset: its metadata.json has no
    ``core_bounds``). A bbox.json or metadata.json that exists but cannot be parsed, or a bbox.json / ``core_bounds``
    entry that is not six numbers, raises ValueError instead of being skipped.
    """
    from insitu.naming import domain_index

    domain_dir = Path(domain_dir)
    bbox_path = domain_dir / "bbox.json"
    if bbox_path.is_file():
        bbox = _read_json_object(bbox_path)
        missing = [k for k in _BBOX_KEYS if k not in bbox]
        if missing:
            raise ValueError(f"{bbox_path}: missing {', '.join(missing)}")
        return _six_floats([bbox[k] for k in _BBOX_KEYS], str(bbox_path))

    meta_path = domain_dir / "metadata.json"
    if meta_path.is_file():
        meta = _read_json_object(meta_path)
        if meta.get("core_bounds") is not None:
            return _six_floats(meta["core_bounds"], f"{meta_path} core_bounds")

    idx = domain_index(domain_dir.name)
    split_meta_path = domain_dir.parent / "metadata.json"
    if idx is not None and split_meta_path.is_file():
        entry = (_read_json_object(split_meta_path).get("domains") or {}).get(str(idx))
        if entry is not None and entry.get("core_bounds") is not None:
            return _six_floats(entry["core_bounds"], f"{split_meta_path} domains[{idx}].core_bounds")
    return None


def write_ply_timing(indir: Path, total_duration: float, results: dict, max_points: int) -> Path:
    """ply_timing.json of the init-point generator (merged into gt_timing.json by the GT renderer)."""
    ply_per_variant = {
        variant: info.get("duration_sec", 0.0)
        for variant, info in results.items()
    }
    timing_path = indir / "ply_timing.json"
    timing_data = {
        "ply_generation_sec": total_duration,
        "ply_per_variant_sec": ply_per_variant,
        "variants": results,
        "max_points": max_points,
    }
    with open(timing_path, "w") as f:
        json.dump(timing_data, f, indent=2)
    return timing_path
