"""Domain decomposition: uniform and TF-weighted recursive bisection, ghost cells, domain writing.

Partition bounds are inclusive cell-index boxes ``(ix_min, ix_max, iy_min, iy_max, iz_min, iz_max)``
keyed by domain id. ``write_domains`` writes ``<out_root>/domain_<id>/`` (data.vti with one ghost cell
layer on every face not on the grid boundary, its surface.vtp, tf.json, metadata.json, size.json) and
``<out_root>/metadata.json``. Every domain is cut from the in-memory grid (``extract_subset``), which is read once.
"""

from __future__ import annotations

import math
import multiprocessing
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

from insitu.io.metadata import write_domain_files, write_split_metadata
from insitu.io.volume import cleanup_internal_vtk_arrays, extract_surface

if TYPE_CHECKING:
    import pyvista as pv

    from insitu.tf import TransferFunction

# Default number of points recorded in each domain's size.json
DEFAULT_FULL_DATASET_POINTS = 250_000

Bounds = Tuple[int, int, int, int, int, int]


def check_split_feasibility(nx: int, ny: int, nz: int, n_splits: int) -> Tuple[bool, str]:
    """
    Check if a dataset can be split into the requested number of partitions.

    RBB requires each bisection to have at least 2 cells along the split axis.
    With power-of-2 splits, we need min_axis_cells >= 2^(depth) where depth = log2(n_splits)/3.

    Args:
        nx, ny, nz: Grid cell dimensions
        n_splits: Requested number of partitions (must be power of 2)

    Returns:
        Tuple of (is_feasible, reason_string)
    """
    if n_splits <= 1:
        return True, "Single partition always feasible"

    if (n_splits & (n_splits - 1)) != 0:
        return False, f"n_splits={n_splits} must be a power of 2"

    min_dim = min(nx, ny, nz)

    # Each bisection needs at least 2 cells. After log2(n) bisections along the
    # shortest axis, we need min_dim >= 2^(bisections on that axis).
    # In the worst case (unbalanced RBB), all splits happen on shortest axis.
    # More realistically, splits distribute somewhat evenly, so we use cube root.
    # We use a conservative check: min_dim must support at least sqrt(n_splits) cells
    # to guarantee we can always find a valid split axis.

    depth = int(math.log2(n_splits))
    # Conservative: assume balanced splits across 3 axes
    min_required = 2 ** ((depth + 2) // 3)  # Roughly cube root, rounded up

    if min_dim < min_required:
        return False, (
            f"Grid too small for {n_splits} splits: "
            f"min axis has {min_dim} cells, need at least {min_required}. "
            f"Grid is {nx}×{ny}×{nz}"
        )

    return True, f"Grid {nx}×{ny}×{nz} can support {n_splits} splits"


def estimate_memory_requirements(n_cells: int, file_size_bytes: Optional[int] = None) -> Dict[str, Any]:
    """
    Estimate memory requirements for processing a dataset.

    Args:
        n_cells: Total number of cells in the grid
        file_size_bytes: Size of the data file in bytes (if known)

    Returns:
        Dict with memory estimates in GB
    """
    # Scalar data: one float32 per cell
    scalars_gb = n_cells * 4 / (1024**3)

    # During partitioning, we also need:
    # - weights_3d (float32): n_cells * 4 bytes
    # - bin_indices (int32): n_cells * 4 bytes (temporary)
    # - VTI loading overhead: ~2x file size for PyVista/VTK

    partitioning_peak_gb = scalars_gb * 3  # scalars + weights + overhead

    # File size estimate if not provided
    if file_size_bytes is not None:
        file_gb = file_size_bytes / (1024**3)
        vti_loading_gb = file_gb * 2.5  # VTK typically needs ~2.5x file size
    else:
        # Estimate: VTI with float32 scalars and coordinates
        # Each cell has 1 scalar (4 bytes) + coordinates overhead (~12 bytes/point)
        file_gb = n_cells * 16 / (1024**3)
        vti_loading_gb = file_gb * 2.5

    total_peak_gb = max(partitioning_peak_gb, vti_loading_gb)

    return {
        "n_cells": n_cells,
        "scalars_gb": round(scalars_gb, 2),
        "partitioning_peak_gb": round(partitioning_peak_gb, 2),
        "vti_loading_gb": round(vti_loading_gb, 2),
        "estimated_peak_gb": round(total_peak_gb, 2),
    }


def check_memory_available(n_cells: int, file_path: Optional[Path] = None) -> Tuple[bool, str]:
    """
    Check if sufficient memory is available for processing.

    Args:
        n_cells: Total number of cells
        file_path: Optional path to data file for size check

    Returns:
        Tuple of (has_enough_memory, message_string)
    """
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / (1024**3)
    except ImportError:
        # psutil not available, can't check
        return True, "Memory check skipped (psutil not installed)"

    file_size = file_path.stat().st_size if file_path and file_path.exists() else None
    estimates = estimate_memory_requirements(n_cells, file_size)

    needed_gb = estimates["estimated_peak_gb"]

    if available_gb < needed_gb:
        return False, (
            f"WARNING: Estimated peak memory {needed_gb:.1f} GB exceeds available {available_gb:.1f} GB. "
            f"({estimates['n_cells']:,} cells). Processing may fail or swap heavily."
        )
    elif available_gb < needed_gb * 1.5:
        return True, (
            f"Memory OK but tight: {available_gb:.1f} GB available, need ~{needed_gb:.1f} GB "
            f"({estimates['n_cells']:,} cells)"
        )
    else:
        return True, f"Memory OK: {available_gb:.1f} GB available, need ~{needed_gb:.1f} GB"


def uniform_partition_bounds(nx: int, ny: int, nz: int, n: int) -> Dict[int, Tuple[int, int, int, int, int, int]]:
    """
    Compute partition bounding boxes using Recursive Binary Bisection WITHOUT
    allocating a full partition array. This is O(n) memory instead of O(nx*ny*nz).

    Args:
        nx, ny, nz: Grid cell dimensions
        n: Number of partitions (must be power of 2)

    Returns:
        Dict mapping partition_id -> (ix_min, ix_max, iy_min, iy_max, iz_min, iz_max)
        where bounds are inclusive cell indices.
    """
    if (n & (n - 1) != 0) or n <= 0:
        raise ValueError(f"Number of partitions {n} must be a power of 2.")

    partition_bounds: Dict[int, Tuple[int, int, int, int, int, int]] = {}

    def bisect(x0, x1, y0, y1, z0, z1, p_start, p_end):
        num_parts = p_end - p_start
        if num_parts == 1:
            # Base case: record bounds for this partition
            # Bounds are inclusive: [x0, x1-1], [y0, y1-1], [z0, z1-1]
            partition_bounds[p_start] = (x0, x1 - 1, y0, y1 - 1, z0, z1 - 1)
            return

        # Choose the longest axis to split
        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0

        half = num_parts // 2

        if dx >= dy and dx >= dz:
            mid = x0 + dx // 2
            bisect(x0, mid, y0, y1, z0, z1, p_start, p_start + half)
            bisect(mid, x1, y0, y1, z0, z1, p_start + half, p_end)
        elif dy >= dx and dy >= dz:
            mid = y0 + dy // 2
            bisect(x0, x1, y0, mid, z0, z1, p_start, p_start + half)
            bisect(x0, x1, mid, y1, z0, z1, p_start + half, p_end)
        else:
            mid = z0 + dz // 2
            bisect(x0, x1, y0, y1, z0, mid, p_start, p_start + half)
            bisect(x0, x1, y0, y1, mid, z1, p_start + half, p_end)

    bisect(0, nx, 0, ny, 0, nz, 0, n)
    return partition_bounds


def weighted_partition_bounds(
    nx: int, ny: int, nz: int, n: int,
    scalars: np.ndarray,
    tf: "TransferFunction",
    max_aspect_ratio: float = 4.0,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[Dict[int, Tuple[int, int, int, int, int, int]], Dict[str, Any]]:
    """
    Memory-efficient weighted partitioning that returns bounds instead of a full array.

    Decomposes a grid using transfer-function-weighted Recursive Binary Bisection.
    Splits are chosen to balance total VISIBLE weight (opacity after TF), not raw cell count.

    Key features:
    1. Splits based on visibility (TF-weighted), not raw data
    2. Always splits along axis-aligned planes, longest physical axis first
    3. Returns only partition bounds, not O(N) partition array

    Args:
        nx, ny, nz: Grid cell dimensions
        n: Number of partitions (must be power of 2)
        scalars: Flat array of scalar values (nx*ny*nz) - this is the main memory cost
        tf: Transfer function (insitu.tf.load_tf); a cell's weight is its rendered opacity ``tf.opacity(value)`` in 0..1
        max_aspect_ratio: Reported only: recorded in the balance statistics and warned about
                          when exceeded; it does not influence the split choice.
        spacing: Grid spacing (dx, dy, dz) for physical aspect ratio calculation

    Returns:
        Tuple of:
        - Dict mapping partition_id -> (ix_min, ix_max, iy_min, iy_max, iz_min, iz_max)
          where bounds are inclusive cell indices.
        - Dict with balance statistics for metadata
    """
    if (n & (n - 1) != 0) or n <= 0:
        raise ValueError(f"Number of partitions {n} must be a power of 2.")

    print(f"[weighted] Computing visibility-weighted partitions (n={n}, max_aspect={max_aspect_ratio})")

    # Compute per-cell opacity weights from transfer function
    # This maps raw scalar values to visibility (opacity)
    # (the GT renderer's opacity function, see insitu.tf; NaN voxels weigh 0)
    scalars_flat = scalars.ravel()
    weights = tf.opacity(scalars_flat)

    # Report visibility statistics
    total_weight = float(weights.sum())
    n_visible = int(np.sum(weights > 0.01))  # Cells with >1% opacity
    print(f"[weighted] Total visibility weight: {total_weight:.2f}")
    print(f"[weighted] Visible cells (>1% opacity): {n_visible:,} / {len(weights):,} ({100*n_visible/len(weights):.1f}%)")

    # Reshape to 3D for efficient axis-wise operations (Fortran order matches VTK)
    weights_3d = weights.reshape((nx, ny, nz), order='F')

    # Free the flat arrays - we only need weights_3d now
    del scalars_flat, weights

    fallback = None  # set when the visibility bbox cannot be used (recorded in load_balance)

    # Compute tight bounding box around visible data
    # This ensures we only split within regions that have actual visible content,
    # avoiding empty domains when all visible data is concentrated in one area
    visible_mask = weights_3d > 0.01
    visible_coords = np.argwhere(visible_mask)

    if len(visible_coords) > 0:
        vis_x_min, vis_y_min, vis_z_min = visible_coords.min(axis=0)
        vis_x_max, vis_y_max, vis_z_max = visible_coords.max(axis=0)
        # Convert to exclusive upper bounds for range operations
        vis_x_max += 1
        vis_y_max += 1
        vis_z_max += 1

        vis_nx = vis_x_max - vis_x_min
        vis_ny = vis_y_max - vis_y_min
        vis_nz = vis_z_max - vis_z_min

        print(f"[weighted] Tight visible bbox: x=[{vis_x_min}:{vis_x_max}], "
              f"y=[{vis_y_min}:{vis_y_max}], z=[{vis_z_min}:{vis_z_max}]")
        print(f"[weighted] Visible region: {vis_nx}×{vis_ny}×{vis_nz} = {vis_nx*vis_ny*vis_nz:,} cells "
              f"({100*vis_nx*vis_ny*vis_nz/(nx*ny*nz):.1f}% of total)")

        # Check if the visible region can support the requested splits; if not (narrow TF, many
        # domains), bisect the full grid instead (still visibility-weighted) and record that.
        is_feasible, reason = check_split_feasibility(vis_nx, vis_ny, vis_nz, n)
        if not is_feasible:
            fallback = (
                f"visible bbox {vis_nx}x{vis_ny}x{vis_nz} cannot be split into {n} parts ({reason}); "
                f"bisected the full {nx}x{ny}x{nz} grid instead"
            )
            print(f"[weighted] WARNING: {fallback}")
            vis_x_min, vis_y_min, vis_z_min = 0, 0, 0
            vis_x_max, vis_y_max, vis_z_max = nx, ny, nz
    else:
        # No visible data at all: fall back to the full grid
        fallback = "no visible cells (all opacity <= 0.01); bisected the full grid"
        print("[weighted] WARNING: No visible cells found (all opacity < 0.01). Using full grid.")
        vis_x_min, vis_y_min, vis_z_min = 0, 0, 0
        vis_x_max, vis_y_max, vis_z_max = nx, ny, nz

    del visible_mask, visible_coords  # Free memory

    dx, dy, dz = spacing
    partition_bounds: Dict[int, Tuple[int, int, int, int, int, int]] = {}

    def physical_extent(x0, x1, y0, y1, z0, z1):
        """Compute physical dimensions of a box."""
        return ((x1 - x0) * dx, (y1 - y0) * dy, (z1 - z0) * dz)

    def aspect_ratio(x0, x1, y0, y1, z0, z1):
        """Compute aspect ratio (max/min) of a box in physical space."""
        extents = physical_extent(x0, x1, y0, y1, z0, z1)
        extents = [e for e in extents if e > 0]  # Filter zero extents
        if not extents:
            return 1.0
        return max(extents) / max(min(extents), 1e-12)

    def find_weighted_midpoint(axis, x0, x1, y0, y1, z0, z1):
        """Find the split point that divides visibility weight in half."""
        slab = weights_3d[x0:x1, y0:y1, z0:z1]

        if axis == 0:  # X axis
            slice_weights = slab.sum(axis=(1, 2))
            base, length = x0, x1 - x0
        elif axis == 1:  # Y axis
            slice_weights = slab.sum(axis=(0, 2))
            base, length = y0, y1 - y0
        else:  # Z axis
            slice_weights = slab.sum(axis=(0, 1))
            base, length = z0, z1 - z0

        cumsum = np.cumsum(slice_weights)
        total = cumsum[-1] if cumsum.size else 0

        if total == 0:
            # No visible data - fall back to geometric midpoint
            return base + length // 2

        # Find split point that divides weight in half
        target = total * 0.5
        idx = np.searchsorted(cumsum, target)

        # Clamp to avoid degenerate splits (at least 1 cell on each side)
        return base + max(1, min(idx + 1, length - 1))

    def choose_split_axis(x0, x1, y0, y1, z0, z1):
        """
        Choose which axis to split, considering both aspect ratio and visibility balance.

        Strategy:
        1. Compute physical extents along each axis
        2. Prefer splitting the longest axis (keeps domains cubic)
        3. But if splitting an axis would create a degenerate domain (length 1),
           try the next longest axis
        """
        extents = [
            ((x1 - x0) * dx, 0, x1 - x0),  # (physical_extent, axis_id, cell_count)
            ((y1 - y0) * dy, 1, y1 - y0),
            ((z1 - z0) * dz, 2, z1 - z0),
        ]

        # Sort by physical extent (longest first)
        extents.sort(key=lambda e: e[0], reverse=True)

        # Try each axis in order of length, but skip if it would create degenerate split
        for _, axis, cell_count in extents:
            if cell_count >= 2:  # Need at least 2 cells to split
                return axis

        # Fallback: return longest axis even if degenerate
        return extents[0][1]

    def bisect(x0, x1, y0, y1, z0, z1, p_start, p_end):
        num_parts = p_end - p_start

        if num_parts == 1:
            # Base case: record bounds for this partition (inclusive)
            partition_bounds[p_start] = (x0, x1 - 1, y0, y1 - 1, z0, z1 - 1)

            # Compute and report statistics for this partition
            slab = weights_3d[x0:x1, y0:y1, z0:z1]
            part_weight = float(slab.sum())
            part_cells = (x1 - x0) * (y1 - y0) * (z1 - z0)
            part_visible = int(np.sum(slab > 0.01))
            ar = aspect_ratio(x0, x1, y0, y1, z0, z1)

            print(f"[weighted]   Domain {p_start}: cells={part_cells:,}, visible={part_visible:,}, "
                  f"weight={part_weight:.1f} ({100*part_weight/max(total_weight,1):.1f}%), aspect={ar:.2f}")
            return

        # Choose axis to split (prefers longest for cubic domains)
        axis = choose_split_axis(x0, x1, y0, y1, z0, z1)

        # Find weighted midpoint along chosen axis
        mid = find_weighted_midpoint(axis, x0, x1, y0, y1, z0, z1)

        half = num_parts // 2

        if axis == 0:  # Split along X
            bisect(x0, mid, y0, y1, z0, z1, p_start, p_start + half)
            bisect(mid, x1, y0, y1, z0, z1, p_start + half, p_end)
        elif axis == 1:  # Split along Y
            bisect(x0, x1, y0, mid, z0, z1, p_start, p_start + half)
            bisect(x0, x1, mid, y1, z0, z1, p_start + half, p_end)
        else:  # Split along Z
            bisect(x0, x1, y0, y1, z0, mid, p_start, p_start + half)
            bisect(x0, x1, y0, y1, mid, z1, p_start + half, p_end)

    # Start bisection from visible bounding box, not full grid
    bisect(vis_x_min, vis_x_max, vis_y_min, vis_y_max, vis_z_min, vis_z_max, 0, n)

    # Compute comprehensive balance statistics
    domain_stats = []
    for p in range(n):
        x0, x1, y0, y1, z0, z1 = partition_bounds[p]
        slab = weights_3d[x0:x1+1, y0:y1+1, z0:z1+1]
        weight = float(slab.sum())
        cells = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1)
        visible = int(np.sum(slab > 0.01))
        ar = aspect_ratio(x0, x1+1, y0, y1+1, z0, z1+1)
        domain_stats.append({
            "domain_id": p,
            "visibility_weight": weight,
            "total_cells": cells,
            "visible_cells": visible,
            "aspect_ratio": ar,
        })

    weights_list = [d["visibility_weight"] for d in domain_stats]
    cells_list = [d["total_cells"] for d in domain_stats]
    aspect_list = [d["aspect_ratio"] for d in domain_stats]

    # Compute balance metrics
    # Weight imbalance: max/min ratio (1.0 = perfect balance)
    min_w, max_w = min(weights_list), max(weights_list)
    weight_imbalance = max_w / max(min_w, 1e-12) if min_w > 0 else float('inf')

    # Coefficient of variation for weights (std/mean, lower = more balanced)
    mean_w = np.mean(weights_list)
    std_w = np.std(weights_list)
    weight_cv = std_w / max(mean_w, 1e-12)

    # Cell count imbalance
    min_c, max_c = min(cells_list), max(cells_list)
    cell_imbalance = max_c / max(min_c, 1)

    # Aspect ratio stats
    max_aspect = max(aspect_list)
    mean_aspect = np.mean(aspect_list)

    balance_stats = {
        "n_domains": n,
        "splitting_method": "visibility_weighted_rbb",
        "total_visibility_weight": total_weight,
        "total_visible_cells": int(n_visible),
        "total_cells": nx * ny * nz,
        "visible_bounding_box": {
            "x_min": int(vis_x_min),
            "x_max": int(vis_x_max),
            "y_min": int(vis_y_min),
            "y_max": int(vis_y_max),
            "z_min": int(vis_z_min),
            "z_max": int(vis_z_max),
            "dimensions": [int(vis_x_max - vis_x_min), int(vis_y_max - vis_y_min), int(vis_z_max - vis_z_min)],
        },
        "weight_balance": {
            "min": min_w,
            "max": max_w,
            "mean": mean_w,
            "std": std_w,
            "imbalance_ratio": weight_imbalance,  # max/min, 1.0 = perfect
            "coefficient_of_variation": weight_cv,  # std/mean, 0.0 = perfect
        },
        "cell_balance": {
            "min": min_c,
            "max": max_c,
            "imbalance_ratio": cell_imbalance,
        },
        "aspect_ratio": {
            "max": max_aspect,
            "mean": mean_aspect,
            "constraint": max_aspect_ratio,
        },
        "per_domain": domain_stats,
    }
    if fallback is not None:
        balance_stats["fallback"] = fallback

    # Print summary
    if weights_list:
        print(f"[weighted] Load balance: min={min_w:.1f}, max={max_w:.1f}, imbalance={weight_imbalance:.2f}x, CV={weight_cv:.3f}")
        if weight_imbalance > 2.0:
            print("[weighted] WARNING: High imbalance detected. Some domains may have sparse visible data.")
        if max_aspect > max_aspect_ratio:
            print(f"[weighted] WARNING: Aspect ratio {max_aspect:.2f} exceeds constraint {max_aspect_ratio:.2f}")

    return partition_bounds, balance_stats


def core_bounds_world(bounds: Bounds, origin, spacing) -> List[float]:
    """World-space [xmin, xmax, ymin, ymax, zmin, zmax] of an inclusive cell-index box."""
    ix_min, ix_max, iy_min, iy_max, iz_min, iz_max = bounds
    return [
        origin[0] + ix_min * spacing[0],
        origin[0] + (ix_max + 1) * spacing[0],
        origin[1] + iy_min * spacing[1],
        origin[1] + (iy_max + 1) * spacing[1],
        origin[2] + iz_min * spacing[2],
        origin[2] + (iz_max + 1) * spacing[2],
    ]


def cell_count(bounds: Bounds) -> int:
    ix_min, ix_max, iy_min, iy_max, iz_min, iz_max = bounds
    return (ix_max - ix_min + 1) * (iy_max - iy_min + 1) * (iz_max - iz_min + 1)


def expand_by_ghost(bounds: Bounds, nx_cells: int, ny_cells: int, nz_cells: int) -> Bounds:
    """Grow an inclusive cell box by 1 cell on every side that is not on the grid boundary (clamped to the grid).

    That is every interior face, whether or not another domain lies behind it: a TF-weighted split covers only the
    visible bounding box, so a domain at its edge also gets a ghost layer toward the uncovered slab.
    """
    ix_min, ix_max, iy_min, iy_max, iz_min, iz_max = bounds
    ex_ix_min = ix_min - 1 if ix_min > 0 else 0
    ex_ix_max = ix_max + 1 if ix_max < nx_cells - 1 else nx_cells - 1
    ex_iy_min = iy_min - 1 if iy_min > 0 else 0
    ex_iy_max = iy_max + 1 if iy_max < ny_cells - 1 else ny_cells - 1
    ex_iz_min = iz_min - 1 if iz_min > 0 else 0
    ex_iz_max = iz_max + 1 if iz_max < nz_cells - 1 else nz_cells - 1
    return (ex_ix_min, ex_ix_max, ex_iy_min, ex_iy_max, ex_iz_min, ex_iz_max)


def _write_domain(
    p: int,
    subgrid: "pv.DataSet",
    surface: "pv.PolyData",
    subdir: Path,
    core_bounds: List[float],
    expanded_bounds: List[float],
    core_cell_count: int,
    expanded_cell_count: int,
    global_meta: dict,
    nparts: int,
    points_per_domain: int,
    base_points: int,
    tf_json_path: Optional[Path],
) -> Dict[str, Any]:
    """Write one domain's data.vti, surface.vtp, tf.json, metadata.json and size.json; return its domain metadata."""
    subdir.mkdir(parents=True, exist_ok=True)

    data_vti_path = subdir / "data.vti"
    subgrid.save(str(data_vti_path))
    surface.save(str(subdir / "surface.vtp"))

    if tf_json_path is not None and tf_json_path.is_file():
        dst_tf = subdir / "tf.json"
        shutil.copy2(tf_json_path, dst_tf)

    dom_meta = {
        "domain_id": int(p),
        "core_cell_count": int(core_cell_count),
        "expanded_cell_count": int(expanded_cell_count),
        "core_bounds": core_bounds,
        "expanded_bounds": expanded_bounds,
        "ghost_layers": 1,
    }
    write_domain_files(subdir, global_meta, dom_meta, points_per_domain, nparts, base_points)
    return dom_meta


def write_domains(
    mesh: "pv.DataSet",
    partition_bounds: Dict[int, Bounds],
    out_root: Path,
    global_meta: dict,
    nx_cells: int,
    ny_cells: int,
    nz_cells: int,
    tf_json_path: Optional[Path] = None,
    base_points: int = DEFAULT_FULL_DATASET_POINTS,
    balance_stats: Optional[Dict[str, Any]] = None,
    max_workers: Optional[int] = None,
):
    """
    Write all domains of one split from the in-memory mesh, ``max_workers`` domains at a time.

    Subgrids are extracted in the calling thread (VTK is not thread safe); the file writing runs
    in a thread pool.

    Args:
        mesh: Full PyVista mesh (kept in memory)
        partition_bounds: Dict from uniform_partition_bounds() / weighted_partition_bounds()
        out_root: Output directory for split dataset
        global_meta: Global metadata dict
        nx_cells, ny_cells, nz_cells: Grid cell dimensions
        tf_json_path: Optional transfer function, copied into every domain
        base_points: Base number of Gaussian points per domain (recorded in size.json)
        balance_stats: Optional dict with load balance statistics
        max_workers: Maximum parallel workers (default: min(nparts, cpu_count))
    """
    out_root.mkdir(parents=True, exist_ok=True)
    nparts = len(partition_bounds)
    total_cells = nx_cells * ny_cells * nz_cells
    points_per_domain = base_points

    if max_workers is None:
        max_workers = min(nparts, multiprocessing.cpu_count())

    print("-" * 20)
    print(f"[parallel] Writing artifacts for {nparts} partitions to: {out_root}")
    print(f"Points per domain: {points_per_domain} (base={base_points}, domains={nparts})")
    print(f"Using {max_workers} parallel workers")

    if tf_json_path is not None and tf_json_path.is_file():
        print(f"Found transfer function file: {tf_json_path}")
    else:
        tf_json_path = None

    spacing = mesh.spacing
    origin = mesh.origin

    # Pre-extract all subgrids and surfaces first (this is the memory-intensive part)
    # Extraction must be done in main thread due to VTK thread safety
    print(f"[parallel] Extracting {nparts} subgrids...")
    t_extract_start = time.time()

    subgrid_data = {}
    for p in sorted(partition_bounds.keys()):
        core_bounds = core_bounds_world(partition_bounds[p], origin, spacing)
        core_cell_count = cell_count(partition_bounds[p])

        # Expand by 1 ghost cell
        expanded = expand_by_ghost(partition_bounds[p], nx_cells, ny_cells, nz_cells)
        ex_ix_min, ex_ix_max, ex_iy_min, ex_iy_max, ex_iz_min, ex_iz_max = expanded
        expanded_cell_count = cell_count(expanded)

        # Extract subgrid (without internal vtk* arrays) and its boundary surface: the same bytes as
        # extracting the surface from the saved data.vti
        voi = (ex_ix_min, ex_ix_max + 1, ex_iy_min, ex_iy_max + 1, ex_iz_min, ex_iz_max + 1)
        subgrid = cleanup_internal_vtk_arrays(mesh.extract_subset(voi))
        surface = extract_surface(subgrid)

        expanded_bounds = list(map(float, subgrid.bounds)) if subgrid.n_cells > 0 else [0.0] * 6

        subgrid_data[p] = {
            "subgrid": subgrid,
            "surface": surface,
            "core_bounds": core_bounds,
            "expanded_bounds": expanded_bounds,
            "core_cell_count": core_cell_count,
            "expanded_cell_count": expanded_cell_count,
        }
        print(f"  [part {p}] core={core_cell_count}, expanded={expanded_cell_count}")

    t_extract_end = time.time()
    print(f"[parallel] Subgrid extraction: {t_extract_end - t_extract_start:.2f}s")

    # Process domains in parallel (I/O)
    domains_meta: Dict[str, dict] = {}

    print("[parallel] Writing domains...")
    t_write_start = time.time()

    # Use ThreadPoolExecutor for I/O-bound work (file writing)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for p in sorted(subgrid_data.keys()):
            data = subgrid_data[p]
            subdir = out_root / f"domain_{p}"

            future = executor.submit(
                _write_domain,
                p=p,
                subgrid=data["subgrid"],
                surface=data["surface"],
                subdir=subdir,
                core_bounds=data["core_bounds"],
                expanded_bounds=data["expanded_bounds"],
                core_cell_count=data["core_cell_count"],
                expanded_cell_count=data["expanded_cell_count"],
                global_meta=global_meta,
                nparts=nparts,
                points_per_domain=points_per_domain,
                base_points=base_points,
                tf_json_path=tf_json_path,
            )
            futures[future] = p

        for future in as_completed(futures):
            p = futures[future]
            try:
                domains_meta[str(p)] = future.result()
                print(f"  -> domain_{p} complete")
            except Exception as e:
                print(f"  -> domain_{p} FAILED: {e}")
                raise

    t_write_end = time.time()
    print(f"[parallel] Domain writing: {t_write_end - t_write_start:.2f}s")

    # Write dataset-level metadata
    write_split_metadata(out_root, global_meta, domains_meta, balance_stats)
    print("  -> metadata.json (dataset-level)")

    # Verify partitioning: the cores must tile their bounding box (the full grid for uniform splits, the visible
    # bounding box for weighted ones) without gaps or overlaps
    print("-" * 20)
    total_core = sum(cell_count(b) for b in partition_bounds.values())
    bs = list(partition_bounds.values())
    cover = (min(b[0] for b in bs), max(b[1] for b in bs), min(b[2] for b in bs), max(b[3] for b in bs),
             min(b[4] for b in bs), max(b[5] for b in bs))
    cover_cells = cell_count(cover)
    print(f"[check] total_cells={total_cells}, cells covered by the cores={cover_cells}, "
          f"sum_of_core_cells={total_core}")
    if total_core == cover_cells:
        print("[check] Disjoint core partitioning OK.")
    else:
        print(f"[warn] Core cells sum ({total_core}) != cells of their bounding box ({cover_cells}): "
              f"the domains overlap or leave gaps.")

    total_time = t_extract_end - t_extract_start + t_write_end - t_write_start
    print(f"[parallel] Total time: {total_time:.2f}s ({nparts} domains)")
