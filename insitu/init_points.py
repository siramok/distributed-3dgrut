"""Initial Gaussians (random.ply): uniform random sampling of the cells visible under the TF."""

from __future__ import annotations

import gc
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from insitu._pyvista import import_pyvista
from insitu.io.ply import SH_C0, write_ply_3dgs
from insitu.io.volume import find_volume_array, volume_array_values
from insitu.tf import load_tf, render_range


def _visible_cells(values: np.ndarray, offset: int, tf, vmin: float, vmax: float, alpha_threshold: float) -> np.ndarray:
    """Flat indices (``offset`` + position) of the ``values`` whose opacity is >= ``alpha_threshold``.

    Opacity is ``tf.opacity`` (the GT renderer's opacity function) or, without a TF, the value
    normalized to [vmin, vmax]; NaN values are never visible. Module level
    (not a closure with a default argument) so that no reference to the full scalar array outlives
    the visibility pass.
    """
    if tf is not None:
        alpha = tf.opacity(values)
    else:
        t = (values - vmin) / max(vmax - vmin, 1e-12)
        alpha = np.clip(t, 0.0, 1.0).astype(np.float32)
    return np.where(alpha >= alpha_threshold)[0] + offset


def generate_ply_direct(
    vti_path: Path,
    out_dir: Path,
    metadata: dict,
    max_points: int = 250_000,
    scale_cap: bool = True,
    alpha_threshold: float = 1e-4,
    seed: int = 42,
    n_workers: int = 1,
    parallel_min_cells: int = 100_000_000,
) -> Path:
    """
    Generate random.ply using direct sampling (load scalars once, sample directly).

    This is faster than streaming/reservoir sampling when you can fit the scalar
    array in memory (~40GB for 10B cells). Coordinates are computed analytically
    only for the selected points, avoiding the 120GB coordinate array.

    Algorithm:
    1. Load scalar array (the only large memory allocation)
    2. Apply transfer function to get opacity (parallelized if n_workers > 1)
    3. Find indices of visible cells (parallelized if n_workers > 1)
    4. Randomly select K indices from visible cells
    5. Compute coordinates analytically for selected indices only
    6. If fewer than max_points cells are visible, duplicate the points with a small positional
       jitter until there are exactly max_points (the only padding scheme; no exact duplicates)

    The output depends only on the inputs and ``seed`` (one ``np.random.default_rng(seed)`` drives
    selection, jitter and trimming): the parallel visibility pass concatenates the per-chunk results
    in chunk order, so serial and parallel runs write byte-identical PLYs.

    Memory usage: O(N_cells) for scalars + O(K) for output
    Time: O(N_cells) for TF + O(N_visible) for np.where + O(K) for selection

    Args:
        vti_path: Path to data.vti
        out_dir: Output directory for random.ply (also holds tf.json)
        metadata: Dataset metadata dict
        max_points: Number of Gaussians to generate
        scale_cap: Whether to cap Gaussian scales
        alpha_threshold: Minimum opacity for visibility
        seed: Random seed
        n_workers: Number of parallel workers for visibility computation
        parallel_min_cells: The visibility pass is split over ``n_workers`` threads only for grids
            with more than this many cells (default 100M; 0 forces it, e.g. for tests)

    Returns:
        Path to generated random.ply
    """
    pv = import_pyvista()
    print(f"[direct] Generating PLY using direct sampling from VTI (workers={n_workers})...")
    t_start = time.time()

    # Get grid info from VTI header (fast - doesn't load data)
    reader = pv.get_reader(str(vti_path))
    grid = reader.read()
    dims = grid.dimensions
    origin = np.array(grid.origin, dtype=np.float64)
    spacing = np.array(grid.spacing, dtype=np.float64)

    nx, ny, nz = dims[0] - 1, dims[1] - 1, dims[2] - 1
    total_cells = nx * ny * nz

    print(f"[direct] Grid: {nx} x {ny} x {nz} = {total_cells:,} cells")
    print(f"[direct] Scalars memory: {total_cells * 4 / 1024**3:.2f} GB")

    # Load scalars (this is the main memory allocation)
    t_load = time.time()
    # Init points are voxel centres: cell data only (scripts/prepare_volume.py converts point data, see
    # insitu.io.volume.as_cell_scalar_grid)
    found = find_volume_array(grid, point_data=False)
    scalars = None if found is None else np.asarray(volume_array_values(grid, found), dtype=np.float32)
    if scalars is None or scalars.size != total_cells:
        raise ValueError(
            f"{vti_path} has no cell scalars with one value per voxel ({total_cells:,} cells; cell arrays "
            f"{list(grid.cell_data.keys())}, point arrays {list(grid.point_data.keys())}). "
            f"Run scripts/prepare_volume.py on it first (it converts point data to cell scalars)."
        )

    del grid, reader
    gc.collect()
    print(f"[direct] Loaded VTI scalars in {time.time() - t_load:.2f}s")

    # Get value range and transfer function
    # Render range (GT clim): metadata global_value_min/max, else the NaN-ignoring data range
    vmin, vmax = render_range(metadata, scalars)
    global_bounds = metadata.get("global_bounds", None)

    # The GT renderer's opacity function (insitu.tf); without a tf.json the opacity is the value
    # normalized to [vmin, vmax]; without a finite data range nothing is visible.
    tf_path = out_dir / "tf.json"
    tf = None
    if vmin is None:
        print("[direct] No finite data range (all-NaN scalars?)")
        return None
    if tf_path.is_file():
        tf = load_tf(tf_path, vmin, vmax)
    else:
        print(f"[tf] No transfer function found at {tf_path}, using linear opacity")

    # Apply transfer function and find visible cells
    # Parallelized for large datasets
    t_tf = time.time()

    if n_workers > 1 and total_cells > parallel_min_cells:
        # Parallel visibility computation for very large datasets
        print(f"[direct] Using {n_workers} workers for visibility computation...")

        chunk_size = (total_cells + n_workers - 1) // n_workers
        visible_indices_list = []

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = []
            for i in range(n_workers):
                start_idx = i * chunk_size
                end_idx = min(start_idx + chunk_size, total_cells)
                if start_idx < end_idx:
                    futures.append(executor.submit(
                        _visible_cells, scalars[start_idx:end_idx], start_idx, tf, vmin, vmax, alpha_threshold
                    ))

            # Collect in submission (= chunk) order so the result equals the serial np.where.
            for future in futures:
                visible_indices_list.append(future.result())

        # Combine results
        visible_indices = np.concatenate(visible_indices_list)
        del visible_indices_list, futures
        n_visible = len(visible_indices)
    else:
        # Sequential processing for smaller datasets
        visible_indices = _visible_cells(scalars, 0, tf, vmin, vmax, alpha_threshold)
        n_visible = len(visible_indices)

    print(f"[direct] Applied TF and found visible cells in {time.time() - t_tf:.2f}s")
    print(f"[direct] Found {n_visible:,} visible cells ({100*n_visible/total_cells:.2f}%)")

    if n_visible == 0:
        print("[direct] No visible cells found!")
        return None

    # Randomly select K indices from visible cells
    t_sample = time.time()
    rng = np.random.default_rng(seed)
    K = min(max_points, n_visible)
    selected_flat_indices = rng.choice(visible_indices, size=K, replace=False)
    print(f"[direct] Selected {K:,} points in {time.time() - t_sample:.2f}s")

    # Get scalar values for selected points
    raw_vals = scalars[selected_flat_indices]

    # Free scalars and visible_indices - we don't need them anymore
    del scalars, visible_indices
    gc.collect()

    # Convert flat indices to 3D indices (Fortran order: X varies fastest)
    # flat_index = ix + iy * nx + iz * nx * ny
    t_coords = time.time()
    iz = selected_flat_indices // (nx * ny)
    remainder = selected_flat_indices % (nx * ny)
    iy = remainder // nx
    ix = remainder % nx

    # Compute coordinates analytically (cell centers)
    xyz = np.empty((K, 3), dtype=np.float32)
    xyz[:, 0] = (origin[0] + (ix + 0.5) * spacing[0]).astype(np.float32)
    xyz[:, 1] = (origin[1] + (iy + 0.5) * spacing[1]).astype(np.float32)
    xyz[:, 2] = (origin[2] + (iz + 0.5) * spacing[2]).astype(np.float32)
    print(f"[direct] Computed coordinates in {time.time() - t_coords:.2f}s")

    # Compute scales
    base_scale = 0.5 * float(min(spacing))
    if scale_cap and global_bounds is not None:
        xmin, xmax, ymin, ymax, zmin, zmax = global_bounds
        scene_diagonal = np.sqrt((xmax-xmin)**2 + (ymax-ymin)**2 + (zmax-zmin)**2)
        max_relative_scale = 0.0005 * scene_diagonal
        if base_scale > max_relative_scale:
            print(f"[direct] Capping scale from {base_scale:.6f} to {max_relative_scale:.6f}")
            base_scale = max_relative_scale

    # Prepare PLY data
    N = K
    scales = np.full((N, 3), base_scale, dtype=np.float32)
    opacity = np.full((N,), 0.5, dtype=np.float32)
    f_dc = np.full((N, 3), 1.0 / SH_C0, dtype=np.float32)
    quat = np.zeros((N, 4), dtype=np.float32)
    quat[:, 0] = 1.0

    # Padding if needed: ensure exactly max_points Gaussians by iterative doubling.
    # Jitter is added to duplicated coordinates to avoid exact coincident
    # gaussians, which can cause illegal memory access in tile-sorted
    # backward rendering kernels.
    if 0 < N < max_points:
        print(f"[direct] Padding from {N:,} to {max_points:,} Gaussians by iterative doubling (with jitter)...")

        # Compute jitter magnitude from gaussian scales (half the smallest scale)
        jitter_std = float(np.median(scales[:, 0])) * 0.5
        print(f"[direct]   Jitter std: {jitter_std:.6f}")

        # Keep doubling until we exceed max_points
        while xyz.shape[0] < max_points:
            current_n = xyz.shape[0]
            # Duplicate with small random jitter on coordinates
            xyz_dup = xyz[:current_n].copy()
            xyz_dup += rng.normal(0.0, jitter_std, xyz_dup.shape).astype(np.float32)
            xyz = np.concatenate([xyz, xyz_dup], axis=0)
            raw_vals = np.concatenate([raw_vals, raw_vals[:current_n]], axis=0)
            scales = np.concatenate([scales, scales[:current_n]], axis=0)
            opacity = np.concatenate([opacity, opacity[:current_n]], axis=0)
            f_dc = np.concatenate([f_dc, f_dc[:current_n]], axis=0)
            quat = np.concatenate([quat, quat[:current_n]], axis=0)
            print(f"[direct]   Doubled: {current_n:,} -> {xyz.shape[0]:,}")

        # Trim to exactly max_points
        if xyz.shape[0] > max_points:
            indices = rng.choice(xyz.shape[0], size=max_points, replace=False)
            xyz = xyz[indices]
            raw_vals = raw_vals[indices]
            scales = scales[indices]
            opacity = opacity[indices]
            f_dc = f_dc[indices]
            quat = quat[indices]
            print(f"[direct]   Trimmed to exactly {max_points:,}")

        N = max_points

    # Write PLY
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ply = out_dir / "random.ply"

    write_ply_3dgs(out_ply, xyz, f_dc, opacity, scales, quat, value_f32=raw_vals, binary=True)

    t_end = time.time()
    print(f"[direct] Wrote {out_ply} with {N:,} Gaussians in {t_end - t_start:.2f}s total")

    return out_ply


def generate_random_ply(
    vti_path: Path,
    out_dir: Path,
    metadata: dict,
    max_points: int = 250_000,
    scale_cap: bool = True,
    alpha_threshold: float = 1e-4,
    n_workers: int = 1,
    seed: int = 42,
    parallel_min_cells: int = 100_000_000,
) -> dict:
    """
    Generate out_dir/random.ply unless it already exists.

    Returns:
        {"random": {"duration_sec": ..., "path": ...}} if a PLY was written, else {}
    """
    out_dir = Path(out_dir)
    results = {}
    random_path = out_dir / "random.ply"
    if random_path.is_file():
        print(f"[skip] {random_path} already exists")
        print("[info] All requested PLY variants already exist, nothing to generate")
        return results

    print("\n" + "=" * 60)
    print("Generating random.ply (direct sampling from VTI)")
    print("=" * 60)
    t_start = time.time()
    result = generate_ply_direct(
        vti_path=vti_path,
        out_dir=out_dir,
        metadata=metadata,
        max_points=max_points,
        scale_cap=scale_cap,
        alpha_threshold=alpha_threshold,
        seed=seed,
        n_workers=n_workers,
        parallel_min_cells=parallel_min_cells,
    )
    t_end = time.time()
    if result:
        results["random"] = {"duration_sec": t_end - t_start, "path": str(result)}
    return results
