#!/usr/bin/env python3
"""Convert a volume to data.vti + surface.vtp + metadata.json and split it into domain datasets.

Library code lives in insitu.io.volume (loading), insitu.io.metadata (metadata.json) and
insitu.decomposition (partitioning and domain writing).
"""
import argparse
import os
import sys
from pathlib import Path

# PyVista headless mode (VTI I/O only, no rendering); set before anything imports pyvista.
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_USE_EGL"] = "true"

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.decomposition import (
    DEFAULT_FULL_DATASET_POINTS,
    check_memory_available,
    check_split_feasibility,
    uniform_partition_bounds,
    weighted_partition_bounds,
    write_domains,
)
from insitu.io.metadata import dataset_metadata, write_metadata_if_absent
from insitu.io.volume import find_volume_array, load_volume_grid, save_surface, save_vti_cache, volume_array_values
from insitu.tf import load_tf, render_range


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Convert a RAW/NPZ/VTU volume to data.vti + metadata.json, then split it into "
            "<indir>-N/domain_*/ datasets by (optionally TF-weighted) recursive bisection."
        )
    )
    ap.add_argument("indir", type=Path, help="Directory containing data.vti OR (*.raw + spacing.txt) OR (*.npz) OR data.vtu")
    ap.add_argument(
        "--grid-n",
        type=int,
        default=512,
        help="VTU input only: resample onto GRID_N^3 voxels spanning the mesh bounds (default: 512).",
    )
    ap.add_argument(
        "--splits",
        type=str,
        default="2,4,8",
        help="Comma-separated list of power-of-two domain counts to generate. Default: '2,4,8'.",
    )
    ap.add_argument(
        "--no-split",
        action="store_true",
        help="Only convert input data to VTI format (data.vti + surface.vtp + metadata.json) without creating split datasets.",
    )
    ap.add_argument("--npz-key", type=str, default="", help="Optional array key inside the .npz (default: auto-pick).")
    ap.add_argument(
        "--npz-spacing",
        type=str,
        default="1,1,1",
        help="Spacing for NPZ volumes as 'sx,sy,sz' (default: 1,1,1).",
    )
    ap.add_argument(
        "--npz-shape",
        type=str,
        default=None,
        help="Grid shape 'NX,NY,NZ' of an NPZ that stores the volume as a flattened 1-D array "
             "(reshaped in C order: the flat index is (ix*NY + iy)*NZ + iz, z varies fastest). "
             "Required for 1-D arrays; ignored for 3-D/4-D arrays.",
    )
    ap.add_argument(
        "--base-points",
        type=int,
        default=DEFAULT_FULL_DATASET_POINTS,
        help=f"Base number of Gaussian points per domain, recorded in each domain's size.json "
             f"(default: {DEFAULT_FULL_DATASET_POINTS}).",
    )
    ap.add_argument(
        "--weighted-split",
        action="store_true",
        help="Use transfer-function-weighted partitioning to balance visible voxels across domains. "
             "Requires tf.json in the input directory. Splits based on VISIBILITY (after TF), "
             "not raw cell count, ensuring each domain has roughly equal training workload.",
    )
    ap.add_argument(
        "--parallel",
        action="store_true",
        help="Write the domains of each split concurrently (--workers threads). "
             "Without it, domains are written one at a time.",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers for domain processing. "
             "Default: min(num_domains, cpu_count). Only used with --parallel.",
    )

    args = ap.parse_args()

    try:
        split_counts = [int(s) for s in args.splits.split(",") if s.strip()]
    except ValueError:
        raise ValueError(f"Invalid --splits value {args.splits!r}")

    for n in split_counts:
        if (n & (n - 1) != 0):
             raise ValueError(f"Unsupported split count {n}; must be power of 2.")

    vti_path = args.indir / "data.vti"  # Structured grid format (ImageData)
    tf_json_path = args.indir / "tf.json"

    # Priority: VTI (structured cache) > RAW > NPZ > VTU (may need resampling)
    sampled = load_volume_grid(
        args.indir,
        grid_n=args.grid_n,
        npz_key=args.npz_key.strip() or None,
        npz_spacing=args.npz_spacing,
        npz_shape=args.npz_shape,
    )

    # Cache structured data as VTI for faster future runs (preserves grid structure), plus its boundary
    # surface (surface.vtp: depth geometry for the GT renderer; kept if present, like data.vti)
    save_vti_cache(sampled, vti_path)
    save_surface(sampled, args.indir / "surface.vtp", overwrite=False)

    # Write global metadata for the full dataset
    print("Computing global metadata...")
    global_meta = dataset_metadata(sampled)

    # Write metadata.json for the full dataset (read by the GT renderer and the trainer)
    write_metadata_if_absent(args.indir / "metadata.json", global_meta)

    # If --no-split, we're done
    if args.no_split:
        print("[done] --no-split mode: VTI and metadata created, no splitting performed.")
        sys.exit(0)

    dims = sampled.dimensions
    nx_cells = dims[0] - 1
    ny_cells = dims[1] - 1
    nz_cells = dims[2] - 1
    total_expected_cells = nx_cells * ny_cells * nz_cells
    spacing = tuple(sampled.spacing)

    if sampled.n_cells != total_expected_cells:
        print(
            f"[warn] Sampled grid has n_cells={sampled.n_cells}, "
            f"but nx*ny*nz={total_expected_cells}. Continuing anyway."
        )

    # Early feasibility check: can the grid support the requested splits?
    # This avoids wasting time on datasets that can't be processed.
    print(f"\n[feasibility] Grid dimensions: {nx_cells}×{ny_cells}×{nz_cells} = {total_expected_cells:,} cells")
    infeasible_splits = []
    for n in split_counts:
        feasible, reason = check_split_feasibility(nx_cells, ny_cells, nz_cells, n)
        if not feasible:
            print(f"[feasibility] SKIP {n}-way split: {reason}")
            infeasible_splits.append(n)
        else:
            print(f"[feasibility] OK {n}-way split: {reason}")

    # Remove infeasible splits from processing list
    split_counts = [n for n in split_counts if n not in infeasible_splits]
    if not split_counts:
        print("[ERROR] No feasible split counts remain. Exiting.")
        sys.exit(1)

    # Memory sanity check
    mem_ok, mem_msg = check_memory_available(total_expected_cells, vti_path if vti_path.exists() else None)
    print(f"[memory] {mem_msg}")
    if not mem_ok:
        print("[memory] Proceeding anyway, but expect potential failures or heavy swapping.")

    # Load transfer function for weighted partitioning if requested: the exact opacity function of
    # the GT renderer (table built over tf.json value_range, spread over the data range = GT clim).
    tf = None
    scalars = None
    if args.weighted_split:
        if not tf_json_path.is_file():
            print("[warn] --weighted-split requested but no tf.json found. Using uniform partitioning.")
        else:
            found = find_volume_array(sampled, point_data=False)
            scalars = None if found is None else volume_array_values(sampled, found)
            if scalars is None:  # load_volume_grid always provides cell "scalars"; never split unweighted silently
                sys.exit(f"[error] --weighted-split: no cell scalars in {args.indir} "
                         f"(cell arrays: {list(sampled.cell_data.keys())})")
            data_min, data_max = render_range(global_meta, np.asarray(scalars))
            tf = load_tf(tf_json_path, data_min, data_max)
            print(f"[info] Using transfer-function-weighted partitioning for load balancing "
                  f"(TF table over {tf.value_range}, rendered over data range {tf.clim}).")

    print(f"Computing partitions for splits={split_counts}...")
    max_workers = args.workers if args.parallel else 1
    if args.parallel:
        print("[parallel] Using parallel mode with full dataset in memory")
        print(f"[parallel] Workers: {args.workers or 'auto'}")

    for n in split_counts:
        outdir = args.indir.parent / f"{args.indir.name}-{n}"

        balance_stats = None
        if tf is not None:
            print(f"  [split={n}] Using visibility-weighted partitioning...")
            try:
                partition_bounds, balance_stats = weighted_partition_bounds(
                    nx_cells, ny_cells, nz_cells, n,
                    np.asarray(scalars), tf,
                    spacing=spacing,
                )
            except ValueError as e:  # safety net: never lose a split count
                print(f"  [split={n}] WARNING: weighted partitioning failed ({e}); using uniform RBB.")
                partition_bounds = uniform_partition_bounds(nx_cells, ny_cells, nz_cells, n)
                balance_stats = {"n_domains": n, "splitting_method": "uniform_rbb",
                                 "fallback": f"weighted partitioning failed: {e}"}
        else:
            print(f"  [split={n}] Computing partition bounds (uniform RBB)...")
            partition_bounds = uniform_partition_bounds(nx_cells, ny_cells, nz_cells, n)

        print(f"Writing -{n} dataset to: {outdir}")
        write_domains(
            sampled,
            partition_bounds,
            outdir,
            global_meta,
            nx_cells,
            ny_cells,
            nz_cells,
            tf_json_path=tf_json_path,
            base_points=args.base_points,
            balance_stats=balance_stats,
            max_workers=max_workers,
        )

        print(f"[done] Wrote split dataset: {outdir.resolve()}")

    print("[done] All requested split datasets written.")


if __name__ == "__main__":
    main()
