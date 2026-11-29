#!/usr/bin/env python3
"""
Generate the initial Gaussian point cloud (random.ply) of a dataset or domain directory.

Reads <indir>/data.vti and <indir>/metadata.json (written by scripts/prepare_volume.py), maps the scalars
through <indir>/tf.json, and samples up to --max-points visible cell centers uniformly at random.
If fewer cells are visible, the points are duplicated with a small jitter until there are exactly
--max-points. The output is deterministic (--seed, default 42) and identical with or without
--parallel. Also writes <indir>/ply_timing.json.

Usage:
    python scripts/generate_init_points.py data/mydataset/ --max-points 250000 --no-scale-cap

    # Parallel visibility computation (only takes effect for datasets >100M cells, see --parallel-min-cells)
    python scripts/generate_init_points.py data/mydataset/ --parallel --workers 8

The sampler lives in insitu.init_points. No GPU rendering happens here; PyVista is used only
for VTI I/O.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# PyVista headless mode (VTI reading only, no rendering); set before anything imports pyvista.
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_USE_EGL"] = "true"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.init_points import generate_random_ply
from insitu.io.metadata import write_ply_timing


def main():
    ap = argparse.ArgumentParser(
        description="Generate random.ply (initial Gaussians) from <indir>/data.vti, sampling cells "
                    "that are visible under <indir>/tf.json."
    )
    ap.add_argument("indir", type=Path, help="Directory containing data.vti and metadata.json")
    ap.add_argument(
        "--max-points",
        type=int,
        default=250_000,
        help="Number of Gaussians to generate (default: 250000)"
    )
    ap.add_argument(
        "--scale-cap",
        action="store_true",
        default=True,
        help="Cap the Gaussian scales written to the PLY at 0.0005 x the scene diagonal (default: True). "
             "Training re-initializes the scales and reads only the positions, so this only changes the "
             "jitter of the padded duplicates."
    )
    ap.add_argument(
        "--no-scale-cap",
        action="store_false",
        dest="scale_cap",
        help="Disable scale capping for Gaussians"
    )
    ap.add_argument(
        "--alpha-threshold",
        type=float,
        default=1e-4,
        help="Minimum opacity to consider a cell visible (default: 1e-4)"
    )
    ap.add_argument(
        "--parallel",
        action="store_true",
        help="Enable parallel visibility computation for random.ply "
             "(only takes effect for datasets with more than --parallel-min-cells cells). "
             "The output is identical to the serial path."
    )
    ap.add_argument(
        "--parallel-min-cells",
        type=int,
        default=100_000_000,
        help="With --parallel, split the visibility pass over the workers only for grids with more "
             "than this many cells (default: 100000000; 0 always splits)."
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed of the point selection / jitter RNG (default: 42)."
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers for visibility computation (default: auto based on CPU count)"
    )

    args = ap.parse_args()

    metadata_path = args.indir / "metadata.json"
    vti_path = args.indir / "data.vti"
    if not vti_path.is_file():
        print(f"[error] No data.vti found in {args.indir}")
        print("[hint] Run scripts/prepare_volume.py --no-split first to generate data.vti and metadata.json.")
        sys.exit(1)
    if not metadata_path.is_file():
        print(f"[error] Metadata file not found: {metadata_path}")
        print("[hint] Run scripts/prepare_volume.py --no-split first to generate metadata.json.")
        sys.exit(1)
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    print(f"[info] Input: {args.indir}")
    print(f"[info] Data source: VTI ({vti_path.name})")
    print(f"[info] Max points: {args.max_points}")
    print("[info] Generating PLY variants: random")

    # Determine number of workers for parallel processing
    if args.parallel:
        if args.workers is not None:
            n_workers = max(1, args.workers)
        else:
            n_workers = max(1, os.cpu_count() or 4)
        print(f"[info] Parallel mode: {n_workers} workers")
    else:
        n_workers = 1

    t_total_start = time.time()
    results = generate_random_ply(
        vti_path=vti_path,
        out_dir=args.indir,
        metadata=metadata,
        max_points=args.max_points,
        scale_cap=args.scale_cap,
        alpha_threshold=args.alpha_threshold,
        n_workers=n_workers,
        seed=args.seed,
        parallel_min_cells=args.parallel_min_cells,
    )
    t_total_end = time.time()
    total_duration = t_total_end - t_total_start

    if results:
        print(f"\n[done] PLY generation completed in {total_duration:.2f}s")

        # Timing JSON (per-variant timing is merged into gt_timing.json by scripts/render_ground_truth.py)
        timing_path = write_ply_timing(args.indir, total_duration, results, args.max_points)
        print(f"[timing] Wrote {timing_path}")
    elif (args.indir / "random.ply").is_file():
        print("\n[info] random.ply already exists; nothing generated")
    else:
        print(f"\n[error] No random.ply was generated for {args.indir} (no visible voxels under tf.json, "
              f"or all-NaN data)")
        sys.exit(1)


if __name__ == "__main__":
    main()
