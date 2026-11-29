"""Render the ground truth of one dataset or domain directory (see insitu.gt_render).

Usage: python scripts/render_ground_truth.py <dir with data.vti> [--resolution R | --resolutions R1,R2] [--views V]
       [--colmap] [--in-place]

Output layout: 1024 px GT is written into the dataset directory; any other resolution R goes to a sibling tree
<name><suffix>[-N]/[domain_i] (suffix 2K / 4K / R, e.g. data/skull2K-4/domain_0), the layout of the 2K study,
which holds only the GT (link data.vti, random.ply, metadata.json, ... in with scripts/prepare_multiresolution.py).
--in-place writes the GT of a single resolution into the dataset directory itself instead, so a small-resolution
dataset (e.g. the smoke test's 256 px) is trainable directly.
"""
import os

# ─────────────────────────────────────────────────────────────────────────────
# GPU setup: Enable EGL rendering. GPU selection is controlled by
# VTK_EGL_DEVICE_INDEX environment variable (set by scripts/render_ground_truth_mpi.py or caller).
#
# IMPORTANT: VTK's environment variables like VTK_DEFAULT_RENDER_WINDOW_DEVICE_INDEX
# do NOT work reliably with EGL rendering. Instead, we use VTK_EGL_DEVICE_INDEX
# which is read in setup_plotter() and applied via SetDeviceIndex().
# ─────────────────────────────────────────────────────────────────────────────

# Force headless/EGL rendering - must be set BEFORE importing pyvista/VTK
# PYVISTA_OFF_SCREEN forces off-screen mode globally
os.environ["PYVISTA_OFF_SCREEN"] = "true"
# PYVISTA_USE_EGL tells PyVista to use EGL instead of OSMesa
os.environ["PYVISTA_USE_EGL"] = "true"

# Report GPU configuration
egl_device = os.environ.get("VTK_EGL_DEVICE_INDEX", "0")
cuda_device = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
print(f"[GPU] VTK_EGL_DEVICE_INDEX={egl_device}, CUDA_VISIBLE_DEVICES={cuda_device}")

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.gt_render import generate_gt  # imports pyvista lazily, inside generate_gt()


def main():
    """CLI entry point - parse args and call generate_gt()."""
    ap = argparse.ArgumentParser()
    ap.add_argument("input_folder", type=str, help="Path to directory containing data.vti")
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--resolutions", type=str, default=None,
                    help="Comma-separated list of resolutions for multi-resolution mode "
                         "(e.g., '1024,2048,4096'). Renders all views at each resolution "
                         "without reloading the mesh. Output goes to resolution-specific "
                         "directories (base, *2K, *4K). Overrides --resolution.")
    ap.add_argument("--in-place", action="store_true",
                    help="Write the GT into the dataset directory (or --output_dir) at any --resolution "
                         "(default: only 1024 px goes there; other resolutions go to the <name><res>[-N] sibling "
                         "tree). Not combinable with several --resolutions.")
    ap.add_argument("--views", type=int, default=300,
                    help="Number of Fibonacci-sphere camera views (default: 300). The 6 axis-aligned views (+-X, +-Y, +-Z) are added, but an axis view is dropped when it or its opposite lies within ~2.5 degrees (|cos| >= 0.999) of a Fibonacci view; at 300 views this drops +-Y, so 304 views are rendered (100 -> 106, 200 -> 204, 400 -> 406, 500 -> 504).")
    ap.add_argument("--split", type=str, default="80,10,10")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cmap", type=str, default="viridis")
    ap.add_argument("--generate-masks", dest="generate_masks", action="store_true", default=True,
                    help="Generate *_mask.png files for each view (the default; training multiplies "
                         "the mask into the loss).")
    ap.add_argument("--no-masks", "--no-generate-masks", dest="generate_masks", action="store_false",
                    help="Do not write *_mask.png files (e.g. for PSNR comparisons with methods that "
                         "score full images including the background).")
    ap.add_argument("--colmap", action="store_true", default=False,
                    help="Also export data in COLMAP format (sparse/0/cameras.txt, images.txt, points3D.txt). "
                         "Reads random.ply from output directory for point cloud conversion.")
    args = ap.parse_args()
    if args.in_place and args.resolutions and "," in args.resolutions:
        ap.error("--in-place renders a single resolution; use --resolution R")

    return generate_gt(
        input_folder=args.input_folder,
        output_dir=args.output_dir,
        resolution=args.resolution,
        resolutions=args.resolutions,
        views=args.views,
        split=args.split,
        seed=args.seed,
        cmap=args.cmap,
        generate_masks=args.generate_masks,
        colmap=args.colmap,
        in_place=args.in_place,
    )


if __name__ == "__main__":
    sys.exit(main())