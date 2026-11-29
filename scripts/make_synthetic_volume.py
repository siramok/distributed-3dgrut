#!/usr/bin/env python3
"""Write a small deterministic synthetic scalar volume (the pipeline's test input).

The volume is a sum of four anisotropic Gaussian blobs, scaled to 0..255 (uint8). Output, in the RAW input
convention of scripts/prepare_volume.py:

    <outdir>/<name>_<NX>x<NY>x<NZ>_uint8.raw   x fastest (C order of a (z, y, x) array)
    <outdir>/spacing.txt                       "1 1 1"
    <outdir>/tf.json                           transfer function (value_range, opacity_points, colormap)

Example:
    python scripts/make_synthetic_volume.py data/synthetic --size 64 64 64
    python scripts/make_synthetic_volume.py data/synthetic-T1 --time 1   # blobs drifted by one time step
"""

import argparse
import json
from pathlib import Path

import numpy as np

BLOBS = [
    # center (fraction of extent), sigma (fraction of extent), amplitude
    ((0.30, 0.35, 0.40), (0.10, 0.14, 0.12), 1.00),
    ((0.68, 0.62, 0.55), (0.13, 0.09, 0.11), 0.85),
    ((0.50, 0.25, 0.72), (0.08, 0.08, 0.15), 0.70),
    ((0.40, 0.75, 0.30), (0.09, 0.12, 0.07), 0.60),
]

# Opacity 0 up to value 60, then rising to 1 at 255
TRANSFER_FUNCTION = {
    "value_range": [0.0, 255.0],
    "opacity_points": [[0.0, 0.0], [60.0, 0.0], [120.0, 0.35], [200.0, 0.8], [255.0, 1.0]],
    "colormap": "viridis",
}


def make_volume(nx: int, ny: int, nz: int, t: int = 0) -> np.ndarray:
    """(nz, ny, nx) uint8 volume at time step ``t`` (each blob drifts by 2% of the extent per step)."""
    z, y, x = np.meshgrid(
        (np.arange(nz) + 0.5) / nz,
        (np.arange(ny) + 0.5) / ny,
        (np.arange(nx) + 0.5) / nx,
        indexing="ij",
    )
    vol = np.zeros((nz, ny, nx), dtype=np.float64)
    for i, ((cx, cy, cz), (sx, sy, sz), amp) in enumerate(BLOBS):
        cx += 0.02 * t * np.cos(i * 1.7)
        cy += 0.02 * t * np.sin(i * 1.7)
        vol += amp * np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2 + ((z - cz) / sz) ** 2))
    vol = vol / vol.max()
    return np.clip(np.round(vol * 255.0), 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", type=Path, help="Output directory (created if missing).")
    ap.add_argument("--name", default="synthetic", help="RAW file name prefix (default: synthetic).")
    ap.add_argument("--size", type=int, nargs=3, default=[64, 64, 64], metavar=("NX", "NY", "NZ"),
                    help="Grid size in voxels (default: 64 64 64).")
    ap.add_argument("--time", type=int, default=0, help="Time step; blobs drift by 2%% of the extent per step.")
    args = ap.parse_args()

    nx, ny, nz = args.size
    args.outdir.mkdir(parents=True, exist_ok=True)
    vol = make_volume(nx, ny, nz, args.time)
    raw_path = args.outdir / f"{args.name}_{nx}x{ny}x{nz}_uint8.raw"
    vol.tofile(raw_path)
    (args.outdir / "spacing.txt").write_text("1 1 1\n")
    (args.outdir / "tf.json").write_text(json.dumps(TRANSFER_FUNCTION, indent=2) + "\n")
    print(f"wrote {raw_path} ({vol.nbytes} bytes, voxels above the opacity threshold 60: {(vol > 60).sum()})")


if __name__ == "__main__":
    main()
