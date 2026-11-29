"""3DGS Gaussian PLY files (init points ``random.ply``)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def write_ply_3dgs(path: Path, xyz_f32, f_dc_f32, opacity_f32, scale_f32, quat_f32,
                   value_f32: np.ndarray = None, binary: bool = True) -> None:
    """Write a 3D Gaussian Splatting PLY file."""
    N = xyz_f32.shape[0]
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rotation_0", "f4"), ("rotation_1", "f4"), ("rotation_2", "f4"), ("rotation_3", "f4"),
    ]
    if value_f32 is not None:
        dtype.append(("value", "f4"))

    data = np.empty(N, dtype=dtype)
    data["x"], data["y"], data["z"] = xyz_f32[:, 0], xyz_f32[:, 1], xyz_f32[:, 2]
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = f_dc_f32[:, 0], f_dc_f32[:, 1], f_dc_f32[:, 2]
    data["opacity"] = opacity_f32
    data["scale_0"], data["scale_1"], data["scale_2"] = scale_f32[:, 0], scale_f32[:, 1], scale_f32[:, 2]
    data["rotation_0"], data["rotation_1"], data["rotation_2"], data["rotation_3"] = quat_f32[:, 0], quat_f32[:, 1], quat_f32[:, 2], quat_f32[:, 3]
    if value_f32 is not None:
        data["value"] = value_f32

    el = PlyElement.describe(data, "vertex")
    PlyData([el], text=not binary).write(str(path))


def read_ply_points(ply_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Read XYZ coordinates and optional RGB colors from a PLY file.

    Returns:
        xyz: (N, 3) float32 array of positions
        rgb: (N, 3) uint8 array of colors, or None if not present
    """
    ply_data = PlyData.read(str(ply_path))
    vertex = ply_data["vertex"]

    xyz = np.stack([
        np.asarray(vertex["x"], dtype=np.float32),
        np.asarray(vertex["y"], dtype=np.float32),
        np.asarray(vertex["z"], dtype=np.float32),
    ], axis=1)

    # Try to read RGB colors
    rgb = None
    if "red" in vertex.data.dtype.names:
        rgb = np.stack([
            np.asarray(vertex["red"], dtype=np.uint8),
            np.asarray(vertex["green"], dtype=np.uint8),
            np.asarray(vertex["blue"], dtype=np.uint8),
        ], axis=1)

    return xyz, rgb
