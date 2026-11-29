"""COLMAP export of a GT dataset: sparse/0/{cameras,images,points3D,split_info}.txt, images/ symlinks,
and for full datasets points3D-N.txt combining the domains' random.ply of every <name>-N decomposition."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from insitu.io.ply import read_ply_points
from insitu.naming import split_count


def rotation_matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z) in COLMAP convention."""
    # Using Shepperd's method for numerical stability
    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    # Normalize quaternion
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    return (w/norm, x/norm, y/norm, z/norm)


def c2w_to_colmap_extrinsics(c2w: np.ndarray) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float]]:
    """
    Convert camera-to-world (c2w) matrix to COLMAP extrinsics.

    COLMAP uses world-to-camera convention with OpenCV coordinate system:
    - R_wc: rotation from world to camera
    - t_wc: translation in camera coordinates (t = -R @ camera_position)

    NeRF uses OpenGL convention: +X right, +Y up, -Z forward
    COLMAP uses OpenCV convention: +X right, +Y down, +Z forward

    We need to convert between these coordinate systems.

    Args:
        c2w: 4x4 camera-to-world transformation matrix (OpenGL/NeRF convention)

    Returns:
        (qw, qx, qy, qz), (tx, ty, tz) in COLMAP convention (OpenCV)
    """
    # OpenGL to OpenCV conversion: flip Y and Z axes
    # This matrix converts from OpenGL camera space to OpenCV camera space
    gl_to_cv = np.array([
        [1,  0,  0],
        [0, -1,  0],
        [0,  0, -1]
    ], dtype=np.float64)

    # Extract rotation and translation from c2w
    R_cw = c2w[:3, :3]  # Camera-to-world rotation (OpenGL)
    t_cw = c2w[:3, 3]   # Camera position in world coordinates

    # Convert camera-to-world rotation to OpenCV convention
    # R_cw_cv = R_cw @ gl_to_cv.T  (transform the camera axes)
    R_cw_cv = R_cw @ gl_to_cv.T

    # Convert to world-to-camera (COLMAP convention)
    R_wc = R_cw_cv.T  # Transpose to get world-to-camera rotation
    t_wc = -R_wc @ t_cw  # Translation in camera frame

    quat = rotation_matrix_to_quaternion(R_wc)
    return quat, (float(t_wc[0]), float(t_wc[1]), float(t_wc[2]))


def write_cameras_txt(out_path: Path, camera_angle_x: float, width: int, height: int) -> None:
    """
    Write COLMAP cameras.txt file.

    Uses PINHOLE camera model: fx, fy, cx, cy
    """
    # Convert horizontal FOV to focal length
    # camera_angle_x = 2 * atan(width / (2 * fx))
    # fx = width / (2 * tan(camera_angle_x / 2))
    fx = width / (2.0 * np.tan(camera_angle_x / 2.0))
    fy = fx  # Square pixels assumed
    cx = width / 2.0
    cy = height / 2.0

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Camera list with one line of data per camera:\n")
        f.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write("# Number of cameras: 1\n")
        f.write(f"1 PINHOLE {width} {height} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}\n")

    print(f"[colmap] Wrote {out_path}")


def write_images_txt(
    out_path: Path,
    frames_by_split: Dict[str, List[dict]],
) -> List[Tuple[str, str]]:
    """
    Write COLMAP images.txt file.

    Format: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
    followed by empty line for POINTS2D (we don't have 2D-3D correspondences)

    Images are ordered: test, val, train (test first so "last N" holdout works).
    All images use sequential flat naming: r_0.png, r_1.png, etc.

    Args:
        out_path: Path to write images.txt
        frames_by_split: Dict mapping split name -> list of frame dicts

    Returns:
        List of (original_path, flat_name) tuples for symlink creation
        e.g., [("test/r_0.png", "r_0.png"), ("test/r_1.png", "r_1.png"), ...]
    """
    image_id = 1
    flat_idx = 0
    symlink_map = []  # (original_path, flat_name)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Image list with two lines of data per image:\n")
        f.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        f.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")

        # Count total images
        total_images = sum(len(frames) for frames in frames_by_split.values())
        f.write(f"# Number of images: {total_images}\n")
        f.write("# Order: test, val, train\n")

        # Process splits in order: test, val, train
        for split_name in ["test", "val", "train"]:
            frames = frames_by_split.get(split_name, [])
            for frame in frames:
                c2w = np.array(frame["transform_matrix"], dtype=np.float64)
                quat, trans = c2w_to_colmap_extrinsics(c2w)
                qw, qx, qy, qz = quat
                tx, ty, tz = trans

                # file_path is like "./train/r_0", convert to "train/r_0.png"
                file_path = frame["file_path"]
                if file_path.startswith("./ "):
                    file_path = file_path[2:]
                elif file_path.startswith("./"):
                    file_path = file_path[2:]
                if not file_path.endswith(".png"):
                    file_path = file_path + ".png"

                # Use flat sequential naming for images/
                flat_name = f"r_{flat_idx}.png"
                symlink_map.append((file_path, flat_name))

                # Write image line with flat name
                f.write(f"{image_id} {qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f} ")
                f.write(f"{tx:.10f} {ty:.10f} {tz:.10f} 1 {flat_name}\n")
                # Empty POINTS2D line
                f.write("\n")

                image_id += 1
                flat_idx += 1

    print(f"[colmap] Wrote {out_path} with {total_images} images")
    return symlink_map


POINTS3D_HEADER = (
    "# 3D point list with one line of data per point:\n"
    "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
)


def write_points3d_rows(f, xyz: np.ndarray, rgb: np.ndarray, chunk: int = 1_000_000) -> None:
    """Write COLMAP points3D rows ``ID X Y Z R G B 0.0`` (ID from 1, ERROR 0, empty TRACK) to the text file ``f``.

    XYZ are written with 8 decimals (exact decimal rounding of the float32 values, as before); written with
    np.savetxt, ``chunk`` rows at a time.
    """
    n = xyz.shape[0]
    rows = np.empty((min(n, chunk), 7), dtype=np.float64)  # ids, float32 coordinates and uint8 colors are exact
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        r = rows[: stop - start]
        r[:, 0] = np.arange(start + 1, stop + 1)
        r[:, 1:4] = xyz[start:stop]
        r[:, 4:7] = rgb[start:stop]
        np.savetxt(f, r, fmt="%d %.8f %.8f %.8f %d %d %d 0.0")


def write_points3d_txt(out_path: Path, ply_path: Path) -> None:
    """
    Convert PLY point cloud to COLMAP points3D.txt format.

    Format: POINT3D_ID X Y Z R G B ERROR TRACK[]
    We set ERROR=0 and leave TRACK empty since we don't have 2D-3D correspondences.
    """
    print(f"[colmap] Reading {ply_path}...")
    xyz, rgb = read_ply_points(ply_path)
    N = xyz.shape[0]

    # Default to gray if no colors
    if rgb is None:
        rgb = np.full((N, 3), 128, dtype=np.uint8)

    print(f"[colmap] Writing {N} points to {out_path}...")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(POINTS3D_HEADER)
        f.write(f"# Number of points: {N}\n")
        write_points3d_rows(f, xyz, rgb)

    print(f"[colmap] Wrote {out_path}")


def write_points3d_from_domains(out_path: Path, domain_ply_paths: List[Path]) -> int:
    """
    Combine random.ply files from multiple domains into a single COLMAP points3D.txt.

    Args:
        out_path: Output path for the combined points3D-N.txt file
        domain_ply_paths: List of paths to domain random.ply files

    Returns:
        Total number of points written
    """
    all_xyz = []
    all_rgb = []

    for ply_path in domain_ply_paths:
        xyz, rgb = read_ply_points(ply_path)
        all_xyz.append(xyz)
        if rgb is None:
            rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
        all_rgb.append(rgb)

    # Concatenate all points
    xyz_combined = np.concatenate(all_xyz, axis=0)
    rgb_combined = np.concatenate(all_rgb, axis=0)
    N = xyz_combined.shape[0]

    print(f"[colmap] Writing {N:,} combined points from {len(domain_ply_paths)} domains to {out_path}...")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(POINTS3D_HEADER)
        f.write(f"# Number of points: {N}\n")
        f.write(f"# Combined from {len(domain_ply_paths)} domain random.ply files\n")
        write_points3d_rows(f, xyz_combined, rgb_combined)

    print(f"[colmap] Wrote {out_path}")
    return N


def write_decomposition_points3d(input_folder: Path, sparse_dir: Path) -> None:
    """
    Generate COLMAP point cloud files for each domain decomposition size.

    Looks for sibling directories like <dataset>-4, <dataset>-8, etc. and combines
    the random.ply from each domain within those directories.

    Args:
        input_folder: Path to full dataset (e.g., data/chameleon/)
        sparse_dir: COLMAP sparse directory (e.g., data/chameleon/sparse/0/)
    """
    dataset_name = input_folder.name
    parent_dir = input_folder.parent

    # Find all domain decomposition directories
    # They follow the pattern: <dataset>-N where N is the number of domains
    decomp_dirs = {}
    for item in parent_dir.iterdir():
        if item.is_dir():
            n_domains = split_count(item.name, dataset_name)
            if n_domains is not None:
                decomp_dirs[n_domains] = item

    if not decomp_dirs:
        print(f"[colmap] No domain decomposition directories found for {dataset_name}")
        return

    print(f"[colmap] Found domain decomposition sizes: {sorted(decomp_dirs.keys())}")

    # Process each decomposition size
    for n_domains in sorted(decomp_dirs.keys()):
        decomp_dir = decomp_dirs[n_domains]

        # Check if output file already exists
        out_path = sparse_dir / f"points3D-{n_domains}.txt"
        if out_path.is_file():
            print(f"[colmap] {out_path.name} already exists, skipping...")
            continue

        # Collect random.ply from each domain_N subdirectory
        domain_ply_paths = []
        for domain_idx in range(n_domains):
            domain_dir = decomp_dir / f"domain_{domain_idx}"
            ply_path = domain_dir / "random.ply"
            if ply_path.is_file():
                domain_ply_paths.append(ply_path)
            else:
                print(f"[colmap] Warning: {ply_path} not found, skipping domain {domain_idx}")

        if len(domain_ply_paths) == 0:
            print(f"[colmap] No domain random.ply files found for {n_domains}-domain decomposition, skipping")
            continue

        if len(domain_ply_paths) < n_domains:
            print(f"[colmap] Warning: Only found {len(domain_ply_paths)}/{n_domains} domain PLY files for {decomp_dir.name}")

        # Write combined points3D file with domain count suffix
        out_path = sparse_dir / f"points3D-{n_domains}.txt"
        total_points = write_points3d_from_domains(out_path, domain_ply_paths)
        print(f"[colmap] Created {out_path.name} with {total_points:,} points from {len(domain_ply_paths)} domains")


def write_split_info(out_path: Path, frames_by_split: Dict[str, List[dict]]) -> None:
    """
    Write split information file for other pipelines to use exact same train/val/test splits.

    This file describes:
    - The order of images in images.txt (test, val, train)
    - The count for each split
    - The 1-based image ID ranges for each split

    Format is both human-readable and easy to parse programmatically.
    """
    train_count = len(frames_by_split.get("train", []))
    val_count = len(frames_by_split.get("val", []))
    test_count = len(frames_by_split.get("test", []))
    total = train_count + val_count + test_count

    # Compute 1-based image ID ranges (matching images.txt order: test, val, train)
    test_start = 1
    test_end = test_count
    val_start = test_end + 1
    val_end = test_end + val_count
    train_start = val_end + 1
    train_end = val_end + train_count

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Split information for COLMAP images.txt\n")
        f.write("# Images are ordered: test, val, train\n")
        f.write("# Image IDs are 1-based (matching COLMAP convention)\n")
        f.write("# Flat image names: r_0.png, r_1.png, ... (sequential across all splits)\n")
        f.write("#\n")
        f.write(f"# Total images: {total}\n")
        f.write("#\n")
        f.write("# Format: split_name count start_id end_id\n")
        f.write(f"test {test_count} {test_start} {test_end}\n")
        f.write(f"val {val_count} {val_start} {val_end}\n")
        f.write(f"train {train_count} {train_start} {train_end}\n")

    print(f"[colmap] Wrote {out_path}")
    print(f"[colmap]   test:  {test_count} images (IDs {test_start}-{test_end}, r_0.png - r_{test_end-1}.png)")
    print(f"[colmap]   val:   {val_count} images (IDs {val_start}-{val_end}, r_{test_count}.png - r_{test_count+val_count-1}.png)")
    print(f"[colmap]   train: {train_count} images (IDs {train_start}-{train_end}, r_{test_count+val_count}.png - r_{total-1}.png)")


def export_colmap(
    out_root: Path,
    transforms: Dict[str, dict],
    resolution: int,
    ply_path: Optional[Path] = None,
) -> None:
    """
    Export dataset in COLMAP format.

    Creates:
        sparse/0/cameras.txt
        sparse/0/images.txt
        sparse/0/points3D.txt
        sparse/0/split_info.txt
        images/              (symlinks to all images for COLMAP compatibility)

    Args:
        out_root: Output directory root
        transforms: Dict with 'train', 'val', 'test' keys containing frame data
        resolution: Image resolution (assumed square)
        ply_path: Optional path to PLY file for point cloud conversion
    """
    # Create COLMAP sparse reconstruction directory structure
    sparse_dir = out_root / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # Get camera_angle_x from any split (they should all be the same)
    camera_angle_x = None
    for split_name in ["train", "val", "test"]:
        if split_name in transforms and transforms[split_name].get("camera_angle_x") is not None:
            camera_angle_x = transforms[split_name]["camera_angle_x"]
            break

    if camera_angle_x is None:
        raise ValueError("No camera_angle_x found in transforms data")

    # Write cameras.txt
    write_cameras_txt(sparse_dir / "cameras.txt", camera_angle_x, resolution, resolution)

    # Collect all frames by split
    frames_by_split = {}
    for split_name in ["train", "val", "test"]:
        if split_name in transforms:
            frames_by_split[split_name] = transforms[split_name].get("frames", [])

    # Write images.txt and get symlink map
    symlink_map = write_images_txt(sparse_dir / "images.txt", frames_by_split)

    # Write split_info.txt for other pipelines to use exact same splits
    write_split_info(sparse_dir / "split_info.txt", frames_by_split)

    # Create flat images/ directory with symlinks for COLMAP compatibility
    # (many COLMAP-based pipelines expect images directly in images/ folder)
    # Symlinks: images/r_0.png -> ../test/r_0.png, etc.
    images_dir = out_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for orig_path, flat_name in symlink_map:
        # orig_path is like "test/r_0.png", flat_name is like "r_0.png"
        src = out_root / orig_path  # e.g., out_root/test/r_0.png
        dst = images_dir / flat_name  # e.g., out_root/images/r_0.png

        # Remove existing symlink/file if it exists
        if dst.exists() or dst.is_symlink():
            dst.unlink()

        # Create relative symlink (e.g., ../test/r_0.png)
        rel_src = os.path.relpath(src, images_dir)
        dst.symlink_to(rel_src)

    print(f"[colmap] Created images/ directory with {len(symlink_map)} symlinks")

    # Write points3D.txt if PLY file exists
    if ply_path is not None and ply_path.is_file():
        write_points3d_txt(sparse_dir / "points3D.txt", ply_path)
    else:
        # Write empty points3D.txt
        points3d_path = sparse_dir / "points3D.txt"
        with open(points3d_path, "w", encoding="utf-8") as f:
            f.write(POINTS3D_HEADER)
            f.write("# Number of points: 0\n")
        print(f"[colmap] Wrote empty {points3d_path}")

    print(f"[colmap] COLMAP export complete: {sparse_dir}")
