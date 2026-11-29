"""GT camera rig: Fibonacci-sphere view directions plus deduplicated axis views, a seeded
train/val/test split, and look-at cameras fitted to a bounding box.

The functions taking ``pl`` only use its VTK camera (``pl.camera``) and ``pl.window_size``.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

# Axis directions closer than this (|cosine|) to a Fibonacci direction are dropped (< ~2.5 deg apart)
DUPLICATE_THRESHOLD = 0.999


def parse_split(split_str: str) -> Tuple[int, int, int]:
    parts = [int(x) for x in split_str.split(",")]
    if len(parts) != 3 or sum(parts) != 100:
        raise ValueError("--split must be 'train,val,test' percentages summing to 100")
    return parts[0], parts[1], parts[2]


def fibonacci_sphere_directions(n: int) -> np.ndarray:
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    golden_angle = np.pi * (1 + 5 ** 0.5)
    theta = golden_angle * i
    x = np.cos(theta) * np.sin(phi); y = np.sin(theta) * np.sin(phi); z = np.cos(phi)
    dirs = np.stack([x, y, z], axis=1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs.astype(np.float64)


def axis_directions() -> List[np.ndarray]:
    return [
        np.array([+1, 0, 0], float), np.array([-1, 0, 0], float),
        np.array([0, +1, 0], float), np.array([0, -1, 0], float),
        np.array([0, 0, +1], float), np.array([0, 0, -1], float),
    ]


def fov_x(pl) -> float:
    vfov_deg = pl.camera.view_angle
    vfov = np.deg2rad(vfov_deg)
    aspect = pl.window_size[0] / pl.window_size[1]
    return float(2.0 * np.arctan(np.tan(vfov * 0.5) * aspect))


def camera_to_world(pl) -> np.ndarray:
    cam = pl.camera
    cpos = np.array(cam.position, dtype=np.float64)
    cfwd = np.array(cam.focal_point, dtype=np.float64) - cpos
    vup = np.array(cam.up, dtype=np.float64)

    def _norm(x):
        n = np.linalg.norm(x)
        return x if n == 0 else x / n

    f = _norm(cfwd)
    r = _norm(np.cross(f, vup))
    u = _norm(np.cross(r, f))
    b = -f

    c2w = np.eye(4, dtype=np.float64)
    c2w[0:3, 0] = r
    c2w[0:3, 1] = u
    c2w[0:3, 2] = b
    c2w[0:3, 3] = cpos
    return c2w


def fit_distance_for_bounds(pl, bounds):
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    center = np.array([(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5], dtype=np.float64)
    bbox = np.array([xmax - xmin, ymax - ymin, zmax - zmin], dtype=np.float64)
    radius = 0.5 * np.linalg.norm(bbox)
    vfov = np.deg2rad(pl.camera.view_angle); hfov = fov_x(pl)
    fov_min = max(min(vfov, hfov), 1e-3)
    d = radius / np.sin(0.5 * fov_min)
    return float(d * 1.05), center, float(radius)


def look_at(pl, eye, center, up_hint=np.array([0, 1, 0], dtype=np.float64)):
    cam = pl.camera
    fn = (center - eye).astype(np.float64); fn /= (np.linalg.norm(fn) + 1e-12)
    right = np.cross(up_hint, fn)
    if np.linalg.norm(right) < 1e-8:
        up_hint = np.array([1, 0, 0], dtype=np.float64); right = np.cross(up_hint, fn)
    right /= (np.linalg.norm(right) + 1e-12); up = np.cross(fn, right); up /= (np.linalg.norm(up) + 1e-12)
    cam.position = eye.tolist(); cam.focal_point = center.tolist(); cam.up = up.tolist()


def add_axis_directions(dirs: np.ndarray) -> Tuple[np.ndarray, set]:
    """Append the axis directions not within ``DUPLICATE_THRESHOLD`` of ``dirs``.

    Returns (all_dirs, axis_gidx_set): the indices of the appended axis views occupy the tail.
    """
    # Add axis-aligned views for guaranteed coverage of principal directions
    axis_dirs = np.array(axis_directions(), dtype=np.float64)  # 6 directions: ±X, ±Y, ±Z

    # Deduplicate: remove axis directions that are too close to existing Fibonacci directions
    unique_axis_dirs = []
    for ax_dir in axis_dirs:
        similarities = np.abs(dirs @ ax_dir)  # Dot product with all Fibonacci dirs
        if similarities.max() < DUPLICATE_THRESHOLD:
            unique_axis_dirs.append(ax_dir)

    if unique_axis_dirs:
        all_dirs = np.concatenate([dirs, np.stack(unique_axis_dirs, axis=0)], axis=0)
    else:
        all_dirs = dirs

    # Track which gidx values correspond to axis-aligned directions
    # (they occupy the tail of all_dirs beyond the Fibonacci views)
    axis_gidx_set = set(range(len(dirs), len(all_dirs)))
    return all_dirs, axis_gidx_set


def view_directions(views: int) -> Tuple[np.ndarray, set]:
    """``views`` Fibonacci directions (300 if ``views`` is not positive) plus the deduplicated axis views.

    An axis view is dropped when it or its opposite lies within ~2.5 degrees (``DUPLICATE_THRESHOLD``:
    |cos| >= 0.999) of a Fibonacci direction; at 300 views this drops +-Y (one Fibonacci direction is ~1 degree
    from -Y), so 304 directions are returned (100 -> 106, 200 -> 204, 400 -> 406, 500 -> 504).
    """
    # Use the requested view count directly; default to 300 if unspecified or non-positive.
    # No upper/lower clamp so ablation studies can request any count (e.g. 100, 500).
    n_views = int(views) if (views and views > 0) else 300
    dirs = fibonacci_sphere_directions(n_views)
    return add_axis_directions(dirs)


def split_views(n_total: int, split: str, seed: int) -> Dict[int, str]:
    """Seeded train/val/test assignment of view indices: {view index: "train" | "val" | "test"}."""
    rng = np.random.default_rng(seed)
    idxs = np.arange(n_total); rng.shuffle(idxs)
    p_train, p_val, _ = parse_split(split)
    n_train = int(round(n_total * p_train / 100))
    n_val = int(round(n_total * p_val / 100))
    splits = {"train": idxs[:n_train], "val": idxs[n_train:n_train + n_val], "test": idxs[n_train + n_val:]}

    which_subset = {}
    for subset, arr in splits.items():
        for gidx in arr: which_subset[int(gidx)] = subset
    return which_subset
