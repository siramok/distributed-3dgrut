"""Ground-truth renderer: PyVista/VTK GPU volume ray casting (off-screen, EGL) of data.vti.

Writes, per requested resolution, ``{train,val,test}/r_N.png`` (+ ``r_N_mask.png``, test
``r_N_depth_0001.png``), ``transforms_{train,val,test,axes}.json``, ``bbox.json`` (domains only) and
optionally COLMAP data; plus ``bbox.json`` (domains) and ``gt_timing.json`` in the primary output
directory. 1024 px output goes to the input directory; other resolutions to ``<base><suffix>[-N]/[domain_i]``
siblings (``output_root_for_resolution``, the 2K-study layout), unless ``in_place=True``: then the single
requested resolution is written into the input directory itself (next to data.vti, random.ply, metadata.json,
so the dataset is trainable as is).

The EGL device comes from ``VTK_EGL_DEVICE_INDEX`` (set by scripts/render_ground_truth_mpi.py). The caller must set
PYVISTA_OFF_SCREEN / PYVISTA_USE_EGL before pyvista is imported (scripts/render_ground_truth.py does so at the top;
``import_pyvista`` does it as well).
"""

from __future__ import annotations

import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing

from insitu._pyvista import import_pyvista
from insitu.cameras import camera_to_world, fit_distance_for_bounds, fov_x, look_at, split_views, view_directions
from insitu.colmap import export_colmap, write_decomposition_points3d
from insitu.io.metadata import opacity_unit_distance_from_bounds, read_render_metadata, write_bbox_json
from insitu.io.volume import extract_surface, find_volume_array
from insitu.naming import gt_base_name, is_domain_dir_name, resolution_suffix, split_name
from insitu.tf import load_tf


def save_image(img_array: np.ndarray, path: Path) -> None:
    """Save image to disk (called from thread pool)."""
    Image.fromarray(img_array).save(path)


def setup_plotter(resolution: int, device_index: int = -1):
    """Create and configure a PyVista plotter for off-screen rendering.

    Args:
        resolution: Image resolution (width and height).
        device_index: GPU device index for EGL rendering. If -1, reads from
            VTK_EGL_DEVICE_INDEX environment variable, or defaults to 0.
    """
    pv = import_pyvista()
    pv.global_theme.transparent_background = True
    pl = pv.Plotter(off_screen=True)

    # The GPU device must be set before any rendering operation.
    # Environment variables like VTK_DEFAULT_RENDER_WINDOW_DEVICE_INDEX don't
    # work reliably with EGL - we must use SetDeviceIndex() programmatically.
    if device_index < 0:
        device_index = int(os.environ.get("VTK_EGL_DEVICE_INDEX", "0"))
    pl.ren_win.SetDeviceIndex(device_index)
    print(f"[GPU] Set EGL device index to {device_index}")

    pl.window_size = [resolution, resolution]
    pl.set_background("black")
    return pl


def depth16_from_depth_array(z: np.ndarray) -> np.ndarray:
    fg = np.isfinite(z)
    z_norm = np.zeros_like(z, dtype=np.float32)
    if not np.any(fg):
        return z_norm.astype(np.uint16)
    zf = z[fg]
    zmin, zmax = float(np.nanmin(zf)), float(np.nanmax(zf))
    if zmax > zmin:
        z_norm[fg] = 1.0 - ((zf - zmin) / (zmax - zmin))
    else:
        z_norm[fg] = 1.0
    return np.clip(np.round(z_norm * 65535.0), 0, 65535).astype(np.uint16)


def mask_from_alpha(alpha_u8: np.ndarray) -> np.ndarray:
    m = alpha_u8.astype(np.uint16) >= 15
    m = binary_closing(m, structure=np.ones((3, 3), dtype=bool), iterations=1)
    return (m.astype(np.uint8) * 255)


def read_skip_indices(input_folder: Path) -> set:
    """Raw test-view indices listed (comma-separated) in ``input_folder/skip.txt``; empty if absent/unparsable."""
    skip_test_indices: set[int] = set()
    skip_file = input_folder / "skip.txt"
    if skip_file.is_file():
        try:
            raw = skip_file.read_text(encoding="utf-8").strip()
            if raw:
                skip_test_indices = {int(tok.strip()) for tok in raw.split(",") if tok.strip() != ""}
                if skip_test_indices:
                    print(f"[info] Loaded skip.txt; will skip test views with raw indices: {sorted(skip_test_indices)}")
        except Exception:
            print(f"WARNING: Could not parse skip indices from {skip_file}. Ignoring.")
            skip_test_indices = set()
    return skip_test_indices


def output_root_for_resolution(
    input_folder: Path,
    base_name: str,
    current_resolution: int,
    output_dir: str | Path | None = None,
    in_place: bool = False,
) -> Path:
    """
    Determine output directory for a given resolution.

    With ``in_place`` every resolution goes to ``output_dir`` if given, else ``input_folder``.
    Otherwise (the default) the resolution mapping is:
    - 1024 -> input_folder (base dataset)
    - 2048 -> input_folder/../{base_name}2K
    - 4096 -> input_folder/../{base_name}4K

    For domain directories (e.g., domain_0 inside skull-4):
    - 1024 -> input_folder
    - 2048 -> input_folder/../../{split_name}2K-{N}/domain_0
    - 4096 -> input_folder/../../{split_name}4K-{N}/domain_0

    Args:
        input_folder: Base input folder path
        base_name: Base dataset name (without resolution suffix)
        current_resolution: Resolution (1024, 2048, or 4096)
        output_dir: Optional output directory override

    Returns:
        Output directory path
    """
    # If explicit output_dir is given and we're at base resolution (or in place), use it
    if output_dir and (current_resolution == 1024 or in_place):
        return Path(output_dir).resolve()

    if current_resolution == 1024 or in_place:
        return input_folder

    suffix = resolution_suffix(current_resolution)

    # Check if this is a domain directory
    if is_domain_dir_name(input_folder.name):
        # e.g., input_folder = data/skull-4/domain_0
        # We want: data/skull2K-4/domain_0
        domain_name = input_folder.name  # domain_0
        split_dir = input_folder.parent  # data/skull-4
        split_dir_name = split_dir.name  # skull-4

        # Parse split name to insert resolution suffix
        # skull-4 -> skull2K-4
        split_base, split_num = split_name(split_dir_name)  # skull, 4
        if split_num is not None:
            new_split_name = f"{split_base}{suffix}-{split_num}"  # skull2K-4
            return split_dir.parent / new_split_name / domain_name
        else:
            # Fallback: just append suffix
            return split_dir.parent / f"{split_dir_name}{suffix}" / domain_name
    else:
        # Regular dataset: data/skull -> data/skull2K
        return input_folder.parent / f"{base_name}{suffix}"


def generate_gt(
    input_folder: str | Path,
    output_dir: str | Path | None = None,
    resolution: int = 1024,
    resolutions: str | None = None,
    views: int = 300,
    split: str = "80,10,10",
    seed: int = 42,
    cmap: str = "viridis",
    generate_masks: bool = True,
    colmap: bool = False,
    in_place: bool = False,
) -> int:
    """
    Generate ground truth images for a dataset.

    This is the main API entry point that can be called directly from Python
    (e.g., from scripts/render_ground_truth_mpi.py) without spawning a subprocess.

    Args:
        input_folder: Path to directory containing data.vti
        output_dir: Output directory (defaults to input_folder)
        resolution: Image resolution for single-resolution mode (default 1024)
        resolutions: Comma-separated list of resolutions for multi-resolution mode
                    (e.g., "1024,2048,4096"). If provided, overrides 'resolution'.
                    Output directories are determined by resolution:
                    - 1024 -> input_folder (base)
                    - 2048 -> input_folder/../{basename}2K
                    - 4096 -> input_folder/../{basename}4K
        views: Number of Fibonacci-sphere views (default 300); the axis-aligned views that do not
            coincide with one of them are added (300 -> 304 views, see insitu.cameras.view_directions)
        split: Train/val/test split percentages (default "80,10,10")
        seed: Random seed (default 42)
        cmap: Colormap name (default "viridis")
        generate_masks: Write ``r_N_mask.png`` per view (default True; the trainer multiplies the
            mask into the loss, so only turn it off for full-image comparisons)
        colmap: Also export data in COLMAP format (default False)
        in_place: Write the GT of the (single) requested resolution into ``output_dir`` / ``input_folder``
            even when it is not 1024 (default False: non-1024 resolutions go to the sibling trees above)

    Returns:
        0 on success, non-zero on error
    """
    # 1. Start Timer immediately
    t0_start = time.time()

    input_folder = Path(input_folder).resolve()

    # Auto-detect data.vti
    vti_path = input_folder / "data.vti"
    if not vti_path.is_file():
         raise FileNotFoundError(f"data.vti not found in {input_folder}")

    # Read skip.txt
    skip_test_indices = read_skip_indices(input_folder)

    # Load Grid - this initializes pyvista/VTK
    pv = import_pyvista()
    print(f"[Load] Reading {vti_path}...")
    mesh_domain = pv.read(str(vti_path))
    if not isinstance(mesh_domain, pv.ImageData):
        raise ValueError("Input must be a .vti (ImageData) file")

    found = find_volume_array(mesh_domain, active_first=True)
    if found is None:
        raise ValueError(f"No numeric scalar array in {vti_path} for volume rendering")
    scalar_association, scalar_name = found
    if mesh_domain.active_scalars_name != scalar_name:
        mesh_domain.set_active_scalars(scalar_name, preference=scalar_association)
        print(f"[info] Set active scalars to {scalar_association}_data['{scalar_name}']")

    # Metadata & TF Loading
    meta_path = input_folder / "metadata.json"
    vmin, vmax, oud, global_bounds, global_grid, core_bounds = read_render_metadata(meta_path)

    local_bounds = tuple(mesh_domain.bounds)
    if global_bounds is None:
        global_bounds = local_bounds
        print("WARNING: global_bounds not found in metadata; using VTI bounds as global.")

    if vmin is None or vmax is None:
        vmin, vmax = mesh_domain.get_data_range(scalar_name)

    if oud is None:
        oud = opacity_unit_distance_from_bounds(global_bounds)
        print(f"[fallback] computed opacity_unit_distance={oud:.8g} from global_bounds")

    print(f"clim=({vmin:.8g}, {vmax:.8g}) opacity_unit_distance={oud:.8g}")

    tf_path = input_folder / "tf.json"
    tf_opacity = None
    tf_colormap = None
    if tf_path.is_file():
        try:
            tf = load_tf(tf_path, vmin, vmax)
            tf_opacity, tf_colormap = tf.lut255, tf.colormap
            print(f"[info] Loaded tf.json from {tf_path}")
            if tf_colormap:
                print(f"[info] Using colormap from tf.json: {tf_colormap}")
        except Exception as e:
            print(f"WARNING: Failed to load tf.json: {e}")
    else:
        print("[info] No tf.json found; using scalar opacity.")

    # Use colormap from tf.json if specified, otherwise use the provided cmap argument
    if tf_colormap:
        cmap = tf_colormap

    # Parse resolutions list for multi-resolution mode
    if resolutions:
        resolution_list = [int(r.strip()) for r in resolutions.split(",")]
        print(f"[info] Multi-resolution mode: {resolution_list}")
    else:
        resolution_list = [resolution]
    if in_place and len(resolution_list) > 1:
        raise ValueError(f"in_place renders one resolution into the dataset directory, got {resolution_list}")

    # Get base name for resolution variant directories (e.g., skull2K -> skull, skull-4 -> skull)
    base_name = gt_base_name(input_folder.name)

    # Primary output root (bbox.json, timing; render outputs per resolution below)
    primary_out_root = Path(output_dir).resolve() if output_dir else input_folder

    # Output Setup for primary resolution (PLY, bbox, etc.)
    out_root = primary_out_root
    out_train, out_val, out_test = out_root / "train", out_root / "val", out_root / "test"
    for p in (out_train, out_val, out_test):
        p.mkdir(parents=True, exist_ok=True)

    if core_bounds is not None:
        write_bbox_json(out_root, core_bounds)

    # RENDER SETUP - use first resolution for initial setup
    t_render_start = time.time()
    first_resolution = resolution_list[0]
    pl = setup_plotter(resolution=first_resolution)
    opacity_arg = tf_opacity if tf_opacity is not None else 0.007

    # Single Volume Actor
    vol_actor = pl.add_volume(
        mesh_domain,
        scalars=scalar_name,
        cmap=cmap,
        clim=(vmin, vmax),
        opacity=opacity_arg,
        opacity_unit_distance=oud,
        specular=0.0,
        diffuse=0.0,
        ambient=0.0,
        shade=False,
        show_scalar_bar=False,
        pickable=False
    )

    print("Generating surface geometry for depth...")
    surface_vtp_path = input_folder / "surface.vtp"
    surface_extraction_duration = 0.0
    if surface_vtp_path.is_file():
        print(f"[info] Loading pre-computed surface mesh from {surface_vtp_path}")
        surface_mesh = pv.read(str(surface_vtp_path))
    else:
        print("[info] Extracting surface mesh (not pre-computed)...")
        t_surface_start = time.time()
        surface_mesh = extract_surface(mesh_domain)  # identical to prep's surface.vtp
        surface_extraction_duration = time.time() - t_surface_start
        print(f"[timing] Surface extraction took {surface_extraction_duration:.2f}s")
    depth_actor = pl.add_mesh(surface_mesh, color="white", opacity=1.0, pickable=False, render=False)
    depth_actor.SetVisibility(0)

    pl.view_xy()
    pl.show(auto_close=False, interactive=False)

    # Generate camera directions once (resolution-independent): Fibonacci + deduplicated axis views
    all_dirs, axis_gidx_set = view_directions(views)
    which_subset = split_views(all_dirs.shape[0], split, seed)

    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    fit_dist_l, center_l, _ = fit_distance_for_bounds(pl, local_bounds)

    # MULTI-RESOLUTION RENDERING LOOP
    # Iterate over all requested resolutions, rendering all views for each
    is_domain = is_domain_dir_name(input_folder.name)

    for res_idx, current_resolution in enumerate(resolution_list):
        print(f"\n[render] Resolution {res_idx + 1}/{len(resolution_list)}: {current_resolution}x{current_resolution}")

        # Resize plotter window for this resolution
        if res_idx > 0:  # First resolution was set during setup_plotter
            pl.window_size = [current_resolution, current_resolution]
            pl.render()  # Force window resize to take effect

        # Determine output directory for this resolution
        res_out_root = output_root_for_resolution(
            input_folder=input_folder,
            base_name=base_name,
            current_resolution=current_resolution,
            output_dir=output_dir,
            in_place=in_place,
        )

        # Create output directories
        res_out_train = res_out_root / "train"
        res_out_val = res_out_root / "val"
        res_out_test = res_out_root / "test"
        for p in (res_out_train, res_out_val, res_out_test):
            p.mkdir(parents=True, exist_ok=True)

        # Every resolution tree of a domain gets its bbox.json (e.g. <name>2K-N/domain_i/, which
        # scripts/prepare_multiresolution.py cannot copy because it runs before GT)
        if core_bounds is not None:
            write_bbox_json(res_out_root, core_bounds)

        # Initialize transforms for this resolution
        transforms = {"train": {"camera_angle_x": None, "frames": []},
                      "val": {"camera_angle_x": None, "frames": []},
                      "test": {"camera_angle_x": None, "frames": []}}
        cam_angle_x = fov_x(pl)
        for k in transforms.keys():
            transforms[k]["camera_angle_x"] = cam_angle_x
        transforms_axes = {"camera_angle_x": cam_angle_x, "frames": []}

        counters = {"train": 0, "val": 0, "test": 0}
        skipped = {"train": 0, "val": 0, "test": 0}
        test_raw_idx = 0
        start_time = time.time()

        # Use thread pool for async image saving - allows rendering to continue
        # while PNG compression/disk I/O happens in background
        save_futures = []
        with ThreadPoolExecutor(max_workers=4) as save_executor:
            for gidx, d in enumerate(all_dirs):
                subset = which_subset[gidx]

                if subset == "test":
                    current_raw = test_raw_idx
                    test_raw_idx += 1
                    if current_raw in skip_test_indices:
                        continue

                eye = center_l + (-d) * fit_dist_l
                look_at(pl, eye=eye, center=center_l, up_hint=up_hint)

                local_idx = counters[subset]
                out_split = res_out_train if subset == "train" else res_out_val if subset == "val" else res_out_test
                rel_path = f"./{subset}/r_{local_idx}"

                # Render RGB & Mask
                vol_actor.SetVisibility(1)
                depth_actor.SetVisibility(0)
                pl.reset_camera_clipping_range()
                pl.render()

                # Capture RGBA
                rgba = pl.screenshot(return_img=True, transparent_background=True)

                # Extract RGB and Alpha/Mask
                if rgba.ndim == 3 and rgba.shape[2] == 4:
                    rgb = rgba[..., :3]
                    alpha = rgba[..., 3]
                else:
                    rgb = rgba
                    # Fallback for RGB-only return (assume black background)
                    alpha = (np.any(rgb > 0, axis=2).astype(np.uint8) * 255)

                # Compute mask for empty-frame rejection (always needed internally)
                mask = mask_from_alpha(alpha)

                if np.count_nonzero(mask) == 0:
                     print(f"    -> rejected r_{local_idx} ({subset}): empty mask")
                     skipped[subset] += 1
                     continue

                # Queue async saves - copies arrays to avoid race conditions
                save_futures.append(save_executor.submit(save_image, rgb.copy(), out_split / f"r_{local_idx}.png"))

                # Mask files (on by default; the trainer multiplies them into the loss)
                if generate_masks:
                    save_futures.append(save_executor.submit(save_image, mask.copy(), out_split / f"r_{local_idx}_mask.png"))

                # Test Set: Depth Map
                if subset == "test":
                    vol_actor.SetVisibility(0)
                    depth_actor.SetVisibility(1)
                    pl.reset_camera_clipping_range()
                    # Force render to update depth buffer for the mesh
                    pl.render()
                    z_depth = pl.get_image_depth(fill_value=np.nan, reset_camera_clipping_range=False).astype(np.float32)
                    z16 = depth16_from_depth_array(z_depth)
                    z16_masked = (z16 * (mask > 0).astype(np.uint16)).astype(np.uint16)
                    save_futures.append(save_executor.submit(save_image, z16_masked.copy(), out_split / f"r_{local_idx}_depth_0001.png"))

                c2w = camera_to_world(pl).tolist()
                transforms[subset]["frames"].append({"file_path": rel_path, "rotation": 0.0, "transform_matrix": c2w})
                if gidx in axis_gidx_set:
                    transforms_axes["frames"].append({"file_path": rel_path, "rotation": 0.0, "transform_matrix": c2w})
                counters[subset] += 1

            # Wait for all saves to complete before moving to next resolution
            for future in save_futures:
                future.result()  # Raises exception if save failed

        for k in transforms.keys():
            with open(res_out_root / f"transforms_{k}.json", "w") as f:
                json.dump(transforms[k], f, indent=4)
        with open(res_out_root / "transforms_axes.json", "w") as f:
            json.dump(transforms_axes, f, indent=4)

        # Export COLMAP format
        # - For domain directories: always export (single points3D.txt from random.ply)
        # - For full datasets: export if --colmap flag is set (plus points3D-N.txt files)
        should_export_colmap = colmap or is_domain

        if should_export_colmap:
            # Check if COLMAP files already exist
            sparse_dir = res_out_root / "sparse" / "0"
            colmap_complete = (
                (sparse_dir / "cameras.txt").is_file() and
                (sparse_dir / "images.txt").is_file() and
                (sparse_dir / "points3D.txt").is_file()
            )

            if colmap_complete:
                print(f"[colmap] COLMAP files already exist in {sparse_dir}, skipping...")
            else:
                if is_domain:
                    print("[colmap] Domain directory detected - exporting COLMAP format...")
                else:
                    print("[colmap] Exporting COLMAP format...")
                # Look for random.ply in the output directory
                random_ply_path = res_out_root / "random.ply"
                if not random_ply_path.is_file():
                    # Also check input folder and primary output root
                    random_ply_path = primary_out_root / "random.ply"
                if not random_ply_path.is_file():
                    random_ply_path = input_folder / "random.ply"
                if not random_ply_path.is_file():
                    print("[colmap] Warning: random.ply not found, point cloud will be empty")
                    random_ply_path = None

                export_colmap(
                    out_root=res_out_root,
                    transforms=transforms,
                    resolution=current_resolution,
                    ply_path=random_ply_path,
                )

            # Generate combined point clouds from domain decompositions (e.g., points3D-4.txt, points3D-8.txt, ...)
            # This is only done for full datasets, not for individual domain directories
            if not is_domain:
                sparse_dir = res_out_root / "sparse" / "0"
                if sparse_dir.is_dir():
                    write_decomposition_points3d(input_folder, sparse_dir)

        print(f"[render] Completed resolution {current_resolution}: train={counters['train']} val={counters['val']} test={counters['test']}")
        print(f"[render] Skipped: {skipped}")
        print(f"[render] Duration: {time.time() - start_time:.2f}s")

    # Use the primary output root for timing file
    out_root = primary_out_root

    pl.close(); gc.collect()
    t_render_end = time.time()
    render_duration = t_render_end - t_render_start
    print(f"\n[timing] Total rendering (all resolutions) took {render_duration:.2f}s")

    t1_end = time.time()
    total_duration = t1_end - t0_start

    # Define output path (out_root already defined above, but recalculate for timing)
    timing_out_root = Path(output_dir).resolve() if output_dir else input_folder
    timing_json_path = timing_out_root / "gt_timing.json"

    ply_timing_path = input_folder / "ply_timing.json"
    surface_extraction_sec = surface_extraction_duration  # Use our own measurement if we did it

    # PLY timing recorded by scripts/generate_init_points.py (scripts/render_ground_truth.py does not generate PLYs)
    ply_duration = 0.0
    ply_per_variant = {}
    if ply_timing_path.is_file():
        try:
            with open(ply_timing_path, "r", encoding="utf-8") as f:
                ply_timing_data = json.load(f)
            ply_duration = ply_timing_data.get("ply_generation_sec", 0.0)
            print(f"[timing] Using pre-recorded PLY generation time: {ply_duration:.2f}s")
            ply_per_variant = dict(ply_timing_data.get("ply_per_variant_sec", {}))
            # Only use pre-recorded surface time if we didn't extract it ourselves
            if surface_extraction_duration == 0.0:
                surface_extraction_sec = ply_timing_data.get("surface_extraction_sec", 0.0)
        except Exception as e:
            print(f"[timing] Could not read ply_timing.json: {e}")

    timing_data = {
        "dataset": out_root.name,
        "create_gt_sec": total_duration,
        "ply_generation_sec": ply_duration,
        "ply_per_variant_sec": ply_per_variant,
        "surface_extraction_sec": surface_extraction_sec,
        "render_sec": render_duration,
        "create_gt_rc": 0
    }

    try:
        with open(timing_json_path, "w", encoding="utf-8") as f:
            json.dump(timing_data, f, indent=2)
        print(f"[timing] Wrote {timing_json_path}")
    except Exception as e:
        print(f"[timing] Error writing JSON: {e}")

    return 0  # Success
