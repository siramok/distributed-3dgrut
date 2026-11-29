"""
experiments/benchmarks/benchmark_culling.py - Compare quality and throughput across AABB culling modes.

Evaluates each mode on a single trained PLY file:

  none      - No AABB restriction.  All Gaussians rendered, no fragment clipping.
  gaussian  - Gaussians whose centres fall outside the domain AABB are removed
              before building the acceleration structure; no fragment clipping.
  fragment  - All Gaussians kept; the C++ tracer clips fragments outside the AABB
              at render time.  This is the current default in distributed rendering.
    boundary_plane - Timing-only boundary artifact views. Renders one centered camera
                            view per shared AABB plane with a neighboring domain and skips GT-based
                            quality metrics.

For each mode the script performs:
  1. A *quality pass* using render_all() to compute PSNR / SSIM / LPIPS.
  2. A *timing pass* (warmup + timed loop) to measure raw inference FPS.

The culling / setup step itself is excluded from timing.

Usage (single domain):
  python experiments/benchmarks/benchmark_culling.py \\
      --ply    runs/skull-64/domain_0/export_last.ply \\
      --full-dataset  3dgs-training-data/skull \\
      --data-root     3dgs-training-data/skull-64 \\
      --warmup-frames 50 --num-frames 500 \\
      --out-dir runs/skull-64/domain_0/culling_benchmark

Output:
  <out-dir>/culling-benchmark-results.json
  <out-dir>/culling_none/phase1-metrics.json         (and rendered images)
  <out-dir>/culling_gaussian/phase1-metrics.json
  <out-dir>/culling_fragment/phase1-metrics.json
"""

import argparse
import json
import os
import re
import sys
import time
from itertools import cycle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.io.metadata import read_domain_core_bounds
from insitu.launch import (
    abort_parallel_job,
    discover_domains,
    init_mpi_if_launched,
    list_domain_dirs,
    run_mpi_main,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Per-Gaussian parameter attribute names in MixtureOfGaussians.
# Core attrs are always present; feature attrs depend on model.feature_fields().
_CORE_GAUSSIAN_ATTRS = ["positions", "rotation", "scale", "density"]

# Bbox that is effectively infinite — used to disable fragment clipping.
_INF = 1e6
_BOUNDARY_EPS = 1e-5
_BOUNDARY_CAMERA_OFFSET_SCALE = 0.01


# ---------------------------------------------------------------------------
# MPI globals (populated in main)
# ---------------------------------------------------------------------------

COMM = None
RANK = 0
SIZE = 1
MPI_AVAILABLE = False
_ASSIGNED_GPU = 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Benchmark PSNR and FPS for three AABB culling modes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--ply", type=Path, default=None,
                    help="Path to export_last.ply for a single domain.  "
                         "Mutually exclusive with --model-root.")
    ap.add_argument("--model-root", type=Path, default=None,
                    help="Folder containing domain_* subdirectories with export_last.ply.  "
                         "Use for distributed (MPI) benchmarks over a split dataset.  "
                         "Mutually exclusive with --ply.")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="Path to ckpt_last.pt.  If omitted, inferred from PLY parent directory.")
    ap.add_argument("--full-dataset", type=str, default="",
                    help="Path to the full (non-decomposed) dataset for camera views and GT images.")
    ap.add_argument("--data-root", type=str, default="",
                    help="Path to the decomposed data root (e.g. 3dgs-training-data/skull-64) "
                         "containing domain_*/bbox.json files.")
    ap.add_argument("--warmup-frames", type=int, default=50,
                    help="Frames rendered before timing begins.")
    ap.add_argument("--num-frames", type=int, default=500,
                    help="Frames timed after warmup.")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="Output directory.  Defaults to <ply-parent>/culling_benchmark.")
    ap.add_argument("--modes", nargs="+",
                    choices=["none", "gaussian", "fragment", "boundary_plane"],
                    default=["none", "gaussian", "fragment"],
                    help="Culling modes to benchmark.")
    ap.add_argument("--no-save-gt", action="store_true",
                    help="Skip saving ground-truth images during the quality pass.")
    ap.add_argument("--no-extra-metrics", action="store_true",
                    help="Skip SSIM and LPIPS computation.")
    ap.add_argument("--no-timing", action="store_true",
                    help="Skip the warmup and timed FPS pass after image generation.")
    ap.add_argument("--comparison-frames", type=int, default=5,
                    help="Number of test frames to include in side-by-side "
                         "GT / no-culling / Gaussian / fragment comparison images. "
                         "Set to 0 to disable.")
    ap.add_argument("--boundary-eps", type=float, default=_BOUNDARY_EPS,
                    help="Axis-aligned tolerance when detecting shared AABB planes.")
    ap.add_argument("--boundary-camera-offset-scale", type=float,
                    default=_BOUNDARY_CAMERA_OFFSET_SCALE,
                    help="Camera standoff from boundary as a fraction of current-domain "
                         "bbox diagonal.")
    ap.add_argument("--gpu", type=int, default=None,
                    help="GPU index to use.  If omitted, uses the current CUDA_VISIBLE_DEVICES "
                         "or GPU 0.")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    prefix = f"[culling-bench][rank {RANK:02d}/{SIZE:02d}]" if SIZE > 1 else "[culling-bench]"
    print(f"{prefix} {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stats helper (mirrors experiments/benchmarks/benchmark_render.py)
# ---------------------------------------------------------------------------

def _summarize(times_sec: List[float]) -> Dict[str, Any]:
    arr = np.array(times_sec, dtype=np.float64)
    total = float(arr.sum())
    n = len(arr)
    fps = float(n / total) if total > 0 else 0.0
    return {
        "num_frames": n,
        "total_benchmark_sec": total,
        "fps": fps,
        "mean_ms": float(arr.mean() * 1000),
        "std_ms": float(arr.std() * 1000),
        "min_ms": float(arr.min() * 1000),
        "p50_ms": float(np.percentile(arr, 50) * 1000),
        "p90_ms": float(np.percentile(arr, 90) * 1000),
        "p99_ms": float(np.percentile(arr, 99) * 1000),
        "max_ms": float(arr.max() * 1000),
    }


# ---------------------------------------------------------------------------
# Culling setup functions
# ---------------------------------------------------------------------------

def _infinite_bbox(device: str = "cuda") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return an effectively infinite bounding box (no culling)."""
    return (
        torch.tensor([-_INF, -_INF, -_INF], device=device, dtype=torch.float32),
        torch.tensor([_INF,  _INF,  _INF],  device=device, dtype=torch.float32),
    )


def apply_no_culling(model: Any) -> None:
    """Disable all AABB culling: set object_bbox to ±1e6.

    No Gaussians are removed and the fragment shader performs no clipping.
    Does not require a build_acc() call.
    """
    model.object_bbox = _infinite_bbox(model.device)
    log("mode=none  : object_bbox reset to ±1e6 (no culling)")


def apply_gaussian_culling(
    model: Any,
    bbox_min: torch.Tensor,
    bbox_max: torch.Tensor,
) -> int:
    """Remove Gaussians whose centres fall outside [bbox_min, bbox_max].

    After filtering, sets object_bbox to ±1e6 so the tracer performs no
    additional fragment clipping.  Rebuilds the acceleration structure to
    reflect the reduced Gaussian set.

    Returns the number of Gaussians that were removed.
    """
    with torch.no_grad():
        positions = model.positions.detach()
        inside = ((positions >= bbox_min) & (positions <= bbox_max)).all(dim=1)
        n_total = int(inside.shape[0])
        n_keep = int(inside.sum().item())
        n_culled = n_total - n_keep

        if n_culled == 0:
            log("mode=gaussian: no Gaussians outside bbox — nothing to cull")
        else:
            # Filter all per-Gaussian parameter tensors.
            feature_attrs = model.feature_fields()
            all_attrs = _CORE_GAUSSIAN_ATTRS + feature_attrs
            for attr_name in all_attrs:
                tensor = getattr(model, attr_name).detach()
                setattr(
                    model,
                    attr_name,
                    torch.nn.Parameter(tensor[inside].contiguous(), requires_grad=False),
                )
            log(f"mode=gaussian: culled {n_culled:,} / {n_total:,} Gaussians "
                f"({100.0 * n_culled / n_total:.1f}%)")

        # Disable fragment clipping — Gaussian-level culling is already applied.
        model.object_bbox = _infinite_bbox(model.device)
        # Rebuild the acceleration structure with the filtered set.
        model.build_acc(rebuild=True)

    return n_culled


def apply_fragment_culling(
    model: Any,
    bbox_min: torch.Tensor,
    bbox_max: torch.Tensor,
) -> None:
    """Set object_bbox so the C++ tracer clips fragments outside the AABB.

    This is the current default in distributed rendering and is already
    applied by Renderer.from_ply() for every domain (it raises when a domain has no core bounds).  This function
    is provided for completeness / explicit mode transitions.

    No Gaussians are removed; no build_acc() call is needed.
    """
    model.object_bbox = (bbox_min, bbox_max)
    log(f"mode=fragment: object_bbox = "
        f"[{bbox_min.tolist()}, {bbox_max.tolist()}]")


# ---------------------------------------------------------------------------
# Comparison image generation
# ---------------------------------------------------------------------------

def create_comparison_images(
    modes: List[str],
    out_dir: Path,
    full_dataset: str,
    num_frames: int = 5,
) -> None:
    """Stitch GT + per-mode renders into side-by-side PNG comparison images.

    Rendered images are read from <out_dir>/culling_<mode>/ours_*/renders/.
    Render files are named 00000.png, 00001.png, ... in the order that frames
    appear in transforms_test.json.

    When <full_dataset>/transforms_axes.json exists, the comparison uses the
    axis-aligned views that landed in the test set (identified by file_path
    entries of the form ./test/r_N).  Otherwise falls back to the first
    num_frames sequential test views from transforms_test.json.
    """
    if num_frames <= 0:
        return

    try:
        from PIL import Image
    except ImportError:
        log("Pillow not available — skipping comparison image generation")
        return

    comp_dir = out_dir / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Locate render output dirs for each completed mode.
    mode_render_dirs: Dict[str, Path] = {}
    for mode in modes:
        ours_dirs = sorted((out_dir / f"culling_{mode}").glob("ours_*/renders"))
        if ours_dirs:
            mode_render_dirs[mode] = ours_dirs[0]

    if not mode_render_dirs:
        log("No render directories found — skipping comparison images")
        return

    # All render files sorted by filename; position i = i-th frame in transforms_test.json.
    any_mode = next(iter(mode_render_dirs))
    all_render_files = sorted(mode_render_dirs[any_mode].glob("*.png"))
    if not all_render_files:
        log("No render images found — skipping comparison images")
        return

    # Build a mapping from file_path -> render position index using transforms_test.json.
    # Render files are saved as {iteration:05d}.png in the order frames are loaded,
    # so position 0 -> first frame in transforms_test.json, etc.
    test_fp_to_pos: Dict[str, int] = {}
    if full_dataset:
        transforms_test_path = Path(full_dataset) / "transforms_test.json"
        if transforms_test_path.is_file():
            with open(transforms_test_path) as fh:
                test_data = json.load(fh)
            for pos, frame in enumerate(test_data["frames"]):
                test_fp_to_pos[frame["file_path"]] = pos

    # ------------------------------------------------------------------
    # Determine which frames to compare.
    # Prefer axis-aligned views (transforms_axes.json, test-set entries only).
    # Fall back to the first num_frames sequential test views.
    # frame_specs: list of (render_pos, gt_path_or_None)
    # ------------------------------------------------------------------
    frame_specs: List[Tuple[int, Optional[Path]]] = []

    if full_dataset:
        axes_path = Path(full_dataset) / "transforms_axes.json"
        if axes_path.is_file():
            with open(axes_path) as fh:
                axes_data = json.load(fh)
            for frame in axes_data["frames"]:
                fp = frame["file_path"]
                m = re.match(r"^\./test/r_(\d+)$", fp)
                if not m:
                    continue
                test_idx = int(m.group(1))
                render_pos = test_fp_to_pos.get(fp)
                if render_pos is None:
                    log(f"  axis view {fp} not found in transforms_test.json; skipping")
                    continue
                gt_path: Optional[Path] = None
                for ext in (".png", ".jpg", ".jpeg"):
                    candidate = Path(full_dataset) / f"test/r_{test_idx}{ext}"
                    if candidate.is_file():
                        gt_path = candidate
                        break
                frame_specs.append((render_pos, gt_path))
            if frame_specs:
                log(f"Using {len(frame_specs)} axis-aligned test view(s) for comparison images")
            else:
                log("transforms_axes.json has no test-set entries; falling back to sequential test frames")

    if not frame_specs:
        # Fallback: first num_frames test frames in sequential order.
        fallback_gt: List[Optional[Path]] = []
        if full_dataset:
            transforms_path = Path(full_dataset) / "transforms_test.json"
            if transforms_path.is_file():
                with open(transforms_path) as fh:
                    transforms_data = json.load(fh)
                for i, frame in enumerate(transforms_data["frames"]):
                    if i >= num_frames:
                        break
                    fp = frame["file_path"].lstrip("./")
                    for ext in (".png", ".jpg", ".jpeg"):
                        candidate = Path(full_dataset) / (fp + ext)
                        if candidate.is_file():
                            fallback_gt.append(candidate)
                            break
                    else:
                        fallback_gt.append(None)

        # Secondary fallback: saved GT inside any mode output dir.
        if not fallback_gt:
            for mode in modes:
                gt_dirs = sorted((out_dir / f"culling_{mode}").glob("ours_*/gt"))
                if gt_dirs:
                    for rf in all_render_files[:num_frames]:
                        p = gt_dirs[0] / rf.name
                        fallback_gt.append(p if p.is_file() else None)
                    break

        for i, gt_path in enumerate(fallback_gt[:num_frames]):
            frame_specs.append((i, gt_path))

    # ------------------------------------------------------------------
    saved = 0

    for render_pos, gt_path in frame_specs:
        if render_pos >= len(all_render_files):
            log(f"  skipping frame at render position {render_pos}: out of range")
            continue
        render_file = all_render_files[render_pos]

        panels: List[Any] = []

        # GT panel
        if gt_path and gt_path.is_file():
            panels.append(Image.open(gt_path).convert("RGB"))

        # Per-mode render panels
        for mode in modes:
            if mode not in mode_render_dirs:
                continue
            rp = mode_render_dirs[mode] / render_file.name
            if rp.is_file():
                panels.append(Image.open(rp).convert("RGB"))

        if len(panels) < 2:
            continue

        # Normalise all panels to the reference size (first panel).
        W, H = panels[0].size
        panels = [
            p.resize((W, H), Image.LANCZOS) if p.size != (W, H) else p
            for p in panels
        ]

        # Concatenate horizontally with no gaps or labels.
        comp = Image.new("RGB", (W * len(panels), H))
        for i, panel in enumerate(panels):
            comp.paste(panel, (i * W, 0))

        try:
            frame_num = int(render_file.stem)
            out_path = comp_dir / f"frame_{frame_num:05d}.png"
        except ValueError:
            out_path = comp_dir / f"comparison_{render_file.name}"

        comp.save(out_path)
        saved += 1

    log(f"Saved {saved} comparison image(s) to {comp_dir}")


# ---------------------------------------------------------------------------
# Warmup and timed loop (mirrors experiments/benchmarks/benchmark_render.py)
# ---------------------------------------------------------------------------

def _run_warmup(renderer: Any, warmup_frames: int) -> None:
    frame_iter = cycle(renderer.dataloader)
    log(f"warming up ({warmup_frames} frames) ...")
    with torch.no_grad():
        for _ in range(warmup_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)
            renderer.model(gpu_batch)
    torch.cuda.synchronize()
    log("warmup complete")


def _run_timed_local(renderer: Any, num_frames: int) -> List[float]:
    """Return per-frame inference times in seconds (CUDA-synced)."""
    frame_iter = cycle(renderer.dataloader)
    frame_times: List[float] = []
    with torch.no_grad():
        for i in range(num_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            renderer.model(gpu_batch)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            frame_times.append(t1 - t0)
            if (i + 1) % 100 == 0:
                recent = _summarize(frame_times[-100:])
                log(f"  frame {i + 1}/{num_frames}  "
                    f"fps={recent['fps']:.1f}  "
                    f"p50={recent['p50_ms']:.1f} ms  "
                    f"p99={recent['p99_ms']:.1f} ms")
    return frame_times


def _load_domain_bboxes(data_root: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """(min, max) core bounds of every ``domain_<i>`` under ``data_root`` that records them
    (``insitu.io.metadata.read_domain_core_bounds``)."""
    if not data_root:
        return {}
    root = Path(data_root)
    if not root.is_dir():
        return {}

    domain_bboxes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for p in list_domain_dirs(root):
        bounds = read_domain_core_bounds(p)
        if bounds is not None:
            xmin, xmax, ymin, ymax, zmin, zmax = bounds
            domain_bboxes[p.name] = (np.array([xmin, ymin, zmin], dtype=np.float32),
                                     np.array([xmax, ymax, zmax], dtype=np.float32))
    return domain_bboxes


def _camera_pose_right_down_front(
    camera_pos: np.ndarray,
    look_at: np.ndarray,
) -> torch.Tensor:
    front = look_at - camera_pos
    f_norm = np.linalg.norm(front)
    if f_norm < 1e-8:
        raise ValueError("degenerate camera direction (zero-length)")
    front = front / f_norm

    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(front, up_hint))) > 0.95:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    right = np.cross(front, up_hint)
    r_norm = np.linalg.norm(right)
    if r_norm < 1e-8:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(front, up_hint)
        r_norm = np.linalg.norm(right)
        if r_norm < 1e-8:
            raise ValueError("degenerate camera basis")
    right = right / r_norm
    down = np.cross(front, right)
    d_norm = np.linalg.norm(down)
    if d_norm < 1e-8:
        raise ValueError("degenerate camera down vector")
    down = down / d_norm

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = down
    c2w[:3, 2] = front
    c2w[:3, 3] = camera_pos
    return torch.from_numpy(c2w)


def _build_camera_space_rays(
    h: int,
    w: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    dirs = torch.stack(
        [
            (grid_x - cx + 0.5) / fx,
            (grid_y - cy + 0.5) / fy,
            torch.ones_like(grid_x),
        ],
        dim=-1,
    )
    dirs = torch.nn.functional.normalize(dirs, dim=-1)
    rays_dir = dirs.unsqueeze(0).contiguous()
    rays_ori = torch.zeros((1, h, w, 3), dtype=torch.float32, device=device)
    return rays_ori, rays_dir


def _shared_boundary_specs(
    current_name: str,
    current_bbox: Tuple[np.ndarray, np.ndarray],
    domain_bboxes: Dict[str, Tuple[np.ndarray, np.ndarray]],
    eps: float,
) -> List[Dict[str, Any]]:
    a_min, a_max = current_bbox
    specs: List[Dict[str, Any]] = []

    for other_name, (b_min, b_max) in domain_bboxes.items():
        if other_name == current_name:
            continue

        for axis in range(3):
            for sign in (+1, -1):
                if sign > 0:
                    plane_ok = abs(float(a_max[axis] - b_min[axis])) <= eps
                    plane_coord = float(a_max[axis])
                else:
                    plane_ok = abs(float(a_min[axis] - b_max[axis])) <= eps
                    plane_coord = float(a_min[axis])
                if not plane_ok:
                    continue

                other_axes = [i for i in (0, 1, 2) if i != axis]
                lo0 = max(float(a_min[other_axes[0]]), float(b_min[other_axes[0]]))
                hi0 = min(float(a_max[other_axes[0]]), float(b_max[other_axes[0]]))
                lo1 = max(float(a_min[other_axes[1]]), float(b_min[other_axes[1]]))
                hi1 = min(float(a_max[other_axes[1]]), float(b_max[other_axes[1]]))
                if (hi0 - lo0) <= eps or (hi1 - lo1) <= eps:
                    continue

                center = np.zeros((3,), dtype=np.float32)
                center[axis] = plane_coord
                center[other_axes[0]] = np.float32(0.5 * (lo0 + hi0))
                center[other_axes[1]] = np.float32(0.5 * (lo1 + hi1))

                normal = np.zeros((3,), dtype=np.float32)
                normal[axis] = float(sign)

                specs.append(
                    {
                        "neighbor_domain": other_name,
                        "axis": axis,
                        "axis_name": "xyz"[axis],
                        "sign": sign,
                        "plane_coord": plane_coord,
                        "plane_center": center,
                        "plane_normal": normal,
                        "overlap_min": [lo0, lo1],
                        "overlap_max": [hi0, hi1],
                    }
                )
    return specs


def _render_boundary_plane_views(
    renderer: Any,
    mode_out_dir: Path,
    data_root: str,
    current_domain_name: Optional[str],
    current_bbox: Tuple[torch.Tensor, torch.Tensor],
    eps: float,
    camera_offset_scale: float,
) -> Tuple[List[float], Dict[str, Any]]:
    views_dir = mode_out_dir / "boundary_views"
    views_dir.mkdir(parents=True, exist_ok=True)

    if not current_domain_name:
        log("mode=boundary_plane: current run is not domain_*; no shared boundaries")
        return [], {"num_planes": 0, "num_views": 0, "output_dir": str(views_dir), "views": []}

    domain_bboxes = _load_domain_bboxes(data_root)
    if not domain_bboxes:
        log("mode=boundary_plane: no domain core bounds (bbox.json / metadata.json) found under data_root")
        return [], {"num_planes": 0, "num_views": 0, "output_dir": str(views_dir), "views": []}

    if current_domain_name not in domain_bboxes:
        cmin = current_bbox[0].detach().cpu().numpy().astype(np.float32)
        cmax = current_bbox[1].detach().cpu().numpy().astype(np.float32)
        domain_bboxes[current_domain_name] = (cmin, cmax)

    current_np = domain_bboxes[current_domain_name]
    specs = _shared_boundary_specs(current_domain_name, current_np, domain_bboxes, eps=eps)
    if not specs:
        log("mode=boundary_plane: no shared AABB planes detected")
        return [], {"num_planes": 0, "num_views": 0, "output_dir": str(views_dir), "views": []}

    fx, fy, cx, cy = renderer.dataset.intrinsics
    h = int(renderer.dataset.image_h)
    w = int(renderer.dataset.image_w)
    rays_ori, rays_dir = _build_camera_space_rays(h, w, fx, fy, cx, cy, device=renderer.model.device)

    diag = float(np.linalg.norm(current_np[1] - current_np[0]))
    cam_offset = max(1e-4, camera_offset_scale * max(diag, 1e-4))

    frame_times: List[float] = []
    views_meta: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, spec in enumerate(specs):
            center = np.array(spec["plane_center"], dtype=np.float32)
            normal = np.array(spec["plane_normal"], dtype=np.float32)

            camera_pos = center - normal * cam_offset
            look_at = center + normal * cam_offset
            c2w = _camera_pose_right_down_front(camera_pos, look_at).to(renderer.model.device)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outputs = renderer.model.trace(rays_ori, rays_dir, T_to_world=c2w.unsqueeze(0))
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            frame_times.append(t1 - t0)

            pred = outputs["pred_rgb_raw"].squeeze(0).permute(2, 0, 1).contiguous().clamp(0, 1)
            filename = f"boundary_{idx:03d}_{spec['axis_name']}_{'p' if spec['sign'] > 0 else 'm'}_{spec['neighbor_domain']}.png"
            out_path = views_dir / filename
            torchvision.utils.save_image(pred, str(out_path))

            views_meta.append(
                {
                    "view_index": idx,
                    "neighbor_domain": spec["neighbor_domain"],
                    "plane": {
                        "axis": spec["axis"],
                        "axis_name": spec["axis_name"],
                        "sign": spec["sign"],
                        "coord": spec["plane_coord"],
                        "center": [float(v) for v in center.tolist()],
                        "normal": [float(v) for v in normal.tolist()],
                    },
                    "camera": {
                        "position": [float(v) for v in camera_pos.tolist()],
                        "look_at": [float(v) for v in look_at.tolist()],
                        "offset": cam_offset,
                        "c2w": [[float(x) for x in row] for row in c2w.detach().cpu().numpy().tolist()],
                    },
                    "image": filename,
                    "frame_ms": (t1 - t0) * 1000.0,
                }
            )

    meta = {
        "domain": current_domain_name,
        "num_planes": len(specs),
        "num_views": len(views_meta),
        "output_dir": str(views_dir),
        "views": views_meta,
    }

    with (mode_out_dir / "boundary_views.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    log(f"mode=boundary_plane: rendered {len(views_meta)} boundary view(s) to {views_dir}")
    return frame_times, meta


def _run_timed_distributed(
    renderer: Any,
    num_frames: int,
    mpi_comm: Any,
    mpi_rank: int,
    mpi_size: int,
) -> Tuple[List[float], List[float], List[float]]:
    """Barrier-synced timing loop with IceT compositing (mirrors experiments/benchmarks/benchmark_render.py).

    Returns (frame_times_sec, render_times_sec, composite_times_sec).
    composite_times_sec is non-empty on rank 0 only.
    """
    from insitu.compositing import composite_order, domain_distance, icet_composite

    num_views = len(renderer.dataset)
    comp_bbox = getattr(renderer.model, "compositing_bbox", None) or renderer.model.object_bbox

    # Pre-compute per-view composite orders (one allgather per view, not per frame).
    composite_orders: List[torch.Tensor] = []
    if mpi_rank == 0:
        log(f"precomputing composite orders for {num_views} dataset views...")
    with torch.no_grad():
        for batch in renderer.dataloader:
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)
            cam_pos = gpu_batch.T_to_world[0, :3, 3]
            composite_orders.append(composite_order(mpi_comm, domain_distance(cam_pos, comp_bbox)))

    # Allocate a pinned RGBA buffer for faster GPU→CPU transfers.
    with torch.no_grad():
        sample_batch = next(iter(renderer.dataloader))
        sample_gpu = renderer.dataset.get_gpu_batch_with_intrinsics(sample_batch)
        sample_out = renderer.model(sample_gpu)
        torch.cuda.synchronize()
        H = int(sample_out["pred_rgb_raw"].shape[1])
        W = int(sample_out["pred_rgb_raw"].shape[2])
        alpha_2d = sample_out["pred_opacity_raw"].squeeze(0).dim() == 2
    rgba_pinned = torch.empty((H, W, 4), dtype=torch.float32, pin_memory=True)

    # Warm-up IceT to avoid paying one-time init cost inside the timed loop.
    rgba_pinned.zero_()
    icet_composite(rgba_pinned, composite_orders[0], 0)
    mpi_comm.Barrier()
    if mpi_rank == 0:
        log("IceT context initialized; starting timed loop")

    frame_iter = cycle(renderer.dataloader)
    frame_times: List[float] = []
    render_times: List[float] = []
    composite_times: List[float] = []

    with torch.no_grad():
        for i in range(num_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)

            mpi_comm.Barrier()
            torch.cuda.synchronize()
            frame_t0 = time.perf_counter()

            outputs = renderer.model(gpu_batch)

            torch.cuda.synchronize()
            render_t1 = time.perf_counter()
            render_times.append(render_t1 - frame_t0)

            order = composite_orders[i % num_views]
            raw_rgb   = outputs["pred_rgb_raw"].squeeze(0)
            raw_alpha = outputs["pred_opacity_raw"].squeeze(0)
            rgba_pinned[:, :, :3].copy_(raw_rgb.detach(), non_blocking=True)
            if alpha_2d:
                rgba_pinned[:, :, 3].copy_(raw_alpha.detach().clamp(0, 1), non_blocking=True)  # type: ignore[index]
            else:
                rgba_pinned[:, :, 3:].copy_(raw_alpha.detach().clamp(0, 1), non_blocking=True)  # type: ignore[index]
            torch.cuda.synchronize()

            comp_t0 = time.perf_counter()
            icet_composite(rgba_pinned, order, 0)
            comp_t1 = time.perf_counter()
            if mpi_rank == 0:
                composite_times.append(comp_t1 - comp_t0)

            mpi_comm.Barrier()
            frame_t1 = time.perf_counter()
            frame_times.append(frame_t1 - frame_t0)

            if (i + 1) % 100 == 0 and mpi_rank == 0:
                rf = _summarize(frame_times[-100:])
                rr = _summarize(render_times[-100:])
                log(f"  frame {i + 1}/{num_frames}  "
                    f"fps={rf['fps']:.1f}  "
                    f"render_p50={rr['p50_ms']:.1f} ms  "
                    f"frame_p50={rf['p50_ms']:.1f} ms")

    return frame_times, render_times, composite_times


# ---------------------------------------------------------------------------
# Renderer loading helper
# ---------------------------------------------------------------------------

def _load_renderer(
    ply_path: Path,
    checkpoint_path: Optional[Path],
    full_dataset: str,
    data_root: str,
    mode_out_dir: Path,
    save_gt: bool,
    compute_extra_metrics: bool,
) -> Any:
    """Load a fresh Renderer from the PLY file.

    Renderer.from_ply() will:
      - Load model config from the checkpoint
      - Populate Gaussian parameters from the PLY
      - Set model.object_bbox to the domain's core bounds (insitu.io.metadata.read_domain_core_bounds;
        a domain without them raises, a full dataset stays unclipped)
      - Call model.build_acc()
    """
    from threedgrut.render import Renderer

    log("[INFO] Creating output directory...")
    mode_out_dir.mkdir(parents=True, exist_ok=True)

    log("[INFO] Loading renderer from PLY file...")
    renderer = Renderer.from_ply(
        ply_path=str(ply_path),
        out_dir=str(mode_out_dir),
        path=full_dataset,
        save_gt=save_gt,
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
        computes_extra_metrics=compute_extra_metrics,
        data_root=data_root,
    )

    log("[INFO] Renderer successfully loaded.")
    return renderer


# ---------------------------------------------------------------------------
# Per-mode benchmark
# ---------------------------------------------------------------------------

def benchmark_one_mode(
    mode: str,
    ply_path: Path,
    checkpoint_path: Optional[Path],
    full_dataset: str,
    data_root: str,
    warmup_frames: int,
    num_frames: int,
    out_dir: Path,
    save_gt: bool,
    compute_extra_metrics: bool,
    no_timing: bool = False,
    boundary_eps: float = _BOUNDARY_EPS,
    boundary_camera_offset_scale: float = _BOUNDARY_CAMERA_OFFSET_SCALE,
) -> Dict[str, Any]:
    """Run quality + timing benchmark for a single culling mode.

    Returns a dict with keys: num_gaussians, [num_gaussians_culled], quality, timing.
    """
    log(f"{'=' * 60}")
    log(f"Starting mode: {mode}")

    mode_out_dir = out_dir / f"culling_{mode}"

    # ---- Load a fresh renderer for this mode --------------------------------
    log("Loading renderer from PLY/checkpoint ...")
    renderer = _load_renderer(
        ply_path=ply_path,
        checkpoint_path=checkpoint_path,
        full_dataset=full_dataset,
        data_root=data_root,
        mode_out_dir=mode_out_dir,
        save_gt=save_gt,
        compute_extra_metrics=compute_extra_metrics,
    )
    model = renderer.model
    log(f"Renderer loaded: {model.num_gaussians:,} Gaussians")

    # ---- Check whether a bbox was found -------------------------------------
    bbox_min_loaded, bbox_max_loaded = model.object_bbox
    bbox_found = not (
        (bbox_min_loaded == torch.tensor([-_INF, -_INF, -_INF], device=model.device)).all()
        and
        (bbox_max_loaded == torch.tensor([_INF, _INF, _INF], device=model.device)).all()
    )
    if not bbox_found:
        log("WARNING: full (undecomposed) dataset, no domain bounds — 'gaussian' and 'fragment' modes will "
            "behave identically to 'none' for this run.")

    # Always record the real domain bbox for compositing depth sort.  For none/gaussian
    # modes object_bbox will be overwritten to ±1e6, but _render_all_distributed and
    # _run_timed_distributed use compositing_bbox (if present) for distance sorting so
    # each domain is placed at the correct depth during IceT compositing.
    if bbox_found:
        model.compositing_bbox = (bbox_min_loaded, bbox_max_loaded)

    num_gaussians_before = model.num_gaussians

    # ---- Apply culling setup ------------------------------------------------
    n_culled = 0
    if mode == "none":
        apply_no_culling(model)
    elif mode == "gaussian":
        if bbox_found:
            n_culled = apply_gaussian_culling(model, bbox_min_loaded, bbox_max_loaded)
        else:
            apply_no_culling(model)
    elif mode == "fragment":
        if bbox_found:
            apply_fragment_culling(model, bbox_min_loaded, bbox_max_loaded)
        else:
            apply_no_culling(model)
    elif mode == "boundary_plane":
        if bbox_found:
            apply_fragment_culling(model, bbox_min_loaded, bbox_max_loaded)
        else:
            apply_no_culling(model)

    log("Culling/setup complete")

    num_gaussians_after = model.num_gaussians

    boundary_summary: Dict[str, Any] = {}
    if mode == "boundary_plane":
        current_domain = ply_path.parent.name if ply_path.parent.name.startswith("domain_") else None
        frame_times, boundary_summary = _render_boundary_plane_views(
            renderer=renderer,
            mode_out_dir=mode_out_dir,
            data_root=data_root,
            current_domain_name=current_domain,
            current_bbox=(bbox_min_loaded, bbox_max_loaded),
            eps=boundary_eps,
            camera_offset_scale=boundary_camera_offset_scale,
        )
        quality = {}
        timing = _summarize(frame_times) if frame_times else {
            "num_frames": 0,
            "total_benchmark_sec": 0.0,
            "fps": 0.0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
        log(f"mode={mode}: boundary_views={boundary_summary.get('num_views', 0)}  "
            f"FPS={timing.get('fps', 0.0):.2f}  p50={timing.get('p50_ms', 0.0):.2f} ms")
    else:
        # ---- Quality pass ---------------------------------------------------
        log(f"Running quality pass ({len(renderer.dataloader)} test views) ...")
        renderer.render_all(composite=MPI_AVAILABLE)

        # phase1-metrics.json is written by _render_all_local (single-rank).
        # phase2-metrics.json is written by _render_all_distributed (rank 0 only)
        # to out_dir.parent — i.e. the culling_benchmark/ directory.  Read
        # immediately after render_all() returns so the next mode does not
        # overwrite it before we capture the value.
        metrics_path = mode_out_dir / "phase1-metrics.json"
        phase2_path  = mode_out_dir.parent / "phase2-metrics.json"
        if metrics_path.is_file():
            with open(metrics_path, "r") as f:
                quality = json.load(f)
        elif phase2_path.is_file():
            with open(phase2_path, "r") as f:
                quality = json.load(f)
        else:
            log("WARNING: metrics JSON not written — quality metrics unavailable.")
            quality = {}

        # ---- Timing pass ----------------------------------------------------
        if no_timing:
            timing = {
                "num_frames": 0,
                "total_benchmark_sec": 0.0,
                "fps": 0.0,
                "mean_ms": 0.0,
                "std_ms": 0.0,
                "min_ms": 0.0,
                "p50_ms": 0.0,
                "p90_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
            }
            log("Skipping timing pass (--no-timing)")
        else:
            log(f"Running timing pass (warmup={warmup_frames}, frames={num_frames}) ...")
            _run_warmup(renderer, warmup_frames)
            if SIZE > 1 and COMM is not None:
                frame_times, render_times, composite_times = _run_timed_distributed(
                    renderer, num_frames, COMM, RANK, SIZE
                )
                timing = _summarize(frame_times)
                timing["render"] = _summarize(render_times)
                if composite_times:
                    timing["composite"] = _summarize(composite_times)
            else:
                frame_times = _run_timed_local(renderer, num_frames)
                timing = _summarize(frame_times)

        log(f"mode={mode}: FPS={timing['fps']:.2f}  "
            f"p50={timing['p50_ms']:.2f} ms  "
            f"p99={timing['p99_ms']:.2f} ms  "
            f"PSNR={quality.get('mean_psnr', float('nan')):.2f} dB")

    result: Dict[str, Any] = {
        "num_gaussians": num_gaussians_after,
        "quality": quality,
        "timing": timing,
    }
    if mode == "gaussian":
        result["num_gaussians_before_culling"] = num_gaussians_before
        result["num_gaussians_culled"] = n_culled
        if num_gaussians_before > 0:
            result["fraction_culled"] = n_culled / num_gaussians_before
    if mode == "boundary_plane":
        result["boundary_summary"] = boundary_summary

    return result


# ---------------------------------------------------------------------------
# Main benchmark driver
# ---------------------------------------------------------------------------

def benchmark_all_modes(args: argparse.Namespace) -> int:
    ply_path = args.ply.resolve()
    if not ply_path.is_file():
        abort_parallel_job(f"[error] PLY not found: {ply_path}")
        return 1

    checkpoint_path: Optional[Path] = None
    if args.checkpoint:
        checkpoint_path = args.checkpoint.resolve()
        if not checkpoint_path.is_file():
            abort_parallel_job(f"[error] Checkpoint not found: {checkpoint_path}")
            return 1

    out_dir = args.out_dir if args.out_dir else (ply_path.parent / "culling_benchmark")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    save_gt = not args.no_save_gt
    compute_extra_metrics = not args.no_extra_metrics

    log(f"PLY:          {ply_path}")
    log(f"Full dataset: {args.full_dataset or '<from checkpoint>'}")
    log(f"Data root:    {args.data_root or '<none>'}")
    log(f"Output dir:   {out_dir}")
    log(f"Modes:        {args.modes}")
    log(f"Warmup:       {args.warmup_frames}  Benchmark: {args.num_frames}")

    mode_results: Dict[str, Any] = {}
    failures: List[str] = []

    for mode in args.modes:
        try:
            result = benchmark_one_mode(
                mode=mode,
                ply_path=ply_path,
                checkpoint_path=checkpoint_path,
                full_dataset=args.full_dataset,
                data_root=args.data_root,
                warmup_frames=args.warmup_frames,
                num_frames=args.num_frames,
                out_dir=out_dir,
                save_gt=save_gt,
                compute_extra_metrics=compute_extra_metrics,
                no_timing=getattr(args, "no_timing", False),
                boundary_eps=getattr(args, "boundary_eps", _BOUNDARY_EPS),
                boundary_camera_offset_scale=getattr(
                    args,
                    "boundary_camera_offset_scale",
                    _BOUNDARY_CAMERA_OFFSET_SCALE,
                ),
            )
            mode_results[mode] = result
        except Exception as exc:
            log(f"ERROR in mode '{mode}': {exc}")
            import traceback
            traceback.print_exc()
            # With several ranks the others are in (or entering) this mode's composite/barrier collectives:
            # moving on to the next mode would desynchronize them, so abort the job.
            abort_parallel_job(f"[culling-bench][rank {RANK:02d}] mode '{mode}' failed on {ply_path}; aborting the job")
            failures.append(mode)

    # ---- Write combined results JSON ----------------------------------------
    # Retrieve total Gaussian count from any successfully completed mode result.
    num_gaussians_total = 0
    for r in mode_results.values():
        candidate = r.get("num_gaussians_before_culling") or r.get("num_gaussians", 0)
        if candidate > num_gaussians_total:
            num_gaussians_total = candidate

    combined: Dict[str, Any] = {
        "ply_path": str(ply_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "full_dataset": args.full_dataset,
        "data_root": args.data_root,
        "warmup_frames": args.warmup_frames,
        "num_frames": args.num_frames,
        "num_gaussians_total": num_gaussians_total,
        "modes": mode_results,
    }
    if failures:
        combined["failed_modes"] = failures

    # ---- Comparison images --------------------------------------------------
    comparison_frames = getattr(args, "comparison_frames", 5)
    comparison_modes = [m for m in args.modes if m in mode_results and m != "boundary_plane"]
    if comparison_frames > 0 and comparison_modes:
        try:
            create_comparison_images(
                modes=comparison_modes,
                out_dir=out_dir,
                full_dataset=args.full_dataset,
                num_frames=comparison_frames,
            )
        except Exception as exc:
            log(f"WARNING: comparison image generation failed: {exc}")

    results_path = out_dir / "culling-benchmark-results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
    log(f"Results written to {results_path}")

    # ---- Print summary table ------------------------------------------------
    header = f"{'Mode':<10}  {'Gaussians':>12}  {'FPS':>8}  {'p50 ms':>8}  {'PSNR':>8}  {'SSIM':>7}  {'LPIPS':>7}"
    log("")
    log("Summary:")
    log(header)
    log("-" * len(header))
    for mode in args.modes:
        if mode in mode_results:
            r = mode_results[mode]
            q = r.get("quality", {})
            t = r.get("timing", {})
            culled_str = ""
            if mode == "gaussian" and "num_gaussians_culled" in r:
                culled_str = f" (-{r['num_gaussians_culled']:,})"
            log(
                f"{mode:<10}  "
                f"{r.get('num_gaussians', 0):>12,}{culled_str:<0}  "
                f"{t.get('fps', 0):>8.2f}  "
                f"{t.get('p50_ms', 0):>8.2f}  "
                f"{q.get('mean_psnr', float('nan')):>8.3f}  "
                f"{q.get('mean_ssim', float('nan')):>7.4f}  "
                f"{q.get('mean_lpips', float('nan')):>7.4f}"
            )
        else:
            log(f"{mode:<10}  FAILED")

    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    global COMM, RANK, SIZE, MPI_AVAILABLE, _ASSIGNED_GPU

    args = parse_args()

    # ---------- MPI initialisation (before GPU assignment) -------------------
    # Only under an MPI launcher; MPI is finalized cleanly at exit (insitu.launch.init_mpi).
    COMM, RANK, SIZE, _launched = init_mpi_if_launched()
    MPI_AVAILABLE = _launched and SIZE > 1

    # ---------- GPU assignment -----------------------------------------------
    # When launched via experiments/polaris/set_gpu_per_rank.sh, CUDA_VISIBLE_DEVICES is already
    # set to the single GPU allocated to this rank; preserve that assignment.
    if args.gpu is not None:
        _ASSIGNED_GPU = args.gpu
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    elif "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    # ---------- Validate mode-exclusive flags --------------------------------
    if args.ply is None and args.model_root is None:
        print("[error] Specify either --ply or --model-root.", file=sys.stderr)
        return 1
    if args.ply is not None and args.model_root is not None:
        print("[error] --ply and --model-root are mutually exclusive.", file=sys.stderr)
        return 1

    t0 = time.time()

    # ---------- Distributed (--model-root) mode ------------------------------
    if args.model_root is not None:
        model_root = args.model_root.resolve()

        # Rank 0 discovers domains and broadcasts the list to all ranks.
        if RANK == 0:
            domains = discover_domains(model_root)
            log(f"Found {len(domains)} domain(s) under {model_root}")
        else:
            domains = None
        if MPI_AVAILABLE:
            domains = COMM.bcast(domains, root=0)
        else:
            if domains is None:
                domains = discover_domains(model_root)

        # Distribute domains round-robin across ranks.
        my_domains = [d for i, d in enumerate(domains) if i % SIZE == RANK]
        log(f"Rank {RANK}: assigned {len(my_domains)} domain(s): "
            f"{[d.name for d in my_domains]}")

        overall_rc = 0
        for domain_dir in my_domains:
            ply_path = domain_dir / "export_last.ply"
            if not ply_path.is_file():
                # A rank without its domain would skip the composite collectives the others enter.
                abort_parallel_job(f"[culling-bench][rank {RANK:02d}] export_last.ply not found in "
                                   f"{domain_dir}; aborting the job")
                log(f"export_last.ply not found in {domain_dir.name} — failed")
                overall_rc = 1
                continue

            ckpt = domain_dir / "ckpt_last.pt"
            if not ckpt.is_file():
                ckpt = None

            domain_out_dir = (
                (args.out_dir / domain_dir.name) if args.out_dir
                else (domain_dir / "culling_benchmark")
            )

            domain_args = argparse.Namespace(
                ply=ply_path,
                checkpoint=ckpt,
                full_dataset=args.full_dataset,
                data_root=args.data_root,
                warmup_frames=args.warmup_frames,
                num_frames=args.num_frames,
                out_dir=domain_out_dir,
                modes=args.modes,
                no_save_gt=args.no_save_gt,
                no_extra_metrics=args.no_extra_metrics,
                comparison_frames=getattr(args, "comparison_frames", 5),
                boundary_eps=getattr(args, "boundary_eps", _BOUNDARY_EPS),
                boundary_camera_offset_scale=getattr(
                    args,
                    "boundary_camera_offset_scale",
                    _BOUNDARY_CAMERA_OFFSET_SCALE,
                ),
            )
            rc = benchmark_all_modes(domain_args)
            if rc != 0:
                overall_rc = rc
        rc = overall_rc
        # Let every rank finish its domains, then exit with the same code everywhere (a non-zero
        # code aborts the job in exit_mpi, which must not cut off ranks still writing results).
        if MPI_AVAILABLE:
            from mpi4py import MPI
            rc = COMM.allreduce(rc, op=MPI.MAX)

    # ---------- Single-domain (--ply) mode -----------------------------------
    else:
        rc = benchmark_all_modes(args)

    elapsed = time.time() - t0
    h = int(elapsed // 3600)
    m = int((elapsed % 3600) // 60)
    s = elapsed % 60
    log(f"Total elapsed: {h:02d}:{m:02d}:{s:05.2f} (hh:mm:ss)")
    return rc


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(main)
