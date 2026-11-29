#!/usr/bin/env python3
"""
Parallel Ground Truth Generation using MPI.

This script distributes GT rendering across multiple GPUs using MPI: rank 0 collects the work items
(datasets/domains) and hands them out one at a time, largest data.vti first, to whichever rank is free
(rank 0 renders too). Each item is rendered by a scripts/render_ground_truth.py subprocess on the rank's GPU.

Usage:
    # Generate GT for all domains in a single split directory
    mpirun -np 4 python scripts/render_ground_truth_mpi.py data/bluntfin-4

    # Generate GT for multiple split directories
    mpirun -np 4 python scripts/render_ground_truth_mpi.py data/bluntfin-2 data/bluntfin-4 data/bluntfin-8

    # Generate GT for all splits of a base dataset (auto-discovers -N directories)
    mpirun -np 4 python scripts/render_ground_truth_mpi.py data/bluntfin --discover-splits

    # Also generate GT for the full (non-split) dataset
    mpirun -np 4 python scripts/render_ground_truth_mpi.py data/bluntfin --discover-splits --include-full

    # Small GT (256 px) written into the dataset/domain directories themselves (as scripts/smoke_test.sh does);
    # without --in-place, any resolution but 1024 goes to <name><res>[-N]/domain_i sibling trees (2K-study layout)
    mpirun -np 2 python scripts/render_ground_truth_mpi.py data/synthetic --discover-splits --include-full \\
        --resolution 256 --in-place
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.launch import (
    assign_gpu,
    format_hms,
    gpu_ids_from_env,
    init_mpi,
    list_domain_dirs,
    rank_log,
    run_mpi_main,
    torch_or_nvidia_smi_gpu_count,
)
from insitu.naming import split_count

SCRIPT_DIR = Path(__file__).resolve().parent  # scripts/

# MPI and GPU state, set by init_runtime() (after argument parsing, so --help never starts MPI)
MPI = None
COMM = None
RANK = 0
SIZE = 1
_ASSIGNED_GPU = -1


def init_runtime() -> None:
    """Initialize MPI (finalized cleanly at exit, see insitu.launch.init_mpi) and pick this rank's GPU.

    The GPU is only passed to the scripts/render_ground_truth.py subprocesses (VTK_EGL_DEVICE_INDEX / CUDA_VISIBLE_DEVICES);
    this process never imports pyvista/VTK. GPU ids are in reverse order (rank 0 gets the last GPU,
    matching scripts/train_domains.py).
    """
    global MPI, COMM, RANK, SIZE, _ASSIGNED_GPU
    MPI = init_mpi()
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
    gpus = gpu_ids_from_env(lambda: torch_or_nvidia_smi_gpu_count(max(1, SIZE)))
    _ASSIGNED_GPU = assign_gpu(RANK, gpus, export=False)


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    """Log with rank and GPU info."""
    rank_log(msg, RANK, SIZE, _ASSIGNED_GPU)


# ─────────────────────────────────────────────────────────────────────────────
# Domain Discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_split_directories(base_path: Path) -> List[Path]:
    """
    Discover all split directories (e.g., bluntfin-2, bluntfin-4, ...) for a base dataset.

    Given base_path = data/bluntfin, finds:
    - data/bluntfin-2
    - data/bluntfin-4
    - data/bluntfin-8
    - etc.
    """
    parent = base_path.parent
    base_name = base_path.name

    splits = [p for p in parent.iterdir() if p.is_dir() and split_count(p.name, base_name) is not None]
    # Sort by split count
    splits.sort(key=lambda p: split_count(p.name, base_name))
    return splits


def needs_gt_generation(domain_path: Path) -> bool:
    """Check if a domain needs GT generation (missing transforms_train.json or train/ images)."""
    transforms_train = domain_path / "transforms_train.json"
    train_dir = domain_path / "train"

    # If no transforms_train.json, definitely needs generation
    if not transforms_train.is_file():
        return True

    # If train directory is empty or missing, needs generation
    if not train_dir.is_dir():
        return True

    # Check if train has any images
    train_images = list(train_dir.glob("*.png"))
    if not train_images:
        return True

    return False


def collect_all_work_items(
    paths: List[Path],
    discover_splits: bool,
    include_full: bool,
    force: bool,
    max_split: Optional[int] = None,
) -> List[Path]:
    """
    Collect all domains that need GT generation (each at most once, in the order given).

    Per path: a domain directory is one item; a split directory (with domain_* subdirectories) gives
    exactly its domains, with or without ``discover_splits``; a base dataset gives itself, or with
    ``discover_splits`` the domains of its <name>-N split directories (N <= ``max_split``) and, with
    ``include_full``, itself.

    Returns a flat list of domain paths (or dataset paths for full datasets).
    """
    work_items: List[Path] = []
    seen = set()

    def add(item: Path) -> None:
        if item not in seen and (force or needs_gt_generation(item)):
            seen.add(item)
            work_items.append(item)

    for path in paths:
        path = path.resolve()
        if path.name.startswith("domain_"):
            add(path)  # single domain
            continue
        domains = list_domain_dirs(path)
        if domains:
            # A split directory: exactly its domains (there is no <split>-N to discover)
            for dom in domains:
                add(dom)
        elif discover_splits:
            # Optionally include the full (non-split) dataset
            if include_full and path.is_dir() and (path / "data.vti").is_file():
                add(path)
            # Auto-discover split directories
            split_dirs = discover_split_directories(path)
            if max_split is not None:
                split_dirs = [s for s in split_dirs if split_count(s.name, path.name) <= max_split]
            for split_dir in split_dirs:
                for dom in list_domain_dirs(split_dir):
                    add(dom)
        elif (path / "data.vti").is_file():
            add(path)  # a full dataset directory

    return work_items


# ─────────────────────────────────────────────────────────────────────────────
# GT Generation
# ─────────────────────────────────────────────────────────────────────────────

def gt_command(
    domain_path: Path,
    resolution: Optional[int] = None,
    resolutions: Optional[str] = None,
    views: Optional[int] = None,
    generate_masks: bool = True,
    colmap: bool = False,
    in_place: bool = False,
) -> List[str]:
    """scripts/render_ground_truth.py command line for one work item."""
    cmd = [sys.executable, str(SCRIPT_DIR / "render_ground_truth.py"), str(domain_path)]
    if resolutions is not None:
        # Multi-resolution mode: render all resolutions in one pass
        cmd.extend(["--resolutions", resolutions])
    elif resolution is not None:
        cmd.extend(["--resolution", str(resolution)])
    if views is not None:
        cmd.extend(["--views", str(views)])
    cmd.append("--generate-masks" if generate_masks else "--no-masks")
    if colmap:
        cmd.append("--colmap")
    if in_place:
        cmd.append("--in-place")
    return cmd


def gt_env() -> dict:
    """Environment of the scripts/render_ground_truth.py subprocesses: headless EGL rendering on this rank's GPU.

    - X11 variables removed, so VTK never falls back to the desktop;
    - VTK_EGL_DEVICE_INDEX = the physical GPU index, applied by scripts/render_ground_truth.py's setup_plotter() via
      SetDeviceIndex() (VTK's own VTK_DEFAULT_RENDER_WINDOW_DEVICE_INDEX does not work reliably with EGL);
    - CUDA_VISIBLE_DEVICES = the same GPU, for any CUDA operations (neither is set when no GPU was found);
    - PYVISTA_OFF_SCREEN / PYVISTA_USE_EGL / VTK_USE_OFFSCREEN_EGL = true.
    """
    env = os.environ.copy()
    for x11_var in ["DISPLAY", "XAUTHORITY", "XDG_SESSION_TYPE"]:
        env.pop(x11_var, None)
    if _ASSIGNED_GPU >= 0:  # without a GPU (assign_gpu gave -1) the inherited environment is kept
        env["VTK_EGL_DEVICE_INDEX"] = str(_ASSIGNED_GPU)
        env["CUDA_VISIBLE_DEVICES"] = str(_ASSIGNED_GPU)
    env["PYVISTA_OFF_SCREEN"] = "true"
    env["PYVISTA_USE_EGL"] = "true"
    env["VTK_USE_OFFSCREEN_EGL"] = "true"
    return env


def item_label(path: Path) -> str:
    """'<split>/domain_<i>' for a domain, the directory name for a dataset."""
    return f"{path.parent.name}/{path.name}" if path.name.startswith("domain_") else path.name


def start_gt(domain_path: Path, args: argparse.Namespace) -> Optional[subprocess.Popen]:
    """Spawn scripts/render_ground_truth.py for one work item (returns None if it could not be started)."""
    cmd = gt_command(
        domain_path,
        resolution=args.resolution,
        resolutions=args.resolutions,
        views=args.views,
        generate_masks=args.generate_masks,
        colmap=args.colmap,
        in_place=args.in_place,
    )
    log(f"Spawning scripts/render_ground_truth.py for {item_label(domain_path)} "
        f"(VTK_EGL_DEVICE_INDEX={_ASSIGNED_GPU}, CUDA={_ASSIGNED_GPU}, DISPLAY=unset)")
    try:
        return subprocess.Popen(cmd, cwd=REPO_ROOT, env=gt_env())
    except Exception as e:
        log(f"scripts/render_ground_truth.py {item_label(domain_path)}: exception: {e}")
        return None


def report_item(item: Path, rc: int, elapsed: float) -> None:
    if rc == 0:
        log(f"✓ {item_label(item)} completed in {elapsed:.1f}s")
    else:
        log(f"✗ {item_label(item)} FAILED (rc={rc}) after {elapsed:.1f}s")


def run_gt(domain_path: Path, args: argparse.Namespace) -> int:
    """Run scripts/render_ground_truth.py for one work item to completion; returns its exit code."""
    t0 = time.perf_counter()
    proc = start_gt(domain_path, args)
    rc = 1 if proc is None else proc.wait()
    report_item(domain_path, rc, time.perf_counter() - t0)
    return rc


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Parallel GT generation using MPI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "paths",
        type=Path,
        nargs="+",
        help="Paths to dataset directories: split directories (data/bluntfin-4: all their domains), "
             "base datasets (data/bluntfin: the dataset itself; with --discover-splits its splits) or "
             "individual domains. Every item is rendered once."
    )
    ap.add_argument(
        "--discover-splits",
        action="store_true",
        help="Auto-discover split directories (e.g., -2, -4, -8) for each base dataset path "
             "(split-directory and domain paths are unaffected)."
    )
    ap.add_argument(
        "--include-full",
        action="store_true",
        help="Also generate GT for the full (non-split) dataset when using --discover-splits."
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration even if GT already exists."
    )
    ap.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Resolution for rendered images (passed to scripts/render_ground_truth.py)."
    )
    ap.add_argument(
        "--resolutions",
        type=str,
        default=None,
        help="Comma-separated list of resolutions for multi-resolution mode "
             "(e.g., '1024,2048,4096'). Renders all views at each resolution "
             "in a single pass without reloading the mesh. Overrides --resolution."
    )
    ap.add_argument(
        "--views",
        type=int,
        default=None,
        help="Number of Fibonacci-sphere camera views, passed to scripts/render_ground_truth.py only when given "
             "(scripts/render_ground_truth.py default: 300, i.e. 304 rendered views after adding the non-duplicate axis views)."
    )
    ap.add_argument(
        "--generate-masks",
        dest="generate_masks",
        action="store_true",
        default=True,
        help="Write *_mask.png files (the default; passed to scripts/render_ground_truth.py as --generate-masks)."
    )
    ap.add_argument(
        "--no-masks",
        dest="generate_masks",
        action="store_false",
        help="Do not write *_mask.png files (passed to scripts/render_ground_truth.py as --no-masks)."
    )
    ap.add_argument(
        "--colmap",
        action="store_true",
        default=False,
        help="Export COLMAP format data (passed to scripts/render_ground_truth.py)."
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Write the GT into each dataset/domain directory itself at any --resolution (passed to "
             "render_ground_truth.py). Default: only 1024 px goes there; other resolutions go to "
             "<name><res>[-N]/domain_i sibling trees (the 2K-study layout), which hold no random.ply/metadata.json."
    )
    ap.add_argument(
        "--max-split",
        type=int,
        default=None,
        dest="max_split",
        help="Only include split directories with split count <= this value (used with --discover-splits)."
    )
    return ap


# Message tags of the work queue
TAG_REQUEST = 1  # worker -> rank 0: (index, rc) of the item it finished, or None; asks for the next item
TAG_ASSIGN = 2   # rank 0 -> worker: next item index, or None (no work left: stop)


def order_by_cost(work_items: List[Path]) -> List[Path]:
    """Largest data.vti first (longest-processing-time first: the full dataset is never handed out last)."""
    def size(p: Path) -> int:
        try:
            return (p / "data.vti").stat().st_size
        except OSError:
            return 0
    return sorted(work_items, key=size, reverse=True)  # stable: equal sizes keep their order


def serve_queue(work_items: List[Path], args: argparse.Namespace) -> Dict[int, int]:
    """Rank 0: hand out items one at a time to the ranks that ask for work, and render items itself in between.

    Rank 0's own scripts/render_ground_truth.py runs as a subprocess that is polled, so requests are answered while it renders.
    Returns {item index: exit code} for every item.
    """
    n = len(work_items)
    results: Dict[int, int] = {}
    next_i = 0
    stopped = 0  # workers told to stop
    own = None   # (index, Popen or None, start time)
    status = MPI.Status()
    while stopped < SIZE - 1 or own is not None or next_i < n:
        busy = False
        while COMM.Iprobe(source=MPI.ANY_SOURCE, tag=TAG_REQUEST, status=status):
            src = status.Get_source()
            done = COMM.recv(source=src, tag=TAG_REQUEST)
            if done is not None:
                results[done[0]] = done[1]
            if next_i < n:
                COMM.send(next_i, dest=src, tag=TAG_ASSIGN)
                next_i += 1
            else:
                COMM.send(None, dest=src, tag=TAG_ASSIGN)
                stopped += 1
            busy = True
        if own is not None:
            i, proc, t0 = own
            rc = 1 if proc is None else proc.poll()
            if rc is not None:
                results[i] = rc
                report_item(work_items[i], rc, time.perf_counter() - t0)
                own = None
                busy = True
        if own is None and next_i < n:
            own = (next_i, start_gt(work_items[next_i], args), time.perf_counter())
            next_i += 1
            busy = True
        if not busy:
            time.sleep(0.05)
    return results


def work_queue(work_items: List[Path], args: argparse.Namespace) -> None:
    """Ranks > 0: ask rank 0 for an item, render it, report the exit code with the next request; until told to stop."""
    done = None
    while True:
        COMM.send(done, dest=0, tag=TAG_REQUEST)
        i = COMM.recv(source=0, tag=TAG_ASSIGN)
        if i is None:
            return
        done = (i, run_gt(work_items[i], args))


def main(args: argparse.Namespace) -> int:
    # Rank 0 discovers all work items
    if RANK == 0:
        log(f"Discovering work items from {len(args.paths)} path(s)...")
        work_items = collect_all_work_items(
            args.paths,
            discover_splits=args.discover_splits,
            include_full=args.include_full,
            force=args.force,
            max_split=args.max_split,
        )
        log(f"Found {len(work_items)} domains/datasets needing GT generation")
        for i, item in enumerate(work_items):
            log(f"  [{i:3d}] {item}")
        work_items = order_by_cost(work_items)
    else:
        work_items = []

    # Broadcast work items to all ranks
    work_items = COMM.bcast(work_items, root=0)

    if not work_items:
        if RANK == 0:
            log("No work items found. Nothing to do.")
        return 0

    # Dynamic work queue: rank 0 hands out the next item (largest data.vti first) to whichever rank is free.
    # Every rank, rank 0 included, renders; each item runs in its own scripts/render_ground_truth.py subprocess (no EGL race).
    if RANK == 0:
        log(f"Distributing {len(work_items)} items across {SIZE} ranks (dynamic queue, largest first)")
        results = serve_queue(work_items, args)
        total_failures = sum(1 for rc in results.values() if rc != 0)
        total_successes = len(results) - total_failures
    else:
        work_queue(work_items, args)
        total_successes = total_failures = None

    # Every rank returns the same exit code
    total_successes, total_failures = COMM.bcast((total_successes, total_failures), root=0)

    COMM.Barrier()

    if RANK == 0:
        total = len(work_items)
        log(f"[summary] Total: {total} | Success: {total_successes} | Failed: {total_failures}")

    return 0 if total_failures == 0 else 1


def cli() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.in_place and args.resolutions and "," in args.resolutions:
        ap.error("--in-place renders a single resolution; use --resolution R")
    init_runtime()
    t0 = time.perf_counter()
    exit_code = main(args)
    if exit_code != 0:
        return exit_code  # exit_mpi aborts the job (no trailing collective)

    COMM.Barrier()

    elapsed = time.perf_counter() - t0

    if RANK == 0:
        print(f"[summary:time] elapsed: {format_hms(elapsed)} (hh:mm:ss)")
    return 0


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(cli)