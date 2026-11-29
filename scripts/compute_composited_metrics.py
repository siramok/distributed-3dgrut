#!/usr/bin/env python3
"""
Post-hoc composited PSNR computation from interval checkpoints.

This script loads interval checkpoints saved during distributed training and
computes composited PSNR metrics without having done the compositing during
training. This allows training to run at full speed while still enabling
analysis of convergence and early stopping behavior.

Usage:
    # Run with MPI (same number of ranks as training)
    mpirun -np 8 python scripts/compute_composited_metrics.py \\
        --model-root /path/to/runs/experiment \\
        --full-dataset /path/to/full/dataset \\
        --output metrics.csv

The script will:
1. Discover all domain_* subdirectories under model-root
2. Load interval checkpoints from each domain's interval_checkpoints/ folder
3. For each checkpoint step, render all validation views and composite with IceT
4. Compute PSNR, SSIM, LPIPS against ground truth
5. Output a CSV with: step, wall_time_sec, psnr, ssim, lpips

wall_time_sec is domain_0's training wall time at that step (its interval_checkpoints/timing.jsonl), as in
the paper's analysis; the slowest domain, which bounds the time to solution, is not taken into account.

A model root with a single domain can be evaluated without MPI (its render is used as is, no compositing).
With several ranks, a failure on any rank aborts the whole job (MPI_Abort): every step is a collective.
Without MPI, the exit status is 1 if any step failed.

From this CSV, you can simulate early stopping with any patience value by
post-processing the data (e.g., find the step where PSNR stops improving).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf
from torchmetrics import PeakSignalNoiseRatio
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.compositing import (
    CompositeOrder,
    RGBAStager,
    aabb_from_bounds,
    gather_domain_boxes,
    icet_composite,
    load_icet_extension,
    premultiplied_rgba_device,
)
from insitu.io.metadata import read_domain_core_bounds
from insitu.launch import (
    abort_parallel_job,
    assign_gpu,
    discover_domains,
    gpu_ids_from_env,
    init_mpi_if_launched,
    rank_log,
    run_mpi_main,
    torch_gpu_count,
)

# Register custom OmegaConf resolvers used in configs
OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)

# MPI globals
COMM = None
RANK = 0
SIZE = 1
MPI_AVAILABLE = False
_ASSIGNED_GPU = 0


def log(msg: str) -> None:
    """Print a log message with rank and GPU info."""
    rank_log(msg, RANK, SIZE, _ASSIGNED_GPU)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compute composited PSNR from interval checkpoints (post-hoc).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="Root folder containing domain_* subdirectories with interval_checkpoints/",
    )
    ap.add_argument(
        "--full-dataset",
        type=Path,
        required=True,
        help="Path to the full (non-decomposed) dataset for GT images and camera views.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV file path. Defaults to model-root/composited_metrics.csv",
    )
    ap.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated list of specific steps to compute (e.g., '1000,2000,5000'). "
             "If not specified, all available checkpoint steps are used.",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip steps that already exist in the output CSV.",
    )
    ap.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete checkpoint files after successfully computing their metrics.",
    )
    return ap.parse_args()


def init_mpi() -> None:
    """Initialize MPI if launched under an MPI launcher and assign GPU in reverse order."""
    global COMM, RANK, SIZE, MPI_AVAILABLE, _ASSIGNED_GPU

    COMM, RANK, SIZE, MPI_AVAILABLE = init_mpi_if_launched()

    # Assign GPU in reverse order (same as scripts/render_domains.py)
    _ASSIGNED_GPU = assign_gpu(RANK, gpu_ids_from_env(lambda: torch_gpu_count(1)))

    if MPI_AVAILABLE:
        log("MPI initialized")


def discover_checkpoint_steps(domains: List[Path]) -> List[int]:
    """Find all checkpoint steps that exist across ALL domains."""
    step_sets = []
    for domain in domains:
        ckpt_dir = domain / "interval_checkpoints"
        if not ckpt_dir.is_dir():
            log(f"Warning: {domain.name} has no interval_checkpoints/ directory")
            continue

        steps = set()
        for f in ckpt_dir.glob("ckpt_*.pt"):
            try:
                step = int(f.stem.split("_")[1])
                steps.add(step)
            except (ValueError, IndexError):
                continue
        step_sets.append(steps)

    if not step_sets:
        return []

    # Intersection: only steps that exist in ALL domains
    common_steps = step_sets[0]
    for s in step_sets[1:]:
        common_steps = common_steps.intersection(s)

    return sorted(common_steps)


def load_timing_info(domain: Path) -> Dict[int, float]:
    """Load wall-clock times from timing.jsonl for a domain."""
    timing_file = domain / "interval_checkpoints" / "timing.jsonl"
    step_to_time = {}
    if timing_file.is_file():
        with open(timing_file, "r") as f:
            for line in f:
                try:
                    record = json.loads(line.strip())
                    step_to_time[record["step"]] = record["wall_time_sec"]
                except (json.JSONDecodeError, KeyError):
                    continue
    return step_to_time


def compute_metrics_for_step(
    step: int,
    domains: List[Path],
    full_dataset_path: Path,
) -> Tuple[float, float, float]:
    """
    Render all validation views, composite across ranks, and compute metrics.

    Returns:
        Tuple of (mean_psnr, mean_ssim, mean_lpips)
    """
    from omegaconf import OmegaConf

    import threedgrut.datasets as datasets
    from threedgrut.datasets.utils import configure_dataloader_for_platform
    from threedgrut.model.model import MixtureOfGaussians
    from threedgrut.render import complete_legacy_config, render_outputs

    # Each rank loads its own domain's checkpoint
    my_domain = domains[RANK]
    ckpt_path = my_domain / "interval_checkpoints" / f"ckpt_{step}.pt"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    log(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, weights_only=False)
    conf = complete_legacy_config(checkpoint["config"])

    # Initialize model from checkpoint
    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
    model.build_acc()
    model.eval()

    # Domain AABB for halo clipping (read_domain_core_bounds: bbox.json, else metadata.json core_bounds), from the
    # run's domain dir if it has one, else from the training data dir recorded in the checkpoint
    data_dir = Path(conf.path).resolve()
    bounds = read_domain_core_bounds(my_domain)
    if bounds is None:
        bounds = read_domain_core_bounds(data_dir)
    if bounds is None:
        raise RuntimeError(f"No core bounds for domain {my_domain.name}: neither {my_domain} nor {data_dir} has a "
                           f"bbox.json or metadata.json core_bounds")
    domain_bbox = aabb_from_bounds(bounds, device="cuda")
    model.object_bbox = domain_bbox

    # Load the full dataset for camera views and GT
    full_conf = OmegaConf.create(OmegaConf.to_container(conf, resolve=True))
    full_conf.path = str(full_dataset_path)

    _, val_dataset = datasets.make(name=full_conf.dataset.type, config=full_conf, ray_jitter=None)

    val_dataloader_kwargs = configure_dataloader_for_platform({
        "num_workers": 0,
        "batch_size": 1,
        "shuffle": False,
        "pin_memory": True,
        "persistent_workers": False,
    })
    val_dataloader = torch.utils.data.DataLoader(val_dataset, **val_dataloader_kwargs)

    # Load the IceT compositing extension (built on first use); a single process without MPI (one domain)
    # uses its render as is
    composite = COMM is not None
    if composite:
        load_icet_extension()
        orderer = CompositeOrder(gather_domain_boxes(COMM, domain_bbox))  # exact front-to-back domain order
        stager = RGBAStager()

    # Initialize metrics
    psnr_fn = PeakSignalNoiseRatio(data_range=1).to("cuda")
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to("cuda")

    psnr_values = []
    ssim_values = []
    lpips_values = []

    # Process each validation view
    for view_idx, batch_idx in enumerate(val_dataloader):
        gpu_batch = val_dataset.get_gpu_batch_with_intrinsics(batch_idx)

        # Render
        with torch.no_grad():
            outputs = render_outputs(model, gpu_batch)

        # Premultiplied RGBA (raw outputs)
        rgb = outputs.get("pred_rgb_raw", outputs["pred_rgb"])
        alpha = outputs.get("pred_opacity_raw", outputs.get("pred_opacity", torch.ones_like(rgb[..., :1])))

        if composite:
            # Composite across all ranks in exact front-to-back order, sending only the visible rectangle
            rgba_cpu, viewport = stager.stage(rgb, alpha)
            comp_color = icet_composite(rgba_cpu, orderer(gpu_batch.T_to_world[0, :3, 3]), 0, viewport)
        else:
            comp_color = premultiplied_rgba_device(rgb, alpha)

        # Compute metrics on rank 0
        if RANK == 0:
            composited_rgb = comp_color[..., :3].to("cuda")  # [H, W, 3]
            gt_rgb = gpu_batch.rgb_gt[0]  # [H, W, 3]

            # Format for torchmetrics: [B, C, H, W]
            pred_bchw = composited_rgb.permute(2, 0, 1).unsqueeze(0)
            gt_bchw = gt_rgb.permute(2, 0, 1).unsqueeze(0)

            # Clamp to [0, 1] - rendered values can slightly exceed 1.0
            pred_bchw = pred_bchw.clamp(0, 1)
            gt_bchw = gt_bchw.clamp(0, 1)

            psnr_values.append(psnr_fn(pred_bchw, gt_bchw).item())
            ssim_values.append(ssim_fn(pred_bchw, gt_bchw).item())
            lpips_values.append(lpips_fn(pred_bchw, gt_bchw).item())

    # Clean up
    del model
    torch.cuda.empty_cache()

    # Compute means on rank 0
    if RANK == 0:
        mean_psnr = float(np.mean(psnr_values))
        mean_ssim = float(np.mean(ssim_values))
        mean_lpips = float(np.mean(lpips_values))
    else:
        mean_psnr = 0.0
        mean_ssim = 0.0
        mean_lpips = 0.0

    return mean_psnr, mean_ssim, mean_lpips


def main() -> int:
    args = parse_args()

    # Initialize MPI
    init_mpi()

    model_root = args.model_root.resolve()
    full_dataset = args.full_dataset.resolve()

    # Output file
    if args.output:
        output_path = args.output.resolve()
    else:
        output_path = model_root / "composited_metrics.csv"

    # Discover domains
    if RANK == 0:
        try:
            domains = discover_domains(model_root)
            log(f"Found {len(domains)} domains")
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            domains = []
    else:
        domains = []

    if MPI_AVAILABLE and COMM is not None:
        domains = COMM.bcast(domains, root=0)

    if not domains:
        return 1

    if len(domains) != SIZE:
        if RANK == 0:
            hint = "" if MPI_AVAILABLE else " (without MPI only a single-domain model root works; use mpirun -np N)"
            print(f"Error: Number of domains ({len(domains)}) must match MPI size ({SIZE}){hint}",
                  file=sys.stderr)
        return 1

    # Discover checkpoint steps
    if RANK == 0:
        if args.steps:
            steps = [int(s.strip()) for s in args.steps.split(",")]
            log(f"Using specified steps: {steps}")
        else:
            steps = discover_checkpoint_steps(domains)
            log(f"Found {len(steps)} checkpoint steps: {steps}")
    else:
        steps = []

    if MPI_AVAILABLE and COMM is not None:
        steps = COMM.bcast(steps, root=0)

    if not steps:
        if RANK == 0:
            print("No checkpoint steps found", file=sys.stderr)
        return 1

    # Training wall time per step: domain_0's (as in the paper's analysis; not the slowest domain)
    timing_info = {}
    if RANK == 0:
        timing_info = load_timing_info(domains[0])
    if MPI_AVAILABLE and COMM is not None:
        timing_info = COMM.bcast(timing_info, root=0)

    # Load existing results if skip_existing
    existing_steps = set()
    if args.skip_existing and RANK == 0 and output_path.is_file():
        try:
            with open(output_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_steps.add(int(row["step"]))
            log(f"Skipping {len(existing_steps)} existing steps")
        except Exception:
            pass
    if MPI_AVAILABLE and COMM is not None:
        existing_steps = COMM.bcast(existing_steps, root=0)

    # Filter steps
    steps = [s for s in steps if s not in existing_steps]

    if not steps:
        if RANK == 0:
            print("All steps already computed", flush=True)
        return 0

    # Prepare output file (rank 0 only)
    if RANK == 0:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not output_path.is_file() or not args.skip_existing
        out_file = open(output_path, "a" if args.skip_existing else "w", newline="")
        writer = csv.writer(out_file)
        if write_header:
            # wall_time_sec: domain_0's training wall time at the step (see the module docstring)
            writer.writerow(["step", "wall_time_sec", "psnr", "ssim", "lpips"])

    # Process each step
    processed_steps = []  # Track successfully processed steps for cleanup
    failed_steps = []

    for step in steps:
        if RANK == 0:
            log(f"Computing metrics for step {step}...")

        wall_time = timing_info.get(step, 0.0)

        try:
            psnr, ssim, lpips = compute_metrics_for_step(
                step=step,
                domains=domains,
                full_dataset_path=full_dataset,
            )

            if RANK == 0:
                writer.writerow([step, f"{wall_time:.2f}", f"{psnr:.4f}", f"{ssim:.4f}", f"{lpips:.4f}"])
                out_file.flush()
                log(f"Step {step}: wall_time={wall_time:.2f}s, PSNR={psnr:.4f}, SSIM={ssim:.4f}, LPIPS={lpips:.4f}")
            processed_steps.append(step)

        except Exception as e:
            log(f"Error computing metrics for step {step}: {e}")
            import traceback
            traceback.print_exc()
            # The other ranks are in (or entering) this step's composite collectives: going on to the next step
            # would desynchronize them, so abort the job. Single process: record the failure and go on.
            abort_parallel_job(f"[rank {RANK:02d}] step {step} failed; aborting the job")
            failed_steps.append(step)
            continue

        # Barrier to keep ranks in sync
        if MPI_AVAILABLE and COMM is not None:
            COMM.Barrier()

    # Clean up
    if RANK == 0:
        out_file.close()
        log(f"Results written to: {output_path}")
    if failed_steps:  # single process only (with several ranks a failure aborted the job)
        print(f"Error: {len(failed_steps)} of {len(steps)} step(s) failed: {failed_steps}", file=sys.stderr)

    # Cleanup checkpoint files if requested (all ranks delete their own checkpoints)
    if args.cleanup and processed_steps:
        if MPI_AVAILABLE and COMM is not None:
            COMM.Barrier()  # Ensure CSV is written before cleanup

        my_domain = domains[RANK]
        ckpt_dir = my_domain / "interval_checkpoints"
        deleted_count = 0
        for step in processed_steps:
            ckpt_path = ckpt_dir / f"ckpt_{step}.pt"
            if ckpt_path.is_file():
                try:
                    ckpt_path.unlink()
                    deleted_count += 1
                except Exception as e:
                    log(f"Warning: Failed to delete {ckpt_path}: {e}")
        log(f"Deleted {deleted_count} checkpoint files from {my_domain.name}")

    return 1 if failed_steps else 0


def cli() -> int:
    t0 = time.time()
    exit_code = main()
    if exit_code != 0:
        return exit_code  # exit_mpi aborts the job (no trailing collective)

    if MPI_AVAILABLE and COMM is not None:
        COMM.Barrier()

    t1 = time.time()
    if RANK == 0:
        elapsed = t1 - t0
        print(f"[summary] Elapsed time: {elapsed:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(cli)
