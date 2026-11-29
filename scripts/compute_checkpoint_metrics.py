#!/usr/bin/env python3
"""
Post-hoc PSNR computation from interval checkpoints (single-process version).

This script loads interval checkpoints saved during training and computes
PSNR/SSIM/LPIPS metrics without having done validation during training.
This allows training to run at full speed while still enabling analysis of
convergence and early stopping behavior.

For distributed (MPI) training with compositing, use scripts/compute_composited_metrics.py instead.

Usage:
    python scripts/compute_checkpoint_metrics.py \\
        --checkpoint-dir /path/to/runs/experiment/interval_checkpoints \\
        --dataset /path/to/dataset \\
        --output metrics.csv

The script will:
1. Load each checkpoint from the interval_checkpoints/ folder
2. Render all validation views
3. Compute PSNR, SSIM, LPIPS against ground truth
4. Output a CSV with: step, wall_time_sec, psnr, ssim, lpips

From this CSV, you can simulate early stopping with any patience value using
analyze_early_stopping.py. The exit status is 1 if any requested step failed.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.launch import assign_gpu, gpu_ids_from_env, torch_gpu_count

# Register custom OmegaConf resolvers used in configs
OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)


# Assign GPU before any CUDA use: single process -> the first id of the reversed list
# (the last GPU, same as rank 0 of scripts/render_domains.py)
_ASSIGNED_GPU = assign_gpu(0, gpu_ids_from_env(lambda: torch_gpu_count(1)))


def log(msg: str) -> None:
    """Print a log message with GPU info."""
    print(f"[compute_metrics][gpu {_ASSIGNED_GPU}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compute PSNR metrics from interval checkpoints (single-process).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Directory containing interval checkpoints (ckpt_*.pt files)",
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to dataset for GT images and camera views. "
             "If not specified, uses the path from checkpoint config.",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV file path. Defaults to checkpoint-dir/metrics.csv",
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
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Which dataset split to use for metrics.",
    )
    ap.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete checkpoint files after successfully computing their metrics.",
    )
    return ap.parse_args()


def discover_checkpoint_steps(ckpt_dir: Path) -> List[int]:
    """Find all checkpoint steps in the directory."""
    steps = []
    for f in ckpt_dir.glob("ckpt_*.pt"):
        try:
            step = int(f.stem.split("_")[1])
            steps.append(step)
        except (ValueError, IndexError):
            continue
    return sorted(steps)


def load_timing_info(ckpt_dir: Path) -> Dict[int, float]:
    """Load wall-clock times from timing.jsonl."""
    timing_file = ckpt_dir / "timing.jsonl"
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


def compute_metrics_for_checkpoint(
    ckpt_path: Path,
    dataset_path: Optional[Path],
    split: str,
) -> Tuple[float, float, float]:
    """
    Load checkpoint, render validation/test views, and compute metrics.

    Args:
        ckpt_path: Path to checkpoint file
        dataset_path: Optional override for dataset path
        split: "val" or "test"

    Returns:
        Tuple of (mean_psnr, mean_ssim, mean_lpips)
    """
    from torchmetrics import PeakSignalNoiseRatio
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    import threedgrut.datasets as datasets
    from threedgrut.datasets.utils import configure_dataloader_for_platform
    from threedgrut.model.model import MixtureOfGaussians
    from threedgrut.render import complete_legacy_config, render_outputs

    # Load checkpoint
    checkpoint = torch.load(ckpt_path, weights_only=False)
    conf = complete_legacy_config(checkpoint["config"])

    # Override dataset path if specified
    if dataset_path is not None:
        conf.path = str(dataset_path)

    # Initialize model
    model = MixtureOfGaussians(conf)
    model.init_from_checkpoint(checkpoint, setup_optimizer=False)
    model.build_acc()
    model.eval()

    # Create dataset/dataloader
    if split == "val":
        _, dataset = datasets.make(name=conf.dataset.type, config=conf, ray_jitter=None)
    else:  # test
        dataset = datasets.make_test(name=conf.dataset.type, config=conf)

    dataloader_kwargs = configure_dataloader_for_platform({
        "num_workers": 0,
        "batch_size": 1,
        "shuffle": False,
        "pin_memory": True,
        "persistent_workers": False,
    })
    dataloader = torch.utils.data.DataLoader(dataset, **dataloader_kwargs)

    # Initialize metrics
    psnr_fn = PeakSignalNoiseRatio(data_range=1).to("cuda")
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to("cuda")
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to("cuda")

    psnr_values = []
    ssim_values = []
    lpips_values = []

    # Render and compute metrics for each view
    with torch.no_grad():
        for batch_idx in dataloader:
            gpu_batch = dataset.get_gpu_batch_with_intrinsics(batch_idx)

            # Render
            outputs = render_outputs(model, gpu_batch)

            pred_rgb = outputs["pred_rgb"]  # [1, H, W, 3]
            gt_rgb = gpu_batch.rgb_gt  # [1, H, W, 3]

            # Format for torchmetrics: [B, C, H, W]
            pred_bchw = pred_rgb.permute(0, 3, 1, 2)
            gt_bchw = gt_rgb.permute(0, 3, 1, 2)

            # Clamp to [0, 1] - rendered values can slightly exceed 1.0
            pred_bchw = pred_bchw.clamp(0, 1)
            gt_bchw = gt_bchw.clamp(0, 1)

            psnr_values.append(psnr_fn(pred_bchw, gt_bchw).item())
            ssim_values.append(ssim_fn(pred_bchw, gt_bchw).item())
            lpips_values.append(lpips_fn(pred_bchw, gt_bchw).item())

    # Clean up
    del model
    torch.cuda.empty_cache()

    return float(np.mean(psnr_values)), float(np.mean(ssim_values)), float(np.mean(lpips_values))


def main() -> int:
    args = parse_args()

    ckpt_dir = args.checkpoint_dir.resolve()
    if not ckpt_dir.is_dir():
        print(f"Error: Checkpoint directory not found: {ckpt_dir}", file=sys.stderr)
        return 1

    # Output file
    if args.output:
        output_path = args.output.resolve()
    else:
        output_path = ckpt_dir / "metrics.csv"

    # Discover checkpoint steps
    if args.steps:
        steps = [int(s.strip()) for s in args.steps.split(",")]
        log(f"Using specified steps: {steps}")
    else:
        steps = discover_checkpoint_steps(ckpt_dir)
        log(f"Found {len(steps)} checkpoints: {steps}")

    if not steps:
        print("No checkpoints found", file=sys.stderr)
        return 1

    # Load timing info
    timing_info = load_timing_info(ckpt_dir)

    # Load existing results if skip_existing
    existing_steps = set()
    if args.skip_existing and output_path.is_file():
        try:
            with open(output_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    existing_steps.add(int(row["step"]))
            log(f"Skipping {len(existing_steps)} existing steps")
        except Exception:
            pass

    # Filter steps
    steps = [s for s in steps if s not in existing_steps]

    if not steps:
        print("All steps already computed", flush=True)
        return 0

    # Prepare output file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.is_file() or not args.skip_existing
    out_file = open(output_path, "a" if args.skip_existing else "w", newline="")
    writer = csv.writer(out_file)
    if write_header:
        writer.writerow(["step", "wall_time_sec", "psnr", "ssim", "lpips"])

    # Process each checkpoint
    processed_checkpoints = []  # Track successfully processed checkpoints for cleanup
    failed_steps = []

    for step in steps:
        ckpt_path = ckpt_dir / f"ckpt_{step}.pt"
        if not ckpt_path.is_file():
            log(f"Error: Checkpoint not found: {ckpt_path}")
            failed_steps.append(step)
            continue

        log(f"Processing step {step}...")
        wall_time = timing_info.get(step, 0.0)

        try:
            psnr, ssim, lpips = compute_metrics_for_checkpoint(
                ckpt_path=ckpt_path,
                dataset_path=args.dataset,
                split=args.split,
            )

            writer.writerow([step, f"{wall_time:.2f}", f"{psnr:.4f}", f"{ssim:.4f}", f"{lpips:.4f}"])
            out_file.flush()
            log(f"Step {step}: wall_time={wall_time:.2f}s, PSNR={psnr:.4f}, SSIM={ssim:.4f}, LPIPS={lpips:.4f}")
            processed_checkpoints.append(ckpt_path)

        except Exception as e:
            log(f"Error processing step {step}: {e}")
            import traceback
            traceback.print_exc()
            failed_steps.append(step)
            continue

    out_file.close()
    log(f"Results written to: {output_path}")
    if failed_steps:
        print(f"Error: {len(failed_steps)} of {len(steps)} step(s) failed: {failed_steps}", file=sys.stderr)

    # Cleanup checkpoint files if requested
    if args.cleanup and processed_checkpoints:
        log(f"Cleaning up {len(processed_checkpoints)} checkpoint files...")
        for ckpt_path in processed_checkpoints:
            try:
                ckpt_path.unlink()
                log(f"Deleted: {ckpt_path.name}")
            except Exception as e:
                log(f"Warning: Failed to delete {ckpt_path}: {e}")

    return 1 if failed_steps else 0


if __name__ == "__main__":
    t0 = time.time()
    exit_code = main()
    elapsed = time.time() - t0
    print(f"[summary] Elapsed time: {elapsed:.2f}s", flush=True)
    sys.exit(exit_code)
