#!/usr/bin/env python3
"""Simulate early stopping with several patience values on a metrics CSV.

Input is a ``composited_metrics.csv`` (split runs) or ``interval_metrics.csv`` (full runs) with columns
``step, wall_time_sec, psnr, ssim, lpips``. For each patience value 1..N the script prints the step at which
training would have stopped, the best metric reached, the wall-clock time at that point and the time saved
compared to training for the full schedule.

Usage (from the repository root):
    python experiments/analysis/analyze_early_stopping.py <runs>/<experiment>/<dataset>-4/composited_metrics.csv
    python experiments/analysis/analyze_early_stopping.py metrics.csv --metric ssim --max-patience 10
"""
import argparse
import sys
from pathlib import Path

try:
    from experiments.analysis import common
except ModuleNotFoundError:  # executed as a script: put the repository root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.analysis import common


def format_time(seconds: float) -> str:
    """Format seconds as a plain number."""
    return f"{seconds:.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze early stopping behavior from composited metrics CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("csv_file", type=Path, help="Path to composited_metrics.csv or interval_metrics.csv")
    parser.add_argument("--metric", type=str, default="psnr", choices=["psnr", "ssim", "lpips"],
                        help="Metric to monitor for early stopping")
    parser.add_argument("--max-patience", type=int, default=5, help="Maximum patience value to simulate")
    parser.add_argument("--min-delta", type=float, default=0.0, help="Minimum improvement threshold")
    args = parser.parse_args()

    if not args.csv_file.is_file():
        print(f"Error: File not found: {args.csv_file}", file=sys.stderr)
        return 1

    records = common.read_metrics_csv(args.csv_file)
    if not records:
        print("Error: No records found in CSV", file=sys.stderr)
        return 1

    print(f"Loaded {len(records)} checkpoints from {args.csv_file}")
    print(f"Step range: {records[0]['step']} - {records[-1]['step']}")
    print(f"Time range: {format_time(records[0]['wall_time_sec'])} - {format_time(records[-1]['wall_time_sec'])}")
    print()

    # PSNR and SSIM improve upwards, LPIPS downwards
    mode = "max" if args.metric in ("psnr", "ssim") else "min"
    pick = max if mode == "max" else min
    best_overall = pick(records, key=lambda r: r[args.metric])

    print(f"Best {args.metric.upper()} overall: {best_overall[args.metric]:.4f} at step {best_overall['step']}")
    print()

    print(f"{'Patience':>10} | {'Stop Step':>10} | {'Best Step':>10} | "
          f"{'Best {}'.format(args.metric.upper()):>10} | {'Time (sec)':>12} | {'Time Saved vs Full (sec)':>14}")
    print("-" * 84)

    final_step = records[-1]["step"]
    final_time = records[-1]["wall_time_sec"]

    for patience in range(1, args.max_patience + 1):
        stop_step, best_val, stop_time, best_step = common.simulate_early_stopping(
            records, patience, args.metric, mode, args.min_delta
        )
        print(f"{patience:>10} | {stop_step:>10} | {best_step:>10} | "
              f"{best_val:>10.4f} | {format_time(stop_time):>12} | {format_time(final_time - stop_time):>14}")

    # No early stopping baseline
    print("-" * 84)
    final_best = pick(r[args.metric] for r in records)
    print(f"{'No ES':>10} | {final_step:>10} | {best_overall['step']:>10} | "
          f"{final_best:>10.4f} | {format_time(final_time):>12} | {format_time(0):>14}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
