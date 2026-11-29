"""Command-line entry point: ``python -m experiments.plotting --runs-dir runs --output-dir results``."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from experiments.plotting.bars import plot_experiment_summary, plot_run_comparison
from experiments.plotting.curves import plot_metric_curve
from experiments.plotting.densification import (
    plot_densification_analysis,
    plot_densification_operations,
    plot_training_speed_vs_gaussians,
    plot_training_throughput,
)
from experiments.plotting.early_stopping import plot_early_stopping_analysis
from experiments.plotting.grendel import generate_grendel_comparison_plots
from experiments.plotting.io import discover_experiments, discover_grendel_experiments
from experiments.plotting.model import Experiment
from experiments.plotting.resolution import find_resolution_pairs, plot_resolution_comparison
from experiments.plotting.scaling import generate_scaling_plots
from experiments.plotting.style import setup_plot_style
from experiments.plotting.tables import (
    export_metrics_csv,
    export_timing_csv,
    plot_summary_table,
    print_grendel_summary,
    print_summary,
)
from experiments.plotting.timeseries import discover_timeseries_groups, generate_timeseries_plots, is_timeseries_dataset

# Per-dataset plots, in the order they are generated: (callable taking experiment, dataset, output dir)
DATASET_PLOTS = [
    plot_experiment_summary,
    lambda e, d, o: plot_run_comparison(e, d, o, "timing"),
    lambda e, d, o: plot_run_comparison(e, d, o, "psnr"),
    lambda e, d, o: plot_run_comparison(e, d, o, "ssim"),
    lambda e, d, o: plot_run_comparison(e, d, o, "lpips"),
    lambda e, d, o: plot_run_comparison(e, d, o, "fps"),
    *[(lambda m, x: lambda e, d, o: plot_metric_curve(e, d, o, m, x))(metric, x)
      for metric in ("psnr", "ssim", "lpips") for x in ("iterations", "time")],
    plot_summary_table,
    plot_training_speed_vs_gaussians,
    plot_densification_analysis,
    plot_densification_operations,
    plot_training_throughput,
    plot_early_stopping_analysis,
]


def generate_all_plots(experiments: list[Experiment], output_dir: Path) -> list[Path]:
    """Generate all plots; per-experiment plots go to ``<output_dir>/<experiment>/<dataset>/``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_plot_style()
    generated_files: list[Path] = []

    for experiment in experiments:
        print(f"\nProcessing experiment: {experiment.name}")
        exp_output_dir = output_dir / experiment.name
        exp_output_dir.mkdir(parents=True, exist_ok=True)

        for dataset_name in experiment.dataset_runs:
            print(f"  Dataset: {dataset_name}")
            dataset_output_dir = exp_output_dir / dataset_name
            dataset_output_dir.mkdir(parents=True, exist_ok=True)
            for plot in DATASET_PLOTS:
                path = plot(experiment, dataset_name, dataset_output_dir)
                if path:
                    generated_files.append(path)
                    print(f"    Generated: {dataset_name}/{path.name}")

    print("\n" + "=" * 40)
    print("SCALING COMPARISON PLOTS")
    print("=" * 40)
    generated_files.extend(generate_scaling_plots(experiments, output_dir))

    print("\n" + "=" * 40)
    print("RESOLUTION COMPARISON PLOTS")
    print("=" * 40)
    resolution_pairs = find_resolution_pairs(experiments)
    if resolution_pairs:
        print(f"Found {len(resolution_pairs)} resolution pair(s): {list(resolution_pairs.keys())}")
        resolution_files = plot_resolution_comparison(experiments, output_dir, resolution_pairs)
        generated_files.extend(resolution_files)
        for f in resolution_files:
            print(f"  Generated: {f.name}")
    else:
        print("No resolution pairs found (looking for datasets like 'skull' and 'skull2K')")

    print("\n" + "=" * 40)
    print("TIME-SERIES ANALYSIS PLOTS")
    print("=" * 40)
    for experiment in experiments:
        if discover_timeseries_groups(experiment):
            print(f"\nExperiment: {experiment.name}")
            generated_files.extend(generate_timeseries_plots(experiment, output_dir / experiment.name))
        else:
            ts_datasets = [name for name in experiment.dataset_runs if is_timeseries_dataset(name)]
            if ts_datasets:
                print(f"\nExperiment: {experiment.name}")
                print(f"  Found {len(ts_datasets)} time-series dataset(s) but could not group them")
    return generated_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.plotting",
        description="Extract and plot experiment data from training runs",
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Directory containing experiment runs (default: runs)")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="Directory to save plots and CSV files (default: results)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Directory containing dataset ground truth data (default: data)")
    parser.add_argument("--grendel", type=Path, default=None,
                        help="Path to Grendel-GS runs directory for comparison plots")
    parser.add_argument("--no-plots", action="store_true", help="Skip plot generation, only export CSV files")
    parser.add_argument("--summary-only", action="store_true", help="Only print summary, don't generate any files")
    parser.add_argument("--workers", type=int, default=8,
                        help="Number of parallel workers for TensorBoard loading (default: 8, use more on compute nodes)")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)

    print(f"Discovering experiments in: {args.runs_dir}")
    print(f"Using data directory: {args.data_dir}")
    experiments = discover_experiments(args.runs_dir, args.data_dir, num_workers=args.workers)
    if not experiments:
        print("No experiments found!")
        return
    print(f"Found {len(experiments)} experiment(s)")

    grendel_experiments = []
    if args.grendel:
        print(f"\nDiscovering Grendel-GS experiments in: {args.grendel}")
        grendel_experiments = discover_grendel_experiments(args.grendel)
        if grendel_experiments:
            print(f"Found {len(grendel_experiments)} Grendel-GS experiment(s)")
        else:
            print("No Grendel-GS experiments found!")

    print_summary(experiments)
    if grendel_experiments:
        print_grendel_summary(grendel_experiments)
    if args.summary_only:
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("EXPORTING CSV FILES")
    print("=" * 60)
    print(f"Exported: {export_metrics_csv(experiments, args.output_dir)}")
    print(f"Exported: {export_timing_csv(experiments, args.output_dir)}")

    if not args.no_plots:
        print("\n" + "=" * 60)
        print("GENERATING PLOTS")
        print("=" * 60)
        generated_files = generate_all_plots(experiments, args.output_dir)
        print(f"\nGenerated {len(generated_files)} plot(s)")

        if grendel_experiments:
            print("\n" + "=" * 60)
            print("GRENDEL-GS vs IN-SITU-3DGRUT COMPARISON PLOTS")
            print("=" * 60)
            comparison_files = generate_grendel_comparison_plots(experiments, grendel_experiments, args.output_dir)
            print(f"\nGenerated {len(comparison_files)} comparison plot(s)")

    print("\nDone!")


if __name__ == "__main__":
    main()
