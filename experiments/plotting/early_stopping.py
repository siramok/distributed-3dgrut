"""Early-stopping analysis of one dataset: training time and PSNR for patience 1..N versus no early stopping."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.analysis import common
from experiments.plotting.model import Experiment
from experiments.plotting.style import BLUE, GREEN, save_figure


def plot_early_stopping_analysis(experiment: Experiment, dataset_name: str, output_dir: Path,
                                 max_patience: int = 5) -> Optional[Path]:
    """early_stopping_analysis_<dataset>.png: left training time, right PSNR for each patience level.

    Uses the run with the most domains (``composited_metrics.csv``), else the full run (``interval_metrics.csv``).
    """
    runs = experiment.dataset_runs.get(dataset_name, [])
    if not runs:
        return None

    def csv_path(run):
        return run.run_path / ("composited_metrics.csv" if run.is_decomposed else "interval_metrics.csv")

    target_run = next((r for r in sorted(runs, key=lambda r: (-r.num_domains if r.is_decomposed else 0, r.is_decomposed))
                       if csv_path(r).exists()), None)
    if target_run is None:
        return None
    path = csv_path(target_run)
    run_label = f"{target_run.num_domains} domains" if target_run.is_decomposed else "Full"

    try:
        records = common.read_metrics_csv(path)
    except (KeyError, ValueError) as e:
        print(f"    Warning: Could not parse {path}: {e}")
        return None
    if len(records) < 2:
        return None

    labels = [str(p) for p in range(1, max_patience + 1)] + ["No ES"]
    times, psnrs = [], []
    for patience in range(1, max_patience + 1):
        _, best_psnr, stop_time, _ = common.simulate_early_stopping(records, patience)
        times.append(stop_time)
        psnrs.append(best_psnr)
    times.append(records[-1]["wall_time_sec"])  # no early stopping: full training
    psnrs.append(max(r["psnr"] for r in records))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(len(labels))

    for ax, values, color, ylabel, title, fmt, suffix in (
        (ax1, times, BLUE, "Training Time (seconds)", "Training Time vs Early Stopping Patience", ".1f", "s"),
        (ax2, psnrs, GREEN, "PSNR (dB)", "PSNR vs Early Stopping Patience", ".2f", ""),
    ):
        bars = ax.bar(x, values, 0.6, color=color, edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Patience Level", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(f"{title}\n{dataset_name} ({run_label})", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylim(0, max(values) * 1.15)
        for bar, v in zip(bars, values):
            ax.annotate(f"{v:{fmt}}{suffix}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    return save_figure(fig, output_dir / f"early_stopping_analysis_{dataset_name}.png", dpi=200)
