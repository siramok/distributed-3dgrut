"""Metric-vs-iterations and metric-vs-time curves of one dataset (full and split runs side by side)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.model import Experiment
from experiments.plotting.style import save_figure, tab10

MARKERS = ["o", "s", "^", "D", "v", "p", "h", "*", "X", "P"]


@dataclass(frozen=True)
class MetricSpec:
    key: str  # attribute of IntervalMetricsData / file-name prefix
    name: str  # used in titles
    ylabel: str
    legend_loc: str
    ylim: dict  # kwargs of ax.set_ylim


METRICS = {
    "psnr": MetricSpec("psnr", "PSNR", "PSNR (dB)", "lower right", {"bottom": 0}),
    "ssim": MetricSpec("ssim", "SSIM", "SSIM", "lower right", {"top": 1.1}),  # SSIM is close to 1
    "lpips": MetricSpec("lpips", "LPIPS", "LPIPS (↓ better)", "upper right", {"bottom": 0}),
}

# x axis: (file-name suffix, title, label)
X_AXES = {
    "iterations": ("iterations", "Iterations", "Iterations"),
    "time": ("time", "Training Time", "Training Time (seconds)"),
}


def plot_metric_curve(experiment: Experiment, dataset_name: str, output_dir: Path, metric: str, x: str) -> Optional[Path]:
    """One metric (psnr/ssim/lpips) against iterations or wall-clock time, for every run of the dataset.

    Full runs use ``interval_metrics.csv`` and split runs ``composited_metrics.csv``, i.e. all three metrics
    come from the same composited evaluation. Writes ``<metric>_iterations.png`` / ``<metric>_time.png``.
    """
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None
    spec = METRICS[metric]
    suffix, title, xlabel = X_AXES[x]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = tab10()
    has_data = False
    x_max = 0
    marker_idx = 0

    for color_idx, run in enumerate(runs):
        interval = run.interval_metrics
        if not (interval and interval.has_data()):
            continue
        xs, values = interval.series(metric, x)
        if len(values) == 0:  # the CSV has no column for this metric
            continue
        label = f"{run.num_domains} domains (composited)" if run.is_decomposed else "Full"
        ax.plot(
            xs, values, label=label, color=colors[color_idx % len(colors)], linewidth=2,
            marker=MARKERS[marker_idx % len(MARKERS)], markersize=6 if run.is_decomposed else 7,
            markevery=max(1, len(xs) // 15),
        )
        has_data = True
        marker_idx += 1
        x_max = max(x_max, xs[-1])

    if not has_data:
        plt.close(fig)
        return None

    ax.set_xlabel(xlabel)
    ax.set_ylabel(spec.ylabel)
    ax.set_title(f"{spec.name} vs {title}: {dataset_name}\n({experiment.name})")
    ax.legend(loc=spec.legend_loc)

    if x_max > 0:
        if x == "iterations":
            # ticks every 1000 iterations (the validation interval)
            ticks = np.arange(1000, x_max + 1000, 1000)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{int(t)}" for t in ticks], rotation=45, ha="right")
            ax.set_xlim(0, x_max * 1.02)
        else:
            # ~10 ticks at multiples of 50 s (long runs) or 10 s
            if x_max > 500:
                tick_interval = max(50, (int(x_max) // 10 // 50) * 50)
            else:
                tick_interval = max(10, (int(x_max) // 10 // 10) * 10)
            ax.set_xticks(np.arange(0, x_max + tick_interval, tick_interval))
    ax.set_ylim(**spec.ylim)

    return save_figure(fig, output_dir / f"{spec.key}_{suffix}.png")
