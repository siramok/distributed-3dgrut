"""Bar charts comparing the runs (full vs split) of one dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.model import DatasetRun, Experiment
from experiments.plotting.style import BLUE, save_figure


@dataclass(frozen=True)
class BarSpec:
    """Everything that differs between the bar-comparison figures."""

    filename: str
    value: Callable[[DatasetRun], float]  # value of a run (0 when unavailable)
    ylabel: str
    title: str  # format string with {dataset} and {experiment}
    fmt: str  # label format of the value
    colors: Optional[tuple[str, float, float]] = None  # (colormap, lo, hi) -> one colour per bar, else solid
    width: float = 0.6
    ylim_zero: bool = False  # y axis starting at 0
    ylim_pad: Optional[float] = None  # y axis from 0 to pad x largest value
    xlabel: Optional[str] = None
    title_fontsize: int = 13
    label_fontsize: int = 12
    label_suffix: str = ""
    label_color: Optional[str] = None
    tight_bbox: bool = False


def _metric(attr: str) -> Callable[[DatasetRun], float]:
    return lambda run: getattr(run.metrics, attr) if run.metrics else 0


BAR_SPECS = {
    "timing": BarSpec(
        "timing.png", lambda run: run.train_sec or 0, "Time (seconds)",
        "Training Time Comparison: {dataset}\n({experiment})", ".1f",
        width=0.5, ylim_pad=1.15, xlabel="Run Configuration", title_fontsize=14, label_fontsize=10,
        label_suffix="s", label_color="black", tight_bbox=True,
    ),
    "psnr": BarSpec(
        "psnr.png", _metric("mean_psnr"), "PSNR (dB)",
        "PSNR Comparison: {dataset} (↑ better)\n({experiment})", ".2f", colors=("Purples", 0.35, 0.65),
    ),
    "ssim": BarSpec(
        "ssim.png", _metric("mean_ssim"), "SSIM",
        "SSIM Comparison: {dataset} (↑ better)\n({experiment})", ".4f", colors=("Purples", 0.35, 0.65),
    ),
    "lpips": BarSpec(
        "lpips.png", _metric("mean_lpips"), "LPIPS",
        "LPIPS Comparison: {dataset} (↓ better)\n({experiment})", ".4f", colors=("Purples", 0.35, 0.65),
    ),
    "fps": BarSpec(
        "fps.png", lambda run: run.render_fps, "FPS (frames per second)",
        "Rendering Speed: {dataset} (↑ better)\n({experiment})", ".1f", colors=("GnBu", 0.4, 0.7), ylim_zero=True,
    ),
}


def plot_run_comparison(experiment: Experiment, dataset_name: str, output_dir: Path, key: str) -> Optional[Path]:
    """Bar chart of one quantity (timing / psnr / ssim / lpips / fps) for the full and split runs of a dataset."""
    spec = BAR_SPECS[key]
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None
    labels = [run.label for run in runs]
    values = [spec.value(run) for run in runs]
    if all(v == 0 for v in values):
        return None

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    if spec.colors:
        cmap, lo, hi = spec.colors
        ax.bar(x, values, spec.width, color=getattr(plt.cm, cmap)(np.linspace(lo, hi, len(labels))),
               edgecolor="black", linewidth=0.5)
    else:
        ax.bar(x, values, spec.width, color=BLUE, edgecolor="white", linewidth=0.5)

    if spec.xlabel:
        ax.set_xlabel(spec.xlabel, fontsize=12)
    ax.set_ylabel(spec.ylabel, fontsize=12)
    ax.set_title(spec.title.format(dataset=dataset_name, experiment=experiment.name), fontsize=spec.title_fontsize)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    if spec.ylim_pad:
        ax.set_ylim(0, max(values) * spec.ylim_pad)
    if spec.ylim_zero:
        ax.set_ylim(bottom=0)

    for i, v in enumerate(values):
        if v > 0:
            ax.annotate(f"{v:{spec.fmt}}{spec.label_suffix}", xy=(i, v), ha="center", va="bottom",
                        fontsize=spec.label_fontsize, fontweight="bold", **({"color": spec.label_color} if spec.label_color else {}))

    return save_figure(fig, output_dir / spec.filename, bbox_inches="tight" if spec.tight_bbox else None)


def plot_experiment_summary(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """summary.png: training time and PSNR of the full run and of every split run of the dataset."""
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None

    labels = [run.label for run in runs]
    train_times = [(run.distributed_train_sec if run.is_decomposed else (run.full_timing.train_sec if run.full_timing else 0)) for run in runs]
    psnrs = [(run.metrics.mean_psnr if run.metrics else 0) for run in runs]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = plt.cm.Purples(np.linspace(0.35, 0.65, len(runs)))
    bar_width = 0.6
    x_pos = np.arange(len(runs))

    # Training time (the preprocessing steps are not part of the comparison)
    ax = axes[0]
    for i, train in enumerate(train_times):
        ax.bar(i, train, width=bar_width, color=BLUE, edgecolor="white", linewidth=0.5)
        if train > 0:
            ax.annotate(f"{train:.1f}s", xy=(i, train), ha="center", va="bottom", fontsize=10,
                        fontweight="bold", color="black")
    max_train = max(train_times)
    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_title("Training Time", fontsize=13)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, max_train * 1.20 if max_train > 0 else 1)

    # PSNR
    ax = axes[1]
    for i, psnr in enumerate(psnrs):
        ax.bar(i, psnr, width=bar_width, color=colors[i], edgecolor="black", linewidth=0.5)
        if psnr > 0:
            ax.annotate(f"{psnr:.2f}", xy=(i, psnr), ha="center", va="bottom", fontsize=11, fontweight="bold")
    max_psnr = max(psnrs, default=0)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title("Quality (PSNR)", fontsize=13)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, max_psnr * 1.1 if max_psnr > 0 else 1)

    fig.suptitle(f"{dataset_name}: Summary\n({experiment.name})", fontsize=14, fontweight="bold")
    return save_figure(fig, output_dir / "summary.png", bbox_inches="tight")
