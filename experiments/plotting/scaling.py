"""Scaling plots: one dataset across experiments that differ only in the node count.

Experiments whose names differ only in ``-<N>-nodes`` form a group; for every dataset present in all of them the
runs (full = 1 GPU, split = N domains) are compared on training time, quality, simulated early stopping
(patience 1) and time-to-PSNR-threshold.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.analysis import common
from experiments.plotting.model import Experiment
from experiments.plotting.style import BLUE, PSNR_AXIS_MAX, PURPLE, save_figure

PSNR_THRESHOLDS = [25, 30, 35, 40, 45]
THRESHOLD_COLORS = {25: "#e74c3c", 30: "#f39c12", 35: "#27ae60", 40: "#3498db", 45: "#9b59b6"}
XLABEL = "Dataset Configuration"


def group_experiments_by_base_name(experiments: list[Experiment]) -> dict[str, list[Experiment]]:
    """Group experiments by name without the node count; only groups with several node counts are kept,
    each sorted by node count."""
    groups: dict[str, list[tuple[int, Experiment]]] = {}
    for exp in experiments:
        base_name, num_nodes = common.split_nodes_suffix(exp.name)
        groups.setdefault(base_name, []).append((num_nodes, exp))
    return {base: [exp for _, exp in sorted(group, key=lambda g: g[0])]
            for base, group in groups.items() if len(group) > 1}


def _collect_points(experiments: list[Experiment], dataset_name: str) -> list[dict]:
    """One data point per run: training time, final quality and early-stopping / threshold results."""
    points = []
    for exp in experiments:
        for run in exp.dataset_runs.get(dataset_name, []):
            metrics = run.metrics
            interval = run.interval_metrics
            records = interval.records() if interval and interval.has_data() else []

            es_time, es_psnr = 0.0, 0.0
            if records:
                _, es_psnr, es_time, _ = common.simulate_early_stopping(records, patience=1)

            threshold_data = {}
            for thresh in PSNR_THRESHOLDS:
                t, p = common.first_reaching(records, thresh)
                threshold_data[f"time_to_psnr_{thresh}"] = t
                threshold_data[f"psnr_at_{thresh}"] = p

            if metrics:
                points.append({
                    "experiment": exp.name,
                    "num_gpus": run.num_domains if run.is_decomposed else 1,
                    "train_time": run.train_sec or 0.0,
                    "psnr": metrics.mean_psnr,
                    "es_time": es_time,
                    "es_psnr": es_psnr,
                    **threshold_data,
                })
    return points


def _style_axes(ax, x_pos, x_labels, *, fontsize, ylabel, title, title_fontsize, title_bold=False, ylim=None):
    ax.set_xlabel(XLABEL, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold" if title_bold else "normal")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, rotation=30, ha="right")
    if ylim is not None:
        ax.set_ylim(*ylim)


def _time_panel(ax, x_pos, times, x_labels, *, ylabel, title, fontsize, title_fontsize, title_bold):
    """Training-time bars labelled with the time in seconds."""
    ax.bar(x_pos, times, color=BLUE, edgecolor="white")
    for i, t in enumerate(times):
        if t > 0:
            ax.annotate(f"{t:.1f}s", (i, t), ha="center", va="bottom", fontsize=10, color="black")
    _style_axes(ax, x_pos, x_labels, fontsize=fontsize, ylabel=ylabel, title=title, title_fontsize=title_fontsize,
                title_bold=title_bold, ylim=(0, (max(times) if times else 1) * 1.15))


def _quality_panel(ax, x_pos, values, deltas, x_labels, *, ylabel, title, fontsize, title_fontsize, title_bold):
    """PSNR bars labelled with the value and, if ``deltas`` is given, the change relative to the baseline."""
    ax.bar(x_pos, values, color=PURPLE, alpha=0.8, edgecolor="black")
    for i, p in enumerate(values):
        if deltas is not None:
            text = f"{p:.2f} dB\n" + (f"({deltas[i]:+.2f})" if i > 0 else "(baseline)")
        else:
            text = f"{p:.2f}"
        ax.annotate(text, (i, p), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=10)
    _style_axes(ax, x_pos, x_labels, fontsize=fontsize, ylabel=ylabel, title=title, title_fontsize=title_fontsize,
                title_bold=title_bold, ylim=(0, PSNR_AXIS_MAX))


def _time_and_quality_figures(output_dir, dataset_name, tag, x_pos, x_labels, times, psnrs, baseline_psnr, titles) -> list[Path]:
    """The three standard figures (time, quality, summary) for one pair of series.

    ``tag`` is the file-name infix ("" or "_es"); ``titles`` = (time title, quality title, summary suptitle).
    """
    time_title, quality_title, suptitle = titles
    deltas = [p - baseline_psnr for p in psnrs]
    paths = []

    fig, ax = plt.subplots(figsize=(10, 6))
    _time_panel(ax, x_pos, times, x_labels, ylabel="Training Time (seconds)", title=f"{time_title}: {dataset_name}",
                fontsize=12, title_fontsize=14, title_bold=True)
    paths.append(save_figure(fig, output_dir / f"scaling_time{tag}_{dataset_name}.png", dpi=200))

    fig, ax = plt.subplots(figsize=(10, 6))
    _quality_panel(ax, x_pos, psnrs, deltas, x_labels, ylabel="PSNR (dB)", title=f"{quality_title}: {dataset_name}",
                   fontsize=12, title_fontsize=14, title_bold=True)
    paths.append(save_figure(fig, output_dir / f"scaling_quality{tag}_{dataset_name}.png", dpi=200))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{suptitle}: {dataset_name}", fontsize=16, fontweight="bold")
    _time_panel(axes[0], x_pos, times, x_labels, ylabel="Time (seconds)", title="Training Time", fontsize=11,
                title_fontsize=12, title_bold=False)
    _quality_panel(axes[1], x_pos, psnrs, None, x_labels, ylabel="PSNR (dB)", title="Quality (PSNR)", fontsize=11,
                   title_fontsize=12, title_bold=False)
    paths.append(save_figure(fig, output_dir / f"scaling_summary{tag}_{dataset_name}.png", dpi=200))
    return paths


def _threshold_plots(output_dir, dataset_name, data_points, gpu_counts, x_pos, x_labels) -> list[Path]:
    """Time-to-PSNR-threshold: combined bars, one figure per threshold, and the speedup versus 1 GPU."""
    paths = []
    n_thresholds = len(PSNR_THRESHOLDS)
    bar_width = 0.15
    x_base = np.arange(len(gpu_counts))

    # --- all thresholds together
    fig, ax = plt.subplots(figsize=(14, 7))
    for idx, thresh in enumerate(PSNR_THRESHOLDS):
        times = [d.get(f"time_to_psnr_{thresh}") or 0 for d in data_points]
        if not any(t > 0 for t in times):
            continue  # no configuration reached this threshold
        offset = (idx - (n_thresholds - 1) / 2) * bar_width
        ax.bar(x_base + offset, times, bar_width, label=f"PSNR ≥ {thresh} dB", color=THRESHOLD_COLORS[thresh],
               edgecolor="black", alpha=0.85)
        for i, t in enumerate(times):
            if t > 0:
                ax.annotate(f"{t:.1f}s", (x_base[i] + offset, t), ha="center", va="bottom", fontsize=8,
                            fontweight="bold", rotation=45)
            else:
                ax.annotate("N/R", (x_base[i] + offset, 1), ha="center", va="bottom", fontsize=7, color="gray")
    _style_axes(ax, x_base, x_labels, fontsize=12, ylabel="Time to Reach Threshold (seconds)",
                title=f"Time to Reach PSNR Thresholds: {dataset_name}", title_fontsize=14, title_bold=True)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(bottom=0)
    paths.append(save_figure(fig, output_dir / f"scaling_psnr_threshold_{dataset_name}.png", dpi=200))

    # --- one figure per threshold
    for thresh in PSNR_THRESHOLDS:
        times = [d.get(f"time_to_psnr_{thresh}") for d in data_points]
        if not any(t is not None and t > 0 for t in times):
            continue
        plot_times = [t if t is not None else 0 for t in times]
        reached = [t is not None and t > 0 for t in times]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x_pos, plot_times, color=[THRESHOLD_COLORS[thresh] if r else "#cccccc" for r in reached],
               edgecolor="black")
        for i, (t, ok) in enumerate(zip(plot_times, reached)):
            if ok:
                ax.annotate(f"{t:.1f}s", (i, t), ha="center", va="bottom", fontsize=10, fontweight="bold")
            else:
                ax.annotate("Not Reached", (i, max(plot_times) * 0.02 if any(plot_times) else 1), ha="center",
                            va="bottom", fontsize=9, color="gray")
        _style_axes(ax, x_pos, x_labels, fontsize=12, ylabel="Training Time (seconds)",
                    title=f"Time to Reach PSNR ≥ {thresh} dB: {dataset_name}", title_fontsize=14, title_bold=True,
                    ylim=(0, (max(plot_times) if any(plot_times) else 1) * 1.15))
        paths.append(save_figure(fig, output_dir / f"scaling_psnr_{thresh}_{dataset_name}.png", dpi=200))

    # --- speedup relative to the 1-GPU run, per threshold
    fig, ax = plt.subplots(figsize=(14, 7))
    for idx, thresh in enumerate(PSNR_THRESHOLDS):
        times = [d.get(f"time_to_psnr_{thresh}") for d in data_points]
        baseline = next((d.get(f"time_to_psnr_{thresh}") for d in data_points if d["num_gpus"] == 1), None)
        if baseline is None or baseline <= 0:
            continue
        speedups = [baseline / t if t is not None and t > 0 else 0 for t in times]
        if any(s > 0 for s in speedups):
            offset = (idx - (n_thresholds - 1) / 2) * bar_width
            ax.bar(x_base + offset, speedups, bar_width, label=f"PSNR ≥ {thresh} dB",
                   color=THRESHOLD_COLORS[thresh], edgecolor="black", alpha=0.85)
            for i, s in enumerate(speedups):
                if s > 0:
                    ax.annotate(f"{s:.2f}x", (x_base[i] + offset, s), ha="center", va="bottom", fontsize=8,
                                fontweight="bold", rotation=45)
    ax.plot(x_base, list(gpu_counts), "k--", linewidth=2, label="Ideal Scaling", marker="o", markersize=6)
    _style_axes(ax, x_base, x_labels, fontsize=12, ylabel="Speedup (relative to Full/1 GPU)",
                title=f"Speedup to Reach PSNR Thresholds: {dataset_name}", title_fontsize=14, title_bold=True)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_ylim(bottom=0)
    paths.append(save_figure(fig, output_dir / f"scaling_psnr_speedup_{dataset_name}.png", dpi=200))
    return paths


def _line_plots(output_dir, dataset_name, x_pos, x_labels, times, psnrs, deltas) -> list[Path]:
    """Line / bar+line variants of the time and quality figures."""
    paths = []
    grid = dict(alpha=0.3, linestyle="--")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_pos, times, marker="o", markersize=10, linewidth=2, color=BLUE, markeredgecolor="white", markeredgewidth=2)
    for i, t in enumerate(times):
        if t > 0:
            ax.annotate(f"{t:.1f}s", (i, t), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10,
                        fontweight="bold")
    _style_axes(ax, x_pos, x_labels, fontsize=12, ylabel="Training Time (seconds)",
                title=f"Training Time (Line): {dataset_name}", title_fontsize=14, title_bold=True,
                ylim=(0, max(times) * 1.2 if times else 1))
    ax.grid(True, **grid)
    paths.append(save_figure(fig, output_dir / f"scaling_time_line_{dataset_name}.png", dpi=200))

    fig, ax = plt.subplots(figsize=(10, 6))
    _barline_time(ax, x_pos, times, marker_size=8)
    _style_axes(ax, x_pos, x_labels, fontsize=12, ylabel="Training Time (seconds)",
                title=f"Training Time: {dataset_name}", title_fontsize=14, title_bold=True,
                ylim=(0, max(times) * 1.2 if times else 1))
    paths.append(save_figure(fig, output_dir / f"scaling_time_barline_{dataset_name}.png", dpi=200))

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x_pos, psnrs, marker="s", markersize=10, linewidth=2, color=PURPLE, markeredgecolor="white", markeredgewidth=2)
    for i, (p, delta) in enumerate(zip(psnrs, deltas)):
        delta_str = f"({delta:+.2f})" if i > 0 else "(baseline)"
        ax.annotate(f"{p:.2f} dB\n{delta_str}", (i, p), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    _style_axes(ax, x_pos, x_labels, fontsize=12, ylabel="PSNR (dB)",
                title=f"Quality vs Dataset Configuration (Line): {dataset_name}", title_fontsize=14, title_bold=True,
                ylim=(0, PSNR_AXIS_MAX))
    ax.grid(True, **grid)
    paths.append(save_figure(fig, output_dir / f"scaling_quality_line_{dataset_name}.png", dpi=200))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Scaling Analysis (Line): {dataset_name}", fontsize=16, fontweight="bold")
    ax = axes[0]
    _barline_time(ax, x_pos, times, marker_size=8)
    _style_axes(ax, x_pos, x_labels, fontsize=11, ylabel="Time (seconds)", title="Training Time", title_fontsize=12,
                ylim=(0, max(times) * 1.2 if times else 1))
    ax = axes[1]
    ax.plot(x_pos, psnrs, marker="s", markersize=10, linewidth=2, color=PURPLE, markeredgecolor="white", markeredgewidth=2)
    for i, p in enumerate(psnrs):
        ax.annotate(f"{p:.2f}", (i, p), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10,
                    fontweight="bold")
    _style_axes(ax, x_pos, x_labels, fontsize=11, ylabel="PSNR (dB)", title="Quality (PSNR)", title_fontsize=12,
                ylim=(0, PSNR_AXIS_MAX))
    ax.grid(True, **grid)
    paths.append(save_figure(fig, output_dir / f"scaling_summary_line_{dataset_name}.png", dpi=200))
    return paths


def _barline_time(ax, x_pos, times, marker_size):
    """Translucent time bars with a line through the tops, labelled in seconds."""
    ax.bar(x_pos, times, color=BLUE, edgecolor="white", alpha=0.7)
    ax.plot(x_pos, times, marker="o", markersize=marker_size, linewidth=2.5, color="#2c3e50",
            markeredgecolor="white", markeredgewidth=2, zorder=5)
    for i, t in enumerate(times):
        if t > 0:
            ax.annotate(f"{t:.1f}s", (i, t), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=10,
                        fontweight="bold")


def plot_scaling_comparison(experiments: list[Experiment], output_dir: Path, dataset_name: str) -> list[Path]:
    """All scaling figures of one dataset across experiments (node counts); returns the written files."""
    data_points = sorted(_collect_points(experiments, dataset_name), key=lambda d: d["num_gpus"])
    if not data_points:
        return []

    baseline = next((d for d in data_points if d["num_gpus"] == 1), data_points[0])
    gpu_counts = [d["num_gpus"] for d in data_points]
    x_labels = ["Full" if g == 1 else f"{g} Domains" for g in gpu_counts]
    x_pos = list(range(len(gpu_counts)))
    times = [d["train_time"] for d in data_points]
    psnrs = [d["psnr"] for d in data_points]

    paths = _time_and_quality_figures(
        output_dir, dataset_name, "", x_pos, x_labels, times, psnrs, baseline["psnr"],
        ("Training Time", "Quality vs Dataset Configuration", "Scaling Analysis"))

    # simulated early stopping (patience 1), only if the interval metrics yielded anything
    es_times = [d["es_time"] for d in data_points]
    es_psnrs = [d["es_psnr"] for d in data_points]
    if any(t > 0 for t in es_times) and any(p > 0 for p in es_psnrs):
        paths += _time_and_quality_figures(
            output_dir, dataset_name, "_es", x_pos, x_labels, es_times, es_psnrs, baseline["es_psnr"],
            ("Training Time (Early Stopping, Patience=1)", "Quality (Early Stopping, Patience=1)",
             "Scaling Analysis (Early Stopping, Patience=1)"))

    if any(d.get(f"time_to_psnr_{t}") is not None for d in data_points for t in PSNR_THRESHOLDS):
        paths += _threshold_plots(output_dir, dataset_name, data_points, gpu_counts, x_pos, x_labels)

    paths += _line_plots(output_dir, dataset_name, x_pos, x_labels, times, psnrs, [p - baseline["psnr"] for p in psnrs])
    return paths


def generate_scaling_plots(experiments: list[Experiment], output_dir: Path) -> list[Path]:
    """Node-scaling plots for every group of experiments that differ only in the node count."""
    output_files: list[Path] = []
    exp_groups = group_experiments_by_base_name(experiments)
    if not exp_groups:
        print("\n  No node scaling groups found (experiments with different -N-nodes suffixes)")
        return output_files

    print("\n  Node scaling comparisons:")
    for base_name, exp_list in exp_groups.items():
        print(f"    Scaling group: {base_name} ({len(exp_list)} node configurations)")
        scaling_dir = output_dir / "scaling" / "node_scaling"
        scaling_dir.mkdir(parents=True, exist_ok=True)

        common_datasets = set(exp_list[0].dataset_runs)
        for exp in exp_list[1:]:
            common_datasets &= set(exp.dataset_runs)

        for dataset_name in sorted(common_datasets):
            print(f"      Dataset: {dataset_name}")
            paths = plot_scaling_comparison(exp_list, scaling_dir, dataset_name)
            output_files.extend(paths)
            for p in paths:
                print(f"        Generated: {p.name}")
    return output_files
