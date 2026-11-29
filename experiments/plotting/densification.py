"""Training-speed and densification plots (from training_speed.jsonl / densification_events.jsonl)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.model import DensificationData, Experiment
from experiments.plotting.style import save_figure, tab10


def _series(data: Optional[DensificationData]) -> Optional[dict]:
    """Plot series of a run: training_speed records if there are >= 2, else per-event records, else None."""
    if data is None:
        return None
    if len(data.training_speed) >= 2:
        records = data.training_speed
        return {
            "steps": [r.validation_step for r in records],
            "iter_per_sec": [r.iter_per_sec for r in records],
            "num_gaussians": [r.num_gaussians_end for r in records],
            "densify_events": [r.num_densify_events for r in records],
            "prune_events": [r.num_prune_events for r in records],
            "gaussian_delta": [r.total_gaussian_delta for r in records],
            "data_source": "training_speed",
        }
    if len(data.densification_events) >= 2:
        events = data.densification_events
        return {
            "steps": [e.step for e in events],
            "iter_per_sec": [0.0] * len(events),  # not available per event
            "num_gaussians": [e.num_gaussians_after for e in events],
            "densify_events": [1 if e.event_type == "densify" else 0 for e in events],
            "prune_events": [1 if e.event_type == "prune" else 0 for e in events],
            "gaussian_delta": [e.gaussian_delta for e in events],
            "data_source": "densification_events",
        }
    return None


def _representative_series(runs, require_speed: bool) -> list[tuple[str, dict]]:
    """(label, series) of the full run and of domain_0 of every split run."""
    out = []
    for run in runs:
        if run.is_decomposed:
            if not run.domains:
                continue
            label, data = f"{run.num_domains} domains (domain_0)", run.domains[0].densification_data
        else:
            label, data = "Full", run.full_densification_data
        series = _series(data)
        if series and len(series["steps"]) >= 2 and (not require_speed or series["data_source"] == "training_speed"):
            out.append((label, series))
    return out


def plot_training_speed_vs_gaussians(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """Training speed (iter/s) and Gaussian count over the training steps, one panel per representative run."""
    all_series = _representative_series(experiment.sorted_runs(dataset_name), require_speed=True)
    if not all_series:
        return None

    n = len(all_series)
    fig, axes = plt.subplots(n, 1, figsize=(14, 5 * n), sharex=True)
    if n == 1:
        axes = [axes]
    fig.suptitle(f"Training Speed vs Gaussian Count: {dataset_name}\n({experiment.name})", fontsize=14, fontweight="bold")

    for ax1, (label, series) in zip(axes, all_series):
        steps, iter_per_sec = series["steps"], series["iter_per_sec"]

        color1 = "tab:blue"
        ax1.set_ylabel("Iterations/sec", color=color1, fontsize=11)
        ax1.plot(steps, iter_per_sec, color=color1, linewidth=2, marker="o", markersize=4, label="iter/sec")
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_ylim(bottom=0)

        ax2 = ax1.twinx()
        color2 = "tab:green"
        ax2.set_ylabel("Gaussians (thousands)", color=color2, fontsize=11)
        ax2.plot(steps, [g / 1000.0 for g in series["num_gaussians"]], color=color2, linewidth=2, linestyle="--",
                 marker="s", markersize=4, label="# Gaussians")
        ax2.tick_params(axis="y", labelcolor=color2)
        ax2.set_ylim(bottom=0)

        ax1.set_title(f"{label}", fontsize=12)

        valid_speeds = [v for v in iter_per_sec if v > 0]
        if valid_speeds:
            avg_speed = sum(valid_speeds) / len(valid_speeds)
            ax1.axhline(y=avg_speed, color="orange", linestyle="--", linewidth=1.5, alpha=0.7)
            ax1.text(0.02, 0.95, f"Avg: {avg_speed:.1f} iter/s", transform=ax1.transAxes,
                     fontsize=9, va="top", color="orange", fontweight="bold")

    axes[-1].set_xlabel("Training Step", fontsize=11)
    return save_figure(fig, output_dir / "training_speed_gaussians.png", dpi=200)


def plot_densification_analysis(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """Training speed (densify/prune intervals marked) and model size over training, per representative run."""
    all_series = _representative_series(experiment.sorted_runs(dataset_name), require_speed=False)
    if not all_series:
        return None

    has_iter_data = any(series["data_source"] == "training_speed" for _, series in all_series)
    num_runs = len(all_series)
    rows_per_run = 2 if has_iter_data else 1
    fig, axes = plt.subplots(num_runs * rows_per_run, 1, figsize=(14, 5 * num_runs), sharex=True)
    axes = [axes] if num_runs * rows_per_run == 1 else list(axes)

    title_suffix = "" if has_iter_data else "\n(Note: iter/sec data not available for some runs)"
    fig.suptitle(f"Training Speed vs Densification: {dataset_name}\n({experiment.name}){title_suffix}",
                 fontsize=14, fontweight="bold")

    for run_idx, (label, series) in enumerate(all_series):
        steps, iter_per_sec = series["steps"], series["iter_per_sec"]
        num_gaussians, gaussian_delta = series["num_gaussians"], series["gaussian_delta"]

        if has_iter_data:
            ax = axes[run_idx * 2]
            if series["data_source"] == "training_speed" and any(v > 0 for v in iter_per_sec):
                ax.plot(steps, iter_per_sec, "b-", linewidth=2, marker="o", markersize=5, label="Training speed")
                ax.fill_between(steps, 0, iter_per_sec, color="blue", alpha=0.15)
                valid_speeds = [v for v in iter_per_sec if v > 0]
                avg_speed = sum(valid_speeds) / len(valid_speeds)
                ax.axhline(y=avg_speed, color="orange", linestyle="--", linewidth=2, label=f"Average: {avg_speed:.1f} iter/s")
            else:
                ax.text(0.5, 0.5, "Iterations/sec data not available\n(training_speed.jsonl is empty)",
                        transform=ax.transAxes, ha="center", va="center", fontsize=12, color="gray", style="italic")

            # densification (delta > 0) and pruning (delta < 0) intervals
            for step, delta in zip(steps, gaussian_delta):
                if delta > 0:
                    ax.axvline(x=step, color="green", alpha=0.3, linestyle="--", linewidth=1)
                elif delta < 0:
                    ax.axvline(x=step, color="red", alpha=0.3, linestyle="--", linewidth=1)

            ax.set_ylabel("Iterations/sec", fontsize=11)
            ax.set_title(f"{label}: Training Speed (green=densify, red=prune)", fontsize=11)
            ax.legend(loc="upper right", fontsize=9)
            ax.set_ylim(bottom=0)
            ax = axes[run_idx * 2 + 1]
        else:
            ax = axes[run_idx]

        num_gaussians_k = [n / 1000.0 for n in num_gaussians]
        ax.plot(steps, num_gaussians_k, "g-", linewidth=2, marker="s", markersize=5, label="Model size")
        ax.fill_between(steps, 0, num_gaussians_k, color="green", alpha=0.15)

        start_g, end_g = num_gaussians[0], num_gaussians[-1]
        change_pct = ((end_g - start_g) / start_g * 100) if start_g > 0 else 0
        total_densify = sum(1 for d in gaussian_delta if d > 0)
        total_prune = sum(1 for d in gaussian_delta if d < 0)
        stats_text = (f"Start: {start_g:,} → End: {end_g:,}\n"
                      f"Δ: {change_pct:+.1f}%\n"
                      f"Densify intervals: {total_densify}\n"
                      f"Prune intervals: {total_prune}")
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10, va="top", ha="left",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

        ax.set_ylabel("Gaussians (thousands)", fontsize=11)
        ax.set_title(f"{label}: Model Size Growth", fontsize=11)
        ax.legend(loc="upper right", fontsize=10)
        ax.set_ylim(bottom=0)

    axes[-1].set_xlabel("Training Step", fontsize=11)
    return save_figure(fig, output_dir / "densification_analysis.png", dpi=200)


def plot_densification_operations(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """Model size, cumulative densify/prune operations and net Gaussian change of one representative run."""
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None

    # first run with data: the full run, else domain_0 of the first split run
    series = label = None
    for run in runs:
        if not run.is_decomposed:
            s = _series(run.full_densification_data)
            if s and len(s["steps"]) >= 2:
                series, label = s, "Full (1 GPU)"
                break
    if series is None:
        for run in runs:
            if run.is_decomposed and run.domains:
                s = _series(run.domains[0].densification_data)
                if s and len(s["steps"]) >= 2:
                    series, label = s, f"{run.num_domains}d domain_0"
                    break
    if series is None:
        return None

    steps, num_gaussians, gaussian_delta = series["steps"], series["num_gaussians"], series["gaussian_delta"]
    cumulative_densify = list(np.cumsum(series["densify_events"]))
    cumulative_prune = list(np.cumsum(series["prune_events"]))

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(f"Densification & Pruning Analysis: {dataset_name} [{label}]\n({experiment.name})",
                 fontsize=14, fontweight="bold")

    # Model size
    ax = axes[0]
    num_gaussians_k = [n / 1000.0 for n in num_gaussians]
    ax.plot(steps, num_gaussians_k, "g-", linewidth=2, marker="o", markersize=4)
    ax.fill_between(steps, 0, num_gaussians_k, color="green", alpha=0.2)
    ax.set_ylabel("Gaussians (thousands)", fontsize=11)
    ax.set_title("Model Size Over Training", fontsize=12)
    ax.set_ylim(bottom=0)
    start_g, end_g = num_gaussians[0], num_gaussians[-1]
    change_pct = ((end_g - start_g) / start_g * 100) if start_g > 0 else 0
    ax.text(0.98, 0.95, f"Start: {start_g:,}\nEnd: {end_g:,}\nΔ: {change_pct:+.1f}%",
            transform=ax.transAxes, fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Cumulative operations
    ax = axes[1]
    ax.plot(steps, cumulative_densify, "b-", linewidth=2, marker="o", markersize=4, label="Cumulative densifications")
    ax.plot(steps, cumulative_prune, "r-", linewidth=2, marker="s", markersize=4, label="Cumulative prunes")
    ax.set_ylabel("Cumulative operations", fontsize=11)
    ax.set_title("Total Densification vs Pruning Operations Over Training", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.text(0.98, 0.95, f"Total densify: {cumulative_densify[-1]}\nTotal prune: {cumulative_prune[-1]}",
            transform=ax.transAxes, fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5))

    # Net change per interval
    ax = axes[2]
    bar_width = (max(steps) - min(steps)) / len(steps) * 0.8 if len(steps) > 1 else 50
    ax.bar(steps, gaussian_delta, width=bar_width, color=["blue" if d >= 0 else "red" for d in gaussian_delta], alpha=0.7)
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Training Step", fontsize=11)
    ax.set_ylabel("Net Gaussian Δ", fontsize=11)
    ax.set_title("Net Change in Gaussians per Interval (blue=added, red=removed)", fontsize=12)

    return save_figure(fig, output_dir / "densification_operations.png", dpi=200)


def plot_training_throughput(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """Training throughput (iterations/s) over the training steps for all runs and domains."""
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = tab10()
    has_data = False

    def has_speed(series):
        return series and len(series["steps"]) >= 2 and any(v > 0 for v in series["iter_per_sec"])

    color_idx = 0  # advances per domain of a split run, per full run
    for run in runs:
        if run.is_decomposed:
            for domain in run.domains:
                series = _series(domain.densification_data)
                if has_speed(series):
                    ax.plot(series["steps"], series["iter_per_sec"], color=colors[color_idx % len(colors)],
                            linestyle="--" if domain.domain_id > 0 else "-", linewidth=2, marker="o", markersize=4,
                            markevery=max(1, len(series["steps"]) // 12),
                            label=f"{run.num_domains}d domain_{domain.domain_id}", alpha=0.8)
                    has_data = True
                color_idx += 1
        else:
            series = _series(run.full_densification_data)
            if has_speed(series):
                ax.plot(series["steps"], series["iter_per_sec"], color=colors[color_idx % len(colors)], linestyle="-",
                        linewidth=2, marker="o", markersize=5, markevery=max(1, len(series["steps"]) // 12),
                        label="Full (1 GPU)", alpha=0.9)
                has_data = True
            color_idx += 1

    if not has_data:
        plt.close(fig)
        return None

    ax.set_xlabel("Training Step", fontsize=11)
    ax.set_ylabel("Iterations/sec", fontsize=11)
    ax.set_title(f"Training Throughput: {dataset_name}\n({experiment.name})", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(bottom=0)
    return save_figure(fig, output_dir / "training_throughput.png", dpi=200)
