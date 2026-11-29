"""Time-series plots: one dataset over its timesteps (<base>-T0, <base>-T1, ...), warm-started or not."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.analysis import common
from experiments.plotting.model import DatasetRun, Experiment, TimeSeriesGroup, TimestepRun
from experiments.plotting.style import save_figure

THRESHOLDS = [25.0, 30.0, 35.0, 40.0]  # PSNR thresholds of the early-stopping plots (dB)
SAVE = dict(dpi=150, bbox_inches="tight")
GRID = dict(alpha=0.3)


# ----------------------------------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------------------------------


def is_timeseries_dataset(name: str) -> bool:
    return common.parse_dataset_name(name).timestep is not None


def discover_timeseries_groups(experiment: Experiment) -> dict[str, TimeSeriesGroup]:
    """Group the time-series datasets of an experiment, one group per decomposition level.

    Group names are the series name plus the domain count for split runs: ``jht`` (full), ``jht-2``, ``jht-4``.
    """
    groups: dict[str, TimeSeriesGroup] = {}
    for dataset_name, runs in experiment.dataset_runs.items():
        ds = common.parse_dataset_name(dataset_name)
        if ds.timestep is None:
            continue
        base_name = ds.series_name

        runs_by_domains: dict[int, DatasetRun] = {}
        for run in runs:
            runs_by_domains[run.num_domains if run.is_decomposed else 1] = run

        for num_domains, run in runs_by_domains.items():
            group_name = base_name if num_domains == 1 else f"{base_name}-{num_domains}"
            group = groups.setdefault(group_name, TimeSeriesGroup(base_name=group_name))

            # warm-start PLY recorded in the training marker (domain_0's for split runs)
            marker_file = run.run_path / ("domain_0" if run.is_decomposed else "") / ".training_complete"
            warm_start_ply = None
            if marker_file.exists():
                try:
                    warm_start_ply = json.loads(marker_file.read_text()).get("warm_start_ply")
                except (json.JSONDecodeError, OSError):
                    pass

            group.timesteps.append(TimestepRun(timestep=ds.timestep, dataset_name=dataset_name, base_name=base_name,
                                               dataset_run=run, warm_start_ply=warm_start_ply))

    for group in groups.values():
        group.timesteps.sort(key=lambda ts: ts.timestep)
    return groups


def compute_timeseries_early_stopping(ts_group: TimeSeriesGroup, thresholds: list[float]) -> dict[float, list[tuple[int, float, float]]]:
    """For each PSNR threshold: ``[(timestep, time_sec, psnr), ...]`` of the timesteps that reach it."""
    results = {t: [] for t in thresholds}
    for ts in ts_group.timesteps:
        interval = ts.dataset_run.interval_metrics if ts.dataset_run else None
        if not interval:
            continue
        records = interval.records()
        for threshold in thresholds:
            time_sec, psnr = common.first_reaching(records, threshold)
            if time_sec is not None:
                results[threshold].append((ts.timestep, time_sec, psnr))
    return results


def _runs(ts_group: TimeSeriesGroup):
    """(timestep entry, run) for the timesteps that have a run."""
    return [(ts, ts.dataset_run) for ts in ts_group.timesteps if ts.dataset_run is not None]


def _train_minutes(ts_group: TimeSeriesGroup) -> dict[int, float]:
    """Training time in minutes per timestep (timesteps without timing data are left out)."""
    return {ts.timestep: run.train_sec / 60.0 for ts, run in _runs(ts_group) if run.train_sec is not None}


# ----------------------------------------------------------------------------------------------
# Single time series
# ----------------------------------------------------------------------------------------------


def plot_timeseries_psnr_over_timesteps(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path) -> Optional[Path]:
    """Final PSNR (with its standard deviation over the views) per timestep."""
    if len(ts_group.timesteps) < 2:
        return None
    rows = [(ts.timestep, run.metrics) for ts, run in _runs(ts_group) if run.metrics]
    if len(rows) < 2:
        return None
    timesteps = [t for t, _ in rows]
    psnrs = [m.mean_psnr for _, m in rows]
    stds = [m.std_psnr for _, m in rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.errorbar(timesteps, psnrs, yerr=stds, marker="o", capsize=4, linewidth=2, markersize=8,
                color="#2ecc71", ecolor="#27ae60")
    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title(f"Final PSNR per Timestep - {ts_group.base_name}\n{experiment_name}", fontsize=13)
    ax.set_xticks(timesteps)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    for t, p, s in zip(timesteps, psnrs, stds):
        ax.annotate(f"{p:.1f}", (t, p + s + 0.3), ha="center", fontsize=9)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_psnr_over_timesteps.png", **SAVE)


def plot_timeseries_training_time(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path) -> Optional[Path]:
    """Training time per timestep (bars) with the cumulative time on a second axis."""
    if len(ts_group.timesteps) < 2:
        return None
    minutes = _train_minutes(ts_group)
    # keep the timestep order of the group
    timesteps = [ts.timestep for ts, _ in _runs(ts_group) if ts.timestep in minutes]
    times_min = [minutes[t] for t in timesteps]
    if len(timesteps) < 2:
        return None

    fig, ax1 = plt.subplots(figsize=(10, 6))
    bars = ax1.bar(timesteps, times_min, color="#3498db", edgecolor="white", linewidth=0.5, alpha=0.8)
    ax1.set_xlabel("Timestep", fontsize=12)
    ax1.set_ylabel("Training Time (minutes)", fontsize=12, color="#3498db")
    ax1.tick_params(axis="y", labelcolor="#3498db")
    ax1.set_xticks(timesteps)
    for bar, t in zip(bars, times_min):
        ax1.annotate(f"{t:.1f}m", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom",
                     fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(timesteps, np.cumsum(times_min), "r--", marker="s", linewidth=2, markersize=6)
    ax2.set_ylabel("Cumulative Time (minutes)", fontsize=12, color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)
    ax1.set_title(f"Training Time per Timestep - {ts_group.base_name}\n{experiment_name}", fontsize=13)
    ax1.grid(True, axis="y", **GRID)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_training_time.png", **SAVE)


def plot_timeseries_psnr_vs_time_curves(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path) -> Optional[Path]:
    """PSNR convergence curve of every timestep (interval / composited metrics)."""
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(ts_group.timesteps)))
    has_data = False
    for i, ts in enumerate(ts_group.timesteps):
        interval = ts.dataset_run.interval_metrics if ts.dataset_run else None
        if not interval or not interval.wall_times:
            continue
        label = f"T{ts.timestep}" + (" (warm-start)" if ts.warm_start_ply else "")
        ax.plot(np.array(interval.wall_times) / 60.0, np.array(interval.psnr), color=colors[i], label=label, linewidth=2)
        has_data = True
    if not has_data:
        plt.close(fig)
        return None

    ax.set_xlabel("Training Time (minutes)", fontsize=12)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title(f"PSNR Convergence Curves - {ts_group.base_name}\n{experiment_name}", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_psnr_vs_time_curves.png", **SAVE)


def _threshold_bars(ax, ts_group, thresholds, timesteps, results, full_times, colors):
    """Grouped bars: time to reach each threshold per timestep, plus the full training time."""
    x = np.arange(len(timesteps))
    width = 0.15
    for i, threshold in enumerate(thresholds):
        reached = {t: sec for t, sec, _ in results[threshold]}
        # a timestep that never reaches the threshold counts with its full training time
        times = [reached[t] / 60.0 if t in reached else full_times.get(t, 0) for t in timesteps]
        ax.bar(x + (i - len(thresholds) / 2 + 0.5) * width, times, width, label=f"≥{int(threshold)}", color=colors[i])
    ax.bar(x + (len(thresholds) - len(thresholds) / 2 + 0.5) * width, [full_times.get(t, 0) for t in timesteps], width,
           label="Full", color="gray", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}" for t in timesteps])


def plot_timeseries_early_stopping_thresholds(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path,
                                              thresholds: Optional[list[float]] = None) -> Optional[Path]:
    """Time to reach each PSNR threshold per timestep, and the total time per stopping criterion."""
    thresholds = thresholds or THRESHOLDS
    results = compute_timeseries_early_stopping(ts_group, thresholds)
    if not any(results.values()):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    full_times = _train_minutes(ts_group)
    timesteps = sorted({ts.timestep for ts in ts_group.timesteps if ts.timestep in full_times})
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(thresholds)))

    _threshold_bars(ax1, ts_group, thresholds, timesteps, results, full_times, colors)
    ax1.set_xlabel("Timestep", fontsize=12)
    ax1.set_ylabel("Time (minutes)", fontsize=12)
    ax1.set_title(f"Time to Reach PSNR Threshold\n{ts_group.base_name}", fontsize=13)
    ax1.legend(fontsize=9)
    ax1.set_ylim(bottom=0)
    ax1.grid(True, axis="y", **GRID)

    # total time per stopping criterion (only criteria that every timestep reaches) versus full training
    total_full_time = sum(full_times.values())
    totals, labels, bar_colors = [], [], []
    for i, threshold in enumerate(thresholds):
        data = results[threshold]
        if len(data) == len(timesteps):
            totals.append(sum(d[1] for d in data) / 60.0)
            labels.append(f"PSNR ≥ {int(threshold)}")
            bar_colors.append(colors[i])
    totals.append(total_full_time)
    labels.append("Full Training")
    bar_colors.append("gray")

    bars = ax2.bar(labels, totals, color=bar_colors)
    ax2.set_ylabel("Total Time (minutes)", fontsize=12)
    ax2.set_title(f"Total Training Time by Stopping Criterion\n{ts_group.base_name}", fontsize=13)
    ax2.tick_params(axis="x", rotation=30)
    ax2.set_ylim(bottom=0)
    ax2.grid(True, axis="y", **GRID)
    for bar, val in zip(bars, totals):
        if val < total_full_time:
            savings = (total_full_time - val) / total_full_time * 100
            text = f"{val:.1f}m\n(-{savings:.0f}%)"
        else:
            text = f"{val:.1f}m"
        ax2.annotate(text, xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"{experiment_name}", fontsize=11, y=0.98)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_early_stopping_thresholds.png", **SAVE)


def plot_timeseries_time_vs_psnr_tradeoff(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path,
                                          thresholds: Optional[list[float]] = None) -> Optional[Path]:
    """Time versus PSNR at each early-stopping threshold (and at the end of training) for every timestep."""
    thresholds = thresholds or THRESHOLDS
    results = compute_timeseries_early_stopping(ts_group, thresholds)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(ts_group.timesteps)))
    has_data = False
    for i, ts in enumerate(ts_group.timesteps):
        run = ts.dataset_run
        if run is None:
            continue
        times, psnrs = [], []
        for threshold in thresholds:
            for t, sec, psnr in results[threshold]:
                if t == ts.timestep:
                    times.append(sec / 60.0)
                    psnrs.append(psnr)
                    break
        if run.train_sec is not None and run.metrics is not None:  # the end of training
            times.append(run.train_sec / 60.0)
            psnrs.append(run.metrics.mean_psnr)
        if times:
            ax.plot(times, psnrs, marker="o", color=colors[i], label=f"T{ts.timestep}", linewidth=2, markersize=6)
            has_data = True
    if not has_data:
        plt.close(fig)
        return None

    for threshold in thresholds:
        ax.axhline(y=threshold, color="gray", linestyle=":", alpha=0.5)
        ax.text(ax.get_xlim()[1] * 0.98, threshold + 0.3, f"{int(threshold)}", ha="right", va="bottom", fontsize=9,
                color="gray")

    ax.set_xlabel("Training Time (minutes)", fontsize=12)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title(f"Early Stopping Trade-off: Time vs PSNR\n{ts_group.base_name} - {experiment_name}", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_time_vs_psnr_tradeoff.png", **SAVE)


def plot_timeseries_summary(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path,
                            thresholds: Optional[list[float]] = None) -> Optional[Path]:
    """2x2 overview: PSNR per timestep, training time, convergence curves, time to threshold."""
    thresholds = thresholds or THRESHOLDS
    if len(ts_group.timesteps) < 2:
        return None

    timesteps, psnrs, stds, times_min = [], [], [], []
    for ts, run in _runs(ts_group):
        timesteps.append(ts.timestep)
        metrics = run.metrics
        psnrs.append(metrics.mean_psnr if metrics else 0)
        stds.append(metrics.std_psnr if metrics else 0)
        times_min.append((run.train_sec or 0.0) / 60.0)
    if len(timesteps) < 2:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    ax.errorbar(timesteps, psnrs, yerr=stds, marker="o", capsize=4, linewidth=2, markersize=8,
                color="#2ecc71", ecolor="#27ae60")
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title("Final PSNR per Timestep", fontsize=12)
    ax.set_xticks(timesteps)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)

    ax = axes[0, 1]
    ax.bar(timesteps, times_min, color="#3498db", alpha=0.8)
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Training Time (min)", fontsize=11, color="#3498db")
    ax.tick_params(axis="y", labelcolor="#3498db")
    ax.set_xticks(timesteps)
    ax.set_title("Training Time per Timestep", fontsize=12)
    ax.grid(True, axis="y", **GRID)
    ax2 = ax.twinx()
    ax2.plot(timesteps, np.cumsum(times_min), "r--", marker="s", linewidth=2, markersize=6)
    ax2.set_ylabel("Cumulative (min)", fontsize=11, color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)

    ax = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(ts_group.timesteps)))
    for i, ts in enumerate(ts_group.timesteps):
        interval = ts.dataset_run.interval_metrics if ts.dataset_run else None
        if interval and interval.wall_times:
            ax.plot(np.array(interval.wall_times) / 60.0, interval.psnr, color=colors[i], label=f"T{ts.timestep}",
                    linewidth=1.5)
    ax.set_xlabel("Training Time (min)", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title("PSNR Convergence Curves", fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    for threshold in thresholds:
        ax.axhline(y=threshold, color="gray", linestyle=":", alpha=0.4)

    ax = axes[1, 1]
    results = compute_timeseries_early_stopping(ts_group, thresholds)
    full_times = _train_minutes(ts_group)
    _threshold_bars(ax, ts_group, thresholds, timesteps, results, full_times,
                    plt.cm.plasma(np.linspace(0.2, 0.8, len(thresholds))))
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Time (min)", fontsize=11)
    ax.set_title("Time to Reach PSNR Threshold", fontsize=12)
    ax.legend(fontsize=8, ncol=2)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", **GRID)

    fig.suptitle(f"Time-Series Analysis: {ts_group.base_name}\n{experiment_name}", fontsize=14, y=1.02)
    return save_figure(fig, output_dir / f"{ts_group.base_name}_timeseries_summary.png", **SAVE)


def generate_timeseries_report(ts_group: TimeSeriesGroup, experiment_name: str, output_dir: Path,
                               thresholds: Optional[list[float]] = None) -> Optional[Path]:
    """Text report: per-timestep summary, early-stopping savings and the effect of warm starting."""
    thresholds = thresholds or THRESHOLDS
    if len(ts_group.timesteps) < 2:
        return None
    results = compute_timeseries_early_stopping(ts_group, thresholds)

    lines = ["=" * 70,
             f"Time-Series Analysis Report: {ts_group.base_name}",
             f"Experiment: {experiment_name}",
             "=" * 70, "",
             "Per-Timestep Summary:", "-" * 70,
             f"{'Timestep':<12} {'Train (min)':<14} {'PSNR (dB)':<12} {'SSIM':<10} {'Warm-Start'}",
             "-" * 70]

    total_time = 0.0
    psnr_list = []
    for ts, run in _runs(ts_group):
        train_min = psnr = ssim = 0.0
        if run.train_sec is not None:
            train_min = run.train_sec / 60.0
            total_time += train_min
        if run.metrics:
            psnr, ssim = run.metrics.mean_psnr, run.metrics.mean_ssim
            psnr_list.append(psnr)
        ws = "Yes" if ts.warm_start_ply else "No"
        lines.append(f"T{ts.timestep:<11} {train_min:>12.2f}   {psnr:>10.2f}   {ssim:>8.4f}   {ws}")

    lines.append("-" * 70)
    avg_psnr = np.mean(psnr_list) if psnr_list else 0.0
    lines += [f"{'Total/Avg':<12} {total_time:>12.2f}   {avg_psnr:>10.2f}", "",
              "Early Stopping Analysis:", "-" * 70]

    num_timesteps = len(_runs(ts_group))
    for threshold in thresholds:
        data = results[threshold]
        if len(data) == num_timesteps:
            total_threshold_time = sum(d[1] for d in data) / 60.0
            savings = (total_time - total_threshold_time) / total_time * 100 if total_time > 0 else 0
            lines.append(f"PSNR ≥ {threshold:>2.0f}: Total = {total_threshold_time:>6.2f} min (saves {savings:>5.1f}%)")
        else:
            lines.append(f"PSNR ≥ {threshold:>2.0f}: Only {len(data)}/{num_timesteps} timesteps reached threshold")
    lines += [f"Full training: Total = {total_time:>6.2f} min", "",
              "Warm-Start Impact (Initial PSNR at First Checkpoint):", "-" * 70]

    first_psnr_t0 = None
    for ts, run in _runs(ts_group):
        interval = run.interval_metrics
        if not interval or not interval.psnr:
            continue
        first_psnr = interval.psnr[0]
        if ts.timestep == 0 or first_psnr_t0 is None:
            first_psnr_t0 = first_psnr
            lines.append(f"T{ts.timestep}: Starting PSNR = {first_psnr:.2f} dB (baseline)")
        else:
            lines.append(f"T{ts.timestep}: Starting PSNR = {first_psnr:.2f} dB ({first_psnr - first_psnr_t0:+.2f} dB from warm-start)")
    lines += ["", "=" * 70]

    output_path = output_dir / f"{ts_group.base_name}_timeseries_report.txt"
    output_path.write_text("\n".join(lines))
    return output_path


# ----------------------------------------------------------------------------------------------
# Decomposition levels of one series (jht, jht-2, jht-4, ...)
# ----------------------------------------------------------------------------------------------


def group_ts_groups_by_decomposition(ts_groups: dict[str, TimeSeriesGroup]) -> dict[str, dict[int, TimeSeriesGroup]]:
    """``{series: {num_domains: group}}``, only for series present at two or more decomposition levels."""
    result: dict[str, dict[int, TimeSeriesGroup]] = {}
    for group_name, ts_group in ts_groups.items():
        ds = common.parse_dataset_name(group_name)
        result.setdefault(ds.name, {})[ds.num_domains] = ts_group
    return {k: v for k, v in result.items() if len(v) >= 2}


def _metrics_by_timestep(ts_group: TimeSeriesGroup):
    return [(ts.timestep, run.metrics) for ts, run in _runs(ts_group) if run.metrics]


def _train_sec_by_timestep(ts_group: TimeSeriesGroup):
    return [(ts.timestep, run.train_sec) for ts, run in _runs(ts_group) if run.train_sec is not None]


def _level_label(num_domains: int) -> str:
    return "Full (1 domain)" if num_domains == 1 else f"{num_domains} domains"


def _timestep_lines(ax, decomp_groups, colors, get_rows, draw, min_rows=2):
    """One line per decomposition level over the timesteps; returns whether anything was drawn."""
    has_data = False
    for (num_domains, ts_group), color in zip(sorted(decomp_groups.items()), colors):
        rows = get_rows(ts_group)
        if len(rows) < min_rows:
            continue
        draw(ax, [t for t, _ in rows], [v for _, v in rows], _level_label(num_domains), color)
        has_data = True
    return has_data


def _draw_psnr(markersize, capsize):
    def draw(ax, timesteps, metrics, label, color):
        ax.errorbar(timesteps, [m.mean_psnr for m in metrics], yerr=[m.std_psnr for m in metrics], marker="o",
                    capsize=capsize, linewidth=2, markersize=markersize, label=label, color=color)
    return draw


def _draw_minutes(markersize):
    def draw(ax, timesteps, seconds, label, color):
        ax.plot(timesteps, [s / 60.0 for s in seconds], marker="s", linewidth=2, markersize=markersize, label=label, color=color)
    return draw


def _bar_value_labels(ax, bars, values, fmt, fontsize):
    for bar, v in zip(bars, values):
        if v > 0:
            ax.annotate(f"{v:{fmt}}", xy=(bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom",
                        fontsize=fontsize, fontweight="bold")


def _time_bar_labels(ax, bars, totals, sorted_domains, fontsize, require_positive):
    """Total-time labels; split levels also show the speedup over the first (smallest) level."""
    baseline = totals[0] if totals[0] > 0 else None
    for bar, v, d in zip(bars, totals, sorted_domains):
        bx = bar.get_x() + bar.get_width() / 2
        if baseline and d != sorted_domains[0] and (v > 0 or not require_positive):
            speedup = baseline / v if v > 0 else 0
            ax.annotate(f"{v:.1f}m\n({speedup:.2f}×)", xy=(bx, v), ha="center", va="bottom", fontsize=fontsize,
                        fontweight="bold")
        else:
            ax.annotate(f"{v:.1f}m", xy=(bx, v), ha="center", va="bottom", fontsize=fontsize, fontweight="bold")


def plot_ts_decomp_psnr_over_timesteps(true_base, decomp_groups, experiment_name, output_dir) -> Optional[Path]:
    """Final PSNR per timestep, one line per decomposition level."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(decomp_groups)))
    if not _timestep_lines(ax, decomp_groups, colors, _metrics_by_timestep, _draw_psnr(7, 4)):
        plt.close(fig)
        return None
    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("PSNR (dB)", fontsize=12)
    ax.set_title(f"PSNR per Timestep by Decomposition Level\n{true_base} — {experiment_name}", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    return save_figure(fig, output_dir / f"{true_base}_decomp_psnr_over_timesteps.png", **SAVE)


def plot_ts_decomp_training_time_over_timesteps(true_base, decomp_groups, experiment_name, output_dir) -> Optional[Path]:
    """Training time per timestep, one line per decomposition level."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(decomp_groups)))
    if not _timestep_lines(ax, decomp_groups, colors, _train_sec_by_timestep, _draw_minutes(7)):
        plt.close(fig)
        return None
    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Training Time (minutes)", fontsize=12)
    ax.set_title(f"Training Time per Timestep by Decomposition Level\n{true_base} — {experiment_name}", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)
    return save_figure(fig, output_dir / f"{true_base}_decomp_training_time_over_timesteps.png", **SAVE)


def _mean_metric(ts_group, attr):
    rows = _metrics_by_timestep(ts_group)
    return float(np.mean([getattr(m, attr) for _, m in rows])) if rows else 0.0


def plot_ts_decomp_quality_comparison(true_base, decomp_groups, experiment_name, output_dir) -> Optional[Path]:
    """Average PSNR / SSIM / LPIPS over the timesteps, one bar per decomposition level."""
    sorted_domains = sorted(decomp_groups)
    labels = [_level_label(d) for d in sorted_domains]
    series = [[_mean_metric(decomp_groups[d], attr) for d in sorted_domains] for attr in ("mean_psnr", "mean_ssim", "mean_lpips")]
    if all(v == 0 for v in series[0]):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = plt.cm.Purples(np.linspace(0.4, 0.75, len(sorted_domains)))
    x = np.arange(len(labels))
    for ax, values, ylabel, name, better in zip(axes, series, ["PSNR (dB)", "SSIM", "LPIPS"],
                                                ["PSNR", "SSIM", "LPIPS"], ["↑", "↑", "↓"]):
        bars = ax.bar(x, values, 0.55, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, rotation=15, ha="right")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(f"{name} ({better} better)", fontsize=12)
        ax.set_ylim(bottom=0)
        ax.grid(True, axis="y", **GRID)
        _bar_value_labels(ax, bars, values, ".2f" if ylabel == "PSNR (dB)" else ".4f", 10)
    fig.suptitle(f"Quality by Decomposition Level: {true_base}\n{experiment_name}", fontsize=13)
    return save_figure(fig, output_dir / f"{true_base}_decomp_quality_comparison.png", **SAVE)


def plot_ts_decomp_timing_comparison(true_base, decomp_groups, experiment_name, output_dir) -> Optional[Path]:
    """Total training time over all timesteps per decomposition level, with the speedup."""
    sorted_domains = sorted(decomp_groups)
    labels = [_level_label(d) for d in sorted_domains]
    totals = [sum(s for _, s in _train_sec_by_timestep(decomp_groups[d])) / 60.0 for d in sorted_domains]
    if all(t == 0 for t in totals):
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.Blues(np.linspace(0.4, 0.75, len(sorted_domains)))
    x = np.arange(len(labels))
    bars = ax.bar(x, totals, 0.55, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Total Training Time (minutes)", fontsize=12)
    ax.set_title(f"Total Training Time by Decomposition Level\n{true_base} — {experiment_name}", fontsize=13)
    ax.set_ylim(bottom=0, top=max(totals) * 1.2)
    ax.grid(True, axis="y", **GRID)
    _time_bar_labels(ax, bars, totals, sorted_domains, fontsize=10, require_positive=False)
    return save_figure(fig, output_dir / f"{true_base}_decomp_timing_comparison.png", **SAVE)


def plot_ts_decomp_summary(true_base, decomp_groups, experiment_name, output_dir) -> Optional[Path]:
    """2x2 comparison of the decomposition levels: PSNR / time per timestep, average PSNR, total time."""
    if len(decomp_groups) < 2:
        return None
    sorted_domains = sorted(decomp_groups)
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(sorted_domains)))
    labels = [_level_label(d) for d in sorted_domains]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    has_psnr = _timestep_lines(ax, decomp_groups, colors, _metrics_by_timestep, _draw_psnr(6, 3))
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("PSNR (dB)", fontsize=11)
    ax.set_title("Final PSNR per Timestep", fontsize=12)
    if has_psnr:
        ax.legend(fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)

    ax = axes[0, 1]
    has_time = _timestep_lines(ax, decomp_groups, colors, _train_sec_by_timestep, _draw_minutes(6))
    ax.set_xlabel("Timestep", fontsize=11)
    ax.set_ylabel("Training Time (minutes)", fontsize=11)
    ax.set_title("Training Time per Timestep", fontsize=12)
    if has_time:
        ax.legend(fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(True, **GRID)

    ax = axes[1, 0]
    avg_psnrs = [_mean_metric(decomp_groups[d], "mean_psnr") for d in sorted_domains]
    bars = ax.bar(x, avg_psnrs, 0.55, color=plt.cm.Purples(np.linspace(0.4, 0.75, len(sorted_domains))),
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Avg PSNR (dB)", fontsize=11)
    ax.set_title("Average PSNR (↑ better)", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", **GRID)
    _bar_value_labels(ax, bars, avg_psnrs, ".2f", 10)

    ax = axes[1, 1]
    totals = [sum(s for _, s in _train_sec_by_timestep(decomp_groups[d])) / 60.0 for d in sorted_domains]
    bars = ax.bar(x, totals, 0.55, color=plt.cm.Blues(np.linspace(0.4, 0.75, len(sorted_domains))),
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Total Training Time (min)", fontsize=11)
    ax.set_title("Total Training Time", fontsize=12)
    ax.set_ylim(bottom=0, top=max(totals) * 1.2 if any(t > 0 for t in totals) else 1)
    ax.grid(True, axis="y", **GRID)
    _time_bar_labels(ax, bars, totals, sorted_domains, fontsize=9, require_positive=True)

    fig.suptitle(f"Decomposition Level Comparison: {true_base}\n{experiment_name}", fontsize=14)
    return save_figure(fig, output_dir / f"{true_base}_decomp_summary.png", **SAVE)


def generate_timeseries_decomp_comparison_plots(ts_groups: dict[str, TimeSeriesGroup], experiment_name: str,
                                                output_dir: Path) -> list[Path]:
    """Decomposition-level comparison plots for every series present at more than one level."""
    generated = []
    for true_base, decomp_groups in sorted(group_ts_groups_by_decomposition(ts_groups).items()):
        print(f"    Decomp comparison: {true_base} "
              f"({', '.join(str(d) + ' domain' + ('s' if d != 1 else '') for d in sorted(decomp_groups))})")
        for plot in (plot_ts_decomp_psnr_over_timesteps, plot_ts_decomp_training_time_over_timesteps,
                     plot_ts_decomp_quality_comparison, plot_ts_decomp_timing_comparison, plot_ts_decomp_summary):
            path = plot(true_base, decomp_groups, experiment_name, output_dir)
            if path:
                generated.append(path)
                print(f"      Generated: {path.name}")
    return generated


def generate_timeseries_plots(experiment: Experiment, output_dir: Path, thresholds: Optional[list[float]] = None) -> list[Path]:
    """All time-series plots and reports of an experiment, written to ``<output_dir>/timeseries/``."""
    thresholds = thresholds or THRESHOLDS
    ts_groups = discover_timeseries_groups(experiment)
    if not ts_groups:
        return []

    ts_output_dir = output_dir / "timeseries"
    ts_output_dir.mkdir(parents=True, exist_ok=True)
    generated_files: list[Path] = []

    for base_name, ts_group in ts_groups.items():
        print(f"    Time-series: {base_name} ({len(ts_group.timesteps)} timesteps)")
        for path in (
            plot_timeseries_psnr_over_timesteps(ts_group, experiment.name, ts_output_dir),
            plot_timeseries_training_time(ts_group, experiment.name, ts_output_dir),
            plot_timeseries_psnr_vs_time_curves(ts_group, experiment.name, ts_output_dir),
            plot_timeseries_early_stopping_thresholds(ts_group, experiment.name, ts_output_dir, thresholds),
            plot_timeseries_time_vs_psnr_tradeoff(ts_group, experiment.name, ts_output_dir, thresholds),
            plot_timeseries_summary(ts_group, experiment.name, ts_output_dir, thresholds),
            generate_timeseries_report(ts_group, experiment.name, ts_output_dir, thresholds),
        ):
            if path:
                generated_files.append(path)
                print(f"      Generated: {path.name}")

    generated_files.extend(generate_timeseries_decomp_comparison_plots(ts_groups, experiment.name, ts_output_dir))
    return generated_files
