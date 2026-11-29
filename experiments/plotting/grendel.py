"""Comparison of in-situ-3DGRUT with Grendel-GS (data-parallel) / SciVis-GS (domain decomposition) baselines."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from experiments.plotting.model import Experiment, GrendelExperiment
from experiments.plotting.style import BLUE, RED, save_figure

INSITU_LABEL = "In-Situ-3DGRUT"
LINE_COLORS = ("#1a5276", "#922b21")  # darker shades for lines drawn over bars
GRENDEL_DISPLAY = {
    "grendel-gs": ("Grendel-GS (Data-Parallel)", "grendel_gs_comparison"),
    "scivis-gs-allgpu": ("SciVis-GS (Domain Decomposition)", "scivis_gs_allgpu_comparison"),
}


@dataclass
class Series:
    """One method's values over the x categories (0 = no data)."""

    values: list[float]
    label: str
    color: str
    line_color: str
    marker: str
    side: int  # -1 = left bar of a pair / left label offset, +1 = right
    suffix: str = ""  # unit appended to value labels ("s" for times)

    def plot_values(self) -> list[Optional[float]]:
        return [v if v > 0 else None for v in self.values]


def _pair(insitu: list[float], grendel: list[float], method: str, suffix: str = "") -> tuple[Series, Series]:
    return (Series(insitu, INSITU_LABEL, BLUE, LINE_COLORS[0], "o", -1, suffix),
            Series(grendel, method, RED, LINE_COLORS[1], "s", 1, suffix))


# ----------------------------------------------------------------------------------------------
# Panels (one axes each)
# ----------------------------------------------------------------------------------------------


def _decorate(ax, xticks, xticklabels, *, xlabel, ylabel, title, fontsize, title_fontsize, legend_fs, ylim,
              title_bold=False, rotation=None, grid=False):
    """Axis labels, title, ticks, legend, y limits (and grid) of one panel."""
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(ylabel, fontsize=fontsize)
    ax.set_title(title, fontsize=title_fontsize, fontweight="bold" if title_bold else "normal")
    ax.set_xticks(xticks)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels, **({"rotation": rotation, "ha": "right"} if rotation else {}))
    ax.legend(loc="upper right", fontsize=legend_fs)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if grid:
        ax.grid(True, alpha=0.3, linestyle="--")


def _bars(ax, x, series, width, *, edge, alpha=None, fmt, fs, rotation=None, with_line=None):
    """Paired bars labelled at their tops; ``with_line`` = marker size of a line through the bar tops."""
    kw = {"edgecolor": edge[0], **({"linewidth": edge[1]} if edge[1] else {}), **({"alpha": alpha} if alpha else {})}
    bars = []
    for s in series:
        bars += list(ax.bar(x + s.side * width / 2, s.values, width, label=s.label, color=s.color, **kw))
        if with_line:
            ax.plot(x + s.side * width / 2, s.values, marker=s.marker, markersize=with_line, linewidth=2,
                    color=s.line_color, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    for bar, v, suffix in zip(bars, series[0].values + series[1].values,
                              [series[0].suffix] * len(series[0].values) + [series[1].suffix] * len(series[1].values)):
        if v > 0:
            ax.annotate(f"{v:{fmt}}{suffix}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center",
                        va="bottom", fontsize=fs, fontweight="bold", **({"rotation": rotation} if rotation else {}))


def _lines(ax, x, series, *, fmt, fs, dx, dy):
    """Paired lines (gaps where there is no data) with value labels offset to either side."""
    for s in series:
        ax.plot(x, s.plot_values(), marker=s.marker, markersize=10, linewidth=2.5, color=s.color,
                markeredgecolor="white", markeredgewidth=2, label=s.label)
    for s in series:
        for xi, v in zip(x, s.values):
            if v > 0:
                ax.annotate(f"{v:{fmt}}{s.suffix}", (xi, v), textcoords="offset points", xytext=(s.side * dx, dy), ha="center",
                            fontsize=fs, fontweight="bold", color=s.color)


def _crossover(ax, all_gpus, series, *, fmt, fs):
    """Lines over the actual GPU counts (only configurations with data), so that the methods can cross."""
    for s in series:
        pts = [(g, v) for g, v in zip(all_gpus, s.values) if v > 0]
        if not pts:
            continue
        ax.plot([g for g, _ in pts], [v for _, v in pts], marker=s.marker, markersize=10, linewidth=2.5,
                color=s.color, markeredgecolor="white", markeredgewidth=2, label=s.label)
        for g, v in pts:
            ax.annotate(f"{v:{fmt}}{s.suffix}", (g, v), textcoords="offset points", xytext=(0, 10 if s.side < 0 else -18),
                        ha="center", fontsize=fs, fontweight="bold", color=s.color)


def _log_axis_if_wide(ax, all_gpus):
    """Base-2 log x axis when the GPU counts span more than a factor 4."""
    if len(all_gpus) > 2 and max(all_gpus) / min(all_gpus) > 4:
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}"))


def _top(*value_lists, factor, default):
    """``factor`` x the largest value of each list's maximum (``default`` for an empty list)."""
    return max(max(v) if v else default for v in value_lists) * factor


def _top_positive(series, factor, default=60):
    values = [v for s in series for v in s.values if v > 0]
    return (max(values) if values else default) * factor


# ----------------------------------------------------------------------------------------------
# One dataset across GPU counts
# ----------------------------------------------------------------------------------------------


def plot_grendel_vs_insitu_scaling(insitu_experiments: list[Experiment], grendel_experiments: list[GrendelExperiment],
                                   output_dir: Path, dataset_name: str, grendel_method_display: str = "Grendel-GS") -> list[Path]:
    """Training time and PSNR of in-situ-3DGRUT and Grendel-GS over the GPU count: bar, line and crossover variants."""
    insitu = {}
    for exp in insitu_experiments:
        for run in exp.dataset_runs.get(dataset_name, []):
            if run.metrics:
                insitu[run.num_domains if run.is_decomposed else 1] = (run.train_sec or 0.0, run.metrics.mean_psnr)
    grendel = {}
    for exp in grendel_experiments:
        for run in exp.dataset_runs.get(dataset_name, []):
            if run.mean_psnr > 0:
                grendel[run.num_domains] = (run.train_sec, run.mean_psnr)
    if not insitu and not grendel:
        return []

    all_gpus = sorted(set(insitu) | set(grendel))
    x_labels = ["1 GPU (Full)" if g == 1 else f"{g} GPUs" for g in all_gpus]
    x = np.arange(len(all_gpus))
    width = 0.35
    method = grendel_method_display
    subtitle = f"\n(In-Situ-3DGRUT vs {method})"

    def column(source, i):
        return [source[g][i] if g in source else 0 for g in all_gpus]

    time_s = _pair(column(insitu, 0), column(grendel, 0), method, suffix="s")
    psnr_s = _pair(column(insitu, 1), column(grendel, 1), method)
    time_top = _top(time_s[0].values, time_s[1].values, factor=1, default=1)
    psnr_top = _top(psnr_s[0].values, psnr_s[1].values, factor=1, default=1)
    out: list[Path] = []

    def single(name, title, ylabel, draw, *, xticks=x, xticklabels=x_labels, xlabel="Configuration", ylim, rotation=30,
               crossover=False, grid=False):
        fig, ax = plt.subplots(figsize=(12, 6))
        draw(ax)
        _decorate(ax, xticks, xticklabels, xlabel=xlabel, ylabel=ylabel, title=title + subtitle, fontsize=12,
                  title_fontsize=14, title_bold=True, legend_fs=11, ylim=ylim, rotation=rotation, grid=grid)
        if crossover:
            _log_axis_if_wide(ax, all_gpus)
        out.append(save_figure(fig, output_dir / f"{name}_{dataset_name}.png", dpi=200))

    def summary(name, suptitle, draw_time, draw_psnr, *, time_ylim, psnr_ylim, crossover=False, grid_right=False):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(suptitle, fontsize=16, fontweight="bold")
        draw_time(axes[0])
        draw_psnr(axes[1])
        xticks, xticklabels = (all_gpus, None) if crossover else (x, x_labels)
        common_kw = dict(xlabel="Number of GPUs" if crossover else "Configuration", fontsize=11, title_fontsize=12,
                         legend_fs=10, rotation=None if crossover else 30)
        _decorate(axes[0], xticks, xticklabels, ylabel="Time (seconds)", title="Training Time (↓ better)",
                  ylim=time_ylim, grid=crossover, **common_kw)
        _decorate(axes[1], xticks, xticklabels, ylabel="PSNR (dB)", title="Quality - PSNR (↑ better)",
                  ylim=psnr_ylim, grid=grid_right or crossover, **common_kw)
        if crossover:
            _log_axis_if_wide(axes[0], all_gpus)
            _log_axis_if_wide(axes[1], all_gpus)
        out.append(save_figure(fig, output_dir / f"{name}_{dataset_name}.png", dpi=200))

    white, black = ("white", None), ("black", 0.5)
    time_ylim, psnr_ylim = (0, time_top * 1.15), (0, psnr_top * 1.25)

    single("compare_time", f"Training Time Comparison: {dataset_name}", "Training Time (seconds)",
           lambda ax: _bars(ax, x, time_s, width, edge=white, fmt=".1f", fs=10), ylim=time_ylim)
    single("compare_psnr", f"Quality (PSNR) Comparison: {dataset_name}", "PSNR (dB)",
           lambda ax: _bars(ax, x, psnr_s, width, edge=black, fmt=".2f", fs=10), ylim=psnr_ylim)
    summary("compare_summary", f"In-Situ-3DGRUT vs {method}: {dataset_name}",
            lambda ax: _bars(ax, x, time_s, width, edge=white, fmt=".1f", fs=9),
            lambda ax: _bars(ax, x, psnr_s, width, edge=black, fmt=".2f", fs=9), time_ylim=time_ylim, psnr_ylim=psnr_ylim)

    single("compare_time_line", f"Training Time Comparison (Line): {dataset_name}", "Training Time (seconds)",
           lambda ax: _lines(ax, x, time_s, fmt=".1f", fs=9, dx=15, dy=8), ylim=(0, time_top * 1.2), grid=True)
    single("compare_time_crossover", f"Training Time Scaling: {dataset_name}", "Training Time (seconds)",
           lambda ax: _crossover(ax, all_gpus, time_s, fmt=".1f", fs=9), xticks=all_gpus, xticklabels=None,
           xlabel="Number of GPUs", ylim=(0, time_top * 1.25), rotation=None, crossover=True, grid=True)
    single("compare_time_barline", f"Training Time Comparison: {dataset_name}", "Training Time (seconds)",
           lambda ax: _bars(ax, x, time_s, width, edge=white, alpha=0.7, fmt=".1f", fs=9, with_line=8), ylim=time_ylim)

    single("compare_psnr_line", f"Quality (PSNR) Comparison (Line): {dataset_name}", "PSNR (dB)",
           lambda ax: _lines(ax, x, psnr_s, fmt=".2f", fs=9, dx=15, dy=8), ylim=psnr_ylim, grid=True)
    single("compare_psnr_crossover", f"Quality (PSNR) Scaling: {dataset_name}", "PSNR (dB)",
           lambda ax: _crossover(ax, all_gpus, psnr_s, fmt=".2f", fs=9), xticks=all_gpus, xticklabels=None,
           xlabel="Number of GPUs", ylim=(0, _top_positive(psnr_s, 1.25)), rotation=None, crossover=True, grid=True)

    summary("compare_summary_line", f"In-Situ-3DGRUT vs {method} (Line): {dataset_name}",
            lambda ax: _bars(ax, x, time_s, width, edge=white, alpha=0.7, fmt=".1f", fs=9, with_line=7),
            lambda ax: _lines(ax, x, psnr_s, fmt=".2f", fs=9, dx=12, dy=6),
            time_ylim=time_ylim, psnr_ylim=psnr_ylim, grid_right=True)
    summary("compare_summary_crossover", f"In-Situ-3DGRUT vs {method} Scaling: {dataset_name}",
            lambda ax: _crossover(ax, all_gpus, time_s, fmt=".1f", fs=8),
            lambda ax: _crossover(ax, all_gpus, psnr_s, fmt=".2f", fs=8),
            time_ylim=(0, time_top * 1.25), psnr_ylim=(0, _top_positive(psnr_s, 1.25)), crossover=True)
    return out


# ----------------------------------------------------------------------------------------------
# All datasets, full (1 GPU) runs
# ----------------------------------------------------------------------------------------------

# metric -> (ylabel, title, {figure kind: (value format, label font size, label rotation)})
ALL_DATASETS_PANELS = {
    "train_time": ("Time (seconds)", "Training Time (↓ better)",
                   {"bar": (".0f", 9, None), "line": (".0f", 8, None), "barline": (".0f", 8, None)}),
    "psnr": ("PSNR (dB)", "Quality - PSNR (↑ better)",
             {"bar": (".1f", 9, None), "line": (".1f", 8, None), "barline": (".1f", 8, None)}),
    "ssim": ("SSIM", "Structural Similarity - SSIM (↑ better)",
             {"bar": (".4f", 8, 45), "line": (".3f", 7, 45), "barline": (".4f", 7, 45)}),
    "lpips": ("LPIPS", "Perceptual Similarity - LPIPS (↓ better)",
              {"bar": (".4f", 8, 45), "line": (".3f", 7, 45), "barline": (".4f", 7, 45)}),
}


def plot_grendel_vs_insitu_all_datasets(insitu_experiments: list[Experiment], grendel_experiments: list[GrendelExperiment],
                                        output_dir: Path, grendel_method_display: str = "Grendel-GS") -> list[Path]:
    """Full (1 GPU) runs of every common dataset: time, PSNR, SSIM, LPIPS as bars, lines and bars+lines."""
    insitu_datasets = {name for exp in insitu_experiments for name in exp.dataset_runs}
    grendel_datasets = {name for exp in grendel_experiments for name in exp.dataset_runs}
    common_datasets = sorted(insitu_datasets & grendel_datasets)
    if not common_datasets:
        print(f"  No common datasets found between in-situ-3dgrut and {grendel_method_display}")
        return []

    zero = {"train_time": 0, "psnr": 0, "ssim": 0, "lpips": 0}
    comparison = []
    for dataset_name in common_datasets:
        insitu_entry, grendel_entry = dict(zero), dict(zero)
        for exp in insitu_experiments:
            for run in exp.dataset_runs.get(dataset_name, []):
                if not run.is_decomposed and run.full_metrics:
                    insitu_entry.update(train_time=run.full_timing.train_sec if run.full_timing else 0,
                                        psnr=run.full_metrics.mean_psnr, ssim=run.full_metrics.mean_ssim,
                                        lpips=run.full_metrics.mean_lpips)
                    break
            if insitu_entry["psnr"] > 0:
                break
        for exp in grendel_experiments:
            for run in exp.dataset_runs.get(dataset_name, []):
                if not run.is_decomposed and run.mean_psnr > 0:
                    grendel_entry.update(train_time=run.train_sec, psnr=run.mean_psnr, ssim=run.mean_ssim,
                                         lpips=run.mean_lpips)
                    break
            if grendel_entry["psnr"] > 0:
                break
        if insitu_entry["psnr"] > 0 or grendel_entry["psnr"] > 0:
            comparison.append((dataset_name, insitu_entry, grendel_entry))
    if not comparison:
        return []

    datasets = [d for d, _, _ in comparison]
    x = np.arange(len(datasets))
    width = 0.40
    method = grendel_method_display
    series = {metric: _pair([e[metric] for _, e, _ in comparison], [g[metric] for _, _, g in comparison], method,
                            suffix="s" if metric == "train_time" else "")
              for metric in ALL_DATASETS_PANELS}

    def ylim(metric):
        a, b = series[metric][0].values, series[metric][1].values
        if metric == "psnr":
            return (0, (max(max(a), max(b)) if a and b else 60) * 1.25)
        if metric == "ssim":
            return (0, min((max(max(a), max(b)) if a and b else 1.0) * 1.25, 1.15))
        return None

    out = []
    for kind, suffix, filename in (("bar", "", "grendel_vs_insitu_all_datasets.png"),
                                   ("line", " (Line)", "grendel_vs_insitu_all_datasets_line.png"),
                                   ("barline", " (Bar+Line)", "grendel_vs_insitu_all_datasets_barline.png")):
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle(f"In-Situ-3DGRUT vs {method}: Full (1 GPU) Comparison{suffix}", fontsize=16, fontweight="bold")
        for ax, (metric, (ylabel, title, formats)) in zip(axes.flat, ALL_DATASETS_PANELS.items()):
            s = series[metric]
            fmt, fs, rotation = formats[kind]
            if kind == "line":
                _lines(ax, x, s, fmt=fmt, fs=fs, dx=10 if metric in ("ssim", "lpips") else 8, dy=8)
            else:
                edge = ("white", None) if metric == "train_time" else ("black", 0.5)
                _bars(ax, x, s, width, edge=edge, alpha=0.7 if kind == "barline" else None, fmt=fmt, fs=fs,
                      rotation=rotation, with_line=8 if kind == "barline" else None)
            _decorate(ax, x, datasets, xlabel=None, ylabel=ylabel, title=title, fontsize=11, title_fontsize=12,
                      legend_fs=10, rotation=45, ylim=ylim(metric), grid=kind == "line")
        out.append(save_figure(fig, output_dir / filename, dpi=200))
    return out


# ----------------------------------------------------------------------------------------------
# CSV export and driver
# ----------------------------------------------------------------------------------------------


def export_grendel_comparison_csv(insitu_experiments: list[Experiment], grendel_experiments: list[GrendelExperiment],
                                  output_dir: Path, grendel_method: str = "grendel-gs") -> Path:
    """grendel_vs_insitu_comparison.csv: every in-situ-3DGRUT and Grendel-GS run with quality metrics."""
    rows = []
    all_datasets = {name for exp in [*insitu_experiments, *grendel_experiments] for name in exp.dataset_runs}
    for dataset_name in sorted(all_datasets):
        for exp in insitu_experiments:
            for run in exp.dataset_runs.get(dataset_name, []):
                m = run.metrics
                if m:
                    rows.append({
                        "framework": "in-situ-3dgrut", "experiment": exp.name, "dataset": dataset_name,
                        "num_gpus": run.num_domains if run.is_decomposed else 1, "is_decomposed": run.is_decomposed,
                        "train_time_sec": run.distributed_train_sec if run.is_decomposed else (run.full_timing.train_sec if run.full_timing else 0),
                        "psnr": m.mean_psnr, "ssim": m.mean_ssim, "lpips": m.mean_lpips,
                    })
        for exp in grendel_experiments:
            for run in exp.dataset_runs.get(dataset_name, []):
                if run.mean_psnr > 0:
                    rows.append({
                        "framework": grendel_method, "experiment": exp.name, "dataset": dataset_name,
                        "num_gpus": run.num_domains, "is_decomposed": run.is_decomposed,
                        "train_time_sec": run.train_sec, "psnr": run.mean_psnr, "ssim": run.mean_ssim,
                        "lpips": run.mean_lpips,
                    })

    output_path = output_dir / "grendel_vs_insitu_comparison.csv"
    with open(output_path, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    return output_path


def generate_grendel_comparison_plots(insitu_experiments: list[Experiment], grendel_experiments: list[GrendelExperiment],
                                      output_dir: Path) -> list[Path]:
    """Per Grendel method: per-dataset scaling plots, the all-datasets plots and the comparison CSV."""
    output_files: list[Path] = []
    by_method: dict[str, list[GrendelExperiment]] = {}
    for exp in grendel_experiments:
        by_method.setdefault(exp.method, []).append(exp)

    print(f"\n  Grendel-GS methods found: {list(by_method)}")
    for method, exps in by_method.items():
        print(f"    - {method}: {len(exps)} experiment(s)")

    insitu_datasets = {name for exp in insitu_experiments for name in exp.dataset_runs}
    for method, method_experiments in by_method.items():
        method_display, method_dir_name = GRENDEL_DISPLAY.get(method, (method, f"{method}_comparison"))
        print(f"\n  Processing {method_display}:")
        compare_dir = output_dir / method_dir_name
        compare_dir.mkdir(parents=True, exist_ok=True)

        grendel_datasets = {name for exp in method_experiments for name in exp.dataset_runs}
        common_datasets = sorted(insitu_datasets & grendel_datasets)
        if not common_datasets:
            print(f"    No common datasets found for {method_display}")
            continue
        print(f"    Found {len(common_datasets)} common dataset(s): {', '.join(common_datasets)}")

        for dataset_name in common_datasets:
            print(f"      Generating comparison plots for: {dataset_name}")
            paths = plot_grendel_vs_insitu_scaling(insitu_experiments, method_experiments, compare_dir, dataset_name,
                                                   grendel_method_display=method_display)
            output_files.extend(paths)
            for p in paths:
                print(f"        Generated: {p.name}")

        for p in plot_grendel_vs_insitu_all_datasets(insitu_experiments, method_experiments, compare_dir,
                                                     grendel_method_display=method_display):
            output_files.append(p)
            print(f"      Generated: {p.name}")

        csv_path = export_grendel_comparison_csv(insitu_experiments, method_experiments, compare_dir, grendel_method=method)
        output_files.append(csv_path)
        print(f"      Exported: {csv_path.name}")
    return output_files
