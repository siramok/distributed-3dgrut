"""Resolution comparison: 1K versus 2K variants of the same dataset (e.g. skull and skull2K)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.analysis import common
from experiments.plotting.model import DatasetRun, Experiment
from experiments.plotting.style import BLUE, RED, save_figure

COLOR_1K, COLOR_2K = BLUE, RED
LINE_COLOR_1K, LINE_COLOR_2K = "#1a5276", "#922b21"  # darker shades for lines drawn over bars
LONG_LABELS = ("1K (1024×1024)", "2K (2048×2048)")
SHORT_LABELS = ("1K", "2K")

# metric -> (ylabel, title, value format)
PANEL_TEXT = {
    "time": ("Time (seconds)", "Training Time", ".1f"),
    "psnr": ("PSNR (dB)", "Quality (PSNR) - ↑ better", ".2f"),
    "ssim": ("SSIM", "Structural Similarity (SSIM) - ↑ better", ".4f"),
    "lpips": ("LPIPS", "Perceptual Similarity (LPIPS) - ↓ better", ".4f"),
}
PANEL_ORDER = ("time", "psnr", "ssim", "lpips")

# Per figure kind and metric: legend labels/location, label font size, y limits, bar edge
BAR_STYLE = {
    "time": dict(labels=LONG_LABELS, legend="upper left", fs=10, edge=("white", None), ylim="time"),
    "psnr": dict(labels=SHORT_LABELS, legend="upper right", fs=10, edge=("black", 0.5), ylim={"bottom": 0}),
    "ssim": dict(labels=SHORT_LABELS, legend="upper right", fs=9, edge=("black", 0.5), ylim=(0, 1.2)),
    "lpips": dict(labels=SHORT_LABELS, legend="upper right", fs=9, edge=("black", 0.5), ylim=None),
}
LINE_STYLE = {
    "time": dict(labels=LONG_LABELS, legend="upper left", fs=9, ylim=None),
    "psnr": dict(labels=SHORT_LABELS, legend="lower right", fs=9, ylim={"bottom": 0}),
    "ssim": dict(labels=SHORT_LABELS, legend="lower right", fs=8, ylim=(0, 1.1)),
    "lpips": dict(labels=SHORT_LABELS, legend="upper right", fs=8, ylim=None),
}
BARLINE_STYLE = {
    "time": dict(legend="upper left", fs=9, edge=("white", None), ylim=None),
    "psnr": dict(legend="lower right", fs=9, edge=("black", 0.5), ylim={"bottom": 0}),
    "ssim": dict(legend="lower right", fs=8, edge=("black", 0.5), ylim=(0, 1.2)),
    "lpips": dict(legend="upper right", fs=8, edge=("black", 0.5), ylim=None),
}


def find_resolution_pairs(experiments: list[Experiment]) -> dict[str, tuple[str, str]]:
    """Pairs of dataset names that differ only in the 2K resolution: ``{"skull": ("skull", "skull2K")}``."""
    names = {name for exp in experiments for name in exp.dataset_runs}
    parsed = {name: common.parse_dataset_name(name) for name in names}
    pairs = {}
    for name_2k in sorted(names):
        p = parsed[name_2k]
        if p.resolution != "2K":
            continue
        name_1k = f"{p.base}-T{p.timestep}" if p.timestep is not None else p.base
        if name_1k in names:
            pairs[name_1k] = (name_1k, name_2k)
    return pairs


def _comparison_rows(experiments: list[Experiment], name_1k: str, name_2k: str) -> list[dict]:
    """Matching 1K/2K runs (same experiment, same domain count) with their metrics; sorted by domain count."""
    runs_1k = [(exp.name, run) for exp in experiments for run in exp.dataset_runs.get(name_1k, [])]
    runs_2k = [(exp.name, run) for exp in experiments for run in exp.dataset_runs.get(name_2k, [])]
    if not runs_1k or not runs_2k:
        return []

    def key(exp_name: str, run: DatasetRun) -> tuple:
        return (exp_name, run.is_decomposed, run.num_domains)

    by_key_1k = {key(e, r): r for e, r in runs_1k}
    by_key_2k = {key(e, r): r for e, r in runs_2k}
    keys = by_key_1k.keys() & by_key_2k.keys()
    if not keys:
        # no run configuration in common: compare the first full run of each resolution
        pick = lambda runs: next((r for _, r in runs if not r.is_decomposed), runs[0][1])  # noqa: E731
        keys = {("comparison", False, 1)}
        by_key_1k = {("comparison", False, 1): pick(runs_1k)}
        by_key_2k = {("comparison", False, 1): pick(runs_2k)}

    rows = []
    for k in sorted(keys):
        _, is_decomposed, num_domains = k
        run_1k, run_2k = by_key_1k[k], by_key_2k[k]
        if is_decomposed:
            m1, m2 = run_1k.composited_metrics, run_2k.composited_metrics
            t1, t2 = run_1k.distributed_train_sec, run_2k.distributed_train_sec
            label = f"{num_domains} Domains"
        else:
            m1, m2 = run_1k.full_metrics, run_2k.full_metrics
            t1 = run_1k.full_timing.train_sec if run_1k.full_timing else 0
            t2 = run_2k.full_timing.train_sec if run_2k.full_timing else 0
            label = "Full"
        if m1 and m2:
            rows.append({
                "label": label, "num_domains": num_domains,
                "time": (t1, t2),
                "psnr": (m1.mean_psnr, m2.mean_psnr),
                "ssim": (m1.mean_ssim, m2.mean_ssim),
                "lpips": (m1.mean_lpips, m2.mean_lpips),
            })
    rows.sort(key=lambda d: d["num_domains"])
    return rows


def _text(v: float, metric: str) -> str:
    """Value label of a panel: seconds for the time panel, else the metric's own precision."""
    return f"{v:{PANEL_TEXT[metric][2]}}" + ("s" if metric == "time" else "")


def _finish_panel(ax, x, rows, metric, legend_loc, ylim):
    ylabel, title, _ = PANEL_TEXT[metric]
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([d["label"] for d in rows])
    ax.legend(loc=legend_loc, fontsize=9)
    if isinstance(ylim, dict):
        ax.set_ylim(**ylim)
    elif ylim is not None:
        ax.set_ylim(*ylim)


def _bar_panel(ax, x, rows, metric, width):
    style = BAR_STYLE[metric]
    v1, v2 = ([d[metric][i] for d in rows] for i in (0, 1))
    edge, lw = style["edge"]
    kw = {"linewidth": lw} if lw else {}
    ax.bar(x - width / 2, v1, width, label=style["labels"][0], color=COLOR_1K, edgecolor=edge, **kw)
    ax.bar(x + width / 2, v2, width, label=style["labels"][1], color=COLOR_2K, edgecolor=edge, **kw)
    for xs, vals in ((x - width / 2, v1), (x + width / 2, v2)):
        for xi, v in zip(xs, vals):
            if v > 0 or metric != "time":
                ax.annotate(_text(v, metric), (xi, v), ha="center", va="bottom", fontsize=style["fs"])
    ylim = style["ylim"]
    if ylim == "time":
        ylim = (0, max(max(v1), max(v2)) * 1.2)
    _finish_panel(ax, x, rows, metric, style["legend"], ylim)


def _line_panel(ax, x, rows, metric):
    style = LINE_STYLE[metric]
    v1, v2 = ([d[metric][i] for d in rows] for i in (0, 1))
    for vals, marker, color, label in ((v1, "o", COLOR_1K, style["labels"][0]), (v2, "s", COLOR_2K, style["labels"][1])):
        ax.plot(x, vals, marker=marker, markersize=10, linewidth=2.5, color=color, markeredgecolor="white",
                markeredgewidth=2, label=label)
    for i in range(len(x)):
        for vals, dx, color in ((v1, -10, COLOR_1K), (v2, 10, COLOR_2K)):
            if vals[i] > 0 or metric != "time":
                ax.annotate(_text(vals[i], metric), (x[i], vals[i]), textcoords="offset points", xytext=(dx, 8),
                            ha="center", fontsize=style["fs"], fontweight="bold", color=color)
    _finish_panel(ax, x, rows, metric, style["legend"], style["ylim"])
    ax.grid(True, alpha=0.3, linestyle="--")


def _barline_panel(ax, x, rows, metric, width):
    style = BARLINE_STYLE[metric]
    v1, v2 = ([d[metric][i] for d in rows] for i in (0, 1))
    edge, lw = style["edge"]
    kw = {"linewidth": lw} if lw else {}
    bars = []
    for offset, vals, color, label in ((-width / 2, v1, COLOR_1K, "1K"), (width / 2, v2, COLOR_2K, "2K")):
        bars.append(ax.bar(x + offset, vals, width, label=label, color=color, edgecolor=edge, alpha=0.7, **kw))
    for offset, vals, marker, color in ((-width / 2, v1, "o", LINE_COLOR_1K), (width / 2, v2, "s", LINE_COLOR_2K)):
        ax.plot(x + offset, vals, marker=marker, markersize=8, linewidth=2, color=color, markeredgecolor="white",
                markeredgewidth=1.5, zorder=5)
    for bar, v in zip(list(bars[0]) + list(bars[1]), v1 + v2):
        if v > 0 or metric != "time":
            ax.annotate(_text(v, metric), (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center",
                        va="bottom", fontsize=style["fs"])
    _finish_panel(ax, x, rows, metric, style["legend"], style["ylim"])


def _panels_figure(res_dir, base_name, rows, x, title_suffix, filename, draw):
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    fig.suptitle(f"Resolution Comparison{title_suffix}: {base_name}\n(1024×1024 vs 2048×2048)", fontsize=16,
                 fontweight="bold")
    for ax, metric in zip(axes.flat, PANEL_ORDER):
        draw(ax, metric)
    return save_figure(fig, res_dir / filename.format(base=base_name), dpi=200)


def _impact_figure(res_dir, base_name, rows, x) -> Path:
    """Time ratio (2K / 1K) and PSNR change (2K - 1K) per configuration."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Resolution Impact: {base_name}\n(2K relative to 1K baseline)", fontsize=14, fontweight="bold")

    ax = axes[0]
    time_ratios = [(d["time"][1] / d["time"][0] if d["time"][0] > 0 else 0) for d in rows]
    bars = ax.bar(x, time_ratios, width=0.5, color=[RED if r > 1 else "#2ecc71" for r in time_ratios],
                  edgecolor="black", linewidth=0.5)
    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=1, label="1K baseline")
    ax.set_ylabel("Time Ratio (2K / 1K)", fontsize=11)
    ax.set_title("Training Time Increase", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([d["label"] for d in rows])
    for bar, r in zip(bars, time_ratios):
        ax.annotate(f"{r:.2f}×", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom",
                    fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(time_ratios) * 1.2 if time_ratios else 2)

    ax = axes[1]
    psnr_deltas = [d["psnr"][1] - d["psnr"][0] for d in rows]
    bars = ax.bar(x, psnr_deltas, width=0.5, color=["#2ecc71" if d > 0 else RED for d in psnr_deltas],
                  edgecolor="black", linewidth=0.5)
    ax.axhline(y=0, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel("PSNR Delta (dB)", fontsize=11)
    ax.set_title("Quality Change (2K - 1K)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([d["label"] for d in rows])
    for bar, d in zip(bars, psnr_deltas):
        ax.annotate(f"{d:+.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=10, fontweight="bold")
    return save_figure(fig, res_dir / f"resolution_impact_{base_name}.png", dpi=200)


def plot_resolution_comparison(experiments: list[Experiment], output_dir: Path,
                               resolution_pairs: dict[str, tuple[str, str]]) -> list[Path]:
    """Four figures per 1K/2K pair under ``resolution_comparison/``: bars, impact, lines, bars+lines."""
    output_files: list[Path] = []
    if not resolution_pairs:
        return output_files
    res_dir = output_dir / "resolution_comparison"
    res_dir.mkdir(parents=True, exist_ok=True)

    for base_name, (name_1k, name_2k) in resolution_pairs.items():
        rows = _comparison_rows(experiments, name_1k, name_2k)
        if not rows:
            continue
        x = np.arange(len(rows))
        width = 0.35

        output_files.append(_panels_figure(
            res_dir, base_name, rows, x, "", "resolution_comparison_{base}.png",
            lambda ax, m: _bar_panel(ax, x, rows, m, width)))
        output_files.append(_impact_figure(res_dir, base_name, rows, x))
        output_files.append(_panels_figure(
            res_dir, base_name, rows, x, " (Line)", "resolution_comparison_line_{base}.png",
            lambda ax, m: _line_panel(ax, x, rows, m)))
        output_files.append(_panels_figure(
            res_dir, base_name, rows, x, " (Bar+Line)", "resolution_comparison_barline_{base}.png",
            lambda ax, m: _barline_panel(ax, x, rows, m, width)))
    return output_files
