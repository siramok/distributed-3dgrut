"""Tables: CSV exports, the per-dataset summary-table figure and the console summaries."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from experiments.plotting.model import Experiment, GrendelExperiment
from experiments.plotting.style import save_figure

# ----------------------------------------------------------------------------------------------
# CSV exports
# ----------------------------------------------------------------------------------------------


def export_metrics_csv(experiments: list[Experiment], output_dir: Path) -> Path:
    """metrics_summary.csv: final quality and training time of every run."""
    output_path = output_dir / "metrics_summary.csv"
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "dataset", "run_type", "num_domains", "train_time_sec", "render_time_sec",
                         "mean_psnr", "std_psnr", "mean_ssim", "mean_lpips"])
        for exp in experiments:
            for dataset_name, runs in exp.dataset_runs.items():
                for run in runs:
                    if run.is_decomposed:
                        run_type, train, render = "decomposed", run.distributed_train_sec, run.decomposed_render_sec
                    else:
                        timing = run.full_timing
                        run_type, train, render = "full", timing.train_sec if timing else 0, timing.render_sec if timing else 0
                    m = run.metrics
                    writer.writerow([exp.name, dataset_name, run_type, run.num_domains, train, render,
                                     m.mean_psnr if m else 0, m.std_psnr if m else 0,
                                     m.mean_ssim if m else 0, m.mean_lpips if m else 0])
    return output_path


def export_timing_csv(experiments: list[Experiment], output_dir: Path) -> Path:
    """timing_summary.csv: top-level and per-domain training times."""
    output_path = output_dir / "timing_summary.csv"
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "dataset", "run_type", "num_domains", "domain_id", "train_time_sec",
                         "render_time_sec"])
        for exp in experiments:
            for dataset_name, runs in exp.dataset_runs.items():
                for run in runs:
                    if run.is_decomposed:
                        writer.writerow([exp.name, dataset_name, "decomposed", run.num_domains, "all",
                                         run.distributed_train_sec, run.decomposed_render_sec])
                        for domain in run.domains:
                            writer.writerow([exp.name, dataset_name, "decomposed", run.num_domains, domain.domain_id,
                                             domain.timing.train_sec if domain.timing else 0,
                                             domain.timing.render_sec if domain.timing else 0])
                    else:
                        timing = run.full_timing
                        writer.writerow([exp.name, dataset_name, "full", 1, 0,
                                         timing.train_sec if timing else 0, timing.render_sec if timing else 0])
    return output_path


# ----------------------------------------------------------------------------------------------
# Summary table figure
# ----------------------------------------------------------------------------------------------


def _final_gaussians(run) -> Optional[float]:
    """Final Gaussian count from the num_particles/train scalar (summed over the domains of a split run)."""
    tag = "num_particles/train"
    if run.is_decomposed:
        total = sum(d.tensorboard_data[tag].values[-1] for d in run.domains
                    if tag in d.tensorboard_data and d.tensorboard_data[tag].values)
        return total if total > 0 else None
    data = run.full_tensorboard.get(tag)
    return data.values[-1] if data and data.values else None


def plot_summary_table(experiment: Experiment, dataset_name: str, output_dir: Path) -> Optional[Path]:
    """summary_table.png: configuration, GPUs, time, PSNR (and delta to the full run), SSIM, LPIPS, Gaussians."""
    runs = experiment.sorted_runs(dataset_name)
    if not runs:
        return None

    table_data = []
    baseline_psnr = None
    for run in runs:
        metrics = run.metrics
        if run.is_decomposed:
            label, num_gpus, entry_type = f"{run.num_domains} domains", run.num_domains, "decomposed"
        else:
            label, num_gpus, entry_type = "Full (baseline)", 1, "baseline"
            if metrics:
                baseline_psnr = metrics.mean_psnr
        if metrics:
            psnr, ssim, lpips = metrics.mean_psnr, metrics.mean_ssim, metrics.mean_lpips
            delta_psnr = (psnr - baseline_psnr) if baseline_psnr else None
        else:
            psnr = ssim = lpips = delta_psnr = None

        table_data.append({
            "label": label, "num_gpus": num_gpus, "train_time": run.train_sec or 0.0,
            "psnr": psnr, "delta_psnr": delta_psnr, "ssim": ssim, "lpips": lpips,
            "gaussians": _final_gaussians(run), "gaussians_combined": run.is_decomposed, "entry_type": entry_type,
        })

    fig, ax = plt.subplots(figsize=(14, 2.5 + len(table_data) * 0.6))
    ax.axis("off")

    headers = ["Configuration", "GPUs", "Train Time", "PSNR (dB)", "ΔPSNR", "SSIM", "LPIPS", "Gaussians"]
    rows = []
    for d in table_data:
        if d["gaussians"]:
            gauss_str = f"{int(d['gaussians']):,}" + (" (combined)" if d["gaussians_combined"] else "")
        else:
            gauss_str = "N/A"
        rows.append([
            d["label"], str(d["num_gpus"]),
            f"{d['train_time']:.1f}s" if d["train_time"] else "N/A",
            f"{d['psnr']:.2f}" if d["psnr"] else "N/A",
            f"{d['delta_psnr']:+.2f}" if d["delta_psnr"] is not None else "—",
            f"{d['ssim']:.4f}" if d["ssim"] else "N/A",
            f"{d['lpips']:.4f}" if d["lpips"] else "N/A",
            gauss_str,
        ])

    table = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    for row in range(len(table_data) + 1):  # widen the Gaussians column for "(combined)"
        table[(row, 7)].set_width(0.18)
    for j in range(len(headers)):
        table[(0, j)].set_facecolor("#4472C4")
        table[(0, j)].set_text_props(color="white", fontweight="bold")
    row_colors = {"baseline": "#D6EAF8", "decomposed": "#FADBD8"}
    for i, d in enumerate(table_data):
        for j in range(len(headers)):
            table[(i + 1, j)].set_facecolor(row_colors.get(d["entry_type"], "#F2F2F2"))

    ax.set_title(f"{dataset_name}: Configuration Summary\n({experiment.name})", fontsize=14, fontweight="bold", pad=20)
    return save_figure(fig, output_dir / "summary_table.png", dpi=200, bbox_inches="tight")


# ----------------------------------------------------------------------------------------------
# Console summaries
# ----------------------------------------------------------------------------------------------


def print_summary(experiments: list[Experiment]) -> None:
    """Print the discovered experiments and their headline numbers."""
    print("\n" + "=" * 60)
    print("EXPERIMENT DATA SUMMARY")
    print("=" * 60)
    for exp in experiments:
        print(f"\nExperiment: {exp.name}")
        print("-" * 40)
        for dataset_name, runs in sorted(exp.dataset_runs.items()):
            print(f"  Dataset: {dataset_name}")
            for run in sorted(runs, key=lambda r: r.sort_key):
                if run.is_decomposed:
                    print(f"    - Decomposed ({run.num_domains} domains)")
                    print(f"      GT time: {run.decomposed_gt_sec:.2f}s (PLY: {run.decomposed_ply_sec:.2f}s, Render: {run.decomposed_render_sec:.2f}s)")
                    print(f"      Train time: {run.distributed_train_sec:.2f}s")
                    if run.composited_metrics:
                        print(f"      Composited PSNR: {run.composited_metrics.mean_psnr:.2f} dB")
                else:
                    print("    - Full")
                    if run.full_timing:
                        t = run.full_timing
                        print(f"      GT time: {t.create_gt_sec or 0.0:.2f}s (PLY: {t.ply_generation_sec or 0.0:.2f}s, Render: {t.render_sec or 0.0:.2f}s)")
                        print(f"      Train time: {t.train_sec or 0.0:.2f}s")
                    if run.full_metrics:
                        print(f"      PSNR: {run.full_metrics.mean_psnr:.2f} dB")


GRENDEL_DISPLAY_NAMES = {
    "grendel-gs": "Grendel-GS (Data-Parallel)",
    "scivis-gs-allgpu": "SciVis-GS (Domain Decomposition)",
}


def print_grendel_summary(experiments: list[GrendelExperiment]) -> None:
    """Print the discovered Grendel-GS experiments, grouped by method."""
    print("\n" + "=" * 60)
    print("GRENDEL-GS EXPERIMENT DATA SUMMARY")
    print("=" * 60)
    by_method: dict[str, list[GrendelExperiment]] = {}
    for exp in experiments:
        by_method.setdefault(exp.method, []).append(exp)

    for method, method_exps in sorted(by_method.items()):
        print(f"\n{'=' * 40}")
        print(f"Method: {GRENDEL_DISPLAY_NAMES.get(method, method)}")
        print(f"{'=' * 40}")
        for exp in method_exps:
            print(f"\nExperiment: {exp.name}")
            print("-" * 40)
            for dataset_name, runs in sorted(exp.dataset_runs.items()):
                print(f"  Dataset: {dataset_name}")
                for run in sorted(runs, key=lambda r: (r.is_decomposed, r.num_domains)):
                    print(f"    - Decomposed ({run.num_domains} domains)" if run.is_decomposed else "    - Full")
                    print(f"      Train time: {run.train_sec:.2f}s")
                    if run.mean_psnr > 0:
                        print(f"      PSNR: {run.mean_psnr:.2f} dB")
