#!/usr/bin/env python3
"""Aggregate final training results of the base datasets into one CSV (for comparison plotting).

Reads ``<runs-dir>/strategy-{gs,mcmc}-es-on-random[-scale<s>][-nows|-ws[<N>]|-wst0[<N>]]-<N>-nodes/<dataset>[-<N>]/`` (see
``common.py`` for the naming convention) and writes one row per run:

    strategy, budget_scale, dataset, base_name, n_domains, training_time_sec, frame_fps, composite_fps,
    total_gaussians, mean_psnr, mean_ssim, mean_lpips, experiment

* ``frame_fps`` is the end-to-end frame rate (render + copy + composite, all ranks synchronized);
  ``composite_fps`` is the rate of the IceT call alone for split runs and equals ``frame_fps`` for full runs
  (nothing to composite). Both come from ``benchmark-results.json``.
* GS rows come from experiments without a budget scale; MCMC rows from experiments whose per-domain budget was
  allocated with ``--budget`` (default ``naive``: the global budget split equally; ``entropy``: the old
  default, whose experiment names carry no budget token).
* Full runs (no ``-N``) read ``phase1-full-timing.json``, ``benchmark-results.json`` and ``phase1-metrics.json``;
  split runs read ``timing.jsonl``, ``benchmark-results.json`` and ``domain_0/phase2-metrics.json``.
* 2K/4K variants, time series, ``-old`` folders and datasets with more than ``--max-domains`` domains are skipped.

Usage (from the repository root):
    python experiments/analysis/collect_results.py --runs-dir runs --out results.csv
"""
import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

try:
    from experiments.analysis import common
except ModuleNotFoundError:  # executed as a script: put the repository root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.analysis import common

FIELDNAMES = [
    "strategy", "budget_scale", "dataset", "base_name", "n_domains",
    "training_time_sec", "frame_fps", "composite_fps", "total_gaussians",
    "mean_psnr", "mean_ssim", "mean_lpips", "experiment",
]


def experiment_strategy(exp: common.ExperimentName, init_ply: str, budget: str = "naive") -> Optional[str]:
    """Row label for an experiment ("gs" / "mcmc"), None if its runs are not collected."""
    # -scap (scale-capped data) and es-off runs are not part of the paper's results table (strategy-*-es-on-random-...).
    # Every warm-start token is collected (it only matters for time series, which are skipped below), so base
    # datasets submitted with --no-warmstart / --warmstart-anchor t0 are included.
    if exp.early_stopping != "on" or exp.init_ply != init_ply or exp.legacy_old or exp.scale_cap:
        return None
    if exp.strategy == "gs" and exp.budget_scale is None:
        return "gs"
    if exp.strategy == "mcmc" and exp.budget == budget:
        return "mcmc"
    return None


def collect_full(ds_dir: Path, ds: common.DatasetName) -> Optional[dict]:
    """Full (non-split) run."""
    train_sec = (common.read_json(ds_dir / "phase1-full-timing.json") or {}).get("full_train_sec")
    fps = ((common.read_json(ds_dir / "benchmark-results.json") or {}).get("frame") or {}).get("fps")
    metrics = common.read_json(ds_dir / "phase1-metrics.json") or {}
    psnr = metrics.get("mean_psnr")
    if psnr is None and train_sec is None:
        return None
    return dict(training_time_sec=train_sec, frame_fps=fps, composite_fps=fps,
                mean_psnr=psnr, mean_ssim=metrics.get("mean_ssim"), mean_lpips=metrics.get("mean_lpips"))


def collect_split(ds_dir: Path, ds: common.DatasetName) -> Optional[dict]:
    """Split run (GS or MCMC)."""
    train_sec = common.read_event_seconds(ds_dir / "timing.jsonl", "distributed_train_total")
    bench = common.read_json(ds_dir / "benchmark-results.json") or {}
    frame_fps = (bench.get("frame") or {}).get("fps")
    fps = (bench.get("composite") or {}).get("fps")
    metrics = common.read_composited_metrics(ds_dir)
    if metrics["mean_psnr"] is None and train_sec is None:
        return None
    return dict(training_time_sec=train_sec, frame_fps=frame_fps, composite_fps=fps, mean_psnr=metrics["mean_psnr"],
                mean_ssim=metrics["mean_ssim"], mean_lpips=metrics["mean_lpips"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory with the experiment folders (default: runs)")
    ap.add_argument("--out", type=Path, default=Path("results.csv"), help="Output CSV path (default: results.csv)")
    ap.add_argument("--init-ply", default="random", help="Collect experiments with this init PLY (default: random)")
    ap.add_argument("--datasets", nargs="+", default=None, metavar="BASE",
                    help="Only collect these dataset base names, e.g. skull chameleon (default: all)")
    ap.add_argument("--max-domains", type=int, default=32, help="Skip runs with more domains than this (default: 32)")
    ap.add_argument("--budget", choices=("naive", "entropy"), default="naive",
                    help="Collect MCMC experiments with this per-domain budget allocation (default: naive)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"[error] runs directory not found: {args.runs_dir}")

    rows = []
    for exp_dir in common.sort_by_warmstart_preference(p for p in args.runs_dir.iterdir() if p.is_dir()):
        exp = common.parse_experiment_name(exp_dir.name)
        strategy = experiment_strategy(exp, args.init_ply, args.budget) if exp else None
        if strategy is None:
            continue
        for ds_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            ds = common.parse_dataset_name(ds_dir.name)
            if ds.is_old or ds.resolution or ds.timestep is not None:
                continue
            if args.datasets and ds.base not in args.datasets:
                continue
            if ds.num_domains > args.max_domains:
                continue

            row = (collect_split if ds.is_split else collect_full)(ds_dir, ds)
            if row is None:
                print(f"[skip] {strategy}/{ds.folder}: no data found", file=sys.stderr)
                continue
            row.update(
                strategy=strategy, budget_scale=exp.budget_scale, dataset=ds.folder, base_name=ds.base,
                n_domains=ds.num_domains, total_gaussians=common.count_gaussians(ds_dir), experiment=exp.name,
            )
            rows.append(row)

    if not rows:
        print("[error] No rows collected.", file=sys.stderr)
        sys.exit(1)

    rows.sort(key=lambda r: (r["strategy"], r["budget_scale"] or 0.0, r["base_name"], r["n_domains"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[done] Wrote {len(rows)} rows to {args.out}")

    print(f"\n{'strategy':<8} {'scale':>6} {'dataset':<16} {'n_domains':>9} {'train_sec':>10} "
          f"{'frame_fps':>9} {'gaussians':>12} {'psnr':>7}")
    print("-" * 88)
    for r in rows:
        fps = f"{r['frame_fps']:.1f}" if r['frame_fps'] is not None else "N/A"
        psnr = f"{r['mean_psnr']:.2f}" if r['mean_psnr'] is not None else "N/A"
        tsec = f"{r['training_time_sec']:.1f}" if r['training_time_sec'] is not None else "N/A"
        gauss = f"{r['total_gaussians']:,}" if r['total_gaussians'] is not None else "N/A"
        scale = f"{r['budget_scale']:.2f}" if r['budget_scale'] is not None else "  -"
        print(f"{r['strategy']:<8} {scale:>6} {r['dataset']:<16} {r['n_domains']:>9} "
              f"{tsec:>10} {fps:>9} {gauss:>12} {psnr:>7}")


if __name__ == "__main__":
    main()
