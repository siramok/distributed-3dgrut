#!/usr/bin/env python3
"""Compare estimated Gaussian budgets (``domain_budgets.json``) with the Gaussian counts of the GS runs.

For every split dataset ``<data-dir>/<dataset>-<N>/domain_budgets.json`` the script writes one row per domain:
the estimated budget, the actual Gaussian count of the GS run (``<domain>/export_last.ply``), their ratio, the
composited PSNR / training time of the GS run, and, for each MCMC budget scale, the scaled budget and the
composited PSNR / training time of the matching MCMC run.

GS runs come from ``strategy-gs-es-on-random[-<ws>]-<N>-nodes`` and MCMC runs from
``strategy-mcmc-es-on-random-scale<s>[-<ws>]-<N>-nodes`` experiments (any node count and warm-start token; when a
dataset is in several, the one without a token wins, then ``-ws``, then ``-nows`` / ``-wst0``; see ``common.py``).

Usage (from the repository root):
    python experiments/analysis/compare_budgets.py --runs-dir runs --data-dir data --out budget_vs_actual.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

try:
    from experiments.analysis import common
except ModuleNotFoundError:  # executed as a script: put the repository root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.analysis import common

DEFAULT_SCALES = [0.7, 0.8, 0.9, 1.0]


def find_runs(runs_dir: Path):
    """Return (GS experiment dirs, {scale: MCMC experiment dirs}) in preference order: no warm-start token, then
    ``-ws``, then ``-nows`` / ``-wst0`` (folder name order within each group; see common.sort_by_warmstart_preference)."""
    gs_dirs: list[Path] = []
    mcmc_dirs: dict[float, list[Path]] = {}
    for d in common.sort_by_warmstart_preference(p for p in runs_dir.iterdir() if p.is_dir()):
        exp = common.parse_experiment_name(d.name)
        if (exp is None or exp.early_stopping != "on" or exp.init_ply != "random" or exp.budget != "entropy"
                or exp.legacy_old or exp.scale_cap):
            continue
        if exp.strategy == "gs" and exp.budget_scale is None:
            gs_dirs.append(d)
        elif exp.strategy == "mcmc" and exp.budget_scale is not None:
            mcmc_dirs.setdefault(exp.budget_scale, []).append(d)
    return gs_dirs, mcmc_dirs


def find_dataset_dir(experiment_dirs: list[Path], ds_name: str) -> Optional[Path]:
    """First experiment (in the order of :func:`find_runs`) that contains a ``ds_name`` run folder."""
    for run_dir in experiment_dirs:
        candidate = run_dir / ds_name
        if candidate.is_dir():
            return candidate
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory with the experiment folders (default: runs)")
    ap.add_argument("--data-dir", type=Path, default=Path("data"),
                    help="Directory with <dataset>-<N>/domain_budgets.json (default: data)")
    ap.add_argument("--out", type=Path, default=Path("budget_vs_actual.csv"),
                    help="Output CSV path (default: budget_vs_actual.csv)")
    ap.add_argument("--scales", type=float, nargs="+", default=DEFAULT_SCALES,
                    help="MCMC budget scales to include (default: 0.7 0.8 0.9 1.0)")
    ap.add_argument("--max-domains", type=int, default=32, help="Skip datasets with more domains than this (default: 32)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"[error] runs directory not found: {args.runs_dir}")
    gs_dirs, mcmc_dirs = find_runs(args.runs_dir)

    rows = []
    for budget_file in sorted(args.data_dir.glob("*/domain_budgets.json")):
        ds = common.parse_dataset_name(budget_file.parent.name)
        if not ds.is_split or ds.timestep is not None or ds.num_domains > args.max_domains:
            continue
        ds_name = ds.folder
        budgets: dict = json.loads(budget_file.read_text()).get("budgets", {})

        # GS run and its dataset-level metrics
        gs_dir = find_dataset_dir(gs_dirs, ds_name)
        gs_psnr = common.read_psnr(gs_dir) if gs_dir else None
        gs_time = common.read_event_seconds(gs_dir / "timing.jsonl") if gs_dir else None

        # MCMC runs for each scale
        mcmc_metrics: dict[float, dict] = {}
        for scale in args.scales:
            mcmc_dir = find_dataset_dir(mcmc_dirs.get(scale, []), ds_name)
            mcmc_metrics[scale] = {
                "psnr": common.read_psnr(mcmc_dir) if mcmc_dir else None,
                "time": common.read_event_seconds(mcmc_dir / "timing.jsonl") if mcmc_dir else None,
            }

        for domain, estimated in sorted(budgets.items()):
            actual = common.read_ply_vertex_count(gs_dir / domain / "export_last.ply") if gs_dir is not None else None
            row = {
                "dataset": ds_name,
                "base_name": ds.name,
                "n_domains": ds.num_domains,
                "domain": domain,
                "estimated_budget": estimated,
                "actual_gs_count": actual if actual is not None else "",
                "ratio": f"{actual / estimated:.3f}" if actual is not None else "",
                "gs_psnr": f"{gs_psnr:.4f}" if gs_psnr is not None else "",
                "gs_train_sec": f"{gs_time:.1f}" if gs_time is not None else "",
            }
            for scale in args.scales:
                m_psnr = mcmc_metrics[scale]["psnr"]
                m_time = mcmc_metrics[scale]["time"]
                row[f"budget_scale{scale}"] = int(round(estimated * scale))
                row[f"mcmc_psnr_{scale}"] = f"{m_psnr:.4f}" if m_psnr is not None else ""
                row[f"mcmc_train_sec_{scale}"] = f"{m_time:.1f}" if m_time is not None else ""
            rows.append(row)

    scale_cols = []
    for scale in args.scales:
        scale_cols += [f"budget_scale{scale}", f"mcmc_psnr_{scale}", f"mcmc_train_sec_{scale}"]
    fieldnames = [
        "dataset", "base_name", "n_domains", "domain",
        "estimated_budget", "actual_gs_count", "ratio",
        "gs_psnr", "gs_train_sec",
    ] + scale_cols
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
