#!/usr/bin/env python3
"""Compile the interval metrics of all split runs into one CSV (for early-stopping analysis).

Walks ``<runs-dir>/strategy-{gs,mcmc}-es-on-random[-naive-budget][-ws]-<nodes>-nodes[-old]/<dataset>-<N>/`` (see
``common.py`` for the naming convention) and concatenates every ``composited_metrics.csv`` into

    experiment, strategy, budget, is_ws, nodes, dataset, num_domains, step, wall_time_sec, psnr, ssim, lpips

Split datasets only: 2K variants, ``-old`` and ``*timeseries*`` dataset folders and runs without a ``-N`` domain
count (full runs have no composited metrics) are skipped. For time series the dataset column is ``<base>-T<k>``.

Selecting experiments:
    --exclude PATTERN ...   fnmatch patterns of experiment folder names to leave out (e.g. superseded or empty
                            runs: ``--exclude 'strategy-gs-es-on-random-1-nodes' 'strategy-mcmc-*-ws-*-nodes'``).
    --old-fallback          for a dataset folder ``X`` that is missing or looks failed (PSNR range below
                            --min-psnr-gain), use a manually preserved ``X-old`` sibling if it has metrics.
                            Meant for experiments where a run was repeated and the earlier attempt was
                            renamed with an ``-old`` suffix.

Usage (from the repository root):
    python experiments/analysis/compile_early_stopping_metrics.py --runs-dir runs --out early_stopping_metrics.csv
"""
import argparse
import csv
import fnmatch
import sys
from pathlib import Path

try:
    from experiments.analysis import common
except ModuleNotFoundError:  # executed as a script: put the repository root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.analysis import common

OUTPUT_COLUMNS = [
    "experiment", "strategy", "budget", "is_ws", "nodes", "dataset", "num_domains",
    "step", "wall_time_sec", "psnr", "ssim", "lpips",
]


def is_degenerate(metrics_path: Path, min_psnr_gain: float) -> bool:
    """True if the run shows essentially no PSNR improvement (failed/degenerate run)."""
    psnr = [float(row["psnr"]) for row in common.read_metrics_csv_raw(metrics_path)]
    if not psnr:
        return True
    return (max(psnr) - min(psnr)) < min_psnr_gain


def choose_metrics_file(exp_path: Path, folder: str, old_fallback: bool, min_psnr_gain: float):
    """``composited_metrics.csv`` to read for dataset folder ``folder`` (None if there is none)."""
    metrics_path = exp_path / folder / "composited_metrics.csv"
    old_path = exp_path / f"{folder}-old" / "composited_metrics.csv"
    if not metrics_path.is_file():
        return old_path if old_fallback and old_path.is_file() else None
    if old_fallback and old_path.is_file() and is_degenerate(metrics_path, min_psnr_gain):
        return old_path
    return metrics_path


def iter_rows(args):
    """Yield one dict per CSV row across all selected experiments."""
    for exp_path in sorted(p for p in args.runs_dir.iterdir() if p.is_dir()):
        if any(fnmatch.fnmatchcase(exp_path.name, pat) for pat in args.exclude):
            continue
        exp = common.parse_experiment_name(exp_path.name)
        if (exp is None or exp.early_stopping != args.early_stopping or exp.init_ply != args.init_ply
                or exp.scale_cap):
            continue  # not a recognised strategy experiment

        for sub in sorted(p.name for p in exp_path.iterdir() if p.is_dir()):
            ds = common.parse_dataset_name(sub)
            if not ds.is_split or ds.resolution or ds.is_old or "timeseries" in sub:
                continue
            metrics_path = choose_metrics_file(exp_path, sub, args.old_fallback, args.min_psnr_gain)
            if metrics_path is None:
                continue
            for src_row in common.read_metrics_csv_raw(metrics_path):
                yield {
                    "experiment": exp.name,
                    "strategy": exp.strategy,
                    "budget": exp.budget,
                    "is_ws": exp.is_warmstart,
                    "nodes": exp.nodes,
                    "dataset": ds.name,
                    "num_domains": ds.num_domains,
                    **{k: src_row[k] for k in ("step", "wall_time_sec", "psnr", "ssim", "lpips")},
                }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory with the experiment folders (default: runs)")
    ap.add_argument("--out", type=Path, default=Path("early_stopping_metrics.csv"),
                    help="Output CSV path (default: early_stopping_metrics.csv)")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="PATTERN",
                    help="fnmatch patterns of experiment folder names to skip")
    ap.add_argument("--init-ply", default="random", help="Only experiments with this init PLY (default: random)")
    ap.add_argument("--early-stopping", default="on", choices=["on", "off", "target"],
                    help="Only experiments with this early-stopping token (default: on = full-schedule runs; off = --no-early-stopping runs)")
    ap.add_argument("--old-fallback", action="store_true",
                    help="Fall back to a '<dataset>-old' folder for missing/degenerate runs (see above)")
    ap.add_argument("--min-psnr-gain", type=float, default=1.0,
                    help="With --old-fallback: a run whose PSNR range is below this counts as degenerate (default: 1.0)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"ERROR: runs directory not found: {args.runs_dir}")
    rows = list(iter_rows(args))
    if not rows:
        print("ERROR: no rows collected — check --runs-dir and the filters.", file=sys.stderr)
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    experiments = sorted({r["experiment"] for r in rows})
    datasets = sorted({r["dataset"] for r in rows})
    print(f"Wrote {len(rows):,} rows to {args.out}")
    print(f"Experiments ({len(experiments)}): {', '.join(experiments)}")
    print(f"Datasets ({len(datasets)}): {', '.join(datasets)}")


if __name__ == "__main__":
    main()
