#!/usr/bin/env python3
"""Collect the warm-start sweep over time-series runs into a single CSV.

Experiment types, recognised from the experiment folder name (see ``common.py``):

    strategy-gs-es-on-random-ws[<N>]-<nodes>-nodes     sequential warm start (N fine-tune iterations;
                                                       omitted N = ``--default-ws-iters``)
    strategy-gs-es-on-random-nows-<nodes>-nodes        independent full-schedule baseline (no warm start)
    strategy-gs-es-on-random-wst0[<N>]-<nodes>-nodes   T0-anchored warm start

For every full (unsplit) time-series folder ``<base>-T<k>`` inside such an experiment it reads
``phase1-full-timing.json`` and ``phase1-metrics.json`` and writes one row per timestep.

Usage (from the repository root):
    python experiments/analysis/collect_ws_sweep.py --runs-dir runs --out ws_sweep_metrics.csv
"""
import argparse
import csv
import sys
from pathlib import Path

try:
    from experiments.analysis import common
except ModuleNotFoundError:  # executed as a script: put the repository root on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.analysis import common

FIELDNAMES = ["experiment", "experiment_type", "dataset", "timestep", "ws_iterations",
              "is_warmstart", "train_sec", "mean_psnr", "mean_ssim", "mean_lpips"]

EXPERIMENT_TYPES = {"ws": "sequential_ws", "nows": "independent_30k", "wst0": "t0_anchored_ws"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory with the experiment folders (default: runs)")
    ap.add_argument("--out", type=Path, default=Path("ws_sweep_metrics.csv"),
                    help="Output CSV path (default: ws_sweep_metrics.csv)")
    ap.add_argument("--default-ws-iters", type=int, default=4000,
                    help="Fine-tune iterations assumed for -ws/-wst0 experiments that do not record N in the "
                         "folder name (default: 4000, n_iterations of volume_gs_3dgut_warmstart.yaml)")
    ap.add_argument("--datasets", nargs="+", default=None, metavar="BASE",
                    help="Only collect these time-series base names, e.g. jht (default: all)")
    args = ap.parse_args()

    if not args.runs_dir.is_dir():
        sys.exit(f"[error] runs directory not found: {args.runs_dir}")

    rows = []
    for exp_dir in sorted(p for p in args.runs_dir.iterdir() if p.is_dir()):
        exp = common.parse_experiment_name(exp_dir.name)
        if (exp is None or exp.strategy != "gs" or exp.early_stopping != "on" or exp.init_ply != "random"
                or exp.budget != "entropy" or exp.budget_scale is not None or exp.legacy_old or exp.scale_cap
                or exp.warmstart not in EXPERIMENT_TYPES):
            continue
        exp_type = EXPERIMENT_TYPES[exp.warmstart]

        for ts_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            ds = common.parse_dataset_name(ts_dir.name)
            if ds.timestep is None or ds.is_split:  # only full (non-split) time-series folders
                continue
            if args.datasets and ds.series_name not in args.datasets:
                continue

            timing = common.read_json(ts_dir / "phase1-full-timing.json")
            metrics = common.read_json(ts_dir / "phase1-metrics.json")
            if timing is None or metrics is None:
                print(f"[warn] missing data in {ts_dir}", file=sys.stderr)
                continue

            # Does this timestep start from a warm-start PLY? (never T0, never the independent baseline)
            if exp_type == "independent_30k" or ds.timestep == 0:
                is_warmstart, ws_iters = False, ""
            else:
                is_warmstart = True
                ws_iters = exp.ws_iterations if exp.ws_iterations is not None else args.default_ws_iters

            rows.append({
                "experiment": exp.name,
                "experiment_type": exp_type,
                "dataset": ts_dir.name,
                "timestep": ds.timestep,
                "ws_iterations": ws_iters,
                "is_warmstart": is_warmstart,
                "train_sec": timing.get("full_train_sec", ""),
                "mean_psnr": metrics.get("mean_psnr", ""),
                "mean_ssim": metrics.get("mean_ssim", ""),
                "mean_lpips": metrics.get("mean_lpips", ""),
            })

    if not rows:
        print("[error] No rows collected — check --runs-dir", file=sys.stderr)
        sys.exit(1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
