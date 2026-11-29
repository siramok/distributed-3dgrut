# Paper experiments

How to reproduce the experiments of the paper with this repository: data preparation, MCMC budgets, training and
evaluation runs (on ALCF Polaris through PBS, or on a single machine), and the analysis / plotting tools.

> **Status.** The Polaris job scripts have been tested with a dry run (logging stand-ins for `qsub`, `mpiexec` and
> the Python scripts) but not rerun on Polaris since they were restructured. The local path (`mpirun`) is the one
> the repository tests. Differences from the code used for the paper that can affect results are listed in
> [docs/REPRODUCING.md](../docs/REPRODUCING.md).

## Layout

| Path | Purpose |
|---|---|
| `run_benchmark.sh` | Per-dataset driver: train + evaluate one experiment configuration (full / split / time-series modes), locally or inside a PBS job |
| `prepare_datasets.sh` | Data preparation driver: conversion, `random.ply`, domain splitting, GT rendering, 2K variants, view-count ablation |
| `polaris/lib/common.sh` | Shared shell helpers: `run_mpi` (PALS `mpiexec` or `mpirun`), dataset-name parsing, the experiment-name builder `exp_name`, timing / marker files, `qsub` submission |
| `polaris/site.env.example` | Site settings (allocation, queues, filesystems, node layout, MPI launcher, job environment); copy to `polaris/site.env` (gitignored) |
| `polaris/datasets.sh` | Dataset lists, domain counts and the global MCMC budgets |
| `polaris/setup_env.sh` | Builds the job environment on Polaris (virtual environment, PyTorch, layered IceT with the Cray wrappers) |
| `polaris/submit_benchmarks.sh` → `benchmark_job.pbs` | Training / evaluation jobs |
| `polaris/submit_prepare.sh` → `prepare_job.pbs` | Data preparation job |
| `polaris/submit_views_ablation.sh` | View-count ablation GT job (through `submit_prepare.sh`) |
| `polaris/submit_backfill.sh` | Re-run the FPS or culling benchmark on existing runs |
| `polaris/set_gpu_per_rank.sh` | Per-rank GPU binding under PALS |
| `benchmarks/` | `benchmark_render.py` (FPS), `benchmark_culling.py` (boundary culling) |
| `analysis/` | Result collectors and the early-stopping analysis (see `analysis/README.md`) |
| `plotting/` | `python -m experiments.plotting` (see `plotting/README.md`) |

Every script prints its options with `--help`. Run everything from the repository root (the drivers `cd` there
themselves); relative `--data-dir` / `--runs-dir` values are relative to the repository root.

## Setup

* **Local:** `./install_env.sh` (conda environment with CUDA, PyTorch, Open MPI, mpi4py and layered IceT).
  `bash scripts/smoke_test.sh` runs a two-domain end-to-end test on one GPU.
* **Polaris:** `cp experiments/polaris/site.env.example experiments/polaris/site.env`, fill in `PROJECT`,
  `PBS_FILESYSTEMS` and the locations, then `experiments/polaris/setup_env.sh` once on a login node. Every job sources
  `site.env` and runs its `site_activate` function (`module load $CONDA_MODULE`, `conda activate $CONDA_ENV`, the venv,
  `CC=cc CXX=CC THREEDGRUT_MPI_WRAPPER=cray`); module names and versions, package indexes and compilers are site.env
  settings.
  Submit scripts accept `--dry-run` (print the `qsub` commands). Jobs above `QUEUE_MAX_NODES` nodes go to
  `QUEUE_LARGE` (the paper: `visualization` → `prod` above 10 nodes, with a 2-hour minimum walltime) unless `--queue`
  is given.

## Names

* **Datasets** `<base>[<res>][-T<k>][-<N>]`: `skull` (full), `skull-4` (4 domains), `skull2K-4` (2048 px GT),
  `jht-T3` (timestep 3), `jht-T3-8`; view-count variants `skull100` … `skull500` are full datasets.
* **Experiments** (`exp_name` in `polaris/lib/common.sh`; parsed by `analysis/common.py`):
  `strategy-<gs|mcmc>-es-<on|target>-<init>[-scap][-naive-budget][-scale<s>]-<nows|ws[<iters>]|wst0[<iters>]>-<nodes>-nodes`.
  Experiment names keep the `es-on` token for the default full-schedule runs; `es-target` marks runs with the
  optional in-trainer PSNR-target stop (`--early-stopping`). `-scap` marks data prepared with `--scale-cap` (read
  from the data directory's `.gt_config`; `prepare_datasets.sh` rewrites it only in runs that generate `random.ply`
  files). The warm-start token is present in every name (it only affects time series). The analysis tools also
  parse the `es-off` (`--no-early-stopping`) names found in the paper's run trees.
* **Runs** `<runs-dir>/<experiment>/<dataset>/` (split runs: `domain_<i>/` inside). PBS logs and the job's argument
  file (`<job name>.<date>-<time>.<pid>.<n>.args`, one per submission) go to the same folder (time series:
  `<series>[-N]-timeseries/`).

## Data preparation

Input: one folder per volume under the data directory with the raw data (`*.raw` + `spacing.txt`, `*.npz` or
`data.vtu`) and `tf.json`. The JHU turbulence timesteps 1000, 1001, 1010, 1100, 1400 are `jht-T0` … `jht-T4`.

```bash
# Polaris (2 nodes = 8 GT ranks by default; the default domain counts are in polaris/datasets.sh)
experiments/polaris/submit_prepare.sh --datasets skull,chameleon,kingsnake,richtmyer
experiments/polaris/submit_prepare.sh --datasets jht-T0,jht-T1,jht-T2,jht-T3,jht-T4
experiments/polaris/submit_prepare.sh --datasets skull --dataset-splits skull:2,4,8,16,32,64,128,256   # 256 domains
# Local (GT on --ranks ranks)
experiments/prepare_datasets.sh --datasets skull --splits 2,4,8 --ranks 2
```

Per dataset this writes `data.vti`, `metadata.json`, `surface.vtp`, `random.ply` (250K voxel-centre points, padded by
jittered duplication), `<name>-N/domain_*/` (TF-weighted recursive bisection, one ghost layer) with their own
`random.ply`, and the GT: 300 Fibonacci views plus the non-duplicate axis views (304 images; the paper says 306) at
1024 px, masks, `transforms_*.json` and COLMAP files. Time-series timesteps after T0 get no `random.ply` (they
warm-start); the independent baseline (`--no-warmstart`) needs one, e.g.
`for k in 1 2 3 4; do python scripts/generate_init_points.py data/jht-T$k --no-scale-cap; done` (and the same for
their `domain_*` folders).

## MCMC budgets (Section 4.4)

The paper's MCMC runs use the naive budget: the Gaussian count of the single-domain GS run of the dataset divided by
the number of domains, `--budget-mode naive-budget` (counts in `polaris/datasets.sh` → `GLOBAL_BUDGETS`, the
authoritative copy for submissions; `scripts/mcmc_budgets.py` keeps a second copy as its calibration fallback). The full
(single-domain) MCMC runs read their budget from `metadata.global_budget` of the dataset's smallest split
`domain_budgets.json`. The entropy-weighted allocation (tried, not better on Richtmyer–Meshkov) is the default
`--budget-mode entropy`, which reads `<dataset>-N/domain_budgets.json`:

```bash
python scripts/mcmc_budgets.py allocate --dataset-path data/richtmyer-8 --global-budget 578878            # entropy
python scripts/mcmc_budgets.py estimate --data-root data --runs-dir runs/strategy-gs-es-on-random-ws-1-nodes \
    --include-split --write-budgets                                                    # image-based estimates
```

`allocate --allocation naive` writes the same file with `ceil(global budget / N)` per domain (its
`metadata.allocation` says which split it holds). `--budget-mode entropy` trains with whatever that file holds and
names the experiment without `-naive-budget`; the paper's naive runs use `--budget-mode naive-budget`, which does
not read the file. `allocate` refuses to replace an existing `domain_budgets.json` unless `--force` is given
(`estimate --write-budgets` skips existing files unless `--force-budgets`). `--budget-scale S` multiplies every budget (recorded as `-scale<S>`).

## Experiments

Each row lists the Polaris submission; the local equivalent is `experiments/run_benchmark.sh` with the same training
options and dataset arguments (plus `--data-dir` / `--runs-dir`), run on a machine with as many GPUs as domains or
with `DISTRIBUTED_GPUS` mapping several ranks onto one GPU. The default steps per mode are the ones run for the
paper: full and split runs train, compute the interval-checkpoint metrics (`interval_metrics.csv` /
`composited_metrics.csv`) and the early-stopping analysis, render the test views (`render.py` / IceT composite) and
run the FPS and culling benchmarks; full time-series timesteps train and compute the interval metrics (the trainer's
own test pass writes the `phase1-metrics.json` that `collect_ws_sweep.py` reads); split time-series timesteps train,
render the IceT composite and compute the composited interval metrics. `--steps` replaces the defaults for every mode
(e.g. `--steps train,metrics,render,fps,culling` adds FPS / culling to time series). A training failure stops the
dataset (and the rest of its time series); a failed evaluation step is reported and the next step runs. The exit
status is 1 if anything failed.

Time series are trained in timestep order, one job per series and domain count, and only the listed timesteps are
trained: `submit_benchmarks.sh jht-T0-8` trains T0 alone. List all timesteps, or let discovery
(`--dataset-type timeseries`) list them. A timestep whose predecessor is not in the list warm-starts from the
predecessor's run in the experiment folder, if any.

`--early-stopping` (off by default) enables the in-trainer PSNR-target stop for every run, full runs included;
such runs are named `es-target`.

| Paper | Commands | Outputs / analysis |
|---|---|---|
| Tables 1 and 3: weak scaling, GS vs MCMC, 1–256 domains | `submit_benchmarks.sh skull skull-2 skull-4 … skull-64` (likewise chameleon, kingsnake, richtmyer; kingsnake up to `-128`; 128/256 domains need those splits from `--dataset-splits`); MCMC: add `--strategy mcmc --budget-mode naive-budget` | `python -m experiments.plotting` node-scaling figures (`scaling/node_scaling/`), `metrics_summary.csv`, `timing_summary.csv`; `analysis/collect_results.py` |
| Table 2: memory footprint | the runs above | no script in this repository computes it; the Gaussian counts are in each run's TensorBoard log (`num_particles`, used by the summary-table figure) and `export_last.ply` |
| Table 4: 1K vs 2K resolution | `submit_prepare.sh --multi-res --datasets skull` (new or already prepared dataset: creates `skull2K[-N]/` with `prepare_multiresolution.py` and renders the missing 2048 px GT), or only some variants: `submit_prepare.sh --gt-only --force-gt --datasets skull2K,skull2K-64` renders exactly `skull2K` and the domains of `skull2K-64` (creates the variants from `skull` if needed; add `--splits 2,4` to also render `skull2K-2`, `skull2K-4`); then `submit_benchmarks.sh skull2K skull2K-4 …` next to the 1K runs | plotting `resolution_comparison/` |
| Table 5, Figs. 7, 8, 10: temporal fine-tuning (T0 30k iterations from the voxel init, T1–T4 4k warm start) | `submit_benchmarks.sh jht-T0 jht-T1 jht-T2 jht-T3 jht-T4` and per domain count `submit_benchmarks.sh jht-T0-8 … jht-T4-8`; fine-tune from T0 instead of the previous timestep (drift comparison): `--warmstart-anchor t0`; fine-tune iteration ablation (500–6000): `--ws-iterations N`; independent baseline: `--no-warmstart` | `analysis/collect_ws_sweep.py`; plotting `<experiment>/timeseries/` |
| Fig. 9: view-count ablation (100–500 views) | `submit_views_ablation.sh` (GT of `skull100` … `richtmyer500`), then `submit_benchmarks.sh skull100 skull200 skull400 skull500 …`; 300 views are the base runs | plotting per-dataset metrics / `metrics_summary.csv` (figure provenance by topic only) |
| Fig. 11: boundary culling (none / centre-based / fragment) | part of every run (`benchmark_culling.py`, modes `none gaussian fragment`); re-run on existing runs: `submit_backfill.sh --step culling` | `domain_<i>/culling_benchmark/culling-benchmark-results.json` (full runs: `culling_benchmark/`); the script that compiled the paper's figure is not in the repository |
| Section 4.3: PSNR-based early termination | post hoc from the interval checkpoints of the runs above (`compute_*_metrics.py` + `analyze_early_stopping.py`, run by the driver); the optional in-trainer stop: `--early-stopping` (`es-target` experiments) | `analysis/compile_early_stopping_metrics.py`, `analysis/analyze_early_stopping.py <run>/composited_metrics.csv`; plotting early-stopping figures |
| Section 4.4: MCMC budgets | see "MCMC budgets"; scaled entropy budgets: `--strategy mcmc --budget-scale 0.8` | `analysis/compare_budgets.py` |
| FPS (Tables 1/3) | part of every run (`benchmark_render.py`); re-run: `submit_backfill.sh --step fps [--skip-existing]` | `benchmark-results.json` |

The Grendel-GS and RetinaGS baselines were run outside this repository; `python -m experiments.plotting --grendel DIR`
reads Grendel-GS outputs.

## Analysis and plotting

```bash
python experiments/analysis/collect_results.py --runs-dir runs --out results.csv
python experiments/analysis/collect_ws_sweep.py --runs-dir runs --out ws_sweep_metrics.csv
python experiments/analysis/compare_budgets.py --runs-dir runs --data-dir data --out budget_vs_actual.csv
python experiments/analysis/compile_early_stopping_metrics.py --runs-dir runs --out early_stopping_metrics.csv \
    --exclude 'strategy-gs-es-on-random-1-nodes' 'strategy-mcmc-es-on-random-ws-*-nodes' \
              '*-scale*' '*-nows-*' '*-wst0*' '*-ws[0-9]*' --old-fallback
python experiments/analysis/analyze_early_stopping.py runs/<experiment>/<dataset>-4/composited_metrics.csv
python -m experiments.plotting --runs-dir runs --data-dir data --output-dir results
```

Pass `--runs-dir` / `--data-dir` explicitly; the defaults are relative to the current directory (and for
`scripts/mcmc_budgets.py estimate` to the repository root).

The `compile_early_stopping_metrics.py` options above select the experiments of the paper's early-stopping table
from the paper's run tree: there, `strategy-gs-es-on-random-1-nodes-old` holds the single-domain GS runs used in the
table (both it and `strategy-gs-es-on-random-1-nodes` would be read otherwise), the
`strategy-mcmc-es-on-random-ws-*-nodes` experiments are empty, and the table covers only
`strategy-*-es-on-random[-naive-budget][-ws]-<N>-nodes[-old]` (no budget-scale or warm-start-sweep experiments);
`--old-fallback` reads a `<dataset>-old` folder in place of a failed run. On new runs no options are needed.

## Local runs

```bash
W=/tmp/insitu-work   # any directory outside the repository
python scripts/make_synthetic_volume.py $W/data/synthetic --name synthetic --size 64 64 64
DISTRIBUTED_GPUS=0 experiments/prepare_datasets.sh --data-dir $W/data --datasets synthetic --splits 2 \
    --base-points 20000 --gt-resolution 256 --views 100 --in-place --ranks 2
DISTRIBUTED_GPUS=0 experiments/run_benchmark.sh --data-dir $W/data --runs-dir $W/runs \
    --override n_iterations=600 --override interval_checkpoint.frequency=300 --override num_workers=2 \
    --fps-warmup 10 --fps-frames 50 synthetic synthetic-2
```

`MPIRUN` / `MPIRUN_ARGS` choose the launcher (default `mpirun`, with `--bind-to none` for Open MPI). Ranks map onto
`DISTRIBUTED_GPUS` (or `CUDA_VISIBLE_DEVICES`), `train.py` runs on the last listed GPU. Without `polaris/site.env`
`MPI_LAUNCHER` is `mpirun`; on Polaris `site.env` sets it to `pals`.

## Known limitations

* MCMC budget of full time-series runs: the full (single-domain) MCMC budget is looked up in
  `<series>-N/domain_budgets.json` (e.g. `jht-4/`), but time-series splits are named `jht-T<k>-N`, so full MCMC
  timesteps get no budget and train with the config default, as in the paper.
* `--no-warmstart` timesteps after T0 need a `random.ply`, which `prepare_datasets.sh` does not generate for them (see
  "Data preparation").
* GT view count: 300 Fibonacci views give 304 rendered views (an axis view is dropped when it or its opposite lies
  within ~2.5° of a Fibonacci view; at 300 views this drops ±Y); the paper states 306.
* The global MCMC budgets exist twice: `GLOBAL_BUDGETS` in `polaris/datasets.sh` (used by the job scripts) and
  `_KNOWN_ACTUAL_COUNTS` in `scripts/mcmc_budgets.py` (calibration fallback of `estimate`); keep them in sync.
