# Plotting

`python -m experiments.plotting` turns a runs directory into figures and CSV files. It reads
`<runs-dir>/<experiment>/<dataset>[-<N>]/` (experiment folders named
`strategy-<gs|mcmc>-es-<on|off|target>[-<init>][-scap][-naive-budget][-scale<s>][-<ws>]-<nodes>-nodes`, dataset folders named
`<name>[2K][-T<k>][-<N>]`; see `experiments/analysis/common.py`): per run the metric JSONs
(`phase1-metrics.json`, `domain_0/phase2-metrics.json`), the interval curves (`interval_metrics.csv` for full runs,
`composited_metrics.csv` for split runs, used for PSNR, SSIM and LPIPS alike), `timing.jsonl`,
`training_speed.jsonl` / `densification_events.jsonl`, the TensorBoard event files (final Gaussian count) and,
from `--data-dir`, the preprocessing times in `<dataset>/gt_timing.json` and `ply_timing.json`.
An optional `--grendel` directory (`<experiment>/<dataset>[-<N>]/timing.json` and
`test/ours_<iter>/phase1-metrics.json`) adds the Grendel-GS comparison.

```bash
python -m experiments.plotting --runs-dir runs --data-dir data --output-dir results
python -m experiments.plotting --runs-dir runs --output-dir results --grendel grendel_runs   # + Grendel-GS comparison
python -m experiments.plotting --runs-dir runs --summary-only                                 # print what was found, write nothing
python -m experiments.plotting --runs-dir runs --output-dir results --no-plots                # CSV files only
```

Per-experiment figures land in `<output-dir>/<experiment>/<dataset>/`, node-scaling figures in
`<output-dir>/scaling/node_scaling/`, 1K-vs-2K figures in `<output-dir>/resolution_comparison/`, time-series figures
in `<output-dir>/<experiment>/timeseries/`, and `metrics_summary.csv` / `timing_summary.csv` in `<output-dir>`.
