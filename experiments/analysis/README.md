# Analysis tools

Small command-line tools that read the run directories written by the training pipeline and aggregate them into
CSV files or text tables. A run directory has the layout `<runs-dir>/<experiment>/<dataset>[-<N>]/`, where the
experiment folder is named `strategy-<gs|mcmc>-es-<on|off|target>[-<init>][-scap][-naive-budget][-scale<s>][-<ws>]-<nodes>-nodes`
(`<ws>` is `nows`, `ws[<iters>]` or `wst0[<iters>]`; some runs in the paper's run trees have none) and the dataset
folder is `<name>[2K][-T<k>][-<N>]` (`-N` = split into N domains, `-T<k>` = timestep of a time series). Split runs
hold `domain_<i>/` subfolders plus `timing.jsonl`, `composited_metrics.csv` and `benchmark-results.json`; full runs
hold `interval_metrics.csv`, `phase1-metrics.json` and so on. `common.py` is the single place that parses these
names and reads the PLY headers, `timing.jsonl` and the metric files.

Run each tool from the repository root; all inputs and outputs are command-line arguments with defaults relative to
the current directory (see `--help`):

```bash
python experiments/analysis/collect_results.py --runs-dir runs --out results.csv          # final results of the base datasets
python experiments/analysis/collect_ws_sweep.py --runs-dir runs --out ws_sweep_metrics.csv # warm-start sweep over time series
python experiments/analysis/compare_budgets.py --runs-dir runs --data-dir data --out budget_vs_actual.csv
python experiments/analysis/compile_early_stopping_metrics.py --runs-dir runs --out early_stopping_metrics.csv \
    --exclude 'strategy-gs-es-on-random-1-nodes' 'strategy-mcmc-es-on-random-ws-*-nodes' \
              '*-scale*' '*-nows-*' '*-wst0*' '*-ws[0-9]*' --old-fallback   # = the paper's table (see ../README.md)
python experiments/analysis/analyze_early_stopping.py runs/<experiment>/<dataset>-4/composited_metrics.csv
```
