#!/usr/bin/env bash
# Submit PBS training/evaluation jobs (benchmark_job.pbs -> experiments/run_benchmark.sh), one per dataset;
# the timesteps of a time series (per domain count) share one job because each warm-starts from the previous one.
# Nodes: 1 for full datasets, ceil(N / RANKS_PER_NODE) for N domains. Logs and the job's argument file go to
# <runs-dir>/<experiment>/<dataset>/ (time series: <runs-dir>/<experiment>/<series>[-N]-timeseries/).
# Site settings (project, queues, filesystems, environment): experiments/polaris/site.env.
set -euo pipefail
# shellcheck disable=SC2034  # QUEUE_EXPLICIT: read by lib/common.sh

# shellcheck source-path=SCRIPTDIR source=lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

WALLTIME="01:00:00"
WALLTIME_TIMESERIES="01:30:00"
NNODES_OVERRIDE=""
DATASET_TYPE="all"
SPLIT_FILTER=""
STRATEGY="gs"
INIT_PLY="random"  # the only init PLY the pipeline generates (experiment-name token)
EARLY_STOPPING="false"
BUDGET_MODE="naive-budget"
BUDGET_SCALE=""
WS_ITERATIONS=""
WARMSTART_ENABLED="true"
WARMSTART_ANCHOR="prev"
EXPERIMENT=""
EXTRA_ARGS=()
CLI_DATASETS=()

usage() {
    cat << EOF
Usage: experiments/polaris/submit_benchmarks.sh [OPTIONS] [DATASET...]

Submit one job per dataset (default: every dataset folder in the data directory of --dataset-type), or one
job per time series (all its listed timesteps, trained in order with warm start).

PBS:
  --project P            allocation (default from site.env: ${PROJECT:-<unset>})
  --queue Q              queue (default from site.env: ${QUEUE:-<unset>}; jobs above QUEUE_MAX_NODES=$QUEUE_MAX_NODES
                         nodes go to ${QUEUE_LARGE:-<unset>} unless --queue is given)
  --walltime T           walltime of single-dataset jobs (default: $WALLTIME)
  --walltime-ts T        walltime of time-series jobs (default: $WALLTIME_TIMESERIES)
  --nodes N              node count of split jobs (default: ceil(domains / $RANKS_PER_NODE))
  --dry-run              print the qsub commands instead of submitting

Datasets:
  --data-dir DIR         dataset root (default: $(abs_path "$DATA_DIR"))
  --runs-dir DIR         run root (default: $(abs_path "$RUNS_DIR"))
  --dataset-type TYPE    without DATASET arguments: all | full | split | timeseries (full and split time series)
  --split-filter N       without DATASET arguments: only split datasets with N domains

Training (passed to run_benchmark.sh; see experiments/run_benchmark.sh --help):
  --strategy gs|mcmc, --early-stopping / --no-early-stopping,
  --budget-mode entropy|naive-budget, --budget-scale S, --warmstart / --no-warmstart,
  --warmstart-anchor prev|t0, --ws-iterations N, --override KEY=VALUE, --steps LIST,
  --fps-warmup N, --fps-frames N, --experiment NAME

Examples:
  $0 skull skull-4 skull-8                               # GS, one job each
  $0 --strategy mcmc --budget-mode naive-budget --budget-scale 0.8 --dataset-type split
  $0 jht-T0 jht-T1 jht-T2 jht-T3 jht-T4                  # one job: T0 30k iterations, T1..T4 4k warm start
  $0 --ws-iterations 1000 jht-T0-8 jht-T1-8 jht-T2-8     # fine-tune iteration ablation (Fig. 10)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --project) PROJECT="$2"; shift 2 ;;
        --queue) QUEUE="$2"; QUEUE_EXPLICIT=true; shift 2 ;;
        --walltime) WALLTIME="$2"; shift 2 ;;
        --walltime-ts) WALLTIME_TIMESERIES="$2"; shift 2 ;;
        --nodes) NNODES_OVERRIDE="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --dataset-type) DATASET_TYPE="$2"; shift 2 ;;
        --split-filter) SPLIT_FILTER="$2"; shift 2 ;;
        --strategy) STRATEGY="$2"; shift 2 ;;
        --strategy=*) STRATEGY="${1#*=}"; shift ;;
        --early-stopping) EARLY_STOPPING=true; shift ;;
        --no-early-stopping) EARLY_STOPPING=false; shift ;;
        --budget-mode) BUDGET_MODE="$2"; shift 2 ;;
        --budget-scale) BUDGET_SCALE="$2"; shift 2 ;;
        --ws-iterations) WS_ITERATIONS="$2"; shift 2 ;;
        --warmstart) WARMSTART_ENABLED=true; shift ;;
        --no-warmstart) WARMSTART_ENABLED=false; shift ;;
        --warmstart-anchor) WARMSTART_ANCHOR="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --steps) validate_steps "$2"; EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --override | --fps-warmup | --fps-frames) EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        -h | --help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) CLI_DATASETS+=("${1%/}"); shift ;;
    esac
done
[[ -z "$WARMSTART_ANCHOR" ]] && WARMSTART_ANCHOR=prev
validate_training_options
DATA_DIR="$(abs_path "$DATA_DIR")"
RUNS_DIR="$(abs_path "$RUNS_DIR")"
[[ -d "$DATA_DIR" ]] || die "data directory not found: $DATA_DIR"
load_gt_config "$DATA_DIR"
JOB_SCRIPT="$INSITU_POLARIS_DIR/benchmark_job.pbs"

# Datasets to submit
DATASETS=()
if ((${#CLI_DATASETS[@]} > 0)); then
    for ds in "${CLI_DATASETS[@]}"; do
        if [[ -d "$DATA_DIR/$ds" ]]; then DATASETS+=("$ds"); else warn "dataset not found: $DATA_DIR/$ds (skipped)"; fi
    done
else
    for path in "$DATA_DIR"/*/; do
        ds="$(basename "$path")"
        cls="$(ds_class "$ds")"
        case "$DATASET_TYPE" in
            all) ;;
            full | split) [[ "$cls" == "$DATASET_TYPE" ]] || continue ;;
            timeseries) [[ "$cls" == timeseries* ]] || continue ;;
            *) die "invalid --dataset-type '$DATASET_TYPE' (all, full, split, timeseries)" ;;
        esac
        if [[ -n "$SPLIT_FILTER" ]]; then
            ds_is_split "$ds" && [[ "$(ds_split_count "$ds")" == "$SPLIT_FILTER" ]] || continue
        fi
        DATASETS+=("$ds")
    done
fi
((${#DATASETS[@]} > 0)) || die "no datasets to submit (data dir $DATA_DIR, type $DATASET_TYPE)"

# run_benchmark.sh arguments shared by every job
COMMON_ARGS=(--data-dir "$DATA_DIR" --runs-dir "$RUNS_DIR" --strategy "$STRATEGY"
    --budget-mode "$BUDGET_MODE" --warmstart-anchor "$WARMSTART_ANCHOR")
[[ "$EARLY_STOPPING" == "true" ]] && COMMON_ARGS+=(--early-stopping) || COMMON_ARGS+=(--no-early-stopping)
[[ "$WARMSTART_ENABLED" == "true" ]] && COMMON_ARGS+=(--warmstart) || COMMON_ARGS+=(--no-warmstart)
[[ -n "$BUDGET_SCALE" ]] && COMMON_ARGS+=(--budget-scale "$BUDGET_SCALE")
[[ -n "$WS_ITERATIONS" ]] && COMMON_ARGS+=(--ws-iterations "$WS_ITERATIONS")
[[ -n "$EXPERIMENT" ]] && COMMON_ARGS+=(--experiment "$EXPERIMENT")
COMMON_ARGS+=("${EXTRA_ARGS[@]}")

# submit_one JOBNAME NODES WALLTIME LOG_LABEL DATASET...
SUBMITTED=0
submit_one() {
    local name="$1" nodes="$2" walltime="$3" label="$4"
    shift 4
    local exp="${EXPERIMENT:-$(exp_name "$nodes")}"
    local log_dir="$RUNS_DIR/$exp/$label"
    info "$name: $* ($nodes node(s), experiment $exp)"
    pbs_submit "$name" "$nodes" "$walltime" "$log_dir" "$JOB_SCRIPT" "${COMMON_ARGS[@]}" "$@"
    SUBMITTED=$((SUBMITTED + 1))
}

split_nodes() {  # split_nodes N
    if [[ -n "$NNODES_OVERRIDE" ]]; then echo "$NNODES_OVERRIDE"; else nodes_for_ranks "$1"; fi
}

# Time series: one job per series and domain count, timesteps in order
declare -A CHAINS=()
SINGLE=()
for ds in "${DATASETS[@]}"; do
    if ds_is_timeseries "$ds"; then
        key="$(ds_series "$ds")"
        ds_is_split "$ds" && key+="-$(ds_split_count "$ds")"
        CHAINS[$key]+="$(printf '%06d' "$(ds_timestep "$ds")") $ds"$'\n'
    else
        SINGLE+=("$ds")
    fi
done
if ((${#CHAINS[@]} > 0)); then
    mapfile -t chain_keys < <(printf '%s\n' "${!CHAINS[@]}" | sort)
    for key in "${chain_keys[@]}"; do
        mapfile -t chain < <(printf '%s' "${CHAINS[$key]}" | sort | awk '!seen[$2]++ { print $2 }')
        nodes=1
        ds_is_split "${chain[0]}" && nodes="$(split_nodes "$(ds_split_count "${chain[0]}")")"
        submit_one "3DGS_${key}_T0-T$((${#chain[@]} - 1))" "$nodes" "$WALLTIME_TIMESERIES" "${key}-timeseries" "${chain[@]}"
    done
fi
for ds in "${SINGLE[@]}"; do
    nodes=1
    ds_is_split "$ds" && nodes="$(split_nodes "$(ds_split_count "$ds")")"
    submit_one "3DGS_${ds}" "$nodes" "$WALLTIME" "$ds" "$ds"
done
info "submitted $SUBMITTED job(s)${DRY_RUN:+ (dry run)}"
