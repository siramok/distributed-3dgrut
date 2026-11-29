#!/usr/bin/env bash
# Train and evaluate datasets for one experiment configuration (the per-dataset driver of the paper experiments).
#
# The mode follows from the dataset name (<base>[<res>][-T<k>][-<N>]); default steps = those run for the paper:
#   full              skull       train.py (its test pass writes phase1-metrics.json) -> compute_checkpoint_metrics
#                                 + analyze_early_stopping -> render.py -> benchmark_render (FPS) -> benchmark_culling
#   split             skull-4     train_domains (N ranks) -> render_domains (IceT composite) -> benchmark_render
#                                 -> benchmark_culling -> compute_composited_metrics + analyze_early_stopping
#   timeseries        jht-T1      train.py -> compute_checkpoint_metrics + analyze_early_stopping; T>0 warm-starts
#                                 from the previous timestep (configs/apps/*_warmstart.yaml)
#   timeseries-split  jht-T1-8    train_domains -> render_domains -> compute_composited_metrics + analyze_early_stopping;
#                                 every domain warm-starts from the same domain of the previous timestep
# --steps replaces these defaults for every mode (e.g. --steps train,metrics,render,fps,culling for time series).
# Time-series datasets are grouped per series (and domain count), sorted by timestep and trained in order. Only the
# listed timesteps are trained (a single listed timestep does not continue through the later ones); a timestep
# whose predecessor is not in the list warm-starts from that predecessor's run in the experiment folder if there is
# one (--warmstart-anchor t0: always from T0). Outputs go to <runs-dir>/<experiment>/<dataset>/;
# <experiment> is the exp_name() of experiments/polaris/lib/common.sh unless --experiment is given.
# A training failure stops the dataset (and the rest of its time series); a failed evaluation step is reported
# and the next step runs. The exit status is 1 if anything failed.
#
# Local use (one machine, MPI_LAUNCHER=mpirun, the default without experiments/polaris/site.env):
#   DATA_DIR    datasets prepared by experiments/prepare_datasets.sh (or scripts/smoke_test.sh's layout):
#               <data>/<name>/ with GT + random.ply, <data>/<name>-N/domain_*/ for split runs   (default: <repo>/data)
#   RUNS_DIR    output root                                                                     (default: <repo>/runs)
#   MPIRUN      launcher command (default: mpirun; Open MPI gets "--bind-to none" unless MPIRUN_ARGS is set,
#               e.g. MPIRUN_ARGS="--oversubscribe --bind-to none" for more ranks than cores)
#   GPUs        ranks map onto DISTRIBUTED_GPUS (rank r -> entry r mod len, reversed) or CUDA_VISIBLE_DEVICES;
#               train.py runs on the last DISTRIBUTED_GPUS entry. DISTRIBUTED_GPUS=0 puts everything on GPU 0.
#   Example (synthetic volume, 2 domains, shortened schedule):
#     DATA_DIR=/tmp/work/data RUNS_DIR=/tmp/work/runs DISTRIBUTED_GPUS=0 experiments/run_benchmark.sh \
#         --override n_iterations=600 --override interval_checkpoint.frequency=300 --override num_workers=2 \
#         --fps-warmup 10 --fps-frames 50 synthetic synthetic-2
# On Polaris, experiments/polaris/submit_benchmarks.sh runs this script inside PBS jobs (benchmark_job.pbs).
set -euo pipefail
# shellcheck disable=SC2034  # NNODES: read by lib/common.sh

# shellcheck source-path=SCRIPTDIR source=polaris/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/polaris/lib/common.sh"

usage() {
    cat << EOF
Usage: experiments/run_benchmark.sh [OPTIONS] [DATASET...]

Train and evaluate the given datasets (default: every dataset folder in the data directory, see --dataset-type).
Every option has an environment-variable equivalent (in brackets) that sets its default.

Training:
  --strategy gs|mcmc          [STRATEGY] training strategy / config family (default: gs)
  --early-stopping            [EARLY_STOPPING=true] stop each run (full and split) at local val PSNR >=
                              early_stopping.target_psnr; experiment token es-target
  --no-early-stopping         train the full schedule (default)
  --budget-mode MODE          [BUDGET_MODE] MCMC per-domain budget: naive-budget (the global budget split equally:
                              ceil(GLOBAL_BUDGETS[base] / N), experiments/polaris/datasets.sh; default) or entropy
                              (domain_budgets.json, scripts/mcmc_budgets.py allocate)
  --budget-scale S            [BUDGET_SCALE] factor on every MCMC budget, recorded as -scale<S> (default: none)
  --warmstart / --no-warmstart
                              [WARMSTART_ENABLED] time series: warm-start T>0 from the previous timestep (default)
                              or train every timestep from its init PLY (-nows)
  --warmstart-anchor prev|t0  [WARMSTART_ANCHOR] warm-start from the previous timestep (default) or from T0 (-wst0)
  --ws-iterations N           [WS_ITERATIONS] iterations of every warm-started run (default: the warm-start
                              config's n_iterations, 4000); recorded as -ws<N> / -wst0<N>
  --override KEY=VALUE        extra Hydra override for every training run (repeatable), e.g. n_iterations=600

Evaluation:
  --steps LIST                [STEPS] comma-separated subset of train,metrics,render,fps,culling for every mode
                              (default: as for the paper: full and split runs all five, time series train,metrics,
                              split time series train,render,metrics; without train the runs must exist)
  --fps-warmup N, --fps-frames N
                              [FPS_WARMUP_FRAMES, FPS_NUM_FRAMES] frames of benchmark_render / benchmark_culling
                              (default: the scripts' 50 / 500)

Locations and naming:
  --data-dir DIR              [DATA_DIR] dataset root (default: <repo>/data)
  --runs-dir DIR              [RUNS_DIR] output root (default: <repo>/runs)
  --experiment NAME           [EXPERIMENT] experiment folder name (default: built from the options above)
  --nodes N                   [NNODES] node count in the experiment name outside PBS (default: 1; in a PBS job
                              the job's node count)
  --dataset-type TYPE         [DATASET_TYPE] without DATASET arguments: all | full | split | timeseries (default: all)
  -h, --help                  show this help

Time series: only the listed timesteps are trained, in timestep order (list T0..Tn to train a whole series).
EOF
}

STRATEGY="${STRATEGY:-gs}"
INIT_PLY=random  # init points: random.ply of each dataset dir (scripts/generate_init_points.py); name token
EARLY_STOPPING="${EARLY_STOPPING:-false}"
BUDGET_MODE="${BUDGET_MODE:-naive-budget}"
BUDGET_SCALE="${BUDGET_SCALE:-}"
WARMSTART_ENABLED="${WARMSTART_ENABLED:-true}"
WARMSTART_ANCHOR="${WARMSTART_ANCHOR:-prev}"
WS_ITERATIONS="${WS_ITERATIONS:-}"
STEPS="${STEPS:-}"  # empty: the per-mode defaults below
STEPS_FULL="train,metrics,render,fps,culling"
STEPS_SPLIT="train,render,fps,culling,metrics"
STEPS_TIMESERIES="train,metrics"
STEPS_TIMESERIES_SPLIT="train,render,metrics"
FPS_WARMUP_FRAMES="${FPS_WARMUP_FRAMES:-}"
FPS_NUM_FRAMES="${FPS_NUM_FRAMES:-}"
EXPERIMENT="${EXPERIMENT:-}"
DATASET_TYPE="${DATASET_TYPE:-all}"
OVERRIDES=()
DATASETS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --strategy) STRATEGY="$2"; shift 2 ;;
        --strategy=*) STRATEGY="${1#*=}"; shift ;;
        --early-stopping) EARLY_STOPPING=true; shift ;;
        --no-early-stopping) EARLY_STOPPING=false; shift ;;
        --budget-mode) BUDGET_MODE="$2"; shift 2 ;;
        --budget-scale) BUDGET_SCALE="$2"; shift 2 ;;
        --warmstart) WARMSTART_ENABLED=true; shift ;;
        --no-warmstart) WARMSTART_ENABLED=false; shift ;;
        --warmstart-anchor) WARMSTART_ANCHOR="$2"; shift 2 ;;
        --warmstart-anchor=*) WARMSTART_ANCHOR="${1#*=}"; shift ;;
        --ws-iterations) WS_ITERATIONS="$2"; shift 2 ;;
        --override) OVERRIDES+=("$2"); shift 2 ;;
        --steps) STEPS="$2"; shift 2 ;;
        --fps-warmup) FPS_WARMUP_FRAMES="$2"; shift 2 ;;
        --fps-frames) FPS_NUM_FRAMES="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --experiment) EXPERIMENT="$2"; shift 2 ;;
        --nodes) NNODES="$2"; shift 2 ;;
        --dataset-type) DATASET_TYPE="$2"; shift 2 ;;
        --dataset-type=*) DATASET_TYPE="${1#*=}"; shift ;;
        -h | --help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) DATASETS+=("${1%/}"); shift ;;
    esac
done
[[ -z "$WARMSTART_ANCHOR" ]] && WARMSTART_ANCHOR=prev
validate_training_options
validate_steps "$STEPS"
# CUR_STEPS: the steps of the dataset being processed (set by use_steps_for)
CUR_STEPS="$STEPS"
use_steps_for() {
    if [[ -n "$STEPS" ]]; then CUR_STEPS="$STEPS"; return 0; fi
    case "$(ds_class "$1")" in
        full) CUR_STEPS="$STEPS_FULL" ;;
        split) CUR_STEPS="$STEPS_SPLIT" ;;
        timeseries) CUR_STEPS="$STEPS_TIMESERIES" ;;
        timeseries-split) CUR_STEPS="$STEPS_TIMESERIES_SPLIT" ;;
    esac
}
has_step() { [[ ",$CUR_STEPS," == *",$1,"* ]]; }

DATA_DIR="$(abs_path "$DATA_DIR")"
RUNS_DIR="$(abs_path "$RUNS_DIR")"
[[ -d "$DATA_DIR" ]] || die "data directory not found: $DATA_DIR"
load_gt_config "$DATA_DIR"
cd "$REPO_ROOT"

case "$STRATEGY" in
    gs) CONFIG_NAME="apps/volume_gs_3dgut.yaml"; CONFIG_NAME_WARMSTART="apps/volume_gs_3dgut_warmstart.yaml" ;;
    mcmc) CONFIG_NAME="apps/volume_mcmc_3dgut.yaml"; CONFIG_NAME_WARMSTART="apps/volume_mcmc_3dgut_warmstart.yaml" ;;
esac
INIT_PLY_FILE="${INIT_PLY}.ply"
EXPERIMENT="${EXPERIMENT:-$(exp_name "$(job_nodes)")}"
EXP_RUNS_DIR="$RUNS_DIR/$EXPERIMENT"
MAX_RANKS="$(max_ranks)"

# Without dataset arguments: every dataset folder of the requested type
if ((${#DATASETS[@]} == 0)); then
    for path in "$DATA_DIR"/*/; do
        name="$(basename "$path")"
        cls="$(ds_class "$name")"
        case "$DATASET_TYPE" in
            all) ;;
            full | split) [[ "$cls" == "$DATASET_TYPE" ]] || continue ;;
            timeseries) [[ "$cls" == timeseries* ]] || continue ;;
            *) die "invalid --dataset-type '$DATASET_TYPE' (all, full, split, timeseries)" ;;
        esac
        DATASETS+=("$name")
    done
fi
((${#DATASETS[@]} > 0)) || { warn "no datasets selected or found under $DATA_DIR"; exit 0; }

info "experiment: $EXPERIMENT ($EXP_RUNS_DIR)"
info "strategy $STRATEGY (config $CONFIG_NAME, warm start $CONFIG_NAME_WARMSTART), init $INIT_PLY_FILE," \
    "early stopping $EARLY_STOPPING, budget $BUDGET_MODE${BUDGET_SCALE:+ x$BUDGET_SCALE}," \
    "warm start $WARMSTART_ENABLED (anchor $WARMSTART_ANCHOR${WS_ITERATIONS:+, $WS_ITERATIONS iterations})"
info "steps: ${STEPS:-per mode (full/split: $STEPS_FULL; time series: $STEPS_TIMESERIES; split time series: $STEPS_TIMESERIES_SPLIT)}; launcher: $MPI_LAUNCHER${MAX_RANKS:+ ($MAX_RANKS ranks)}"
mkdir -p "$EXP_RUNS_DIR"

FAILURES=()
fail() {
    FAILURES+=("$1")
    warn "$1"
}
# step_run LABEL CMD...: run an evaluation step; a failure is recorded and the driver continues.
step_run() {
    local label="$1"
    shift
    echo "[step] $label"
    local rc=0
    "$@" || rc=$?
    if ((rc == 0)); then return 0; fi
    fail "$label failed (rc $rc)"
    return 1
}

# frames_args: --warmup-frames / --num-frames of the FPS and culling benchmarks, if set
frames_args=()
[[ -n "$FPS_WARMUP_FRAMES" ]] && frames_args+=(--warmup-frames "$FPS_WARMUP_FRAMES")
[[ -n "$FPS_NUM_FRAMES" ]] && frames_args+=(--num-frames "$FPS_NUM_FRAMES")

# Global MCMC budget of a full run: GLOBAL_BUDGETS[series] with --budget-mode naive-budget, else (or if it has
# no entry) metadata.global_budget of the smallest split's domain_budgets.json.
global_budget() {
    local series="$1" n f v
    if [[ "$BUDGET_MODE" == "naive-budget" && -n "${GLOBAL_BUDGETS[$series]:-}" ]]; then
        echo "${GLOBAL_BUDGETS[$series]}"
        return 0
    fi
    for n in 2 4 8 16 32 64 128 256; do
        f="$DATA_DIR/${series}-${n}/domain_budgets.json"
        if [[ -f "$f" ]]; then
            v="$("$PYTHON" - "$f" << 'PY'
import json, sys
print((json.load(open(sys.argv[1])).get("metadata") or {}).get("global_budget") or "")
PY
)" || v=""
            if [[ -n "$v" ]]; then
                echo "$v"
                return 0
            fi
        fi
    done
}

# metrics_done CSV CKPT_DIR...: CSV has data rows and no ckpt_*.pt is left in any CKPT_DIR, i.e. an earlier pass
# computed every step and deleted the checkpoints (--cleanup): the metrics step is complete.
metrics_done() {
    local csv="$1" d
    shift
    [[ -f "$csv" ]] && (($(wc -l < "$csv") > 1)) || return 1
    for d in "$@"; do
        if compgen -G "$d/ckpt_*.pt" > /dev/null; then return 1; fi
    done
    return 0
}

# scale_requested: --budget-scale is set to something other than 1
scale_requested() { [[ -n "$BUDGET_SCALE" ]] && awk -v s="$BUDGET_SCALE" 'BEGIN { exit !(s != 1) }'; }

analyze_early_stopping() {  # analyze_early_stopping CSV OUT
    echo "[step] analyze_early_stopping.py $1"
    "$PYTHON" experiments/analysis/analyze_early_stopping.py "$1" > "$2" 2>&1 || warn "analyze_early_stopping.py failed for $1"
}

# ---------------------------------------------------------------------------------------------------------------
# Full (single-domain) run: run_full DATASET [WARM_START_PLY]
# ---------------------------------------------------------------------------------------------------------------
run_full() {
    local ds="$1" warm_ply="${2:-}"
    use_steps_for "$ds"
    local ds_path="$DATA_DIR/$ds" run_dir="$EXP_RUNS_DIR/$ds"
    local marker="$run_dir/.training_complete" ckpt="$run_dir/ckpt_last.pt" ply="$run_dir/export_last.ply"
    echo "============================================================"
    echo "[experiment] $EXPERIMENT / [dataset] $ds (full)${warm_ply:+, warm start from $warm_ply}"
    echo "============================================================"
    [[ -d "$ds_path" ]] || { fail "$ds: dataset directory $ds_path not found"; return 1; }
    mkdir -p "$run_dir"

    if has_step train; then
        local gt_sec="" gt_rc=0 tr_sec="" tr_rc=0
        if [[ -f "$ds_path/gt_timing.json" ]]; then
            gt_sec="$(json_get "$ds_path/gt_timing.json" create_gt_sec)"
            gt_rc="$(json_get "$ds_path/gt_timing.json" create_gt_rc 0)"
        fi
        if [[ -f "$marker" ]]; then
            echo "[skip] training already complete (marker $marker)"
            tr_sec="$(json_get "$marker" train_sec)"
        else
            local config="$CONFIG_NAME"
            [[ -n "$warm_ply" ]] && config="$CONFIG_NAME_WARMSTART"
            local -a cmd=("$PYTHON" train.py --config-name "$config" path="$ds_path" out_dir="$EXP_RUNS_DIR"
                experiment_name="" "early_stopping.enabled=$EARLY_STOPPING")
            if [[ "$STRATEGY" == "mcmc" ]]; then
                local budget
                budget="$(global_budget "$(ds_series "$ds")")"
                if [[ -n "$budget" ]]; then
                    [[ -n "$BUDGET_SCALE" ]] && budget="$(awk -v b="$budget" -v s="$BUDGET_SCALE" 'BEGIN { printf "%.0f", b * s }')"
                    cmd+=("strategy.add.max_n_gaussians=$budget" "initialization.num_gaussians=$budget")
                    echo "[budget] $ds: $budget Gaussians (global budget${BUDGET_SCALE:+ x $BUDGET_SCALE})"
                elif scale_requested; then
                    fail "$ds: --budget-scale $BUDGET_SCALE needs a global budget (GLOBAL_BUDGETS or a ${DATA_DIR}/$(ds_series "$ds")-N/domain_budgets.json)"
                    return 1
                else
                    echo "[budget] $ds: no global budget (GLOBAL_BUDGETS / domain_budgets.json); using the config default"
                fi
            fi
            if [[ -n "$warm_ply" ]]; then
                cmd+=(import_ply.enabled=true "import_ply.path=$warm_ply" import_ply.init_global_step=0)
                [[ -n "$WS_ITERATIONS" ]] && cmd+=("n_iterations=$WS_ITERATIONS")
            else
                cmd+=("init_ply=$INIT_PLY_FILE")
            fi
            cmd+=("${OVERRIDES[@]}")
            echo "[step] train.py $ds (config $config)"
            local t0 t1
            t0="$(now_sec)"
            set +e
            run_on_train_gpu "${cmd[@]}"
            tr_rc=$?
            set -e
            t1="$(now_sec)"
            tr_sec="$(elapsed_sec "$t0" "$t1")"
            echo "[timing] train.py elapsed_sec=$tr_sec rc=$tr_rc"
            if ((tr_rc == 0)); then
                write_training_marker "$marker" "$ds" "$config" "$tr_sec" "$warm_ply" "$(ds_timestep "$ds")" "$(ds_series "$ds")"
            fi
        fi
        write_full_timing_json "$run_dir/phase1-full-timing.json" "$ds" "$gt_sec" "$gt_rc" "$tr_sec" "$tr_rc"
        if ((tr_rc != 0)); then
            fail "$ds: train.py failed (rc $tr_rc)"
            return 1
        fi
    fi

    if has_step metrics && [[ -d "$run_dir/interval_checkpoints" ]] &&
        metrics_done "$run_dir/interval_metrics.csv" "$run_dir/interval_checkpoints"; then
        echo "[skip] $ds: interval_metrics.csv complete (checkpoints already cleaned up)"
    elif has_step metrics && [[ -d "$run_dir/interval_checkpoints" ]]; then
        step_run "compute_checkpoint_metrics.py $ds" "$PYTHON" scripts/compute_checkpoint_metrics.py \
            --checkpoint-dir "$run_dir/interval_checkpoints" --output "$run_dir/interval_metrics.csv" \
            --skip-existing --cleanup &&
            analyze_early_stopping "$run_dir/interval_metrics.csv" "$run_dir/early_stopping_analysis.txt" || true
    fi
    if [[ ! -f "$ckpt" ]]; then
        if has_step render || has_step fps || has_step culling; then fail "$ds: $ckpt not found; no evaluation"; fi
        return 0
    fi
    if has_step render; then
        if [[ -f "$run_dir/phase1-metrics.json" && -f "$run_dir/phase1-render-timing.json" ]]; then
            echo "[skip] render outputs already exist in $run_dir"
        else
            step_run "render.py $ds" "$PYTHON" render.py --checkpoint "$ckpt" --out-dir "$run_dir" || true
        fi
    fi
    if has_step fps; then
        step_run "benchmark_render.py $ds" "$PYTHON" experiments/benchmarks/benchmark_render.py \
            --checkpoint "$ckpt" --full-dataset "$ds_path" --out-dir "$run_dir" "${frames_args[@]}" || true
    fi
    if has_step culling; then
        if [[ -f "$ply" ]]; then
            step_run "benchmark_culling.py $ds" "$PYTHON" experiments/benchmarks/benchmark_culling.py \
                --ply "$ply" --checkpoint "$ckpt" --full-dataset "$ds_path" --no-save-gt \
                --out-dir "$run_dir/culling_benchmark" "${frames_args[@]}" || true
        else
            fail "$ds: $ply not found; no culling benchmark"
        fi
    fi
    return 0
}

# ---------------------------------------------------------------------------------------------------------------
# Split run (one rank per domain): run_split DATASET [WARM_START_PATTERN]
# ---------------------------------------------------------------------------------------------------------------
run_split() {
    local ds="$1" warm_pattern="${2:-}"
    use_steps_for "$ds"
    local ds_path="$DATA_DIR/$ds" run_dir="$EXP_RUNS_DIR/$ds" n full_path
    n="$(ds_split_count "$ds")"
    full_path="$DATA_DIR/$(ds_unsplit "$ds")"
    echo "============================================================"
    echo "[experiment] $EXPERIMENT / [dataset] $ds ($n domains)${warm_pattern:+, warm start from $warm_pattern}"
    echo "============================================================"
    [[ -d "$ds_path" ]] || { fail "$ds: dataset directory $ds_path not found"; return 1; }
    [[ -d "$full_path" ]] || { fail "$ds: full dataset $full_path (global GT) not found"; return 1; }
    if [[ -n "$MAX_RANKS" ]] && ((n > MAX_RANKS)); then
        fail "$ds: $n domains need $n ranks, the job has $MAX_RANKS ($(nodes_for_ranks "$n") nodes needed)"
        return 1
    fi
    mkdir -p "$run_dir"

    if has_step train; then
        local config="$CONFIG_NAME"
        [[ -n "$warm_pattern" ]] && config="$CONFIG_NAME_WARMSTART"
        local -a cmd=("$PYTHON" scripts/train_domains.py "$ds_path" --runs-root "$run_dir"
            --experiment-name "$EXPERIMENT" --early-stopping "$EARLY_STOPPING" --config-name "$config"
            --init-ply "$INIT_PLY_FILE")
        if [[ "$STRATEGY" == "mcmc" && "$BUDGET_MODE" == "naive-budget" ]]; then
            local series="${ds%%-*}" total
            total="${GLOBAL_BUDGETS[$series]:-}"
            if [[ -n "$total" ]]; then
                cmd+=(--budget-per-domain "$(((total + n - 1) / n))")
                echo "[budget] naive: ceil($total / $n) Gaussians per domain"
            else
                fail "$ds: --budget-mode naive-budget needs a GLOBAL_BUDGETS entry for '$series' (experiments/polaris/datasets.sh)"
                return 1
            fi
        fi
        [[ -n "$BUDGET_SCALE" ]] && cmd+=(--budget-scale "$BUDGET_SCALE")
        [[ -n "$WS_ITERATIONS" ]] && cmd+=(--ws-iterations "$WS_ITERATIONS")
        [[ -n "$warm_pattern" ]] && cmd+=(--warm-start-ply-pattern "$warm_pattern")
        local o
        for o in "${OVERRIDES[@]}"; do cmd+=(--override "$o"); done
        echo "[step] train_domains.py $ds on $n ranks (config $config)"
        if ! run_mpi "$n" "${cmd[@]}"; then
            fail "$ds: train_domains.py failed"
            return 1
        fi
    fi
    if [[ ! -d "$run_dir/domain_0" ]]; then
        fail "$ds: no trained domains in $run_dir; no evaluation"
        return 1
    fi
    if has_step render; then
        step_run "render_domains.py $ds" run_mpi "$n" "$PYTHON" scripts/render_domains.py \
            --full-dataset "$full_path" --data-root "$ds_path" "$run_dir/" || true
    fi
    if has_step fps; then
        step_run "benchmark_render.py $ds" run_mpi "$n" "$PYTHON" experiments/benchmarks/benchmark_render.py \
            --model-root "$run_dir" --full-dataset "$full_path" --data-root "$ds_path" --out-dir "$run_dir" \
            "${frames_args[@]}" || true
    fi
    if has_step culling; then
        step_run "benchmark_culling.py $ds" run_mpi "$n" "$PYTHON" experiments/benchmarks/benchmark_culling.py \
            --model-root "$run_dir" --full-dataset "$full_path" --data-root "$ds_path" --no-save-gt \
            "${frames_args[@]}" || true
    fi
    if has_step metrics && [[ -d "$run_dir/domain_0/interval_checkpoints" ]] &&
        metrics_done "$run_dir/composited_metrics.csv" "$run_dir"/domain_*/interval_checkpoints; then
        echo "[skip] $ds: composited_metrics.csv complete (checkpoints already cleaned up)"
    elif has_step metrics && [[ -d "$run_dir/domain_0/interval_checkpoints" ]]; then
        step_run "compute_composited_metrics.py $ds" run_mpi "$n" "$PYTHON" scripts/compute_composited_metrics.py \
            --model-root "$run_dir" --full-dataset "$full_path" --output "$run_dir/composited_metrics.csv" \
            --skip-existing --cleanup &&
            analyze_early_stopping "$run_dir/composited_metrics.csv" "$run_dir/early_stopping_analysis.txt" || true
    fi
    return 0
}

# ---------------------------------------------------------------------------------------------------------------
# Time series: run_chain DATASET... (one series and domain count, sorted by timestep)
# ---------------------------------------------------------------------------------------------------------------
# warm_source DATASET PREV: the run whose output DATASET warm-starts from (empty: train from the init PLY)
warm_source() {
    local ds="$1" prev="$2" k
    k="$(ds_timestep "$ds")"
    if [[ "$WARMSTART_ENABLED" != "true" ]] || ((k == 0)); then
        return 0
    elif [[ "$WARMSTART_ANCHOR" == "t0" ]]; then
        ds_timestep_name "$ds" 0
    elif [[ -n "$prev" ]]; then
        echo "$prev"
    else
        ds_timestep_name "$ds" $((k - 1))
    fi
}

run_chain() {
    local prev="" ds src
    echo "############################################################"
    echo "# TIME SERIES: $* (warm start: $WARMSTART_ENABLED, anchor $WARMSTART_ANCHOR)"
    echo "############################################################"
    for ds in "$@"; do
        if [[ ! -d "$DATA_DIR/$ds" ]]; then
            fail "$ds: dataset directory $DATA_DIR/$ds not found; skipped"
            continue
        fi
        use_steps_for "$ds"
        src="$(warm_source "$ds" "$prev")"
        if ds_is_split "$ds"; then
            local pattern=""
            if [[ -n "$src" ]] && has_step train; then
                if [[ -d "$EXP_RUNS_DIR/$src/domain_0" ]]; then
                    pattern="$EXP_RUNS_DIR/$src/{domain}/export_last.ply"
                else
                    warn "$ds: no run of $src in $EXP_RUNS_DIR; training without warm start"
                fi
            fi
            run_split "$ds" "$pattern" || { warn "stopping time series at $ds"; return 0; }
        else
            local ply=""
            if [[ -n "$src" ]] && has_step train; then
                for ply in "$EXP_RUNS_DIR/$src/export_last.ply" "$EXP_RUNS_DIR/$src/export_final.ply" ""; do
                    [[ -z "$ply" || -f "$ply" ]] && break
                done
                [[ -z "$ply" ]] && warn "$ds: no exported PLY of $src in $EXP_RUNS_DIR; training without warm start"
            fi
            run_full "$ds" "$ply" || { warn "stopping time series at $ds"; return 0; }
        fi
        prev="$ds"
    done
}

# ---------------------------------------------------------------------------------------------------------------
# Main: non-time-series datasets in the given order, then each time series (sorted by series key and timestep)
# ---------------------------------------------------------------------------------------------------------------
declare -A CHAINS=()
for ds in "${DATASETS[@]}"; do
    if ds_is_timeseries "$ds"; then
        key="$(ds_series "$ds")"
        ds_is_split "$ds" && key+="-$(ds_split_count "$ds")"
        CHAINS[$key]+="$(printf '%06d' "$(ds_timestep "$ds")") $ds"$'\n'
    elif ds_is_split "$ds"; then
        run_split "$ds" || true
    else
        run_full "$ds" || true
    fi
done
if ((${#CHAINS[@]} > 0)); then
    mapfile -t chain_keys < <(printf '%s\n' "${!CHAINS[@]}" | sort)
    for key in "${chain_keys[@]}"; do
        mapfile -t chain < <(printf '%s' "${CHAINS[$key]}" | sort | awk '!seen[$2]++ { print $2 }')
        run_chain "${chain[@]}"
    done
fi

echo "[done] experiment $EXPERIMENT"
if ((${#FAILURES[@]} > 0)); then
    echo "[summary] ${#FAILURES[@]} failure(s):" >&2
    printf '  %s\n' "${FAILURES[@]}" >&2
    exit 1
fi
