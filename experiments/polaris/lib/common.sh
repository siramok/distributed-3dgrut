# shellcheck shell=bash
# Shared helpers of the experiment drivers (experiments/*.sh) and the Polaris submit / job scripts.
#
# Source it from bash; it defines REPO_ROOT (from this file's location), loads the site configuration
# (experiments/polaris/site.env, or the file named by $INSITU_SITE_ENV; see site.env.example) and the dataset
# facts (experiments/polaris/datasets.sh), and provides:
#
#   site_activate                    environment preamble of a batch job (defined by site.env; no-op without one)
#   run_mpi N CMD...                 launch CMD on N ranks: PALS mpiexec + GPU binding (MPI_LAUNCHER=pals) or
#                                    mpirun -np N (MPI_LAUNCHER=mpirun, the default)
#   run_on_train_gpu CMD...          run a single-process GPU command (train.py) on one GPU
#   ds_* NAME                        dataset-name parsing: <base>[<res>][-T<k>][-<N>]
#   exp_name NODES                   THE experiment-folder name (agrees with experiments/analysis/common.py)
#   now_sec / elapsed_sec / write_full_timing_json / write_training_marker / json_get
#   pbs_submit ...                   qsub with the queue switch for large jobs and the large-queue walltime rule

if [[ -n "${_INSITU_COMMON_SH:-}" ]]; then
    return 0
fi
_INSITU_COMMON_SH=1

INSITU_POLARIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REPO_ROOT="$(cd "$INSITU_POLARIS_DIR/../.." && pwd -P)"
export REPO_ROOT

info() { echo "[info] $*"; }
warn() { echo "[warn] $*" >&2; }
die() {
    echo "[error] $*" >&2
    exit 1
}

# ---------------------------------------------------------------------------------------------------------------
# Site configuration and dataset facts
# ---------------------------------------------------------------------------------------------------------------
INSITU_SITE_ENV="${INSITU_SITE_ENV:-$INSITU_POLARIS_DIR/site.env}"
if [[ -f "$INSITU_SITE_ENV" ]]; then
    # shellcheck source-path=SCRIPTDIR source=../site.env.example
    source "$INSITU_SITE_ENV"
fi
# shellcheck source-path=SCRIPTDIR source=../datasets.sh
source "$INSITU_POLARIS_DIR/datasets.sh"

: "${MPI_LAUNCHER:=mpirun}"         # pals (Cray PALS mpiexec, Polaris) | mpirun (local / generic MPI)
: "${RANKS_PER_NODE:=4}"            # MPI ranks (= GPUs used) per node
: "${GPUS_PER_NODE:=4}"
: "${CPU_BIND_DEPTH:=16}"           # PALS --depth
: "${PYTHON:=python}"
: "${DATA_DIR:=data}"
: "${RUNS_DIR:=runs}"
: "${QUEUE:=}"
: "${QUEUE_LARGE:=}"
: "${QUEUE_MAX_NODES:=0}"           # 0 = no automatic queue switch
: "${QUEUE_LARGE_MIN_WALLTIME:=}"
: "${PBS_SELECT_SUFFIX:=}"
: "${PBS_FILESYSTEMS:=}"
: "${PROJECT:=}"
export PYTHONUNBUFFERED=1
export GPUS_PER_NODE  # read by set_gpu_per_rank.sh on every rank

if ! declare -F site_activate > /dev/null; then
    site_activate() { :; }
fi

# abs_path PATH: PATH made absolute (relative paths are relative to the repository root).
abs_path() {
    case "$1" in
        /*) echo "$1" ;;
        *) echo "$REPO_ROOT/${1#./}" ;;
    esac
}

# ---------------------------------------------------------------------------------------------------------------
# MPI launch
# ---------------------------------------------------------------------------------------------------------------
# run_mpi NPROCS CMD...: run CMD on NPROCS ranks and return its exit status (the MPI scripts exit 0 on success).
#   pals:   mpiexec -n N --ppn RANKS_PER_NODE --cpu-bind depth --depth CPU_BIND_DEPTH [PALS_EXTRA_ARGS]
#           experiments/polaris/set_gpu_per_rank.sh CMD...   (one GPU per rank, reversed for the Polaris topology)
#   mpirun: ${MPIRUN:-mpirun} ${MPIRUN_ARGS} -np N CMD...    (MPIRUN_ARGS unset: "--bind-to none" for Open MPI);
#           the Python scripts map ranks to GPUs through DISTRIBUTED_GPUS / CUDA_VISIBLE_DEVICES.
run_mpi() {
    local nprocs="$1"
    shift
    local -a launcher=() extra=()
    case "$MPI_LAUNCHER" in
        pals)
            launcher=(mpiexec -n "$nprocs" --ppn "$RANKS_PER_NODE" --cpu-bind depth --depth "$CPU_BIND_DEPTH")
            if [[ -n "${PALS_EXTRA_ARGS:-}" ]]; then
                read -ra extra <<< "$PALS_EXTRA_ARGS"
                launcher+=("${extra[@]}")
            fi
            launcher+=("$INSITU_POLARIS_DIR/set_gpu_per_rank.sh")
            ;;
        mpirun)
            read -ra launcher <<< "${MPIRUN:-mpirun}"
            if [[ -z "${MPIRUN_ARGS+x}" ]]; then
                MPIRUN_ARGS=""
                if "${launcher[0]}" --version 2>&1 | grep -qi 'open mpi\|open-mpi\|openrte'; then
                    MPIRUN_ARGS="--bind-to none"  # Open MPI binds each rank to one core by default
                fi
            fi
            if [[ -n "$MPIRUN_ARGS" ]]; then
                read -ra extra <<< "$MPIRUN_ARGS"
                launcher+=("${extra[@]}")
            fi
            launcher+=(-np "$nprocs")
            ;;
        *) die "unknown MPI_LAUNCHER '$MPI_LAUNCHER' (pals or mpirun)" ;;
    esac
    echo "[run_mpi] ${launcher[*]} $*"
    "${launcher[@]}" "$@"
}

# max_ranks: ranks available to run_mpi (nodes of the PBS job x RANKS_PER_NODE; unlimited, i.e. empty, outside PBS).
max_ranks() {
    if [[ -n "${PBS_NODEFILE:-}" && -f "${PBS_NODEFILE}" ]]; then
        echo $(($(wc -l < "$PBS_NODEFILE") * RANKS_PER_NODE))
    fi
}

# job_nodes: node count of the current PBS job, else $NNODES (default 1).
job_nodes() {
    if [[ -n "${PBS_NODEFILE:-}" && -f "${PBS_NODEFILE}" ]]; then
        wc -l < "$PBS_NODEFILE" | tr -d ' '
    else
        echo "${NNODES:-1}"
    fi
}

# nodes_for_ranks N: ceil(N / RANKS_PER_NODE), at least 1.
nodes_for_ranks() {
    local n=$((($1 + RANKS_PER_NODE - 1) / RANKS_PER_NODE))
    ((n < 1)) && n=1
    echo "$n"
}

# run_on_train_gpu CMD...: run a single-process command (train.py) on one GPU, chosen as follows: an existing
# CUDA_VISIBLE_DEVICES (even empty) is kept; otherwise the last integer entry of
# DISTRIBUTED_GPUS; otherwise the last GPU on the node (counted with --query-gpu, so MIG instances do not
# inflate the count).
run_on_train_gpu() {
    if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then
        local gpu="" tok n
        local -a toks=()
        IFS=',' read -ra toks <<< "${DISTRIBUTED_GPUS:-}"
        for tok in "${toks[@]}"; do
            tok="${tok//[[:space:]]/}"
            if [[ "$tok" =~ ^[0-9]+$ ]]; then
                gpu=$((10#$tok))
            fi
        done
        if [[ -z "$gpu" ]]; then
            n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2> /dev/null | wc -l)
            if ((n > 0)); then
                gpu=$((n - 1))
            fi
        fi
        if [[ -n "$gpu" ]]; then
            CUDA_VISIBLE_DEVICES="$gpu" "$@"
            return
        fi
    fi
    "$@"
}

# ---------------------------------------------------------------------------------------------------------------
# Dataset names: <base>[<res>][-T<k>][-<N>]  (skull, skull-4, skull2K-4, jht-T3, jht-T3-8)
# Same grammar as experiments/analysis/common.py:parse_dataset_name.
# ---------------------------------------------------------------------------------------------------------------
ds_is_split() { [[ "$1" =~ -[0-9]+$ ]]; }
ds_unsplit() { if [[ "$1" =~ ^(.+)-[0-9]+$ ]]; then echo "${BASH_REMATCH[1]}"; else echo "$1"; fi; }
ds_is_timeseries() { [[ "$(ds_unsplit "$1")" =~ -T[0-9]+$ ]]; }
# ds_split_count NAME: N of a split dataset, 1 otherwise
ds_split_count() { if [[ "$1" =~ -([0-9]+)$ ]]; then echo "${BASH_REMATCH[1]}"; else echo 1; fi; }
# ds_timestep NAME: k of -T<k>, empty if not a time series
ds_timestep() { if [[ "$(ds_unsplit "$1")" =~ -T([0-9]+)$ ]]; then echo "$((10#${BASH_REMATCH[1]}))"; fi; }
# ds_series NAME: name without -T<k> and -N (jht-T3-8 -> jht, skull2K-4 -> skull2K)
ds_series() {
    local n
    n="$(ds_unsplit "$1")"
    echo "${n%-T[0-9]*}"
}
# ds_class NAME: full | split | timeseries | timeseries-split
ds_class() {
    if ds_is_timeseries "$1"; then
        if ds_is_split "$1"; then echo timeseries-split; else echo timeseries; fi
    elif ds_is_split "$1"; then
        echo split
    else
        echo full
    fi
}
# ds_timestep_name NAME K: NAME with its timestep replaced by K (jht-T3-8 2 -> jht-T2-8)
ds_timestep_name() {
    local name="$1" k="$2"
    if ds_is_split "$name"; then
        echo "$(ds_series "$name")-T${k}-$(ds_split_count "$name")"
    else
        echo "$(ds_series "$name")-T${k}"
    fi
}

# ---------------------------------------------------------------------------------------------------------------
# Experiment names (the only builder; parsed by experiments/analysis/common.py:EXPERIMENT_RE):
#   strategy-<gs|mcmc>-es-<on|target>-<init>[-scap][-naive-budget][-scale<s>]-<nows|ws[<iters>]|wst0[<iters>]>-<N>-nodes
# -scap: the data directory's .gt_config says GT_SCALE_CAP="true" (prepared with --scale-cap; see load_gt_config).
# "es-on" marks the default full-schedule runs; "es-target" marks runs that stop at the target PSNR
# (EARLY_STOPPING=true). The es-off token (--no-early-stopping) of the paper's run trees is parsed but not built.
# The warm-start token is part of every name, not only of time-series runs.
# Reads STRATEGY EARLY_STOPPING INIT_PLY GT_SCALE_CAP BUDGET_MODE BUDGET_SCALE WARMSTART_ENABLED WARMSTART_ANCHOR
# WS_ITERATIONS.
# ---------------------------------------------------------------------------------------------------------------
exp_name() {
    local nodes="$1" name
    name="strategy-${STRATEGY}-es-$([[ "${EARLY_STOPPING:-false}" == "true" ]] && echo target || echo on)-${INIT_PLY}"
    [[ "${GT_SCALE_CAP:-}" == "true" ]] && name+="-scap"
    [[ "${BUDGET_MODE:-entropy}" == "naive-budget" ]] && name+="-naive-budget"
    [[ -n "${BUDGET_SCALE:-}" ]] && name+="-scale${BUDGET_SCALE}"
    if [[ "${WARMSTART_ENABLED:-true}" == "false" ]]; then
        name+="-nows"
    elif [[ "${WARMSTART_ANCHOR:-prev}" == "t0" ]]; then
        name+="-wst0${WS_ITERATIONS:-}"
    else
        name+="-ws${WS_ITERATIONS:-}"
    fi
    echo "${name}-${nodes}-nodes"
}

# validate_training_options: checks the variables exp_name and the drivers read (dies on a bad value).
validate_training_options() {
    case "$STRATEGY" in gs | mcmc) ;; *) die "invalid strategy '$STRATEGY' (gs or mcmc)" ;; esac
    case "$EARLY_STOPPING" in true | false) ;; *) die "EARLY_STOPPING must be true or false, got '$EARLY_STOPPING'" ;; esac
    case "$BUDGET_MODE" in entropy | naive-budget) ;; *) die "invalid budget mode '$BUDGET_MODE' (entropy or naive-budget)" ;; esac
    case "$WARMSTART_ENABLED" in true | false) ;; *) die "WARMSTART_ENABLED must be true or false, got '$WARMSTART_ENABLED'" ;; esac
    case "$WARMSTART_ANCHOR" in prev | t0) ;; *) die "invalid warm-start anchor '$WARMSTART_ANCHOR' (prev or t0)" ;; esac
    if [[ -n "$BUDGET_SCALE" && ! "$BUDGET_SCALE" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        die "budget scale must be a number like 0.8, got '$BUDGET_SCALE'"
    fi
    if [[ -n "$WS_ITERATIONS" && ! "$WS_ITERATIONS" =~ ^[0-9]+$ ]]; then
        die "warm-start iterations must be an integer, got '$WS_ITERATIONS'"
    fi
    if [[ "$BUDGET_MODE" == "naive-budget" && "$STRATEGY" != "mcmc" ]]; then
        die "--budget-mode naive-budget is only supported with --strategy mcmc"
    fi
}

# ---------------------------------------------------------------------------------------------------------------
# Timing and marker files
# ---------------------------------------------------------------------------------------------------------------
now_sec() { date +%s.%N; }
elapsed_sec() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.9f\n", b - a }'; }

# json_get FILE KEY [DEFAULT]: top-level value of KEY in a JSON file (DEFAULT if missing / null / unreadable).
json_get() {
    "$PYTHON" - "$1" "$2" "${3:-}" << 'PY'
import json, sys
try:
    value = json.load(open(sys.argv[1])).get(sys.argv[2])
except Exception:
    value = None
print(sys.argv[3] if value is None or value == "" else value)
PY
}

# write_full_timing_json OUT DATASET GT_SEC GT_RC TRAIN_SEC TRAIN_RC: phase1-full-timing.json of a full run.
write_full_timing_json() {
    "$PYTHON" - "$@" << 'PY'
import json, sys
from pathlib import Path
out, dataset, gt_sec, gt_rc, tr_sec, tr_rc = sys.argv[1:7]
p = Path(out)
p.parent.mkdir(parents=True, exist_ok=True)
data = {
    "dataset": dataset,
    "full_create_gt_sec": float(gt_sec) if gt_sec else None,
    "full_create_gt_rc": int(gt_rc),
    "full_train_sec": float(tr_sec) if tr_sec else None,
    "full_train_rc": int(tr_rc),
}
p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(f"[timing] wrote {p}")
PY
}

# write_training_marker MARKER DATASET CONFIG TRAIN_SEC WARM_START_PLY TIMESTEP SERIES: the .training_complete
# marker of a full run (TIMESTEP / SERIES empty for non-time-series datasets).
write_training_marker() {
    "$PYTHON" - "$@" "$STRATEGY" "$INIT_PLY" << 'PY'
import json, sys
from datetime import datetime
from pathlib import Path
marker, dataset, config, tr_sec, warm, timestep, series, strategy, init_ply = sys.argv[1:10]
data = {
    "dataset": dataset,
    "strategy": strategy,
    "init_ply": init_ply,
    "config": config,
    "train_sec": float(tr_sec) if tr_sec else None,
    "warm_start_ply": warm or None,
}
if timestep:
    data["timestep"] = int(timestep)
    data["base_name"] = series
data["completed_at"] = datetime.now().isoformat()
p = Path(marker)
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(f"[marker] Created {p}")
PY
}

# ---------------------------------------------------------------------------------------------------------------
# PBS submission
# ---------------------------------------------------------------------------------------------------------------
_walltime_sec() {
    local -a p
    IFS=':' read -ra p <<< "$1"
    while ((${#p[@]} < 3)); do p=(0 "${p[@]}"); done
    echo $((10#${p[0]} * 3600 + 10#${p[1]} * 60 + 10#${p[2]}))
}
_walltime_str() { printf '%02d:%02d:%02d' $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60)); }

# pbs_submit NAME NODES WALLTIME LOG_DIR JOB_SCRIPT ARG...
#   Submits JOB_SCRIPT (a *.pbs wrapper) from the repository root; the job reads its command-line arguments ARG...
#   from a file written next to its log, unique per submission (<LOG_DIR>/<NAME>.<date>-<time>.<pid>.<n>.args, on
#   the shared filesystem; a later submission never overwrites the arguments of a queued job). Queue: $QUEUE, or
#   $QUEUE_LARGE when NODES exceeds $QUEUE_MAX_NODES and the queue was not given explicitly (QUEUE_EXPLICIT=true);
#   jobs in $QUEUE_LARGE get at least $QUEUE_LARGE_MIN_WALLTIME. With DRY_RUN=true the qsub command and the
#   arguments are only printed (nothing is written).
_INSITU_SUBMIT_SEQ=0
pbs_submit() {
    local name="$1" nodes="$2" walltime="$3" log_dir="$4" job="$5"
    shift 5
    [[ -n "$PROJECT" ]] || die "PROJECT is not set (copy experiments/polaris/site.env.example to site.env)"
    [[ -n "$QUEUE" ]] || die "QUEUE is not set (see experiments/polaris/site.env.example)"
    local queue="$QUEUE"
    if [[ "${QUEUE_EXPLICIT:-false}" != "true" && -n "$QUEUE_LARGE" ]] && ((QUEUE_MAX_NODES > 0 && nodes > QUEUE_MAX_NODES)); then
        queue="$QUEUE_LARGE"
        warn "$name: $nodes nodes > $QUEUE_MAX_NODES (limit of $QUEUE): submitting to $QUEUE_LARGE"
    fi
    if [[ -n "$QUEUE_LARGE" && "$queue" == "$QUEUE_LARGE" && -n "$QUEUE_LARGE_MIN_WALLTIME" ]]; then
        local s min
        s="$(_walltime_sec "$walltime")"
        min="$(_walltime_sec "$QUEUE_LARGE_MIN_WALLTIME")"
        ((s < min)) && s=$min
        walltime="$(_walltime_str "$s")"
    fi
    _INSITU_SUBMIT_SEQ=$((_INSITU_SUBMIT_SEQ + 1))
    local args_file
    args_file="$log_dir/$name.$(date +%Y%m%d-%H%M%S).$$.$_INSITU_SUBMIT_SEQ.args"
    local vars="INSITU_REPO_ROOT=$REPO_ROOT,INSITU_JOB_ARGS=$args_file"
    [[ -f "$INSITU_SITE_ENV" ]] && vars+=",INSITU_SITE_ENV=$INSITU_SITE_ENV"
    local -a cmd=(qsub -N "$name" -A "$PROJECT" -q "$queue" -l "select=${nodes}${PBS_SELECT_SUFFIX}"
        -l "walltime=$walltime")
    [[ -n "$PBS_FILESYSTEMS" ]] && cmd+=(-l "filesystems=$PBS_FILESYSTEMS")
    cmd+=(-j oe -o "$log_dir/" -v "$vars" "$job")
    if [[ "${DRY_RUN:-false}" == "true" ]]; then
        echo "[dry-run] ${cmd[*]}"
        echo "[dry-run]   job arguments: $*"
        return 0
    fi
    mkdir -p "$log_dir"
    if (($# > 0)); then printf '%s\n' "$@" > "$args_file"; else : > "$args_file"; fi  # printf with no args: one empty line
    local jobid
    jobid="$(cd "$REPO_ROOT" && "${cmd[@]}")" || die "qsub failed for $name"
    echo "[submit] $name: $nodes node(s), queue $queue, walltime $walltime -> $jobid (arguments: $args_file)"
}

# validate_steps LIST: dies unless LIST is a comma-separated subset of train,metrics,render,fps,culling.
validate_steps() {
    local step
    for step in ${1//,/ }; do
        case "$step" in train | metrics | render | fps | culling) ;; *) die "unknown step '$step' in --steps (train, metrics, render, fps, culling)" ;; esac
    done
}

# load_gt_config DATA_DIR: GT_SCALE_CAP from <DATA_DIR>/.gt_config (written by experiments/prepare_datasets.sh;
# "true" adds the -scap token to the experiment name).
load_gt_config() {
    GT_SCALE_CAP=""
    if [[ -f "$1/.gt_config" ]]; then
        GT_SCALE_CAP="$(sed -n 's/^GT_SCALE_CAP="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' "$1/.gt_config" | tail -1)"
    fi
}
