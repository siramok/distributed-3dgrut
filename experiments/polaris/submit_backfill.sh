#!/usr/bin/env bash
# Re-run one evaluation step on EXISTING runs (no training): one PBS job per run directory
# (benchmark_job.pbs -> experiments/run_benchmark.sh --experiment <exp> --steps <step> <dataset>).
#   --step fps       benchmark_render.py (FPS); default experiments: GS and naive-budget MCMC runs
#   --step culling   benchmark_culling.py (Fig. 11); default experiments: GS warm-start-token runs, 1-32 domains
# Runs are <runs-dir>/<experiment glob>/<dataset>/: full runs (ckpt_last.pt) use 1 node, split runs (domain_*/)
# ceil(N / RANKS_PER_NODE); the job log goes into the run directory.
set -euo pipefail
# shellcheck disable=SC2034  # PROJECT QUEUE QUEUE_EXPLICIT: read by lib/common.sh

# shellcheck source-path=SCRIPTDIR source=lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

STEP=""
PATTERNS=()
ALLOWED_BASES=("${BASE_DATASETS[@]}")
DOMAIN_COUNTS=()
SKIP_EXISTING=false
WARMUP_FRAMES=50
NUM_FRAMES=500
WALLTIME=""

usage() {
    cat << EOF
Usage: experiments/polaris/submit_backfill.sh --step fps|culling [OPTIONS] [EXP_GLOB...]

  --step fps|culling     evaluation step to re-run
  --exp-pattern GLOB     experiment folder glob under --runs-dir (repeatable; leading positional globs too). Defaults:
                           fps:     strategy-gs-es-on-random-*-nodes strategy-mcmc-es-on-random-naive-budget-*-nodes
                           culling: strategy-gs-es-on-random-ws-*-nodes
  --datasets A,B | A B   base datasets to include, or "all" (default: ${ALLOWED_BASES[*]}); comma- or
                         space-separated (every following word up to the next option)
  --allowed-bases A,B    same as --datasets
  --domain-counts 1,2,4 | 1 2 4
                         domain counts to include, 1 = full runs (default: fps all, culling 1,2,4,8,16,32)
  --skip-existing        fps: skip runs that already have benchmark-results.json
  --warmup-frames N      warmup frames (default: $WARMUP_FRAMES)
  --num-frames N         timed frames (default: $NUM_FRAMES)
  --runs-dir DIR         run root (default: $(abs_path "$RUNS_DIR"))
  --data-dir DIR         dataset root (default: $(abs_path "$DATA_DIR"))
  --project P, --queue Q, --walltime T (default: fps 00:30:00, culling 02:00:00), --dry-run
Exits 1 when no run matches.
EOF
}

# list_words ARG...: the words of a list option, as rerun_culling_benchmarks.sh took them: every argument up to the
# next option, each split at commas (prints one word per line).
list_words() {
    local a
    for a in "$@"; do
        [[ "$a" == -* ]] && break
        tr ',' '\n' <<< "$a"
    done | grep -v '^$' || true
}
count_words() {  # count_words ARG...: number of arguments list_words consumed
    local a n=0
    for a in "$@"; do [[ "$a" == -* ]] && break; n=$((n + 1)); done
    echo "$n"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --step) STEP="$2"; shift 2 ;;
        --exp-pattern) PATTERNS+=("$2"); shift 2 ;;
        --datasets | --allowed-bases)
            shift
            mapfile -t ALLOWED_BASES < <(list_words "$@")
            n_words="$(count_words "$@")"
            ((n_words > 0)) || die "--datasets / --allowed-bases needs at least one value"
            shift "$n_words"
            if [[ "${ALLOWED_BASES[*]}" == "all" ]]; then ALLOWED_BASES=(); fi
            ;;
        --domain-counts)
            shift
            mapfile -t DOMAIN_COUNTS < <(list_words "$@")
            n_words="$(count_words "$@")"
            ((n_words > 0)) || die "--domain-counts needs at least one value"
            shift "$n_words"
            for c in "${DOMAIN_COUNTS[@]}"; do [[ "$c" =~ ^[0-9]+$ ]] || die "invalid domain count '$c'"; done
            ;;
        --skip-existing) SKIP_EXISTING=true; shift ;;
        --warmup-frames) WARMUP_FRAMES="$2"; shift 2 ;;
        --num-frames) NUM_FRAMES="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --project) PROJECT="$2"; shift 2 ;;
        --queue) QUEUE="$2"; QUEUE_EXPLICIT=true; shift 2 ;;
        --walltime) WALLTIME="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h | --help) usage; exit 0 ;;
        -*) die "unknown option: $1 (see --help)" ;;
        *) PATTERNS+=("$1"); shift ;;
    esac
done

case "$STEP" in
    fps)
        ((${#PATTERNS[@]} > 0)) || PATTERNS=("strategy-gs-es-on-random-*-nodes" "strategy-mcmc-es-on-random-naive-budget-*-nodes")
        WALLTIME="${WALLTIME:-00:30:00}"
        ;;
    culling)
        ((${#PATTERNS[@]} > 0)) || PATTERNS=("strategy-gs-es-on-random-ws-*-nodes")
        ((${#DOMAIN_COUNTS[@]} > 0)) || DOMAIN_COUNTS=(1 2 4 8 16 32)
        WALLTIME="${WALLTIME:-02:00:00}"
        ;;
    *) die "--step fps or --step culling is required (see --help)" ;;
esac
RUNS_DIR="$(abs_path "$RUNS_DIR")"
DATA_DIR="$(abs_path "$DATA_DIR")"
[[ -d "$RUNS_DIR" ]] || die "runs directory not found: $RUNS_DIR"

in_list() {  # in_list VALUE ITEM...: VALUE is one of the items (an empty list contains everything)
    local v="$1"
    shift
    (($# == 0)) && return 0
    local x
    for x in "$@"; do [[ "$x" == "$v" ]] && return 0; done
    return 1
}

SUBMITTED=0
for pattern in "${PATTERNS[@]}"; do
    for exp_dir in "$RUNS_DIR"/$pattern/; do
        [[ -d "$exp_dir" ]] || continue
        exp="$(basename "$exp_dir")"
        for run_dir in "$exp_dir"*/; do
            run_dir="${run_dir%/}"
            ds="$(basename "$run_dir")"
            [[ "$ds" == *-timeseries ]] && continue  # PBS log folders of time-series jobs
            in_list "$(ds_series "$ds")" "${ALLOWED_BASES[@]}" || continue
            n="$(ds_split_count "$ds")"
            in_list "$n" "${DOMAIN_COUNTS[@]}" || continue
            if ds_is_split "$ds"; then
                compgen -G "$run_dir/domain_*" > /dev/null || { echo "[skip] $exp/$ds (no domain_* folders)"; continue; }
            else
                [[ -f "$run_dir/ckpt_last.pt" ]] || { echo "[skip] $exp/$ds (no ckpt_last.pt)"; continue; }
            fi
            if [[ "$STEP" == "fps" && "$SKIP_EXISTING" == "true" && -f "$run_dir/benchmark-results.json" ]]; then
                echo "[skip] $exp/$ds (benchmark-results.json exists)"
                continue
            fi
            if [[ "$STEP" == "culling" ]] && [[ -z "$(find "$run_dir" -maxdepth 2 -name export_last.ply -print -quit)" ]]; then
                echo "[skip] $exp/$ds (no export_last.ply)"
                continue
            fi
            name="$([[ "$STEP" == fps ]] && echo "BM_$ds" || echo "cull_$(ds_series "$ds")_$n")"
            pbs_submit "$name" "$(nodes_for_ranks "$n")" "$WALLTIME" "$run_dir" "$INSITU_POLARIS_DIR/benchmark_job.pbs" \
                --data-dir "$DATA_DIR" --runs-dir "$RUNS_DIR" --experiment "$exp" --steps "$STEP" \
                --fps-warmup "$WARMUP_FRAMES" --fps-frames "$NUM_FRAMES" "$ds"
            SUBMITTED=$((SUBMITTED + 1))
        done
    done
done
((SUBMITTED > 0)) || die "no runs matched (patterns: ${PATTERNS[*]}; datasets: ${ALLOWED_BASES[*]:-all};" \
    "domain counts: ${DOMAIN_COUNTS[*]:-all}; runs dir: $RUNS_DIR)"
info "submitted $SUBMITTED job(s)${DRY_RUN:+ (dry run)}"
