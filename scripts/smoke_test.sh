#!/usr/bin/env bash
# Tiny end-to-end run of the volume pipeline on one GPU (a few minutes on a 6 GB laptop GPU), with a PASS/FAIL summary:
#
#   synthetic 64^3 volume -> prepare_volume (full + 2 TF-weighted domains) -> generate_init_points (full + domains)
#   -> GT of the full volume and both domains at SMOKE_RES px (render_ground_truth_mpi --in-place, 2 ranks)
#   -> train_domains (GS, 2 ranks, SMOKE_ITERS iterations) -> render_domains (IceT, 2 ranks)
#   -> compute_composited_metrics (2 ranks) -> checks (files, mpirun exit codes, composited PSNR >= SMOKE_MIN_PSNR)
#
# Usage: bash scripts/smoke_test.sh [WORK_DIR]
#   WORK_DIR  new or empty directory for all outputs (default: a fresh mktemp directory); never inside the repo.
#             A directory left by an earlier smoke test (it holds .insitu_smoke_test) is reused: its data/, runs/
#             and logs/ are replaced.
#
# Environment (all optional):
#   PYTHON          Python interpreter of the installed environment (default: python)
#   MPIRUN          launcher command, e.g. "mpiexec" (default: mpirun; with Open MPI "--bind-to none" is added,
#                   plus --oversubscribe on a 1-core machine and --allow-run-as-root as root)
#   SMOKE_GPU       GPU id used by both ranks of every stage (default: first id in CUDA_VISIBLE_DEVICES, else 0)
#   SMOKE_RES       GT image resolution (default: 256)
#   SMOKE_VIEWS     Fibonacci camera views (default: 100, i.e. 106 rendered views)
#   SMOKE_POINTS    random.ply points per dataset/domain (default: 20000)
#   SMOKE_ITERS     training iterations per domain (default: 600; interval checkpoints every SMOKE_ITERS/2)
#   SMOKE_MIN_PSNR  minimum composited PSNR in dB (default: 30)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PY="${PYTHON:-python}"
RES="${SMOKE_RES:-256}"
VIEWS="${SMOKE_VIEWS:-100}"
POINTS="${SMOKE_POINTS:-20000}"
ITERS="${SMOKE_ITERS:-600}"
MIN_PSNR="${SMOKE_MIN_PSNR:-30}"
GPU="${SMOKE_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU="${GPU%%,*}"
NAME="synthetic"
MARKER=".insitu_smoke_test"

die() { echo "[smoke] ERROR: $*" >&2; exit 2; }

(( ITERS >= 2 )) || die "SMOKE_ITERS must be >= 2"
INTERVAL=$(( ITERS / 2 ))
(( ITERS % INTERVAL == 0 )) || die "SMOKE_ITERS must be even (interval checkpoints every SMOKE_ITERS/2)"

# ── Work directory (never inside the repository) ─────────────────────────────
if [[ $# -ge 1 ]]; then
    WORK="$("$PY" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1")" || die "cannot resolve $1"
    case "$WORK/" in
        "$REPO_ROOT"/*) die "WORK_DIR $WORK is inside the repository $REPO_ROOT" ;;
    esac
    mkdir -p "$WORK" || die "cannot create $WORK"
    if [[ -n "$(ls -A "$WORK")" ]]; then
        [[ -f "$WORK/$MARKER" ]] || die "$WORK is not empty (and not an earlier smoke-test directory)"
        rm -rf "${WORK:?}/data" "${WORK:?}/runs" "${WORK:?}/logs"
    fi
else
    WORK="$(mktemp -d "${TMPDIR:-/tmp}/insitu-smoke.XXXXXX")" || die "mktemp failed"
    WORK="$(cd "$WORK" && pwd -P)"
fi
case "$WORK/" in
    "$REPO_ROOT"/*) die "WORK_DIR $WORK is inside the repository $REPO_ROOT" ;;
esac
touch "$WORK/$MARKER"
D="$WORK/data"
R="$WORK/runs/smoke"
LOGS="$WORK/logs"
mkdir -p "$D" "$R" "$LOGS"
cd "$WORK" || die "cannot cd to $WORK"

# ── MPI launcher: 2 ranks, both on GPU $GPU ──────────────────────────────────
if [[ -n "${MPIRUN:-}" ]]; then
    read -ra MPI <<< "$MPIRUN"
else
    command -v mpirun > /dev/null || die "mpirun not found (set MPIRUN)"
    MPI=(mpirun)
    if mpirun --version 2>&1 | grep -qi "open mpi\|open-mpi\|openrte"; then
        MPI+=(--bind-to none)  # Open MPI binds each rank to one core by default (starves data loading)
        if (( $(nproc 2> /dev/null || echo 2) < 2 )); then MPI+=(--oversubscribe); fi
        if (( EUID == 0 )); then MPI+=(--allow-run-as-root); fi
    fi
fi
MPI+=(-np 2)
# Every stage maps rank -> GPU via DISTRIBUTED_GPUS (reversed first, then rank r gets entry r mod len): one entry =
# both ranks share it
export DISTRIBUTED_GPUS="$GPU" CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
unset DISPLAY WAYLAND_DISPLAY  # VTK renders off-screen through EGL

# ── Step runner and summary ──────────────────────────────────────────────────
declare -a RESULTS=()
FAILED=0
N=0
record() { RESULTS+=("$(printf '%-4s %s' "$1" "$2")"); echo "[smoke] $1: $2"; }
step() {  # step <name> <command...>: run unless an earlier step failed; log to logs/NN_<name>.log
    local name="$1"; shift
    N=$((N + 1))
    local log; log="$LOGS/$(printf '%02d' "$N")_${name}.log"
    if (( FAILED )); then record SKIP "$name"; return 1; fi
    echo "[smoke] ($N) $name: $*"
    local t0=$SECONDS
    "$@" > "$log" 2>&1
    local rc=$?
    if (( rc == 0 )); then
        record PASS "$name (rc 0, $((SECONDS - t0)) s)"
    else
        FAILED=1
        record FAIL "$name (rc $rc, see $log)"
        tail -n 20 "$log" | sed 's/^/    /'
    fi
    return "$rc"
}
check() {  # check <name> <command...>: a check of earlier outputs (skipped after a failure)
    local name="$1"; shift
    if (( FAILED )); then record SKIP "$name"; return 1; fi
    local out
    if out="$("$@" 2>&1)"; then
        record PASS "$name${out:+: $out}"
    else
        FAILED=1
        record FAIL "$name${out:+: $out}"
    fi
}
# shellcheck disable=SC2329  # invoked through check
files_exist() {  # files_exist <path...>: all exist (prints the first missing one)
    local f
    for f in "$@"; do [[ -e "$f" ]] || { echo "missing $f"; return 1; }; done
    echo "${#@} files"
}
summary() {
    echo
    echo "==================== smoke test summary ===================="
    printf '%s\n' "${RESULTS[@]}"
    echo "work dir: $WORK (logs in $LOGS)"
    if (( FAILED )); then echo "RESULT: FAIL"; else echo "RESULT: PASS"; fi
    echo "============================================================"
}

S="$REPO_ROOT/scripts"
FULL="$D/$NAME"
SPLIT="$D/$NAME-2"
DOMS=("$SPLIT/domain_0" "$SPLIT/domain_1")
RUN="$R/$NAME-2"

echo "[smoke] repo $REPO_ROOT | work $WORK | GPU $GPU | ${RES} px, $VIEWS views, $ITERS iterations | ${MPI[*]}"

# 1. Data preparation (CPU)
step make_volume "$PY" "$S/make_synthetic_volume.py" "$FULL" --name "$NAME" --size 64 64 64
step prepare_volume "$PY" "$S/prepare_volume.py" "$FULL" --splits 2 --parallel --weighted-split
step init_points_full "$PY" "$S/generate_init_points.py" "$FULL" --max-points "$POINTS" --no-scale-cap
step init_points_domain_0 "$PY" "$S/generate_init_points.py" "${DOMS[0]}" --max-points "$POINTS" --no-scale-cap
step init_points_domain_1 "$PY" "$S/generate_init_points.py" "${DOMS[1]}" --max-points "$POINTS" --no-scale-cap
check prep_outputs files_exist \
    "$FULL"/{data.vti,metadata.json,surface.vtp,tf.json,random.ply} "$SPLIT/metadata.json" \
    "${DOMS[0]}"/{data.vti,metadata.json,surface.vtp,tf.json,random.ply} \
    "${DOMS[1]}"/{data.vti,metadata.json,surface.vtp,tf.json,random.ply}
check tf_weighted_split "$PY" -c '
import json, sys
lb = json.load(open(sys.argv[1])).get("load_balance") or {}
method = lb.get("splitting_method", "<none>")
print(f"splitting_method={method}")
sys.exit(0 if method == "visibility_weighted_rbb" and "fallback" not in lb else 1)' "$SPLIT/metadata.json"

# 2. Ground truth: full volume + both domains, written into the dataset directories (--in-place)
step ground_truth "${MPI[@]}" "$PY" "$S/render_ground_truth_mpi.py" "$FULL" --discover-splits --include-full \
    --max-split 2 --force --resolution "$RES" --views "$VIEWS" --in-place
check gt_outputs files_exist \
    "$FULL"/{transforms_train.json,transforms_val.json,transforms_test.json,train/r_0.png,train/r_0_mask.png} \
    "${DOMS[0]}"/{transforms_train.json,transforms_val.json,transforms_test.json,bbox.json,train/r_0.png} \
    "${DOMS[1]}"/{transforms_train.json,transforms_val.json,transforms_test.json,bbox.json,train/r_0.png}

# 3. Training: one rank per domain, GS config shortened through Hydra overrides
step train_domains "${MPI[@]}" "$PY" "$S/train_domains.py" "$SPLIT" --runs-root "$RUN" --experiment-name smoke \
    --config-name apps/volume_gs_3dgut --init-ply random.ply --early-stopping false \
    --override "n_iterations=$ITERS" --override "interval_checkpoint.frequency=$INTERVAL" --override num_workers=2
check train_outputs files_exist \
    "$RUN"/domain_0/{export_last.ply,ckpt_last.pt,"interval_checkpoints/ckpt_$ITERS.pt"} \
    "$RUN"/domain_1/{export_last.ply,ckpt_last.pt,"interval_checkpoints/ckpt_$ITERS.pt"} "$RUN/timing.jsonl"

# 4. Composited rendering of the test views (IceT) and post-hoc composited metrics of the interval checkpoints
step render_domains "${MPI[@]}" "$PY" "$S/render_domains.py" "$RUN" --full-dataset "$FULL" --data-root "$SPLIT"
step composited_metrics "${MPI[@]}" "$PY" "$S/compute_composited_metrics.py" --model-root "$RUN" \
    --full-dataset "$FULL" --output "$RUN/composited_metrics.csv"
check composited_psnr "$PY" -c '
import csv, json, sys
min_psnr, iters = float(sys.argv[3]), int(sys.argv[4])
rows = {int(r["step"]): float(r["psnr"]) for r in csv.DictReader(open(sys.argv[1]))}
render = json.load(open(sys.argv[2]))["mean_psnr"]
last = rows.get(iters)
print(f"composited_metrics.csv step {iters}: {last} dB, render_domains test views: {render:.2f} dB (min {min_psnr})")
sys.exit(0 if last is not None and last >= min_psnr and render >= min_psnr else 1)' \
    "$RUN/composited_metrics.csv" "$RUN/domain_0/phase2-metrics.json" "$MIN_PSNR" "$ITERS"

summary
exit "$FAILED"
