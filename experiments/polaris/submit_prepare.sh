#!/usr/bin/env bash
# Submit one PBS data-preparation job (prepare_job.pbs -> experiments/prepare_datasets.sh) on --nodes nodes.
# Every option that is not a PBS option below is passed to prepare_datasets.sh (see its --help), e.g.
#   experiments/polaris/submit_prepare.sh --datasets skull,chameleon,kingsnake,richtmyer
#   experiments/polaris/submit_prepare.sh --gt-only --force-gt --datasets skull2K,skull2K-64   # 2K GT: exactly these
#   experiments/polaris/submit_prepare.sh --multi-res --datasets skull
# The log goes to <runs-dir>/preprocess_gt/.
set -euo pipefail
# shellcheck disable=SC2034  # PROJECT QUEUE QUEUE_EXPLICIT DRY_RUN: read by lib/common.sh

# shellcheck source-path=SCRIPTDIR source=lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

NNODES=2
WALLTIME="02:00:00"
JOBNAME="preprocess_gt"
LOG_LABEL="preprocess_gt"
ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --project) PROJECT="$2"; shift 2 ;;
        --queue) QUEUE="$2"; QUEUE_EXPLICIT=true; shift 2 ;;
        --walltime) WALLTIME="$2"; shift 2 ;;
        --nodes) NNODES="$2"; shift 2 ;;
        --job-name) JOBNAME="$2"; LOG_LABEL="$2"; shift 2 ;;
        --runs-dir) RUNS_DIR="$2"; shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h | --help)
            sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'
            echo
            echo "PBS options: --project P, --queue Q, --walltime T (default $WALLTIME), --nodes N (default $NNODES),"
            echo "             --job-name NAME (default $JOBNAME), --runs-dir DIR (log location), --dry-run"
            exit 0
            ;;
        *) ARGS+=("$1"); shift ;;
    esac
done

LOG_DIR="$(abs_path "$RUNS_DIR")/$LOG_LABEL"
info "$JOBNAME: experiments/prepare_datasets.sh ${ARGS[*]} ($NNODES node(s))"
pbs_submit "$JOBNAME" "$NNODES" "$WALLTIME" "$LOG_DIR" "$INSITU_POLARIS_DIR/prepare_job.pbs" "${ARGS[@]}"
