#!/usr/bin/env bash
# Submit the GT job of the view-count ablation (Fig. 9): data/<dataset><views>/ for every dataset and view count
# (symlinks to the base dataset + GT rendered with --views <views>); see prepare_datasets.sh --views-ablation.
#   experiments/polaris/submit_views_ablation.sh [--datasets skull,chameleon] [--views "100 200"] [--force-gt]
# Then train the new datasets like any full dataset: submit_benchmarks.sh skull100 skull200 ...
set -euo pipefail

# shellcheck source-path=SCRIPTDIR source=lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

DATASETS="$(IFS=,; echo "${BASE_DATASETS[*]}")"
VIEWS="${VIEWS_ABLATION_COUNTS[*]}"
PREP_ARGS=()
PBS_ARGS=(--nodes 1 --walltime 02:00:00 --job-name views_ablation)

while [[ $# -gt 0 ]]; do
    case "$1" in
        --datasets) DATASETS="$2"; shift 2 ;;
        --views) VIEWS="$2"; shift 2 ;;
        --force-gt) PREP_ARGS+=(--force-gt); shift ;;
        --data-dir) PREP_ARGS+=(--data-dir "$2"); shift 2 ;;
        --project | --queue | --walltime | --nodes | --runs-dir) PBS_ARGS+=("$1" "$2"); shift 2 ;;
        --dry-run) PBS_ARGS+=(--dry-run); shift ;;
        -h | --help)
            sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'
            echo
            echo "Options: --datasets A,B (default $DATASETS), --views \"V1 V2\" (default \"$VIEWS\"), --force-gt,"
            echo "         --data-dir DIR, PBS: --project, --queue, --walltime (02:00:00), --nodes (1), --runs-dir, --dry-run"
            exit 0
            ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done

exec "$INSITU_POLARIS_DIR/submit_prepare.sh" "${PBS_ARGS[@]}" --views-ablation "${VIEWS// /,}" \
    --datasets "$DATASETS" "${PREP_ARGS[@]}"
