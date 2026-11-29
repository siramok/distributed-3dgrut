#!/usr/bin/env bash
# Prepare the training data of the paper experiments (locally or in a PBS job via experiments/polaris/submit_prepare.sh).
#
# For every base dataset folder <data>/<name>/ (raw input: *.raw + spacing.txt, *.npz or data.vtu, plus tf.json):
#   1. scripts/prepare_volume.py --no-split        data.vti, surface.vtp, metadata.json
#   2. scripts/generate_init_points.py              random.ply (250K points; skipped for time-series timesteps T>0,
#                                                  which warm-start from the previous timestep)
#   3. scripts/prepare_volume.py --splits ...       <name>-N/domain_*/ (TF-weighted recursive bisection)
#   4. scripts/generate_init_points.py              random.ply of every domain (T0 / non-time-series only)
#   5. scripts/prepare_multiresolution.py           with --multi-res: <name>2K[-N]/ (symlinks; GT at 2048 px)
#   6. scripts/render_ground_truth_mpi.py           GT images, masks, transforms_*.json and COLMAP for the dataset and
#                                                  every domain (MPI, one rank per GPU)
# Steps whose outputs exist are skipped. Split datasets, resolution variants (<name>2K) and view-count variants
# (skull100: data.vti is a symlink to skull/data.vti) are never base datasets.
# Other modes:
#   --gt-only --datasets skull2K,skull2K-64       (re-)render GT only, for exactly the listed datasets / split variants
#                                                  (2K study; add --splits N,M to include those splits of a base entry)
#   --views-ablation 100,200,400,500              <name><V>/ = symlinks to <name>/ + GT with V Fibonacci views (Fig. 9)
#
# Locally the GT runs on --ranks ranks (default 1) through ${MPIRUN:-mpirun}; on Polaris (MPI_LAUNCHER=pals in
# experiments/polaris/site.env) on every GPU of the job.
set -euo pipefail

# shellcheck source-path=SCRIPTDIR source=polaris/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/polaris/lib/common.sh"

SPLITS="$DEFAULT_SPLITS"
SPLITS_GIVEN="false"  # --splits / --dataset-splits given (with --gt-only: also render those splits of a base dataset)
declare -A DATASET_SPLITS=()
SCALE_CAP="false"
WEIGHTED_SPLIT="true"
BASE_POINTS=""
PARALLEL="false"
WORKERS=""
MULTI_RES="false"
FULL_ONLY="false"
GT_ONLY="false"
FORCE_GT="false"
FORCE_COLMAP="false"
DATASETS=""
GT_RESOLUTION=""
GT_VIEWS=""
IN_PLACE="false"
VIEWS_ABLATION=""
RANKS=""

usage() {
    cat << EOF
Usage: experiments/prepare_datasets.sh [OPTIONS]

Data:
  --data-dir DIR              dataset root (default: $(abs_path "$DATA_DIR"))
  --datasets A,B,...          only these datasets (names under the data dir, or paths); with --gt-only also split /
                              resolution variants (skull2K, skull2K-64: rendered from skull / skull-64 at 2048 px;
                              a base entry renders only that dataset, plus its --splits / --dataset-splits if given)
  --splits N,M,...            domain counts (default: $DEFAULT_SPLITS; $EXTENDED_SPLITS for ${EXTENDED_SPLIT_DATASETS[*]})
  --dataset-splits DS:N,M     per-dataset domain counts (repeatable), e.g. skull:2,64
  --full-only, --no-split     no domain splitting
  --weighted-split            TF-weighted (visibility-balanced) partitioning (default)
  --no-weighted-split         split by cell count
  --base-points N             Gaussians per random.ply (default: 250000)
  --scale-cap / --no-scale-cap
                              cap the initial Gaussian scales (default: --no-scale-cap)
  --parallel                  parallel domain writing / visibility computation
  --workers N                 workers of --parallel (default: auto)
  --multi-res                 also prepare <name>2K[-N]/ variants and render their GT at 2048 px
Ground truth:
  --gt-only                   only render GT (no conversion, PLY or splitting)
  --force-gt                  re-render GT that already exists
  --force-colmap              re-export COLMAP data that already exists
  --gt-resolution N           GT resolution (default: 1024; with --gt-only --datasets inferred from the name)
  --in-place                  write non-1024 GT into the dataset folders themselves (small local test runs)
  --views N                   Fibonacci views (default: 300, i.e. 304 rendered views with the axis views)
  --views-ablation V1,V2,...  view-count ablation: <name><V>/ for every --datasets entry (default: ${BASE_DATASETS[*]})
  --ranks N                   GT ranks (default: all GPUs of the PBS job with MPI_LAUNCHER=pals, else 1)
  -h, --help                  show this help

Examples:
  experiments/prepare_datasets.sh --datasets skull                          # skull + skull-2 ... skull-64
  experiments/prepare_datasets.sh --gt-only --force-gt --datasets skull2K,skull2K-64
  experiments/prepare_datasets.sh --views-ablation 100,200,400,500
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --datasets) DATASETS="$2"; shift 2 ;;
        --splits) SPLITS="$2"; SPLITS_GIVEN="true"; shift 2 ;;
        --dataset-splits)
            [[ "$2" =~ ^([^:]+):(.+)$ ]] || die "invalid --dataset-splits '$2' (expected DATASET:N,M,...)"
            DATASET_SPLITS["${BASH_REMATCH[1]}"]="${BASH_REMATCH[2]}"
            SPLITS_GIVEN="true"
            shift 2
            ;;
        --full-only | --no-split) FULL_ONLY="true"; SPLITS=""; shift ;;
        --weighted-split) WEIGHTED_SPLIT="true"; shift ;;
        --no-weighted-split) WEIGHTED_SPLIT="false"; shift ;;
        --base-points) BASE_POINTS="$2"; shift 2 ;;
        --scale-cap) SCALE_CAP="true"; shift ;;
        --no-scale-cap) SCALE_CAP="false"; shift ;;
        --parallel) PARALLEL="true"; shift ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --multi-res) MULTI_RES="true"; shift ;;
        --gt-only) GT_ONLY="true"; shift ;;
        --force-gt) FORCE_GT="true"; shift ;;
        --force-colmap) FORCE_COLMAP="true"; shift ;;
        --gt-resolution) GT_RESOLUTION="$2"; shift 2 ;;
        --in-place) IN_PLACE="true"; shift ;;
        --views) GT_VIEWS="$2"; shift 2 ;;
        --views-ablation) VIEWS_ABLATION="$2"; shift 2 ;;
        --ranks) RANKS="$2"; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        *) die "unknown option: $1 (see --help)" ;;
    esac
done
if [[ -n "$GT_RESOLUTION" ]] && ! [[ "$GT_RESOLUTION" =~ ^[0-9]+$ ]] || [[ "$GT_RESOLUTION" == "0" ]]; then
    die "--gt-resolution must be a positive integer, got '$GT_RESOLUTION'"
fi
DATA_DIR="$(abs_path "$DATA_DIR")"
[[ -d "$DATA_DIR" ]] || die "data directory not found: $DATA_DIR"
cd "$REPO_ROOT"

# GT ranks: every GPU of the PBS job on Polaris (one rank per GPU, the ranks' GPU list exported as
# DISTRIBUTED_GPUS=0..GPUS_PER_NODE-1), else --ranks (default 1).
if [[ -z "$RANKS" ]]; then
    if [[ "$MPI_LAUNCHER" == "pals" ]]; then RANKS="$(max_ranks)"; fi
    RANKS="${RANKS:-1}"
fi
if [[ "$MPI_LAUNCHER" == "pals" ]]; then
    DISTRIBUTED_GPUS="$(seq -s, 0 $((GPUS_PER_NODE - 1)))"
    export DISTRIBUTED_GPUS
fi
info "data: $DATA_DIR; GT ranks: $RANKS (launcher $MPI_LAUNCHER${DISTRIBUTED_GPUS:+, DISTRIBUTED_GPUS=$DISTRIBUTED_GPUS})"

FAILURES=()
fail() {
    FAILURES+=("$1")
    warn "$1"
}
finish() {
    if ((${#FAILURES[@]} > 0)); then
        echo "[summary] ${#FAILURES[@]} failure(s):" >&2
        printf '  %s\n' "${FAILURES[@]}" >&2
        exit 1
    fi
    echo "[done] data preparation complete"
    exit 0
}

# Options of the GT renderer (scripts/render_ground_truth_mpi.py / render_ground_truth.py)
GT_ARGS=()
[[ -n "$GT_VIEWS" ]] && GT_ARGS+=(--views "$GT_VIEWS")
[[ "$IN_PLACE" == "true" ]] && GT_ARGS+=(--in-place)
# Options of scripts/generate_init_points.py
PLY_ARGS=()
if [[ "$SCALE_CAP" == "true" ]]; then PLY_ARGS+=(--scale-cap); else PLY_ARGS+=(--no-scale-cap); fi
[[ -n "$BASE_POINTS" ]] && PLY_ARGS+=(--max-points "$BASE_POINTS")
if [[ "$PARALLEL" == "true" ]]; then
    PLY_ARGS+=(--parallel)
    [[ -n "$WORKERS" ]] && PLY_ARGS+=(--workers "$WORKERS")
fi

render_gt() {  # render_gt LABEL ARGS...: scripts/render_ground_truth_mpi.py on $RANKS ranks
    local label="$1"
    shift
    echo "[step] GT ($label) on $RANKS rank(s)"
    run_mpi "$RANKS" "$PYTHON" scripts/render_ground_truth_mpi.py "$@" || fail "render_ground_truth_mpi.py failed ($label)"
}

# Completeness checks (DIR ends with /)
has_vti() { [[ -f "${1}data.vti" && -f "${1}metadata.json" ]]; }
has_ply() { [[ -f "${1}random.ply" ]]; }
has_surface() { [[ -f "${1}surface.vtp" ]]; }
has_gt() {
    [[ "$FORCE_GT" == "true" ]] && return 1
    [[ -f "${1}transforms_train.json" && -f "${1}transforms_val.json" && -f "${1}transforms_test.json" &&
        -d "${1}train" && -d "${1}val" && -d "${1}test" ]]
}
has_colmap() {
    [[ "$FORCE_COLMAP" == "true" ]] && return 1
    [[ -f "${1}sparse/0/cameras.txt" && -f "${1}sparse/0/images.txt" && -f "${1}sparse/0/points3D.txt" &&
        -d "${1}images" ]]
}
domains_complete() {  # domains_complete SPLIT_DIR CHECK...: at least one domain_*/ and every CHECK passes for each
    local split_dir="$1" d check count=0
    shift
    [[ -d "$split_dir" ]] || return 1
    for d in "${split_dir}"domain_*/; do
        [[ -d "$d" ]] || continue
        count=$((count + 1))
        for check in "$@"; do "$check" "$d" || return 1; done
    done
    ((count > 0))
}
splits_for() {  # splits_for NAME: --dataset-splits > extended list > --splits
    local name="$1" ds
    if [[ -n "${DATASET_SPLITS[$name]:-}" ]]; then
        echo "${DATASET_SPLITS[$name]}"
        return 0
    fi
    if [[ "$FULL_ONLY" != "true" ]]; then
        for ds in "${EXTENDED_SPLIT_DATASETS[@]}"; do
            if [[ "$name" == "$ds" ]]; then
                echo "$EXTENDED_SPLITS"
                return 0
            fi
        done
    fi
    echo "$SPLITS"
}
# variant_2k DIR/: the 2K-study counterpart of a dataset or domain folder (<data>/skull/ -> <data>/skull2K/,
# <data>/skull-4/domain_0/ -> <data>/skull2K-4/domain_0/), where render_ground_truth.py writes its 2048 px GT
variant_2k() {
    local dir="${1%/}" parent leaf
    if [[ "$(basename "$dir")" == domain_* ]]; then
        parent="$(basename "$(dirname "$dir")")"
        leaf="$(basename "$dir")"
        echo "$DATA_DIR/$(ds_unsplit "$parent")2K-$(ds_split_count "$parent")/$leaf/"
    else
        echo "$DATA_DIR/$(basename "$dir")2K/"
    fi
}
# Resolution variants: <name>2K[-N] (2048 px), <name>4K[-N] (4096 px)
resolution_of() {
    local prefix
    prefix="$(ds_unsplit "$1")"
    case "$prefix" in *4K) echo 4096 ;; *2K) echo 2048 ;; *) echo 1024 ;; esac
}
is_resolution_variant() { [[ "$(resolution_of "$1")" != 1024 ]]; }
source_of_variant() {  # skull2K-4 -> skull-4, skull2K -> skull
    local name="$1" prefix suffix=""
    prefix="$(ds_unsplit "$name")"
    ds_is_split "$name" && suffix="-$(ds_split_count "$name")"
    prefix="${prefix%4K}"
    echo "${prefix%2K}${suffix}"
}
# is_views_variant NAME: a view-count variant <base><V>/ (--views-ablation), i.e. its data.vti is a symlink to
# <base>/data.vti
is_views_variant() {
    local dir="$DATA_DIR/$1" base
    [[ -L "$dir/data.vti" && "$1" =~ ^(.*[^0-9])[0-9]+$ ]] || return 1
    base="${BASH_REMATCH[1]}"
    [[ -f "$DATA_DIR/$base/data.vti" && "$(realpath "$dir/data.vti")" == "$(realpath "$DATA_DIR/$base/data.vti")" ]]
}
resolve_dataset_dir() {  # resolve_dataset_dir NAME_OR_PATH: DIR/ (empty + status 1 if not found)
    local raw="${1%/}"
    raw="${raw#"${raw%%[![:space:]]*}"}"
    raw="${raw%"${raw##*[![:space:]]}"}"
    [[ -n "$raw" ]] || return 1
    if [[ -d "$raw" ]]; then echo "$(cd "$raw" && pwd -P)/"; return 0; fi
    raw="${raw#./}"
    raw="${raw#data/}"
    if [[ -d "$DATA_DIR/$raw" ]]; then echo "$DATA_DIR/$raw/"; return 0; fi
    return 1
}

# Record of the preparation options (data/.gt_config); GT_SCALE_CAP="true" adds -scap to the experiment names.
# Written when this run generates random.ply files (the scale cap is an option of the PLYs), not by GT-only or
# view-ablation runs, so that the record keeps describing the PLYs the experiments train from.
GT_CONFIG_WRITTEN="false"
write_gt_config() {
    [[ "$GT_CONFIG_WRITTEN" == "true" ]] && return 0
    cat > "$DATA_DIR/.gt_config" << EOF
# Written by experiments/prepare_datasets.sh
GT_SCALE_CAP="$SCALE_CAP"
GT_WEIGHTED_SPLIT="$WEIGHTED_SPLIT"
GT_BASE_POINTS="${BASE_POINTS:-auto}"
GT_SPLITS="$SPLITS"
GT_PARALLEL_SPLIT="$PARALLEL"
EOF
    GT_CONFIG_WRITTEN="true"
}

SELECTED_DIRS=()
declare -A SELECTED_NAMES=()
if [[ -n "$DATASETS" ]]; then
    IFS=',' read -ra requested <<< "$DATASETS"
    for r in "${requested[@]}"; do
        r="${r//[[:space:]]/}"
        r="${r%/}"
        # --gt-only for a 2K variant that does not exist yet (skull2K, skull2K-64): create it from its base dataset
        if [[ "$GT_ONLY" == "true" && -n "$r" && ! -d "$r" && ! -d "$DATA_DIR/${r#data/}" ]] &&
            [[ "$(resolution_of "${r##*/}")" == 2048 ]]; then
            variant_base="$(ds_unsplit "$(source_of_variant "${r##*/}")")"
            if [[ -d "$DATA_DIR/$variant_base" ]]; then
                echo "[step] prepare_multiresolution.py $variant_base (creates ${r##*/})"
                "$PYTHON" scripts/prepare_multiresolution.py "$DATA_DIR/$variant_base/" ||
                    fail "$variant_base: prepare_multiresolution.py failed"
            fi
        fi
        if dir="$(resolve_dataset_dir "$r")"; then
            SELECTED_DIRS+=("$dir")
            SELECTED_NAMES["$(basename "$dir")"]=1
        elif [[ -n "${r// /}" ]]; then
            warn "dataset not found for --datasets entry: $r"
        fi
    done
    ((${#SELECTED_DIRS[@]} > 0)) || die "no valid datasets in --datasets $DATASETS"
fi

# ---------------------------------------------------------------------------------------------------------------
# View-count ablation: <name><V>/ with symlinks to the static inputs of <name>/ and empty train/ val/ test/
# ---------------------------------------------------------------------------------------------------------------
if [[ -n "$VIEWS_ABLATION" ]]; then
    IFS=',' read -ra view_counts <<< "${VIEWS_ABLATION// /,}"
    names=()
    if ((${#SELECTED_DIRS[@]} > 0)); then
        for d in "${SELECTED_DIRS[@]}"; do names+=("$(basename "$d")"); done
    else
        names=("${BASE_DATASETS[@]}")
    fi
    links=(data.vti metadata.json tf.json surface.vtp random.ply spacing.txt volume.json size.json bbox.json skip.txt)
    for name in "${names[@]}"; do
        src="$DATA_DIR/$name"
        [[ -d "$src" ]] || { warn "source dataset not found: $src (skipped)"; continue; }
        for v in "${view_counts[@]}"; do
            dst="$DATA_DIR/${name}${v}"
            if [[ "$FORCE_GT" != "true" && -f "$dst/transforms_train.json" ]]; then
                echo "[skip] $dst already rendered (use --force-gt to redo)"
                continue
            fi
            mkdir -p "$dst"/{train,val,test}
            for f in "${links[@]}"; do
                [[ -e "$src/$f" ]] || continue
                if [[ -L "$dst/$f" && "$FORCE_GT" == "true" ]]; then rm "$dst/$f"; fi
                if [[ -e "$dst/$f" || -L "$dst/$f" ]]; then continue; fi
                ln -s "$(realpath "$src/$f")" "$dst/$f"
            done
            echo "[setup] $dst (symlinks to $src)"
        done
    done
    force=()
    [[ "$FORCE_GT" == "true" ]] && force=(--force)
    for v in "${view_counts[@]}"; do
        targets=()
        for name in "${names[@]}"; do
            [[ -d "$DATA_DIR/${name}${v}" ]] && targets+=("$DATA_DIR/${name}${v}")
        done
        ((${#targets[@]} > 0)) || { warn "no datasets for $v views"; continue; }
        render_gt "$v views" "${targets[@]}" --views "$v" "${force[@]}"
    done
    finish
fi

# ---------------------------------------------------------------------------------------------------------------
# GT only for selected datasets / variants (skull2K -> skull at 2048 px, skull2K-64 -> skull-64 at 2048 px)
# ---------------------------------------------------------------------------------------------------------------
if [[ "$GT_ONLY" == "true" && ${#SELECTED_DIRS[@]} -gt 0 ]]; then
    declare -A BY_RES=()
    declare -A SEEN=()
    for dir in "${SELECTED_DIRS[@]}"; do
        name="$(basename "${dir%/}")"
        res="${GT_RESOLUTION:-$(resolution_of "$name")}"
        src_name="$(source_of_variant "$name")"
        if [[ -d "$(dirname "${dir%/}")/$src_name" ]]; then
            src="$(dirname "${dir%/}")/$src_name/"
        elif [[ -d "$DATA_DIR/$src_name" ]]; then
            src="$DATA_DIR/$src_name/"
        else
            warn "no source dataset $src_name for $name; skipped"
            continue
        fi
        if [[ -z "${SEEN[$res|$src]:-}" ]]; then
            SEEN[$res|$src]=1
            echo "[info] $name -> $(basename "${src%/}") at ${res}x${res}"
            BY_RES[$res]+="$src"$'\n'
        fi
        # A base dataset renders only itself; with --splits / --dataset-splits also those domain counts
        if [[ "$SPLITS_GIVEN" == "true" ]] && ! ds_is_split "$src_name"; then
            IFS=',' read -ra gt_splits <<< "$(splits_for "$src_name")"
            for n in "${gt_splits[@]}"; do
                split_src="${src%/}-$n/"
                if [[ ! -d "$split_src" ]]; then
                    warn "$name: no split dataset $(basename "${split_src%/}") for --splits; skipped"
                    continue
                fi
                [[ -n "${SEEN[$res|$split_src]:-}" ]] && continue
                SEEN[$res|$split_src]=1
                echo "[info] $name -> $(basename "${split_src%/}") at ${res}x${res}"
                BY_RES[$res]+="$split_src"$'\n'
            done
        fi
    done
    ((${#BY_RES[@]} > 0)) || die "no GT targets resolved from --datasets $DATASETS"
    force=()
    [[ "$FORCE_GT" == "true" || "$FORCE_COLMAP" == "true" ]] && force=(--force)
    mapfile -t resolutions < <(printf '%s\n' "${!BY_RES[@]}" | sort -n)
    for res in "${resolutions[@]}"; do
        mapfile -t targets < <(printf '%s' "${BY_RES[$res]}")
        # Exactly the resolved folders: a base dataset itself, a split dataset all of its domains
        render_gt "${res} px: ${targets[*]}" "${targets[@]}" "${force[@]}" --colmap --resolution "$res" \
            "${GT_ARGS[@]}"
    done
    finish
fi

if [[ ${#SELECTED_DIRS[@]} -gt 0 ]]; then
    for dir in "${SELECTED_DIRS[@]}"; do
        name="$(basename "${dir%/}")"
        if ds_is_split "$name" || is_resolution_variant "$name"; then
            warn "--datasets entry '$name' is a split/resolution variant; only base datasets are prepared (use --gt-only)"
        fi
    done
fi

# ---------------------------------------------------------------------------------------------------------------
# Full pipeline per base dataset
# ---------------------------------------------------------------------------------------------------------------
for ds in "$DATA_DIR"/*/; do
    name="$(basename "$ds")"
    if ((${#SELECTED_DIRS[@]} > 0)) && [[ -z "${SELECTED_NAMES[$name]:-}" ]]; then continue; fi
    ds_is_split "$name" && continue
    is_resolution_variant "$name" && continue
    if is_views_variant "$name"; then
        [[ -n "${SELECTED_NAMES[$name]:-}" ]] && warn "$name: view-count variant of a base dataset; skipped"
        continue
    fi

    splits="$(splits_for "$name")"
    IFS=',' read -ra split_counts <<< "$splits"
    # Time series: random.ply only for T0 (later timesteps warm-start from the previous one)
    need_ply=true
    k="$(ds_timestep "$name")"
    if [[ -n "$k" && "$k" != 0 ]]; then need_ply=false; fi
    echo "[info] $name: splits ${splits:-none}${k:+, timestep T$k}$([[ $need_ply == false ]] && echo ' (no random.ply)')"

    # Complete already?
    checks=(has_vti has_surface has_gt)
    [[ "$need_ply" == true ]] && checks+=(has_ply)
    complete=true
    for check in "${checks[@]}"; do "$check" "$ds" || complete=false; done
    [[ "$need_ply" == true ]] && ! has_colmap "$ds" && complete=false
    if [[ "$complete" == true ]]; then
        for n in "${split_counts[@]}"; do
            domains_complete "$DATA_DIR/${name}-${n}/" "${checks[@]}" || { complete=false; break; }
        done
    fi
    # --multi-res on a prepared dataset: complete only if the 2K variants have their GT too
    if [[ "$complete" == true && "$MULTI_RES" == "true" ]]; then
        has_gt "$(variant_2k "$ds")" || complete=false
        for n in "${split_counts[@]}"; do
            for d in "$DATA_DIR/${name}-${n}"/domain_*/; do
                [[ -d "$d" ]] && ! has_gt "$(variant_2k "$d")" && complete=false
            done
        done
    fi
    if [[ "$complete" == true ]]; then
        echo "[skip] $name fully processed"
        continue
    fi

    if [[ "$GT_ONLY" != "true" ]]; then
        if ! has_vti "$ds" || ! has_surface "$ds"; then
            echo "[step] prepare_volume.py --no-split $name"
            "$PYTHON" scripts/prepare_volume.py --no-split "$ds" || { fail "$name: VTI conversion failed"; continue; }
        fi
        if [[ "$need_ply" == true ]] && ! has_ply "$ds"; then
            echo "[step] generate_init_points.py $name"
            write_gt_config
            "$PYTHON" scripts/generate_init_points.py "$ds" "${PLY_ARGS[@]}" || { fail "$name: random.ply failed"; continue; }
        fi
        if ((${#split_counts[@]} > 0)); then
            data_checks=(has_vti has_surface)
            [[ "$need_ply" == true ]] && data_checks+=(has_ply)
            all_split=true
            for n in "${split_counts[@]}"; do
                domains_complete "$DATA_DIR/${name}-${n}/" "${data_checks[@]}" || { all_split=false; break; }
            done
            if [[ "$all_split" == true ]]; then
                echo "[skip] $name: all splits have their data"
            else
                split_args=(--splits "$splits" --parallel)
                [[ -n "$WORKERS" ]] && split_args+=(--workers "$WORKERS")
                [[ "$WEIGHTED_SPLIT" == "true" ]] && split_args+=(--weighted-split)
                [[ -n "$BASE_POINTS" ]] && split_args+=(--base-points "$BASE_POINTS")
                echo "[step] prepare_volume.py ${split_args[*]} $name"
                "$PYTHON" scripts/prepare_volume.py "${split_args[@]}" "$ds" || { fail "$name: splitting failed"; continue; }
            fi
            if [[ "$need_ply" == true ]]; then
                for n in "${split_counts[@]}"; do
                    for d in "$DATA_DIR/${name}-${n}"/domain_*/; do
                        if [[ ! -d "$d" ]] || has_ply "$d"; then continue; fi
                        echo "[step] generate_init_points.py ${name}-${n}/$(basename "$d")"
                        write_gt_config
                        "$PYTHON" scripts/generate_init_points.py "$d" "${PLY_ARGS[@]}" ||
                            fail "${name}-${n}/$(basename "$d"): random.ply failed"
                    done
                done
            fi
        fi
    fi

    if [[ "$MULTI_RES" == "true" ]]; then
        echo "[step] prepare_multiresolution.py $name"
        "$PYTHON" scripts/prepare_multiresolution.py "$ds" || fail "$name: prepare_multiresolution.py failed"
    fi

    # GT of the dataset and of every domain that lacks it, in one MPI job (with --multi-res also the 2048 px GT of
    # the 2K variants: one pass for both resolutions when the same folders lack both, else one pass each)
    targets=()
    targets_2k=()
    gt_dirs=("$ds")
    for n in "${split_counts[@]}"; do
        for d in "$DATA_DIR/${name}-${n}"/domain_*/; do
            [[ -d "$d" ]] && gt_dirs+=("$d")
        done
    done
    for d in "${gt_dirs[@]}"; do
        has_gt "$d" || targets+=("$d")
        if [[ "$MULTI_RES" == "true" ]] && ! has_gt "$(variant_2k "$d")"; then targets_2k+=("$d"); fi
    done
    res="${GT_RESOLUTION:-$(resolution_of "$name")}"
    if [[ "$MULTI_RES" == "true" && "${targets[*]}" == "${targets_2k[*]}" && ${#targets[@]} -gt 0 ]]; then
        render_gt "$name: ${#targets[@]} folder(s), 1024 + 2048 px" "${targets[@]}" --force --colmap \
            --resolutions 1024,2048 "${GT_ARGS[@]}"
    else
        if ((${#targets[@]} == 0)); then
            echo "[skip] $name: GT exists (dataset and domains)"
        else
            render_gt "$name: ${#targets[@]} folder(s), $res px" "${targets[@]}" --force --colmap --resolution "$res" \
                "${GT_ARGS[@]}"
        fi
        if ((${#targets_2k[@]} > 0)); then
            render_gt "$name: ${#targets_2k[@]} folder(s), 2048 px (2K variants)" "${targets_2k[@]}" --force --colmap \
                --resolution 2048 "${GT_ARGS[@]}"
        fi
    fi
    # COLMAP export of the dataset if still missing (e.g. GT existed already, or --force-colmap)
    if ! has_colmap "$ds"; then
        echo "[step] render_ground_truth.py --colmap $name"
        "$PYTHON" scripts/render_ground_truth.py "$ds" --resolution "$res" "${GT_ARGS[@]}" --colmap ||
            fail "$name: COLMAP export failed"
    fi
    echo "[done] $name"
done
finish
