#!/bin/bash
# Build the Python environment of the batch jobs on Polaris (or a similar Cray PE system): a virtual environment
# on top of the conda module's Python with PyTorch 2.4.0 (CUDA 11.8, the pin of upstream's scripts/cuda_helper.sh),
# mpi4py built against Cray MPICH, the layered-IceT library built with the Cray compiler wrappers, upstream's extra
# requirements (requirements_extra.txt), slangc and the repository itself with its `volume` extra
# (pip install -e .[volume]). Run it once on a login node, from anywhere:
#
#   cp experiments/polaris/site.env.example experiments/polaris/site.env   # then edit it
#   experiments/polaris/setup_env.sh
#
# site.env settings used: SETUP_MODULES and CONDA_MODULE / CONDA_ENV (loaded / activated first), VENV_DIR (default
# <repo>/venv; the jobs' site_activate sources its bin/activate), TORCH_INDEX_URL, ICET_CC / ICET_CXX (default: the
# Cray wrappers cc / CC), PIP_CACHE_DIR / CONDA_PKGS_DIRS (optional caches), TORCH_CUDA_ARCH_LIST (default 8.0, the
# A100). The environment used for the paper runs (PyTorch 2.1.2, upstream 16b7b19) was built the same way, with every
# site-specific path in site.env; this version for upstream v2.0.0 has not been run on Polaris. For a self-contained
# conda environment (workstations, Open MPI) follow the README's installation instead.
set -eo pipefail

# shellcheck source-path=SCRIPTDIR source=lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
cd "$REPO_ROOT"

VENV="$(abs_path "${VENV_DIR:-venv}")"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0}"
[[ -n "${PIP_CACHE_DIR:-}" ]] && export PIP_CACHE_DIR && mkdir -p "$PIP_CACHE_DIR"
[[ -n "${CONDA_PKGS_DIRS:-}" ]] && export CONDA_PKGS_DIRS && mkdir -p "$CONDA_PKGS_DIRS"

# 1. Modules (Cray PE, CUDA 11.8, CMake, GCC <= 11 for the CUDA extensions), then the conda module and environment
modules=("${SETUP_MODULES[@]}")
[[ -n "${CONDA_MODULE:-}" ]] && modules+=("$CONDA_MODULE")
if ((${#modules[@]} > 0)); then
    command -v module > /dev/null || die "modules are configured but the 'module' command is not available"
    for m in "${modules[@]}"; do
        info "module load $m"
        module load "$m"
    done
fi
if [[ -n "${CONDA_ENV:-}" ]]; then
    info "conda activate $CONDA_ENV"
    conda activate "$CONDA_ENV"
fi
command -v python > /dev/null || die "python not found (set CONDA_MODULE / CONDA_ENV in site.env)"
gcc_major="$(gcc -dumpversion 2> /dev/null | cut -d. -f1 || true)"
if [[ -n "$gcc_major" ]] && ((gcc_major > 11)); then
    warn "gcc $gcc_major found; the CUDA 11.8 extensions expect GCC <= 11"
fi

# 2. Virtual environment on top of the conda module's Python
if [[ ! -f "$VENV/bin/activate" ]]; then
    info "creating $VENV"
    python -m venv --system-site-packages "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip

# 3. PyTorch 2.4.0 + CUDA 11.8 (Kaolin is only needed by the playground and is not installed)
pip install torch==2.4.0 torchvision==0.19.0 --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}"
python -c 'import torch; assert str(torch.version.cuda).startswith("11.8"), torch.version.cuda; print("torch", torch.__version__, "cuda", torch.version.cuda)'

# 4. Submodules and layered IceT (MPI from the Cray compiler wrappers)
git submodule update --init --recursive
info "building thirdparty/layered-icet"
cmake -S thirdparty/layered-icet -B thirdparty/layered-icet/build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${ICET_CC:-cc}" \
    -DCMAKE_CXX_COMPILER="${ICET_CXX:-CC}" \
    -DBUILD_SHARED_LIBS=ON \
    -DICET_USE_OPENGL=OFF \
    -DICET_USE_OPENGL3=OFF \
    -DICET_USE_OSMESA=OFF \
    -DICET_USE_OFFSCREEN_EGL=OFF \
    -DICET_USE_MPI=ON \
    -DBUILD_TESTING=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build thirdparty/layered-icet/build --config Release -j"$(nproc)"

# 5. mpi4py (compiled against Cray MPICH through the cc wrapper), the repository with its `volume` extra, upstream's
#    extra requirements (PPISP, fused-ssim) and slangc. The installed torch stack is pinned so that pip cannot
#    replace it while resolving.
constraints="$(mktemp)"
python - > "$constraints" << 'PY'
import torch, torchvision
for mod in (torch, torchvision):
    print(f"{mod.__name__}=={mod.__version__.split('+')[0]}")
PY
pip install "setuptools==78.1.1"
MPICC="${MPICC:-${ICET_CC:-cc} -shared}" pip install --no-binary mpi4py --no-build-isolation -c "$constraints" mpi4py
pip install -c "$constraints" -e ".[volume]"
pip install --no-build-isolation -c "$constraints" -r requirements_extra.txt
UV_PROJECT_ENVIRONMENT="$VENV" bash scripts/install_slangc.sh
rm -f "$constraints"

# 6. Smoke check of the imports (the IceT extension is JIT-built on first use with CXX=CC and
#    THREEDGRUT_MPI_WRAPPER=cray, which site_activate exports for the jobs)
python -c "import torch, fused_ssim, pyvista, mpi4py, threedgrut, insitu; print('environment OK:', torch.__version__)"
info "done: jobs activate $VENV through site_activate (experiments/polaris/site.env)"
