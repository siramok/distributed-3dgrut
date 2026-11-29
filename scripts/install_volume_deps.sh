#!/bin/bash
# Install the dependencies of the distributed volume pipeline into an environment that install_env_uv.sh has set up
# (activate it first):
#
#   - the `volume` extra of pyproject.toml (pyvista/VTK, scipy, psutil, matplotlib), with uv;
#   - an MPI and mpi4py: in a conda env, Open MPI and mpi4py from conda-forge; otherwise mpi4py built with uv against
#     the system MPI (mpicc on PATH, or MPICC=/path/to/mpicc);
#   - the layered-IceT library (thirdparty/layered-icet), built with MPI into thirdparty/layered-icet/build. The IceT
#     compositing extension (insitu/compositing) is JIT-built against it on first use.
#
#   bash scripts/install_volume_deps.sh
#
# Environment variables:
#   WITH_MPI=0        only install the `volume` extra (enough for single-GPU training and rendering; the
#                     distributed pipeline needs MPI and IceT)
#   OPENMPI_VERSION   conda-forge openmpi version (default: 4.1)
#   MPICC             MPI C compiler wrapper for the non-conda path (default: mpicc on PATH)
#
# On HPC systems with a vendor MPI (e.g. Cray MPICH) use the site setup instead; see experiments/polaris/.
set -eo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(dirname "$SCRIPT_DIR")
WITH_MPI=${WITH_MPI:-1}
OPENMPI_VERSION=${OPENMPI_VERSION:-"4.1"}

die() { echo "ERROR: $*" >&2; exit 1; }

cd "$ROOT_DIR"
command -v uv > /dev/null || die "uv is not installed (see install_env_uv.sh)"
if [[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" ]]; then
    die "activate the environment created by install_env_uv.sh first (conda env or .venv)"
fi
# Same torch pin and index as install_env_uv.sh, so uv cannot replace the installed torch stack
UV_ENV="${UV_PROJECT_ENVIRONMENT:-${CONDA_PREFIX:-${VIRTUAL_ENV}}}"
if [[ -f "$UV_ENV/constraints.txt" ]]; then
    export UV_CONSTRAINT="$UV_ENV/constraints.txt"
fi
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
    export UV_INDEX="${UV_INDEX:+$UV_INDEX }pytorch=${TORCH_INDEX_URL}"
fi

echo "[1/3] Installing the volume extra (pyvista, scipy, psutil, matplotlib)..."
uv pip install -e ".[volume]"

if [[ "$WITH_MPI" != "1" ]]; then
    echo "WITH_MPI=0: skipping MPI, mpi4py and layered-IceT"
    exit 0
fi

echo "[2/3] Installing MPI and mpi4py..."
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    # mpi4py and Open MPI from conda-forge, so that both use the same MPI library. (The conda executable is called
    # directly: re-initializing the conda shell hook here would drop the active env from PATH.)
    "${CONDA_EXE:-conda}" install -y -p "$CONDA_PREFIX" -c conda-forge --override-channels "openmpi=${OPENMPI_VERSION}" mpi4py
    MPICC_BIN="$CONDA_PREFIX/bin/mpicc"
else
    MPICC_BIN="${MPICC:-$(command -v mpicc || true)}"
    [[ -n "$MPICC_BIN" ]] || die "no MPI found: install an MPI (e.g. Open MPI) with mpicc on PATH, or set MPICC"
    MPICC="$MPICC_BIN" uv pip install --no-cache --no-binary mpi4py mpi4py
fi
python -c "from mpi4py import MPI; print('mpi4py:', MPI.Get_library_version().splitlines()[0])"

echo "[3/3] Building layered-IceT (thirdparty/layered-icet)..."
[[ -f thirdparty/layered-icet/CMakeLists.txt ]] || git submodule update --init thirdparty/layered-icet
# CMAKE_POLICY_VERSION_MINIMUM: layered-icet's cmake_minimum_required predates what CMake >= 4 accepts.
# (configured from inside the build directory: the conda env's CMake can predate `cmake -S/-B`)
mkdir -p thirdparty/layered-icet/build
cd thirdparty/layered-icet/build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DICET_USE_OPENGL=OFF \
    -DICET_USE_OPENGL3=OFF \
    -DICET_USE_OSMESA=OFF \
    -DICET_USE_OFFSCREEN_EGL=OFF \
    -DICET_USE_MPI=ON \
    -DBUILD_TESTING=OFF \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DMPI_C_COMPILER="$MPICC_BIN"
cmake --build . --config Release -- -j"$(nproc)"
cd "$ROOT_DIR"

python -c "import pyvista, scipy, mpi4py, insitu; print('volume pipeline dependencies OK: pyvista', pyvista.__version__)"
echo "Done. The IceT compositing extension is compiled on first use."
