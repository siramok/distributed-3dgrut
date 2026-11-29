#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

# Create (or update) a self-contained conda environment for 3DGRUT plus the distributed volume pipeline:
# CUDA toolkit + GCC 11 from conda, PyTorch, Open MPI + mpi4py, and the layered-IceT compositing library.
#
#   ./install_env.sh [ENV_NAME]                      # default env name: in-situ-3dgrut, CUDA 11.8
#   CUDA_VERSION=12.8.1 ./install_env.sh [ENV_NAME]
#
# Optional environment variables:
#   TORCH_CUDA_ARCH_LIST   GPU architectures for the JIT-built CUDA extensions (default: all supported by the
#                          CUDA version; set e.g. "8.6" to build faster for one GPU)
#   WITH_MPI=0             skip Open MPI / mpi4py / layered-IceT (single-GPU training and rendering only)
#   OPENMPI_VERSION        conda-forge openmpi version (default: 4.1)
# On HPC systems with a vendor MPI (e.g. Cray MPICH) use the site setup instead; see experiments/polaris/.

set -e

CONDA_ENV=${1:-"in-situ-3dgrut"}
CUDA_VERSION=${CUDA_VERSION:-"11.8.0"}
WITH_MPI=${WITH_MPI:-1}
OPENMPI_VERSION=${OPENMPI_VERSION:-"4.1"}

echo "Arguments:"
echo "  CONDA_ENV: $CONDA_ENV"
echo "  CUDA_VERSION: $CUDA_VERSION"
echo "  WITH_MPI: $WITH_MPI"
echo "  NOTE: Uses conda-provided GCC 11 and pins compilers via conda env vars."
echo ""

# Select arch list
if [ "$CUDA_VERSION" = "11.8.0" ]; then
    DEFAULT_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0"
elif [ "$CUDA_VERSION" = "12.8.1" ]; then
    DEFAULT_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0"
else
    echo "Unsupported CUDA version: $CUDA_VERSION (use 11.8.0 or 12.8.1)"; exit 1
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$DEFAULT_ARCH_LIST}"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

# Submodules first: tiny-cuda-nn, optix-dev and layered-icet are needed by the builds below.
git submodule update --init --recursive

# Conda shell
eval "$(conda shell.bash hook)"

# Create env if missing
if ! conda env list | awk '{print $1}' | grep -q "^${CONDA_ENV}$"; then
  echo "Conda environment '${CONDA_ENV}' not found, creating it"
  conda create --name "${CONDA_ENV}" -y python=3.11
else
  echo "NOTE: Conda environment '${CONDA_ENV}' already exists, reusing"
fi
conda activate "${CONDA_ENV}"

# Persist arch list now
conda env config vars set TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
conda deactivate && conda activate "${CONDA_ENV}"

# --- Core installs ---
if [ "$CUDA_VERSION" = "11.8.0" ]; then
    echo "Installing CUDA 11.8.0 toolchain + GCC 11 from conda-forge…"
    conda install -y -c nvidia/label/cuda-11.8.0 -c conda-forge \
        cuda-toolkit cmake ninja gcc_linux-64=11 gxx_linux-64=11

    conda install -y -c pytorch -c nvidia/label/cuda-11.8.0 -c conda-forge \
        pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 \
        "numpy<2.0" "mkl<=2022.1.0"

    pip3 install --find-links https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.1.2_cu118.html kaolin==0.17.0

elif [ "$CUDA_VERSION" = "12.8.1" ]; then
    echo "Installing CUDA 12.8.1 toolchain + GCC 11 from conda-forge…"
    conda install -y -c nvidia/label/cuda-12.8.1 -c conda-forge \
        cuda-toolkit cmake ninja gcc_linux-64=11 gxx_linux-64=11

    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    pip3 install --force-reinstall "numpy<2"

    # Kaolin from source (pin)
    rm -fr thirdparty/kaolin
    git clone --recursive https://github.com/NVIDIAGameWorks/kaolin.git thirdparty/kaolin
    pushd thirdparty/kaolin
    git checkout c2da967b9e0d8e3ebdbd65d3e8464d7e39005203
    sed -i 's!AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats_in.type()!AT_DISPATCH_FLOATING_TYPES_AND_HALF(feats_in.scalar_type()!g' kaolin/csrc/render/spc/raytrace_cuda.cu
    pip install --upgrade pip
    pip install --no-cache-dir ninja imageio imageio-ffmpeg
    pip install --no-cache-dir \
        -r tools/viz_requirements.txt \
        -r tools/requirements.txt \
        -r tools/build_requirements.txt
    IGNORE_TORCH_VER=1 python setup.py install
    popd
    rm -fr thirdparty/kaolin
fi

CC_BIN="\$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc"
CXX_BIN="\$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
GXX_BIN="\$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"

CMAKE_OPTS="-DCMAKE_C_COMPILER=${CC_BIN} -DCMAKE_CXX_COMPILER=${CXX_BIN} -DCMAKE_CUDA_HOST_COMPILER=${GXX_BIN}"

# CUDA_HOME/CUDA_PATH point at the env's toolkit, so a system CUDA (e.g. /etc/profile.d setting
# CUDA_PATH=/opt/cuda) is never picked up by torch.utils.cpp_extension.
conda env config vars set \
  CC="${CC_BIN}" \
  CXX="${CXX_BIN}" \
  CUDAHOSTCXX="${GXX_BIN}" \
  CMAKE_ARGS="${CMAKE_OPTS}" \
  CUDA_HOME="${CONDA_PREFIX}" \
  CUDA_PATH="${CONDA_PREFIX}"

# Re-activate to load new vars
conda deactivate && conda activate "${CONDA_ENV}"

# Optional: headers for simple OpenGL apps
conda install -y -c conda-forge mesa-libgl-devel-cos7-x86_64 || echo "[warn] mesa-libgl-devel-cos7 not available; skipping"

# MPI, mpi4py and layered IceT (sort-last compositing for the distributed volume pipeline)
if [ "$WITH_MPI" = "1" ]; then
    conda install -y -c conda-forge "openmpi=${OPENMPI_VERSION}" mpi4py

    echo "Building Layered IceT (thirdparty/layered-icet)..."
    pushd thirdparty/layered-icet
    mkdir -p build
    cd build
    # CMAKE_POLICY_VERSION_MINIMUM: layered-icet's cmake_minimum_required predates what CMake >= 4 accepts.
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
      -DMPI_C_COMPILER="${CONDA_PREFIX}/bin/mpicc"
    cmake --build . --config Release -j"$(nproc)"
    popd
fi

# Repo deps. Pin the already-installed torch stack and numpy so pip cannot silently replace them while resolving
# requirements.txt, and keep setuptools old enough for torch's cpp_extension (pkg_resources) to build fused-ssim.
CONSTRAINTS="$(mktemp)"
python - > "${CONSTRAINTS}" <<'PY'
import torch, torchvision, torchaudio
for mod in (torch, torchvision, torchaudio):
    print(f"{mod.__name__}=={mod.__version__.split('+')[0]}")
print("numpy<2.0")
PY
REQUIREMENTS="requirements.txt"
if [ "$WITH_MPI" != "1" ]; then
    REQUIREMENTS="$(mktemp)"
    grep -v '^mpi4py' requirements.txt > "${REQUIREMENTS}"
fi
pip install "setuptools<72.1.0"
pip install --no-build-isolation -c "${CONSTRAINTS}" -r "${REQUIREMENTS}"
pip install -c "${CONSTRAINTS}" -e .
rm -f "${CONSTRAINTS}"
[ "${REQUIREMENTS}" != "requirements.txt" ] && rm -f "${REQUIREMENTS}"

python -c "import torch, fused_ssim, pyvista, threedgrut, insitu; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
echo "Setup completed successfully!"
