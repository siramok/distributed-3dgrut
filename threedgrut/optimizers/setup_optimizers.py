# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
#
# Selective Adam implementation was adpoted from gSplat library (https://github.com/nerfstudio-project/gsplat/blob/main/gsplat/optimizers/selective_adam.py),
# which is based on the original implementation https://github.com/humansensinglab/taming-3dgs that uderlines the work
#
# Taming 3DGS: High-Quality Radiance Fields with Limited Resources by
# Saswat Subhajyoti Mallick*, Rahul Goel*, Bernhard Kerbl, Francisco Vicente Carrasco, Markus Steinberger and Fernando De La Torre
#
# If you use this code in your research, please cite the above works.


import os

import torch
import torch.utils.cpp_extension  # Ensure full module is imported

from threedgrut.utils.logger import logger


def _conda_toolchain():
    """Host compiler and CUDA stub dir from the active conda env, if it provides them.

    Returns ``(gxx_path, cuda_stub_path)``; either may be None. Without a conda env
    (``CONDA_PREFIX`` unset) or without a conda g++ the system toolchain is used, as upstream.
    """
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if not conda_prefix:
        return None, None

    gxx_path = None
    for name in ("x86_64-conda-linux-gnu-g++", "g++"):
        candidate = os.path.join(conda_prefix, "bin", name)
        if os.path.exists(candidate):
            gxx_path = candidate
            break
    if gxx_path is None:
        logger.warning(f"No conda-installed g++ in {conda_prefix}/bin; nvcc will use the default host compiler.")
        return None, None

    # CUDA stub library path (for -lcuda)
    cuda_stub_path = None
    for sub in ("lib", "lib64"):
        candidate = os.path.join(conda_prefix, sub, "stubs")
        if os.path.exists(candidate):
            cuda_stub_path = candidate
            break
    if cuda_stub_path is None:
        logger.warning(f"Could not find lib/stubs or lib64/stubs in {conda_prefix}. Linker might fail.")
    return gxx_path, cuda_stub_path


def setup_lib_optimizers_cc():
    root_dir = os.path.abspath(os.path.dirname(__file__))
    cpp_standard = 17

    gxx_path, cuda_stub_path = _conda_toolchain()

    nvcc_flags = [
        f"-std=c++{cpp_standard}",
        "--extended-lambda",
        "--expt-relaxed-constexpr",
        # The following definitions must be undefined
        # since TCNN requires half-precision operation.
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    if gxx_path:
        nvcc_flags.append(f"-ccbin={gxx_path}")  # use the conda env's g++ as nvcc host compiler

    if os.name == "posix":
        cflags = [f"-std=c++{cpp_standard}"]
        nvcc_flags += [
            "-Xcompiler=-Wno-float-conversion",
            "-Xcompiler=-fno-strict-aliasing",
        ]
    elif os.name == "nt":
        cflags = [f"/std:c++{cpp_standard}", "/DNOMINMAX"]

    include_paths = [root_dir]

    # Linker options.
    if os.name == "posix":
        ldflags = ["-lcuda", "-lnvrtc"]
        if cuda_stub_path:
            ldflags.append(f"-L{cuda_stub_path}")
    elif os.name == "nt":
        ldflags = ["cuda.lib", "advapi32.lib", "nvrtc.lib"]

    build_dir = torch.utils.cpp_extension._get_build_directory("lib_optimizers_cc", verbose=True)

    return torch.utils.cpp_extension.load(
        name="lib_optimizers_cc",
        sources=[
            os.path.join(root_dir, "optimizers.cu"),
            os.path.join(root_dir, "optimizers.cpp"),
        ],
        extra_cflags=cflags,
        extra_cuda_cflags=nvcc_flags,
        extra_ldflags=ldflags,
        extra_include_paths=include_paths,
        build_directory=build_dir,
        with_cuda=True,
        verbose=True,
    )
