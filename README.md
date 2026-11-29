# Scalable Training and Rendering of 3D Gaussians for Large-Scale Scientific Data

This is the code for our paper *Scalable Training and Rendering of 3D Gaussians for Large-Scale Scientific Data*
(Sewell, Han, Wu, Petruzza; Proc. ACM Comput. Graph. Interact. Tech. 9(4), Article 55, 2026,
[doi:10.1145/3820022](https://doi.org/10.1145/3820022)).

We split a large scalar volume into subdomains and train a separate
[3DGUT](https://research.nvidia.com/labs/toronto-ai/3DGUT/) model for each one on its own GPU, with no
communication between GPUs during training. To render, each model is clipped to its subdomain's bounding box and
the images are composited with [IceT](https://gitlab.kitware.com/icet/icet). The repository is a fork of NVIDIA's
[3DGRUT](https://github.com/nv-tlabs/3dgrut) at commit `16b7b19`. Everything from upstream still works, and the
upstream README is included [below](#upstream-3dgrut-readme).

This is the `paper` branch: the code as it was at the end of the project. It is the closest version we have to the
code that produced the paper's results, and it won't change. The
[`main`](https://github.com/siramok/distributed-3dgrut/tree/main) branch has the same pipeline ported to 3DGRUT
v2.0.0, with a few fixes and improvements made after the paper; its `docs/REPRODUCING.md` lists them.

This is research code, provided as-is. It is not actively maintained, so issues and pull requests may not get a
response.

<p align="center"><img src="assets/bluntfin_4domains.png" width="720"
  alt="Blunt Fin: ground-truth volume rendering next to a composite of four independently trained domains"></p>

## What's added on top of 3DGUT

- Domain decomposition (`scripts/prepare_volume.py`): recursive bisection along the longest axis, weighted by the
  transfer function so each domain gets a similar share of the visible data. Domains overlap by one ghost voxel.
- Initialization from 250K randomly sampled visible voxel centers per domain (`scripts/generate_init_points.py`).
- Ground truth rendered with VTK GPU ray casting from 300 Fibonacci-sphere views plus the axis views, split
  80/10/10 into train/val/test, with alpha masks (`scripts/render_ground_truth.py`, or
  `scripts/render_ground_truth_mpi.py` with MPI).
- Training with one MPI rank per domain and no communication (`scripts/train_domains.py`), using either the GS or
  the MCMC strategy. For MCMC, a global Gaussian budget is split across domains (`scripts/mcmc_budgets.py`).
- Rendering with fragments clipped to each domain's box, composited by IceT front to back, ordered by the distance
  from the camera to each domain's center (`scripts/render_domains.py`).
- Time series: the first timestep trains from scratch and later timesteps fine-tune the previous model.
- Early termination at a target PSNR, either analyzed afterwards from interval checkpoints (as in the paper) or
  checked during training.
- The scripts we used to run and analyze the paper's experiments, including the Polaris/PBS job scripts
  (`experiments/`).

## Installation

You need Linux, an NVIDIA GPU with compute capability 7.0 or newer, `git` and conda (e.g.
[Miniforge](https://github.com/conda-forge/miniforge)). The install script puts everything else into the conda
environment: the CUDA toolkit, GCC 11, PyTorch, Open MPI, mpi4py and layered IceT.

```bash
git clone --recursive -b paper https://github.com/siramok/distributed-3dgrut.git
cd distributed-3dgrut
./install_env.sh in-situ-3dgrut          # CUDA 11.8; use CUDA_VERSION=12.8.1 for Blackwell GPUs
conda activate in-situ-3dgrut
```

Setting `TORCH_CUDA_ARCH_LIST="8.6"` (or your GPU's architecture) makes the CUDA extensions build much faster, and
`WITH_MPI=0` skips MPI, mpi4py and IceT. Without them you can still train and render on one GPU, but not run the
distributed pipeline. The CUDA extensions compile the first time they're used. On a cluster with its own MPI, start
from the Polaris setup in [`experiments/polaris/`](experiments/polaris/) (Cray MPICH, PBS, PALS) instead. The Docker
image only covers upstream 3DGRUT; it has no MPI or IceT, so the distributed pipeline doesn't run in it.

## Quick start

```bash
bash scripts/smoke_test.sh
```

This runs the whole pipeline on a small synthetic volume in a temporary directory, on one GPU with two MPI ranks. It
generates a 64³ volume, splits it into 2 domains, renders 256² ground truth, trains for 600 iterations, then renders,
composites and scores the result. It prints `RESULT: PASS` if everything runs and the composited PSNR is above 30 dB.
On an RTX 3060 Laptop GPU it takes about a minute once the CUDA extensions are built, and reaches about 51 dB.

The unit tests (`pip install pytest`, then `python -m pytest tests/unit -q`) run on the CPU in about 15 seconds and
don't need a GPU. One of them
composites two ranks with `mpirun -np 2` and is skipped if MPI or IceT isn't installed.

## Pipeline walkthrough

This section goes through the pipeline one step at a time on a small generated volume, so every command finishes
quickly. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explains how the pieces fit together and where to change
things.

```bash
python scripts/make_synthetic_volume.py data/blobs --name blobs     # data/blobs/blobs_64x64x64_uint8.raw
```

For your own data, use your dataset directory instead of `data/blobs`.

### 1. Input volume

A dataset directory holds one volume in one of these formats (checked in this order):

| Input | Files |
|---|---|
| VTK image data | `data.vti` (also the cache written by step 2). Cell data is used as is; point data becomes one voxel per point, and the original is kept as `data.points.vti` |
| RAW | `<name>_<NX>x<NY>x<NZ>_<dtype>.raw` (x fastest) and `spacing.txt` (`sx sy sz`) |
| NumPy | `*.npz`, with `--npz-key`, `--npz-spacing sx,sy,sz`, and `--npz-shape NX,NY,NZ` for a flat array |
| Unstructured grid | `data.vtu`, resampled on a `--grid-n`³ grid over its bounds (default 512) |

RAW `<dtype>` can be `uint8`, `uint16`, `int16`, `int32`, `uint32`, `float32` or `float64`, or `uchar`, `ushort`,
`short`, `float` or `double`.

Each dataset also needs a `tf.json` transfer function. Its opacity drives the ground truth, the domain weighting and
the init points:

```json
{
  "value_range": [0.0, 255.0],
  "opacity_points": [[0.0, 0.0], [60.0, 0.0], [120.0, 0.35], [200.0, 0.8], [255.0, 1.0]],
  "colormap": "viridis"
}
```

`opacity_points` are `[value, opacity]` pairs and `colormap` is any Matplotlib colormap. One quirk: the renderer
turns the points into a 256-entry table and stretches it over the data's actual min–max range, so `value_range`
only shapes the table. [docs/REPRODUCING.md](docs/REPRODUCING.md) has the details.

For RAW and NPZ input, an optional `volume.json` reorients the data first:

```json
{"axes": {"flip_x": false, "flip_y": true, "flip_z": false},
 "rotations": {"rotate_x": 0, "rotate_y": 0, "rotate_z": 90}}
```

Rotations are multiples of 90°, applied in X, Y, Z order before the flips. `rotate_x: 90` turns +Y into −Z,
`rotate_y: 90` turns +Z into +X and `rotate_z: 90` turns +X into −Y; negative angles go the other way.

### 2. Convert and decompose

```bash
python scripts/prepare_volume.py data/blobs --no-split
python scripts/prepare_volume.py data/blobs --splits 2,4 --parallel --weighted-split
```

The first command converts the input to `data/blobs/data.vti` and writes `metadata.json` (value range, bounds and
grid) and `surface.vtp`, the boundary surface used for the depth images. The second creates `data/blobs-2/` and
`data/blobs-4/`, each with one `domain_<i>/` folder per domain and a `metadata.json` holding every domain's core
bounds, its bounds with ghost voxels, and load-balance statistics.

`--weighted-split` is the paper's TF-weighted split. It only divides the bounding box of the visible voxels
(opacity > 0.01), so fully transparent slabs around the data aren't part of any domain. Without it, the grid is
split by cell count. The number of domains has to be a power of two.

### 3. Initial points

```bash
python scripts/generate_init_points.py data/blobs
for d in data/blobs-2/domain_* data/blobs-4/domain_*; do python scripts/generate_init_points.py "$d"; done
```

Each run writes a `random.ply` with 250,000 points (`--max-points`): visible voxel centers picked at random with a
fixed seed, plus jittered copies if there aren't enough visible voxels. It fails if a directory has no visible
voxels at all. Training only uses the point positions.

### 4. Ground truth

```bash
mpirun -np 2 python scripts/render_ground_truth_mpi.py data/blobs --discover-splits --include-full \
    --colmap --resolution 512 --in-place
```

This renders the full dataset and every domain, handing them out to the MPI ranks. Each one gets `train/`, `val/`
and `test/` images with alpha masks (`r_<k>_mask.png`), depth images for the test views, NeRF-style
`transforms_*.json` files and a COLMAP model (`sparse/0/`, always for domains and with `--colmap` for the full
dataset). Domains also get a `bbox.json` with the bounds their renders are clipped to.

The paper used the defaults: 1024² images and `--views 300`. The six axis views are added too, except that an axis
view is dropped if it or its opposite is within about 2.5° of a Fibonacci view. At 300 views that drops ±Y, so 304
views are rendered. Folders that already have ground truth are skipped; use `--force` to render them again. Other
options:

- Without `--in-place`, resolutions other than 1024 go into a sibling tree like `data/blobs2K/`, which is how we
  organized the 2K study (`scripts/prepare_multiresolution.py` sets those up).
- Training ignores the background pixels that the masks cut out. `--no-masks` turns the masks off.
- `scripts/render_ground_truth.py <dir>` renders one dataset or domain without MPI.

Rendering uses VTK with EGL, so no display is needed. On a node with several GPUs, set `DISTRIBUTED_GPUS=0,1,2,3`
to choose which ones to use.

### 5. Training

To train one model on the whole volume, use upstream's `train.py` with a volume config:

```bash
python train.py --config-name apps/volume_gs_3dgut path=data/blobs out_dir=runs/demo experiment_name="" \
    init_ply=random.ply
```

The run goes to `runs/demo/blobs/`: `ckpt_last.pt`, `export_last.ply`, a checkpoint every 1,000 iterations in
`interval_checkpoints/` with a `timing.jsonl`, and the test-set metrics in `phase1-metrics.json`.

For distributed training, run one MPI rank per domain:

```bash
mpirun -np 2 python scripts/train_domains.py data/blobs-2 --runs-root runs/demo/blobs-2 --init-ply random.ply
```

Each domain writes the same files to `runs/demo/blobs-2/domain_<i>/`.

The configs are in `configs/apps/`: `volume_gs_3dgut` (GS, 30,000 iterations), `volume_mcmc_3dgut` (MCMC,
5,000 iterations, at most 100K Gaussians per domain), and `volume_gs_3dgut_warmstart` /
`volume_mcmc_3dgut_warmstart` for fine-tuning time series (4,000 iterations). Pick one with `--config-name`, and
change any setting with `--override KEY=VALUE`, e.g. `--override n_iterations=3000`.

For MCMC, the paper sets the global budget to the Gaussian count of the single-domain GS model and splits it
evenly across the N domains. `--budget-per-domain` sets the per-domain cap directly. Alternatively,
`python scripts/mcmc_budgets.py allocate ...` writes `<dataset>-N/domain_budgets.json`, which training picks up on
its own. That split is proportional to the entropy of each domain's images by default, or even (as in the paper)
with `--allocation naive`, and an existing file is only replaced with `--force`. `--budget-scale` scales either kind.

For a time series, train the first timestep as usual. For each later one, use
`--config-name apps/volume_gs_3dgut_warmstart` and
`--warm-start-ply-pattern 'runs/<exp>/<previous dataset>/{domain}/export_last.ply'`, where `{domain}` is filled in
for each rank. `--ws-iterations` changes the length of the fine-tune. For a full-volume model, pass
`import_ply.enabled=true import_ply.path=<previous export_last.ply>` to `train.py`.

Early stopping is off by default. `--early-stopping true` stops a domain once its mean PSNR on up to 8 validation
views reaches 35 dB; the target, interval and view count can be changed with overrides such as
`--override early_stopping.target_psnr=40`. The paper's early-termination results were computed afterwards instead
(step 7).

### 6. Render and composite

```bash
mpirun -np 2 python scripts/render_domains.py runs/demo/blobs-2 --full-dataset data/blobs --data-root data/blobs-2
```

Use one rank per domain. Each rank renders its model from the full dataset's test cameras, clipped to its domain's
core bounds. IceT composites the images front to back, ordered by the distance from the camera to each domain's
center. The results end up in `domain_0/`: the images in
`composited/ours_<step>/{renders,gt,diff}/`, PSNR/SSIM/LPIPS against the full ground truth in
`phase2-metrics.json`, and timings in `phase2-render-timing.json`.

### 7. Evaluation

```bash
mpirun -np 2 python scripts/compute_composited_metrics.py --model-root runs/demo/blobs-2 \
    --full-dataset data/blobs --output runs/demo/blobs-2/composited_metrics.csv
python scripts/compute_checkpoint_metrics.py --checkpoint-dir runs/demo/blobs/interval_checkpoints \
    --output runs/demo/blobs/interval_metrics.csv
python experiments/analysis/analyze_early_stopping.py runs/demo/blobs-2/composited_metrics.csv
```

The first two commands score every interval checkpoint, composited across domains or for a single model, and write
the step, training time, PSNR, SSIM and LPIPS for each. They use the full dataset's validation views (`--split test`
changes that). Note that `phase2-metrics.json` from step 6 uses the test views, and `phase1-metrics.json` from step 5
uses the run's own test views (for a domain, its own images), so the three sets of numbers aren't directly
comparable. `analyze_early_stopping.py` reports when each PSNR target would have been reached and how much time
stopping there would have saved; that's how we computed the paper's early-termination results.

### 8. Plotting

```bash
python -m experiments.plotting --runs-dir runs --output-dir plots --data-dir data
```

This plots metric curves, timing and FPS comparisons and summary tables for every experiment under `runs/`. The
tools in `experiments/analysis/` build tables across experiments.

## Directory layout

```
data/<name>/                 input volume, tf.json, data.vti, metadata.json, surface.vtp, random.ply, GT
data/<name>-<N>/             metadata.json (domain bounds, load balance) + domain_<i>/ (same files per domain)
data/<name>2K[-<N>]/         2048² ground truth (resolution study)
data/<name>-T<k>[-<N>]/      time step k of a time series
runs/<experiment>/<name>/              full-volume run: ckpt_last.pt, export_last.ply, interval_checkpoints/,
                                       phase1-metrics.json, interval_metrics.csv
runs/<experiment>/<name>-<N>/          timing.jsonl, composited_metrics.csv, domain_<i>/ (per-domain run),
                                       domain_0/composited/ and domain_0/phase2-*.json (composited render)
```

The scripts in `experiments/` name each experiment folder after its settings (for example
`strategy-gs-es-on-random-ws-4-nodes`), and the analysis and plotting tools read the settings back from the name.

## Reproducing the paper

[`experiments/README.md`](experiments/README.md) lists the commands for each experiment in the paper (weak scaling,
memory, resolution, temporal fine-tuning, view count, boundary culling, early termination and MCMC budgets), on
Polaris or on a single machine. Expect results close to the paper's but not identical: training isn't
deterministic, and this code differs in a few ways from the version that ran the paper's experiments. Those
differences, and how much run-to-run variation to expect, are in [docs/REPRODUCING.md](docs/REPRODUCING.md). The
Polaris job scripts were restructured after the paper and have only been dry-run since.

[docs/FORK_NOTES.md](docs/FORK_NOTES.md) lists every upstream file we changed relative to 3DGRUT `16b7b19`.

## Citation

```bibtex
@article{sewell2026scalable,
  title   = {Scalable Training and Rendering of 3D Gaussians for Large-Scale Scientific Data},
  author  = {Sewell, Andres and Han, Mengjiao and Wu, Qi and Petruzza, Steve},
  journal = {Proc. ACM Comput. Graph. Interact. Tech.},
  volume  = {9}, number = {4}, articleno = {55}, numpages = {25},
  year    = {2026}, month = jul, doi = {10.1145/3820022}
}
```

Please also cite 3DGRT and 3DGUT (see [Citations](#-6-citations) below).

## License and acknowledgments

Apache-2.0, like upstream (see [LICENSE](LICENSE)). Third-party components and their licenses are listed in
[ATTRIBUTIONS.md](ATTRIBUTIONS.md), including the layered IceT fork
([plhempel/layered-icet](https://github.com/plhempel/layered-icet), BSD-3-Clause) we use for compositing.

This work was supported by and used resources of the Argonne Leadership Computing Facility, which is a U.S.
Department of Energy (DOE) Office of Science User Facility supported under Contract DE-AC02-06CH11357.

---

# Upstream 3DGRUT README

<p align="center">
  <img height="100" src="assets/3dgrut_logo.png">
</p>

---
<p align="center">
  <img width="100%" src="assets/nvidia-hq-playground.gif">
</p>

This repository provides the official implementations of **3D Gaussian Ray Tracing (3DGRT)** and **3D Gaussian Unscented Transform (3DGUT)**. Unlike traditional methods that rely on splatting, 3DGRT performs ray tracing of volumetric Gaussian particles instead. This enables support for distorted cameras with complex, time-dependent effects such as rolling shutters, while also efficiently simulating secondary rays required for rendering phenomena like reflection, refraction, and shadows. However, 3DGRT requires dedicated ray-tracing hardware and remains slower than 3DGS.

To mitigate this limitation, we also propose 3DGUT, which enables support for distorted cameras with complex, time-dependent effects within a rasterization framework, maintaining the efficiency of rasterization methods. By aligning the rendering formulations of 3DGRT and 3DGUT, we introduce a hybrid approach called **3DGRUT**. This technique allows for rendering primary rays via rasterization and secondary rays via ray tracing, combining the strengths of both methods for improved performance and flexibility.


> __3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes__
> [Nicolas Moenne-Loccoz*](https://www.linkedin.com/in/nicolas-moënne-loccoz-71040512/?original_referer=https%3A%2F%2Fwww%2Egoogle%2Ecom%2F&originalSubdomain=ca), [Ashkan Mirzaei*](https://ashmrz.github.io), [Or Perel](https://orperel.github.io/), [Riccardo De Lutio](https://riccardodelutio.github.io/), [Janick Martinez Esturo](https://jme.pub/),
> [Gavriel State](https://www.linkedin.com/in/gavstate/?originalSubdomain=ca), [Sanja Fidler](https://www.cs.utoronto.ca/~fidler/), [Nicholas Sharp^](https://nmwsharp.com/), [Zan Gojcic^](https://zgojcic.github.io/) _(*,^ indicates equal contribution)_
> _SIGGRAPH Asia 2024 (Journal Track)_
> __[Project page](https://research.nvidia.com/labs/toronto-ai/3DGRT)&nbsp;/ [Paper](https://research.nvidia.com/labs/toronto-ai/3DGRT/res/3dgrt_compressed.pdf)&nbsp;/ [Video](https://research.nvidia.com/labs/toronto-ai/3DGRT/res/3dgrt_supplementary_video.mp4)&nbsp;/ [BibTeX](assets/3dgrt2024.bib)__

> __3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting__
> [Qi Wu*](https://wilsoncernwq.github.io/), [Janick Martinez Esturo*](https://jme.pub/), [Ashkan Mirzaei](https://ashmrz.github.io),
> [Nicolas Moenne-Loccoz](https://www.linkedin.com/in/nicolas-moënne-loccoz-71040512/?original_referer=https%3A%2F%2Fwww%2Egoogle%2Ecom%2F&originalSubdomain=ca), [Zan Gojcic](https://zgojcic.github.io/)  _(* indicates equal contribution)_
> _CVPR 2025 (Oral)_
> __[Project page](https://research.nvidia.com/labs/toronto-ai/3DGUT)&nbsp;/ [Paper](https://research.nvidia.com/labs/toronto-ai/3DGUT/res/3DGUT_ready_main.pdf)&nbsp;/ [Video](https://research.nvidia.com/labs/toronto-ai/3DGUT/#supp_video)&nbsp;/ [BibTeX](assets/3dgut2025.bib)__


## 🔥 News
- ✅[2025/08] Support for the 3DGRT and 3DGS/3DGRT pipelines is now available with Vulkan API as part of the [Vulkan Gaussian Splatting Project](https://github.com/nvpro-samples/vk_gaussian_splatting). 3DGUT will also be available soon.
- ✅[2025/07] Support for datasets with multiple sensors (only for COLMAP-style datasets).
- ✅[2025/07] Support for Windows has been added.
- ✅[2025/06] Playground supports PBR meshes and environment maps.
- ✅[2025/04] Support for image masks.
- ✅[2025/04] SparseAdam support.
- ✅[2025/04] MCMC densification strategy support.
- ✅[2025/04] Stable release [v1.0.0](https://github.com/nv-tlabs/3dgrut/releases/tag/v1.0.0) tagged.
- ✅[2025/03] Initial code release!
- ✅[2025/02] [3DGUT](https://research.nvidia.com/labs/toronto-ai/3DGUT/res/3DGUT_ready_main.pdf) was accepted to CVPR 2025!
- ✅[2024/08] [3DGRT](https://research.nvidia.com/labs/toronto-ai/3DGRT/res/3dgrt_compressed.pdf) was accepted to SIGGRAPH Asia 2024!

## Contents

- [🔥 News](#-news)
- [Contents](#contents)
- [🔧 1 Dependencies and Installation](#-1-dependencies-and-installation)
  - [Running with Docker](#running-with-docker)
- [💻 2. Train 3DGRT or 3DGUT scenes](#-2-train-3dgrt-or-3dgut-scenes)
  - [Using image masks](#using-image-masks)
  - [Exporting USDZ for use in Omniverse and Isaac Sim](#exporting-usdz-for-use-in-omniverse-and-isaac-sim)
- [🎥 3. Rendering from Checkpoints](#-3-rendering-from-checkpoints)
  - [To visualize training progress interactively](#to-visualize-training-progress-interactively)
  - [To visualize a pre-trained checkpoint](#to-visualize-a-pre-trained-checkpoint)
- [📋 4. Evaluations](#-4-evaluations)
- [🛝 5. Interactive Playground GUI](#-5-interactive-playground-gui)
- [🎓 6. Citations](#-6-citations)
- [🙏 7. Acknowledgements](#-7-acknowledgements)

## 🔧 1 Dependencies and Installation
- CUDA 11.8+ Compatible System
- For good performance with 3DGRT, we recommend using an NVIDIA GPU with Ray Tracing (RT) cores.
- Currently, only Linux environments are supported by the included install script (Windows support coming soon!)

<details>
<summary> NOTE: gcc versions >11 (expand for details)</summary>
</br>
Currently the codebase requires gcc <= 11. In this fork, `install_env.sh` installs GCC 11 from conda-forge and
configures the conda environment to use it, so no system gcc-11 (and no `WITH_GCC11` flag) is needed.
</details>

<details>
<summary> NOTE: Blackwell GPU support</summary>
</br>
The current codebase uses CUDA 11.8, which is not compatible with the new Blackwell GPUs (e.g., RTX 5090) or GPUs with compute capability 10.0+.
An experimental build script has been kindly implemented by <a href="https://www.github.com/johnnynunez">@johnnynunez</a> to support Blackwell GPUs. To enable it:

Run the install script with a CUDA version. Currently, only CUDA 12.8.1 is supported:
```sh
CUDA_VERSION=12.8.1 ./install_env.sh 3dgrut_cuda12
```

To build the docker image, you can use the following command:
```sh
docker build --build-arg CUDA_VERSION=12.8.1 -t 3dgrut:cuda128 .
```
</details>

</br>

To set up the environment using conda, first clone the repository and run `./install_env.sh` script as:

```bash
git clone --recursive https://github.com/nv-tlabs/3dgrut.git
cd 3dgrut

# You can install each component step by step following install_env.sh
chmod +x install_env.sh
./install_env.sh 3dgrut
conda activate 3dgrut
```

On Windows, you can use the `install_env.ps1` script to install the environment.

### Running with Docker

Build the docker image:
```bash
git clone --recursive https://github.com/nv-tlabs/3dgrut.git
cd 3dgrut
docker build . -t 3dgrut
```

Run it:
```bash
xhost +local:root
docker run -v --rm -it --gpus=all --net=host --ipc=host -v $PWD:/workspace --runtime=nvidia -e DISPLAY 3dgrut
```
> [!NOTE]
> Remember to set DISPLAY environment variable if you are running on a remote server from command line.

## 💻 2. Train 3DGRT or 3DGUT scenes

We provide different configurations for training using 3DGRT and 3DGUT models on common benchmark datasets.
For example you can download [NeRF Synthetic dataset](https://www.kaggle.com/datasets/nguyenhung1903/nerf-synthetic-dataset),
[MipNeRF360 dataset](https://jonbarron.info/mipnerf360/) or [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/),
and then run one of the following commands:

```bash
# Train Lego with 3DGRT & 3DGUT
python train.py --config-name apps/nerf_synthetic_3dgrt.yaml path=data/nerf_synthetic/lego out_dir=runs experiment_name=lego_3dgrt
python train.py --config-name apps/nerf_synthetic_3dgut.yaml path=data/nerf_synthetic/lego out_dir=runs experiment_name=lego_3dgut

# Train Bonsai
python train.py --config-name apps/colmap_3dgrt.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgrt dataset.downsample_factor=2
python train.py --config-name apps/colmap_3dgut.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgut dataset.downsample_factor=2

# Train Scannet++
python train.py --config-name apps/scannetpp_3dgrt.yaml path=data/scannetpp/0a5c013435/dslr out_dir=runs experiment_name=0a5c013435_3dgrt
python train.py --config-name apps/scannetpp_3dgut.yaml path=data/scannetpp/0a5c013435/dslr out_dir=runs experiment_name=0a5c013435_3dgut
```

We also support MCMC densification strategy and selective Adam optimizer for 3DGRT and 3DGUT.

To enable MCMC, use:
```bash
python train.py --config-name apps/colmap_3dgrt_mcmc.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgrt dataset.downsample_factor=2
python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgut dataset.downsample_factor=2
```

To enable selective Adam, use:
```bash
python train.py --config-name apps/colmap_3dgrt.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgrt dataset.downsample_factor=2 optimizer.type=selective_adam
python train.py --config-name apps/colmap_3dgut.yaml path=data/mipnerf360/bonsai out_dir=runs experiment_name=bonsai_3dgut dataset.downsample_factor=2 optimizer.type=selective_adam
```

If you use MCMC and Selective Adam in your research, please cite [3dgs-mcmc](https://github.com/ubc-vision/3dgs-mcmc), [taming-3dgs](https://github.com/humansensinglab/taming-3dgs),
and [gSplat](https://github.com/nerfstudio-project/gsplat/tree/main) library from which the code was adopted (links to the code are provided in the source files).

> [!Note]
> For ScanNet++, we expect the dataset to be preprocessed following [FisheyeGS](https://github.com/zmliao/Fisheye-GS?tab=readme-ov-file#prepare-training-data-on-scannet-dataset)'s method.

> [!Note]
> If you're running from PyCharm IDE, enable rich console through:
> Run Configuration > Modify Options > Emulate terminal in output console*

### Using image masks
In order to use image masks, you need to provide a mask for each image in the dataset. The mask is a grayscale image (0s and 1s) that masks out the parts of the image that should not be used during training, i.e. all the pixels with value 0 will be ignored in the loss computation.

The provided masks should have the same resolution as their corresponding images and be stored in the same folder with the same name but with `_mask.png` extension. For example, to mask out the parts of the image `path-to-image/image.jpeg`, the mask should be stored at `path-to-image/image_mask.png`.

**NOTE**: The masks are only used for loss computation and not for computing the metrics.

### Exporting USDZ for use in Omniverse and Isaac Sim

As a beta feature, Omniverse Kit 107.3 and Isaac Sim 5.0 are able to support rendering 3D Gaussians in a specific custom USDZ-based format that uses an extension of the UsdVolVolume Schema.

The 3DGRUT repository can output trained scenes to this format by enabling the `export_usdz` flag:

```bash
python train.py --config-name apps/colmap_3dgut.yaml path=data/mipnerf360/garden/ out_dir=runs experiment_name=garden_3dgut dataset.downsample_factor=2 export_usdz.enabled=true
```

> [!NOTE]
> The USD output schema is currently compatible with Isaac Sim 5.0, but how USD and reconstruction workflows work together is highly likely to change in future versions. This is a beta feature.

#### Converting PLY files to USDZ

If you have existing Gaussian data in PLY format, for example, from 3DGS, you can convert it to the USDZ format using the `ply_to_usd.py` script:

```bash
python -m threedgrut.export.scripts.ply_to_usd path/to/your/model.ply --output_file path/to/output.usdz
```

This is useful for converting 3DGS models from other sources to the USDZ format.

## 🎥 3. Rendering from Checkpoints
Evaluate Checkpoint with Splatting / OptiX Tracer / Torch
```bash
python render.py --checkpoint runs/lego/ckpt_last.pt --out-dir outputs/eval
```


### To visualize training progress interactively
```bash
python train.py --config-name apps/nerf_synthetic_3dgut.yaml path=data/nerf_synthetic/lego with_gui=True
```

### To visualize a pre-trained checkpoint
```bash
python train.py --config-name apps/nerf_synthetic_3dgut.yaml path=data/nerf_synthetic/lego with_gui=True test_last=False export_ingp.enabled=False resume=runs/lego/ckpt_last.pt
```
> [!NOTE]
> Remember to set DISPLAY environment variable if you are running on a remote server from command line.

On start up, you might see a black screen, but you can use the GUI to navigate to correct camera views:
<img src="assets/train_gui_initial.jpg" height="400"/>
<img src="assets/render_lego.jpg" height="400"/>

## 📋 4. Evaluations

We provide scripts to reproduce results reported in publications.

```bash
# Training
bash ./benchmark/mipnerf360_3dgut.sh <config-yaml>
# Rendering
bash ./benchmark/mipnerf360_3dgut_render.sh <results-folder>
```

<details>
<summary><strong><a name="grt-benchmark">3DGRT Results Produced on RTX 5090</a></strong></summary>
<br/>


**NeRF Synthetic Dataset**

```bash
bash ./benchmark/nerf_synthetic.sh apps/nerf_synthetic_3dgrt.yaml
bash ./benchmark/nerf_synthetic_render.sh results/nerf_synthetic
```

|            | PSNR	  | SSIM	| Train (s) |	FPS |
|------------|--------|-------|-------|------|
| Chair      | 35.85	| 0.988	| 556.4	| 299 |
| Drums      | 25.87	| 0.953	| 462.8	| 389 |
| Ficus      | 36.57	| 0.989	| 331.0	| 465 |
| Hotdog     | 37.88	| 0.986	| 597.0	| 270 |
| Lego       | 36.70	| 0.985	| 469.8	| 360 |
| Materials  | 30.42	| 0.962	| 463.3	| 347 |
| Mic        | 35.90	| 0.992	| 443.4	| 291 |
| Ship       | 31.73	| 0.909	| 510.7	| 360 |
| *Average*  | 33.87	| 0.971	| 479.3	| 347 |


**MipNeRF360 Dataset**

```bash
bash ./benchmark/mipnerf360.sh apps/colmap_3dgrt.yaml
bash ./benchmark/mipnerf360_render.sh results/mipnerf360
```
|           | PSNR  | SSIM	| Train (s) |	FPS |
|-----------|-------|-------|-------|------|
| Bicycle   | 24.85	| 0.748	| 2335	| 66 |
| Bonsai    | 31.95	| 0.942	| 3383	| 72 |
| Counter   | 28.47	| 0.905	| 3247	| 62 |
| Flowers   | 21.42	| 0.615	| 2090	| 86 |
| Garden    | 26.97	| 0.852	| 2253	| 70 |
| Kitchen   | 30.13	| 0.921	| 4837	| 39 |
| Room      | 30.35	| 0.911	| 2734	| 73 |
| Stump     | 26.37	| 0.770	| 1995	| 73 |
| Treehill  | 22.08	| 0.622	| 2413	| 68 |
| *Average* | 27.22	| 0.817	| 2869	| 68 |

</details>


<details>
<summary><strong><a name="gut-benchmark">3DGUT Results Produced on RTX 5090</a></strong></summary>
<br/>

**NeRF Synthetic Dataset**

```bash
bash ./benchmark/nerf_synthetic.sh paper/3dgut/unsorted_nerf_synthetic.yaml
bash ./benchmark/nerf_synthetic_render.sh results/nerf_synthetic
```

|            | PSNR	  | SSIM	| Train (s) |	FPS |
|------------|--------|-------|-------|------|
| Chair      | 35.61	| 0.988	| 265.6	| 599  |
| Drums      | 25.99	| 0.953	| 254.1	| 694  |
| Ficus      | 36.43	| 0.988	| 183.5	| 1053 |
| Hotdog     | 38.11	| 0.986	| 184.8	| 952  |
| Lego       | 36.47	| 0.984	| 221.7	| 826  |
| Materials  | 30.39	| 0.960	| 194.3	| 1000 |
| Mic        | 36.32	| 0.992	| 204.7	| 775  |
| Ship       | 31.72	| 0.908	| 208.5	| 870  |
| *Average*  | 33.88	| 0.970	| 214.6	| 846  |


**MipNeRF360 Dataset**

GS Strategy, Unsorted

```bash
bash ./benchmark/mipnerf360.sh paper/3dgut/unsorted_colmap.yaml
bash ./benchmark/mipnerf360_render.sh results/mipnerf360
```

|           | PSNR  | SSIM	| Train (s) |	FPS |
|-----------|-------|-------|-------|------|
| Bicycle   | 25.01	| 0.759	| 949.8	| 275 |
| Bonsai    | 32.46	| 0.945	| 485.3	| 362 |
| Counter   | 29.14	| 0.911	| 484.5	| 380 |
| Flowers   | 21.45	| 0.612	| 782.0	| 253 |
| Garden    | 27.18	| 0.856	| 810.2	| 316 |
| Kitchen   | 31.16	| 0.928	| 664.8	| 275 |
| Room      | 31.63	| 0.920	| 448.8	| 370 |
| Stump     | 26.50	| 0.773	| 742.6	| 319 |
| Treehill  | 22.35	| 0.627	| 809.6	| 299 |
| *Average* | 27.43	| 0.815	| 686.4	| 317 |


MCMC Strategy, Unsorted

```bash
bash ./benchmark/mipnerf360.sh paper/3dgut/unsorted_colmap_mcmc.yaml
bash ./benchmark/mipnerf360_render.sh results/mipnerf360
```
|           | PSNR  | SSIM	| Train (s) |	FPS |
|-----------|-------|-------|-------|------|
| Bicycle   | 25.31	| 0.765	| 502.3	| 361 |
| Bonsai    | 32.51	| 0.947	| 670.6	| 274 |
| Counter   | 29.40	| 0.916	| 752.7	| 254 |
| Flowers   | 21.86	| 0.616	| 553.3	| 298 |
| Garden    | 27.06	| 0.852	| 512.7	| 360 |
| Kitchen   | 31.71	| 0.930	| 739.6	| 258 |
| Room      | 32.04	| 0.928	| 643.7	| 313 |
| Stump     | 27.06	| 0.795	| 487.0	| 339 |
| Treehill  | 23.11	| 0.650	| 508.6	| 365 |
| *Average* | 27.78	| 0.822	| 596.7	| 308 |

GS Strategy, Unsorted, Sparse Adam

|           | PSNR   | SSIM  | Train (s) | FPS |
|-----------|--------|-------|-----------|-----|
| Bicycle   | 25.04  | 0.759 | 835.2     | -   |
| Bonsai    | 32.63  | 0.945 | 457.1     | -   |
| Counter   | 29.12  | 0.911 | 468.8     | -   |
| Flowers   | 21.55  | 0.614 | 741.7     | -   |
| Garden    | 27.12  | 0.855 | 757.4     | -   |
| Kitchen   | 31.37  | 0.929 | 639.3     | -   |
| Room      | 31.72  | 0.921 | 415.2     | -   |
| Stump     | 26.58  | 0.774 | 695.7     | -   |
| Treehill  | 22.30  | 0.625 | 749.8     | -   |
| *Average* | 27.49  | 0.815 | 640.0     | -   |


**Scannet++ Dataset**

```bash
bash ./benchmark/scannetpp.sh paper/3dgut/unsorted_scannetpp.yaml
bash ./benchmark/scannetpp_render.sh results/scannetpp
```
> [!Note]
> We followed [FisheyeGS](https://github.com/zmliao/Fisheye-GS?tab=readme-ov-file#prepare-training-data-on-scannet-dataset)'s convention to prepare the dataset for fair comparisons

|           | PSNR  | SSIM	| Train (s) |	FPS |
|-----------|-------|-------|-------|------|
| 0a5c013435 | 29.67	| 0.930	| 292.3	| 389 |
| 8d563fc2cc | 26.88	| 0.912	| 286.1	| 439 |
| bb87c292ad | 31.58	| 0.941	| 316.9	| 448 |
| d415cc449b | 28.12	| 0.871	| 394.6	| 483 |
| e8ea9b4da8 | 33.47	| 0.954	| 280.8	| 394 |
| fe1733741f | 25.60	| 0.858	| 355.8	| 450 |
| *Average*  | 29.22	| 0.911	| 321.1	| 434 |

</details>

## 🛝 5. Interactive Playground GUI

The playground allows interactive exploration of pretrained scenes, with raytracing effects such as inserted objects,
reflections, refractions, depth of field, and more.

Run the playground UI to visualize a pretrained scene with:
```
python playground.py --gs_object <ckpt_path>
```

See [Playground README](threedgrut_playground/README.md) for details.

*Update (2025/04): The playground engine is now exposed and remote rendering is supported,
see README for details.*

## 📄 6. Contributing

Contributions are welcome! Please feel free to submit a pull request.

Formatting is done with black formatter and isort. Please make sure to run
`black . --target-version=py311 --line-length=120 --exclude=thirdparty/tiny-cuda-nn` and
`isort . --skip=thirdparty/tiny-cuda-nn --profile=black` before submitting a pull request.

## 🎓 6. Citations

```
@article{loccoz20243dgrt,
    author = {Nicolas Moenne-Loccoz and Ashkan Mirzaei and Or Perel and Riccardo de Lutio and Janick Martinez Esturo and Gavriel State and Sanja Fidler and Nicholas Sharp and Zan Gojcic},
    title = {3D Gaussian Ray Tracing: Fast Tracing of Particle Scenes},
    journal = {ACM Transactions on Graphics and SIGGRAPH Asia},
    year = {2024},
}
```

```
@article{wu20253dgut,
    title={3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting},
    author={Wu, Qi and Martinez Esturo, Janick and Mirzaei, Ashkan and Moenne-Loccoz, Nicolas and Gojcic, Zan},
    journal = {Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2025}
}
```

## 🙏 7. Acknowledgements

We sincerely thank our colleagues for their valuable contributions to this project.

Hassan Abu Alhaija, Ronnie Sharif, Beau Perschall and Lars Fabiunke for assistance with assets.
Greg Muthler, Magnus Andersson, Maksim Eisenstein, Tanki Zhang, Nathan Morrical, Dietger van Antwerpen and John Burgess for performance feedback.
Thomas Müller, Merlin Nimier-David, and Carsten Kolve for inspiration and pointers.
Ziyu Chen, Clement Fuji-Tsang, Masha Shugrina, and George Kopanas for technical & experiment assistance,
and to Ramana Kiran and Shailesh Mishra for typo fixes.
