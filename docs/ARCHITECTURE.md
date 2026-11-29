# Architecture

How the fork's distributed volume pipeline is put together, what each stage reads and writes, why it is built
the way it is, and where to change it. It is written for someone extending the code without access to the
original author. Companion documents: the [README](../README.md) (usage walkthrough),
[REPRODUCING.md](REPRODUCING.md) (differences from the code used for the paper, known limitations),
[FORK_NOTES.md](FORK_NOTES.md) (every upstream file the fork touches) and
[experiments/README.md](../experiments/README.md) (paper reproduction).

Statements below name files and functions, not line numbers. If code and this file disagree, the code wins;
please fix this file.

## 1. The big picture

```
 <name>/  *.raw+spacing.txt | *.npz | data.vtu | data.vti     tf.json   [volume.json]
    |
    | scripts/prepare_volume.py           insitu.io.volume, insitu.io.metadata, insitu.decomposition, insitu.tf
    v
 <name>/data.vti, metadata.json                   <name>-N/{metadata.json, domain_<i>/{data.vti, tf.json, ...}}
    |
    | scripts/generate_init_points.py     insitu.init_points (one call per dataset or domain dir)
    v
 random.ply in every dataset/domain dir
    |
    | scripts/render_ground_truth_mpi.py  -> one scripts/render_ground_truth.py subprocess per item
    |                                        insitu.gt_render, insitu.cameras, insitu.colmap
    v
 train/ val/ test/ PNGs (+ optional masks), transforms_*.json, bbox.json (domains), sparse/0, gt_timing.json
    |
    | scripts/train_domains.py (mpirun -np N)   insitu.training -> train.run_training_with_conf (upstream trainer)
    |   or train.py for one full-volume model
    v
 <runs_root>/domain_<i>/{ckpt_last.pt, export_last.ply, interval_checkpoints/, phase1-*.json}
    |
    | scripts/render_domains.py (mpirun -np N)  threedgrut.render.Renderer.from_ply + render_all(composite=True)
    |                                            insitu.compositing (IceT)
    v
 domain_0/composited/ours_<step>/{renders,gt,diff}/, domain_0/phase2-{metrics,render-timing}.json
    |
    | scripts/compute_composited_metrics.py (mpirun -np N) | scripts/compute_checkpoint_metrics.py (full runs)
    v
 composited_metrics.csv | interval_metrics.csv  ->  experiments/analysis/*, python -m experiments.plotting
```

| Step | Script | Implemented in | Reads | Writes |
|---|---|---|---|---|
| Convert | `scripts/prepare_volume.py <dir> --no-split` | `insitu.io.volume.load_volume_grid`, `insitu.io.metadata.dataset_metadata` | raw input, `volume.json` (RAW/NPZ only) | `data.vti`, `metadata.json` (each kept if it exists) |
| Decompose | `scripts/prepare_volume.py <dir> --splits 2,4 [--weighted-split]` | `insitu.decomposition.{uniform,weighted}_partition_bounds`, `write_domains` | `data.vti`, `tf.json` | `<dir>-N/metadata.json`, `<dir>-N/domain_<i>/{data.vti, tf.json, metadata.json, size.json}` |
| Init points | `scripts/generate_init_points.py <dir>` | `insitu.init_points.generate_random_ply` | `data.vti`, `metadata.json`, `tf.json` | `random.ply`, `ply_timing.json` |
| Ground truth | `scripts/render_ground_truth_mpi.py` / `render_ground_truth.py` | `insitu.gt_render.generate_gt` | `data.vti`, `metadata.json`, `tf.json`, `random.ply`, `skip.txt` | images, optional masks, `transforms_*.json`, `bbox.json`, `sparse/0/`, `images/`, `gt_timing.json` |
| MCMC budgets | `scripts/mcmc_budgets.py allocate` / `estimate` | the script itself | GT `train/` images | `<dir>-N/domain_budgets.json` |
| Train | `scripts/train_domains.py` (split) / `train.py` (full) | `insitu.training`, `threedgrut.trainer.Trainer3DGRUT` | domain dir, init PLY or warm-start PLY | run dir (section 3.3) |
| Render + composite | `scripts/render_domains.py` | `threedgrut.render.Renderer`, `insitu.compositing` | `export_last.ply`, `ckpt_last.pt` (config), `bbox.json` (or `core_bounds`), full dataset test split | `composited/`, `phase2-*.json` |
| Interval metrics | `scripts/compute_composited_metrics.py` / `compute_checkpoint_metrics.py` | the scripts themselves | `interval_checkpoints/`, full dataset **val** split (default) | CSV `step,wall_time_sec,psnr,ssim,lpips` |
| Analysis | `experiments/analysis/*.py`, `python -m experiments.plotting` | `experiments/analysis/common.py`, `experiments/plotting/` | run trees, data trees | CSVs, figures |

`experiments/prepare_datasets.sh` and `experiments/run_benchmark.sh` chain these steps per dataset; the Polaris
wrappers in `experiments/polaris/` submit those two drivers as PBS jobs.

## 2. Code map

**Upstream vs fork.** Upstream 3DGRUT (base v2.0.0, `dfd3d54`): `threedgrut/`, `threedgut_tracer/`,
`threedgrt_tracer/`, `threedgrut_playground/`, `tools/`, `train.py`, `render.py`, `validate.py`, `configs/` (except
`configs/apps/volume_*.yaml`), upstream's install scripts (`install_env_uv.sh`, `scripts/create_conda.sh`, ...) and
`thirdparty/tiny-cuda-nn`. Fork-only: `insitu/`, the pipeline scripts in `scripts/`, `experiments/`, `tests/`,
`docs/`, `configs/apps/volume_*.yaml`, `thirdparty/layered-icet`. The fork's edits to upstream files are listed in
[FORK_NOTES.md](FORK_NOTES.md); the ones that matter for the pipeline are `threedgrut/trainer.py` (init PLY,
interval checkpoints, early stopping, `render_local` test pass), `threedgrut/render.py` (`render_outputs`,
`Renderer.from_ply`, `volume_eval`, `_render_all_distributed`), `threedgrut/model/model.py` (`object_bbox`),
`threedgut_tracer/tracer.py` and `threedgut_tracer/src/splatRaster.cpp` (AABB to the rasterizer) and `train.py`
(`run_training_with_conf`).

**Model outputs.** The model's forward pass returns the alpha-blended ray features (`pred_features`, RGB for
spherical-harmonics models) and opacity without the background; upstream's callers then apply the feature decoder
(Neural Harmonic Textures only), the background and post-processing (`threedgrut/utils/render.py`). The fork's code
goes through `threedgrut.render.render_outputs`, which does the same and also keeps the premultiplied colour and
opacity before the background (`pred_rgb_raw`, `pred_opacity_raw`, used for compositing) and the final image as
`pred_rgb`.

**`insitu/`** (no MPI/CUDA at import time; pyvista is imported lazily through `insitu._pyvista.import_pyvista`):

- `naming.py`: dataset directory names `<base>[<res>][-T<k>][-N]` and `domain_<i>`: `split_name`, `split_count`,
  `resolution_suffix` (2048→`2K`, 4096→`4K`, other→the number), `strip_resolution_suffix` (parses `2K`/`4K` only),
  `gt_base_name`, `domain_index`, `is_domain_path`, `strip_timestep`, `timestep_index`, and `views_variant_base`
  (recognizes a view-count variant `<base><V>/` by its `data.vti` symlink). Used by `launch`, `gt_render`,
  `training`, `threedgrut/render.py`, `scripts/prepare_multiresolution.py`, `render_ground_truth_mpi.py`,
  `mcmc_budgets.py` and `experiments/analysis/common.py`.
- `launch.py`: process plumbing for every MPI script. GPU choice (`gpu_ids_from_env`, `assign_gpu`), MPI start-up
  and shutdown (`init_mpi`, `init_mpi_if_launched`, `finalize_mpi`, `exit_mpi`, `abort_parallel_job`,
  `run_mpi_main`), domain discovery in numeric order (`list_domain_dirs`, `discover_domains`), `rank_log`, and
  JSONL timing (`append_jsonl`, `timed_block`).
- `tf.py`: the one transfer-function definition. `load_tf` builds `TransferFunction` (256-entry `lut255` over
  `value_range`, `clim` = data range); `TransferFunction.opacity` evaluates the opacity the GT renderer actually
  produces; `render_range` picks the `clim`. Used by `gt_render`, `decomposition` (via `prepare_volume.py`) and
  `init_points`.
- `io/volume.py`: input loading into a `pyvista.ImageData` with cell array `"scalars"` (x fastest):
  `load_volume_grid` (priority data.vti > *.raw > *.npz > data.vtu), `load_raw_volume_as_grid`,
  `load_npz_volume_as_grid`, `build_regular_grid_sample` (VTU probe), `as_cell_scalar_grid` (point data → cells),
  `volume.json` handling (`load_volume_metadata`, `apply_volume_transforms`), `save_vti_cache`, and the one scalar-array lookup `find_volume_array` (cell before point data, `"scalars"` /
  active / first numeric non-`vtk*` array; `point_data=False` for the voxel-wise callers, `active_first=True` for
  the GT renderer).
- `io/metadata.py`: `metadata.json` (`dataset_metadata`, `write_metadata_if_absent`, `write_domain_files`,
  `write_split_metadata`, `read_render_metadata`), `bbox.json` (`write_bbox_json`), the one lookup of a domain's
  clipping box (`read_domain_core_bounds`: `bbox.json`, else the domain's `metadata.json` `core_bounds`, else the
  split's `metadata.json` `domains["<i>"].core_bounds`), `ply_timing.json`.
- `io/ply.py`: `write_ply_3dgs` (3DGS PLY with an extra `value` field), `read_ply_points` (COLMAP export).
- `decomposition.py`: recursive bisection into inclusive cell boxes (`uniform_partition_bounds`,
  `weighted_partition_bounds`), `check_split_feasibility`, the ghost layer (`expand_by_ghost`), world bounds
  (`core_bounds_world`) and `write_domains` (extracts each subgrid with `extract_subset`, writes the domain files and
  the split-level `metadata.json`, checks that the cores tile their bounding box). Called by `prepare_volume.py`.
- `init_points.py`: `generate_ply_direct` / `generate_random_ply`: visible cells (`tf.opacity >= alpha_threshold`,
  default 1e-4) sampled without replacement with `np.random.default_rng(seed)`, padded by jittered doubling to
  exactly `max_points`. Called by `generate_init_points.py`.
- `cameras.py`: Fibonacci directions plus the 6 axis views (`view_directions`; 306 views by default), the seeded 80/10/10 split
  (`split_views`), look-at cameras fitted to a bounding box (`fit_distance_for_bounds`, `look_at`,
  `camera_to_world`).
- `gt_render.py`: `generate_gt`, the VTK/EGL ray-casting GT renderer, and `output_root_for_resolution` (where a
  resolution goes). Called in-process by `scripts/render_ground_truth.py`.
- `colmap.py`: `export_colmap` (cameras/images/points3D/split_info under `sparse/0`, flat `images/` symlinks) and
  `write_decomposition_points3d` (`points3D-N.txt` for full datasets). Called by `gt_render`.
- `training.py`: per-domain Hydra overrides (`domain_overrides`), the MCMC budget (`resolve_domain_budget`,
  `budget_overrides`) and `compose_domain_config`. Called by `scripts/train_domains.py`.
- `compositing/`: `__init__.py` has `launched_under_mpi`, `load_icet_extension`, `icet_composite`,
  `gather_domain_boxes`, `CompositeOrder`, `RGBAStager`, `premultiplied_rgba_device`; `icet_bindings.cpp` is the CPU-only torch extension
  (`icet_composite_rgba_ordered`); `setup_icet.py` JIT-builds it (`libicet_cc`) against `thirdparty/layered-icet`
  (`ICET_DIR`) and MPI. Called by `threedgrut/render.py`, `scripts/compute_composited_metrics.py` and
  `experiments/benchmarks/*`.

**`scripts/`** are thin CLIs over `insitu` (each puts the repo root on `sys.path`, so no install is needed):
`make_synthetic_volume.py`, `prepare_volume.py`, `generate_init_points.py`, `render_ground_truth.py`,
`render_ground_truth_mpi.py` (rank 0 hands out items, largest `data.vti` first, to free ranks; each item is a
subprocess), `prepare_multiresolution.py` (creates `<name>2K[-N]` trees of symlinks/copies), `mcmc_budgets.py`,
`train_domains.py`, `render_domains.py`, `compute_composited_metrics.py`, `compute_checkpoint_metrics.py`,
`smoke_test.sh`.

**`experiments/`** sits on top: `prepare_datasets.sh` and `run_benchmark.sh` (drivers; mode from the dataset name),
`polaris/` (site config, PBS submitters, `lib/common.sh` with `run_mpi`, dataset-name helpers and `exp_name`),
`benchmarks/` (`benchmark_render.py` FPS, `benchmark_culling.py` none/gaussian/fragment culling), `analysis/`
(collectors; `common.py` parses names and reads run files) and `plotting/`. Nothing in `insitu/` or `scripts/`
imports `experiments/`.

## 3. On-disk contracts

### 3.1 Dataset directory (`data/<name>/`)

| File | Writer | Content / reader |
|---|---|---|
| input | user | `*_<NX>x<NY>x<NZ>_<dtype>.raw` + `spacing.txt`, or one `*.npz`, or `data.vtu`, or `data.vti` |
| `tf.json` | user | `opacity_points`, optional `value_range`, optional `colormap` (section 4.4); copied into every domain |
| `volume.json` | user, optional | `axes.flip_*`, `rotations.rotate_*` (multiples of 90); applied by the RAW and NPZ loaders only |
| `data.vti` | prepare_volume | cell `"scalars"`; doubles as the input cache (loaded first on every later run). A point-data input is kept as `data.points.vti` |
| `metadata.json` | prepare_volume | `global_value_min/max` (NaN-ignoring; null if all-NaN), `global_opacity_unit_distance` (mean extent / max cell count), `global_bounds` [xmin,xmax,ymin,ymax,zmin,zmax], `global_uniform_grid` {origin, spacing, dimensions (point counts)} |
| `random.ply` | generate_init_points | 3DGS PLY (`x..z, f_dc_*, opacity, scale_*, rotation_*, value`); training uses positions only |
| `ply_timing.json` | generate_init_points | `ply_generation_sec`, `ply_per_variant_sec`, `variants`, `max_points` |
| `train/ val/ test/` | GT | `r_<k>.png`, plus `r_<k>_mask.png` (alpha ≥ 15/255, closed) with `--generate-masks`; views whose alpha mask is empty are dropped and `k` is renumbered |
| `transforms_{train,val,test,axes}.json` | GT | NeRF format (`camera_angle_x`, `frames[].file_path/transform_matrix`); `axes` lists the axis-aligned views |
| `sparse/0/`, `images/` | GT | COLMAP text model (+ `split_info.txt`, `points3D-N.txt` for full datasets); always for domains, with `--colmap` for full datasets |
| `gt_timing.json` | GT | `create_gt_sec`, `render_sec`, `ply_generation_sec` (merged from `ply_timing.json`) … |
| `skip.txt` | user, optional | comma-separated raw test-view indices the GT renderer skips |

### 3.2 Split datasets, resolution variants, time series

- `<name>-N/metadata.json` (N a power of two): the global keys above plus `domains["<i>"]` =
  {`domain_id`, `core_cell_count`, `expanded_cell_count`, `core_bounds`, `expanded_bounds`, `ghost_layers` (1)}
  and, for TF-weighted splits only, a
  **top-level** `load_balance` (weight/cell/aspect statistics, `visible_bounding_box`, `per_domain`, and `fallback`
  when the weighted split had to bisect the full grid).
- `<name>-N/domain_<i>/`: its own `data.vti` (core + ghost layer), `tf.json`, `size.json`
  (informational; nothing in training reads it), `metadata.json` (global keys plus that domain's entry at the top
  level, no `domains` map), then `random.ply`, GT and `bbox.json` = `core_bounds` as `{xmin,…,zmax}`.
- `<name>-N/domain_budgets.json` (optional): `{"metadata": {"global_budget", "allocation" (`entropy` or `naive`),
  …}, "budgets": {"domain_<i>": n}}`, written by `mcmc_budgets.py allocate` for either allocation (it refuses to
  replace an existing file without `--force`).
- Resolution variants: GT other than 1024 px goes to `<name><suffix>[-N]/domain_<i>` siblings
  (`insitu.gt_render.output_root_for_resolution`) unless `--in-place`; `scripts/prepare_multiresolution.py` creates
  the `2K` trees (symlinks `data.vti`, `random.ply`; copies the small JSON files).
- Time series: each timestep is a dataset of its own, `<name>-T<k>` and `<name>-T<k>-N`.
- Dataset names are parsed in two places that must agree: `insitu/naming.py` (also behind `parse_dataset_name` in
  `experiments/analysis/common.py`) and the `ds_*` helpers in `experiments/polaris/lib/common.sh`;
  `tests/unit/test_experiment_names.py` checks them against each other. Only `2K` / `4K` are parsed as resolution
  suffixes. View-count variants `<base><V>/` (symlinked `data.vti`) are told apart from base datasets on disk only
  (`views_variant_base`, bash `is_views_variant`); by name, the analysis reports them under their own name.

### 3.3 Run directories

`scripts/train_domains.py` trains domain `i` into `<runs_root>/domain_<i>/` (`domain_overrides`: `out_dir=<runs_root>`,
`experiment_name=`, `object_name_override=domain_<i>`; the volume configs set `run_name_timestamp: false`). A full
run via `train.py ... out_dir=<X> experiment_name=""` lands in `<X>/<dataset name>/`.

| Path | Writer | Notes |
|---|---|---|
| `ckpt_last.pt` | trainer | full checkpoint incl. config and `object_bbox` (±1e6 for trained models) |
| `export_last.ply` | trainer | what rendering, benchmarks and warm start read |
| `interval_checkpoints/ckpt_<step>.pt` | trainer `save_interval_checkpoint` | every `interval_checkpoint.frequency` steps, no optimizer state; deleted by `--cleanup` of the metrics scripts |
| `interval_checkpoints/timing.jsonl` | trainer | `{step, wall_time_sec, num_gaussians}`; wall time counts from the start of the training loop |
| `timing.jsonl` (run dir) | `train_domains.py` / trainer | `event: "train"` (`timed_block`: experiment, dataset, world_size, rank, gpu, domain, phase, start/end UTC, `elapsed_sec`, `rc`; covers config composition, JIT build, training, export and test pass) and, with early stopping, `event: "early_stop"` (`iteration`, `val_psnr`, `target_psnr`, `elapsed_sec`) |
| `<runs_root>/timing.jsonl` | `train_domains.py` rank 0 | `event: "distributed_train_total"` (`elapsed_sec`, `exit_code`, …), read by `experiments/analysis/common.read_event_seconds` |
| `phase1-metrics.json`, `phase1-render-timing.json`, `ours_<step>/` | `Renderer._render_all_local` | the trainer's test pass on the run's **own** test split, unclipped |
| `densification_events.jsonl` | trainer | one line per step where the Gaussian count changed |
| `domain_0/composited/ours_<step>/{renders,gt,diff}/` | `render_domains.py` rank 0 | `--out-root R` puts it in `R/domain_0/` instead |
| `domain_0/phase2-metrics.json`, `phase2-render-timing.json` | `Renderer._render_all_distributed` | written to the parent of rank 0's out dir; test split of `--full-dataset` |
| `composited_metrics.csv` / `interval_metrics.csv` | metrics scripts | columns `step, wall_time_sec, psnr, ssim, lpips`; `wall_time_sec` of a split run is domain_0's |

### 3.4 Experiment folders

`exp_name` in `experiments/polaris/lib/common.sh` builds
`strategy-<gs|mcmc>-es-<on|target>-<init>[-scap][-naive-budget][-scale<s>]-<nows|ws[<iters>]|wst0[<iters>]>-<nodes>-nodes`;
`EXPERIMENT_RE` / `parse_experiment_name` in `experiments/analysis/common.py` parse it (and also the forms found in
the paper's run trees: `es-off`, init aliases, names without a warm-start token and a trailing `-old`). Runs live in
`<runs-dir>/<experiment>/<dataset>/`. Change the two together.

## 4. Design decisions and why

### 4.1 Ghost cells, unclipped training, clipped rendering

Each domain's `data.vti` is its core box grown by one cell on every side that is not on the grid boundary
(`expand_by_ghost`, `ghost_layers: 1`). The domain's GT is a volume rendering of that grid, with cameras fitted to
its own bounds, so the images contain the ghost layer's contribution and the TF behaves across the cut as it does in
the full volume (same `clim` and opacity unit distance: the domain metadata copies the global values). Init points
are sampled from the same grid, ghost layer included.

Training is therefore **not** clipped: the model must explain images that include the ghost voxels. Clipping during
training would remove fragments that the GT images do show (the ghost layer), and the optimizer would try to
explain them with Gaussians inside the core. At render time each model's fragments are clipped to its `core_bounds`, so the overlap is rendered once.
Mechanism: `model.object_bbox` → `Tracer._object_aabb_host` (cached host floats) → `SplatRaster::trace`
(`threedgut_tracer/src/splatRaster.cpp`) sets `renderParameters.objectAABB`; the ray setup in
`include/3dgut/kernels/cuda/common/rayPayload.cuh` intersects each ray with it (`tMinMax`), and the K-buffer
renderer (`renderers/gutKBufferRenderer.cuh`) drops particle hits whose `hitT` is outside it. Clipping is per
fragment along the ray, not a cut of the Gaussian.

`SplatRaster::traceBwd` hardcodes `objectAABB` to ±1e6, while the forward uses the AABB. That is consistent
because the trainer never sets `object_bbox` (it stays at `MixtureOfGaussians.default_object_bbox`, ±1e6); only
`Renderer.from_ply`, `compute_composited_metrics.py` and the culling benchmark set it, all from
`insitu.io.metadata.read_domain_core_bounds`. To experiment with clipped
training: pass the AABB to `traceBwd` (`splatRaster.h`, `bindings.cpp` `trace_bwd`), save it on `ctx` in
`Tracer._Autograd.forward` and pass it in `backward` (`threedgut_tracer/tracer.py`), then set `object_bbox` in the
trainer after the model is initialized (`Trainer3DGRUT.init_model` / `setup_training`), e.g. from the domain's
`bbox.json`.

### 4.2 Communication-free training

Every rank trains a standard upstream 3DGUT model on its own domain's GT (`train_domains.py` composes a Hydra
config per domain and calls `train.run_training_with_conf` in-process). Ranks only meet in a broadcast of the domain
list, the final failure `allreduce` and barriers; there is no gradient or parameter exchange, so domains can differ
in iteration speed, Gaussian count and convergence. Consequences: the slowest domain bounds time to solution, and
per-domain metrics (`phase1-*`) are measured on per-domain images, not on the composite.

### 4.3 Compositing

`Renderer._render_all_distributed`: before the first view every rank contributes its domain box once
(`gather_domain_boxes`, one `allgather`), and `CompositeOrder` rebuilds the bisection tree from the boxes (at each
level an axis-aligned plane that separates them into two groups). For each view, every rank renders the same
full-dataset test camera with its clipped model; `CompositeOrder(camera position)` gives the exact front-to-back
rank order (at every split the half containing the camera comes first), with no communication. `RGBAStager` turns
`pred_rgb_raw` / `pred_opacity_raw` (`render_outputs`: premultiplied, before background) into RGBA on the GPU, finds
the bounding rectangle of the non-transparent pixels and copies only that rectangle into a reused pinned `[H,W,4]`
CPU buffer; `icet_composite` passes the rectangle to IceT as the valid-pixel viewport, so IceT reads and sends only
those pixels. IceT runs with `ICET_STRATEGY_REDUCE`, float RGBA, no depth (ordered blending needs none),
`ICET_COMPOSITE_MODE_BLEND`, `ICET_ORDERED_COMPOSITE`, a single tile on rank 0 and a transparent black background.
Rank 0 takes RGB, i.e. the composite over black, which matches the GT (`pl.set_background("black")`) and the
configs' `model.background.color: black`. Rank 0 alone saves images and writes `phase2-*.json`. Boxes that no
axis-aligned plane can separate (overlapping domains) fall back to sorting by camera-to-centre distance, which is
not a guaranteed visibility order; a warning says so.

### 4.4 Transfer-function semantics (`insitu/tf.py`)

The GT renderer builds a 256-entry table from `opacity_points` over `value_range`, but hands it to
`add_volume(clim=(global_value_min, global_value_max), opacity=lut255)`; PyVista stores it as uint8, caps alpha at
0.998, and VTK spreads the 256 entries evenly over the **data** range. `value_range` therefore only shapes the
table. The colormap (`tf.json` `colormap`, else `--cmap`, default viridis) is also mapped over `clim`.
`TransferFunction.opacity` reproduces that piecewise-linear function (NaN → 0), and the decomposition weights and
init-point visibility use it, so all three stages agree on what is visible. The GT renderer is the one used for
the paper (see [REPRODUCING.md](REPRODUCING.md)). Thresholds differ by stage: the weighted split's visible bounding box
uses opacity > 0.01, init points use ≥ 1e-4 (`--alpha-threshold`).

### 4.5 MCMC budgets

MCMC configs declare `strategy.add.max_n_gaussians`; `insitu.training` sets it and `initialization.num_gaussians`
(subsampling of the init PLY in `MixtureOfGaussians.init_from_fused_point_cloud`) to the same value, chosen as
`--budget-per-domain` > `domain_budgets.json[domain_<i>]` > config default, times `--budget-scale` (a scale without
a budget is an error). GS configs never get budget keys. `mcmc_budgets.py allocate` writes `domain_budgets.json`
with an equal (`--allocation naive`, default) or entropy-weighted (`--allocation entropy`) split of
`--global-budget`. The default budget is the single-domain GS Gaussian count divided by N
(`run_benchmark.sh --budget-mode naive-budget`, the default, passes `--budget-per-domain` from `GLOBAL_BUDGETS` in
`experiments/polaris/datasets.sh`); full MCMC runs take `GLOBAL_BUDGETS` too, or `metadata.global_budget` of the
smallest split's `domain_budgets.json` with `--budget-mode entropy` (`global_budget` in `run_benchmark.sh`).

### 4.6 Warm start

A later timestep fine-tunes the previous timestep's `export_last.ply`: `domain_overrides(warm_start_ply=...)` sets
`import_ply.enabled=true`, `import_ply.path`, `import_ply.init_global_step=0` (and not `init_ply`), and
`--ws-iterations` overrides `n_iterations`. The `*_warmstart.yaml` configs run 4,000 iterations with reduced
learning rates (GS) or a 50K cap (MCMC; no interval checkpoints, so no post-hoc curves). A missing warm-start PLY
fails that domain instead of silently cold-starting.

### 4.7 Early stopping: post hoc vs in-trainer

The paper's numbers are post hoc: interval checkpoints → `compute_composited_metrics.py` (composited, full dataset
val split) or `compute_checkpoint_metrics.py` → `experiments/analysis/analyze_early_stopping.py`. The in-trainer stop
(`early_stopping.*`, off by default; `Trainer3DGRUT.check_early_stopping`) is per process: each domain checks the
mean PSNR of up to `max_val_views` views of its **own** val split every `check_every` steps and stops on its own.
Reaching the target per domain does not imply the composite reaches it.

### 4.8 Why the volume configs set `run_name_timestamp: false`, `volume_eval: true`, `val_frequency: 999999`

Every downstream tool finds runs by fixed paths (`<runs_root>/domain_<i>/export_last.ply`, `interval_checkpoints/`),
which a timestamp suffix would break. `volume_eval` selects `Renderer._render_all_local` (metrics on [0,1]-clipped
images, GT|pred|diff triplets, `phase1-*.json` read by the analysis) instead of upstream's TensorBoard evaluation.
`val_frequency: 999999` turns off periodic validation (so `training_speed.jsonl` is never written for volume runs).
`Renderer.from_checkpoint` treats configs without these keys that carry `object_bbox` as volume runs. Configs
written by the 16b7b19-based code (the paper's checkpoints) also lack v2.0.0's keys (`model.feature_type`,
`post_processing`, the NHT and half-precision render options, ...): `complete_legacy_config` fills them in from
`configs/base_gs.yaml` and `configs/render/<method>.yaml` wherever a checkpoint's config is used
(`Renderer.from_checkpoint` / `from_ply`, the metrics scripts).

### 4.9 MPI lifecycle (`insitu/launch.py`)

MPI starts only after argument parsing (`--help` never initializes it): `init_mpi` (train, GT dispatcher) or
`init_mpi_if_launched` (render, metrics; detects a launcher through `insitu.compositing.launched_under_mpi`, and
raises if mpi4py then fails to import or initialize instead of running N independent single processes).
`init_mpi` disables mpi4py's own finalize, registers `finalize_mpi` at exit (CUDA sync, then `MPI_Finalize`) and
installs an excepthook that `MPI_Abort`s on an uncaught exception. Entry points end through `run_mpi_main` →
`exit_mpi`: 0 finalizes cleanly; non-zero with more than one rank aborts. Rank-local failures inside collective
phases call `abort_parallel_job` so the other ranks do not hang in IceT or an `allgather`.

### 4.10 Rank ↔ domain ↔ GPU

Domains are ordered numerically (`list_domain_dirs`). Every stage runs exactly one rank per domain, rank `i`
taking entry `i`: `train_domains.py` refuses to run unless `SIZE` equals the domain count (fewer ranks than domains
are not supported), and so do `render_domains.py` and `compute_composited_metrics.py` (a single process may
evaluate a single-domain root). Rank 0 owns `domain_0` and all composited outputs. GPUs: `gpu_ids_from_env` reads `DISTRIBUTED_GPUS`, else
`CUDA_VISIBLE_DEVICES`, else all GPUs, **reversed**; rank `r` gets entry `r % len` and is pinned via
`CUDA_VISIBLE_DEVICES` before torch touches CUDA (the GT dispatcher passes the id to its subprocesses as
`VTK_EGL_DEVICE_INDEX` and `CUDA_VISIBLE_DEVICES`).

## 5. How to extend

- **Input format.** Add a loader to `insitu/io/volume.py` that returns an `ImageData` with one cell `"scalars"`
  value per voxel (x fastest; origin/spacing set), and a branch in `load_volume_grid`; route point data through
  `as_cell_scalar_grid`. Expose options in `scripts/prepare_volume.py`. Everything downstream reads `data.vti`
  only. Remember `data.vti` is loaded before any other input.
- **Decomposition strategy.** Write a function in `insitu/decomposition.py` returning `{id: (ix0, ix1, iy0, iy1,
  iz0, iz1)}` (inclusive cell indices, ids `0..N-1`) and optionally a stats dict (stored as `load_balance`); call it
  from the per-split loop in `prepare_volume.py`. `write_domains` does the ghost layer, files and tiling check.
  The power-of-two rule lives in `prepare_volume.py` and the partition functions; downstream code does not need it,
  but compositing needs disjoint axis-aligned boxes; `CompositeOrder` (4.3) gives an exact order for any layout
  that axis-aligned planes can split recursively, and falls back to an approximate order otherwise.
- **TF / colormap.** Opacity semantics: `insitu/tf.py` (`load_tf`, `TransferFunction.opacity`); the GT call:
  `insitu.gt_render.generate_gt` (`add_volume`). Change both together, or decomposition and init points will
  disagree with the images. Any TF change means re-running decomposition (weighted), init points, GT and training.
- **Training strategy or config.** Add `configs/apps/<name>.yaml` (copy a `volume_*` one; keep
  `run_name_timestamp: false`, `volume_eval: true`, `export_ply.enabled: true`, `interval_checkpoint.enabled: true`)
  and select it with `train_domains.py --config-name apps/<name>`. A new upstream-style strategy goes in
  `threedgrut/strategy/` plus `configs/strategy/`; if it has a capacity cap, teach `insitu.training`
  (`BUDGET_KEYS`, `config_accepts_budget`). For the drivers, add it to the `--strategy` case in
  `experiments/run_benchmark.sh` and `validate_training_options` / `exp_name` in `experiments/polaris/lib/common.sh`.
- **Compositing.** Ordering and pixel format: `insitu/compositing/__init__.py`; IceT setup:
  `insitu/compositing/icet_bindings.cpp` (JIT-rebuilt by `setup_icet.py`). Callers to keep in sync:
  `Renderer._render_all_distributed`, `compute_metrics_for_step` in `scripts/compute_composited_metrics.py`,
  `experiments/benchmarks/benchmark_render.py` and `benchmark_culling.py`.
- **Experiment mode.** Modes follow the dataset name (`ds_is_split`, `ds_is_timeseries` in `lib/common.sh`) and run
  `run_full`, `run_split` or `run_chain` in `run_benchmark.sh`; add an option (and its environment variable) there,
  a name token in `exp_name`, the matching group in `EXPERIMENT_RE` / `ExperimentName` in
  `experiments/analysis/common.py`, and pass it through `experiments/polaris/submit_benchmarks.sh` (arguments reach
  `benchmark_job.pbs` via `INSITU_JOB_ARGS`). Check with `submit_benchmarks.sh --dry-run`.
- **Metric in analysis/plots.** Write it as a CSV column (metrics scripts) or a key in `phase*-metrics.json`
  (`threedgrut/render.py`); read it in `experiments/analysis/common.py` (`read_metrics_csv`) and
  `experiments/plotting/io.py` (`load_interval_metrics_csv`, `parse_metrics_json`); add the field to
  `IntervalMetricsData` / `TrainingMetrics` in `experiments/plotting/model.py` and a `MetricSpec` in
  `experiments/plotting/curves.py` `METRICS`; tables are in `experiments/plotting/tables.py`.

## 6. Traps and gotchas

- **GT resolution.** Without `--in-place`, any resolution but 1024 is written to `<name><res>[-N]` siblings, and
  the dispatcher's "already rendered" check (`needs_gt_generation`) looks at the input directory, so use `--force`
  to re-render. Only `2K` / `4K` are parsed back as resolution suffixes (`insitu.naming`), so a directory such as
  `blobs512` is read as a base dataset of that name, the same pattern as the view-count variants (`skull100`).
- **Stale caches.** `data.vti` is the first input `load_volume_grid` tries, and `metadata.json` is kept if
  present: after changing the raw input or `volume.json`, delete them. Split directories are rewritten.
- **Reproducibility.** GT renders are not bit-reproducible (a few pixels differ by one level); training is unseeded
  (apart from upstream's seeded Gaussian initialization, `seed_initialization`) and the 3DGUT backward is
  nondeterministic (repeated runs differ by up to ~0.5 dB composited PSNR for GS, ~1 dB
  for MCMC). Compare with tolerances. Single-domain MCMC runs are especially noisy (36.6–39.2 dB across three runs of the synthetic
  volume).
- **Split counts** must be powers of two; counts the grid cannot support are skipped with a message.
- **Weighted splits cover only the visible bounding box** (opacity > 0.01). Voxels outside it belong to no domain,
  so faint voxels (0 < opacity ≤ 0.01) there appear in the full GT but in no composite. The ghost layer is still
  added toward those uncovered slabs. If the box cannot be split, `load_balance.fallback` records a full-grid split.
- **Missing AABB.** `read_domain_core_bounds` looks in `bbox.json`, then the domain's `metadata.json`
  `core_bounds`, then the split's `metadata.json` `domains["<i>"].core_bounds`; a malformed file raises.
  `Renderer.from_ply` applies it to `<data_root>/<object_name_override>` (or the checkpoint's `path`) and raises for
  a domain directory (`domain_<i>` or inside a `<name>-N`) without bounds, with or without MPI; a full dataset
  renders unclipped. `compute_composited_metrics.py` applies it to the run's domain dir, then the checkpoint's
  `path`, and raises if neither has bounds.
- **Metric splits differ.** `phase1-*` = the run's own test split (a domain's own images); `phase2-*`
  (`render_domains.py`) = the full dataset's test split; `composited_metrics.csv` (`compute_composited_metrics.py`)
  = the full dataset's val split, and `interval_metrics.csv` (`compute_checkpoint_metrics.py`) = the model's dataset
  val split by default (`--split test` to change it).
- **Timing.** The `train` event's `elapsed_sec` includes JIT compilation, the test pass and export; interval
  `wall_time_sec` counts the training loop only, and in `composited_metrics.csv` it is domain_0's.
- **Known limitations** kept for comparability with the paper ([REPRODUCING.md](REPRODUCING.md)): TF table
  stretched over the data range; full MCMC time-series runs look up `<series>-N/` and fall back to the config cap;
  `wall_time_sec` is domain_0's.
- **volume.json** is applied only to RAW and NPZ input (identically: the NPZ loader transposes its (x, y, z) array
  to the (z, y, x) layout `apply_volume_transforms` works on). The rotation directions are not one convention:
  `rotate_x=90` maps +Y → −Z, `rotate_y=90` +Z → +X (right-hand rule), `rotate_z=90` +X → −Y
  (`load_volume_metadata`); existing `volume.json` files are written against them.
- **`--cleanup`** on the metrics scripts deletes the interval checkpoints after use.
- **MPI launcher detection.** `launched_under_mpi` also fires on `SLURM_NTASKS`, which is set inside every SLURM
  allocation: a plain `python scripts/render_domains.py` there also initializes MPI (normally a singleton of size
  1) and, if mpi4py cannot, fails with an error naming the variable instead of quietly running single-process.
- **JIT extensions.** `lib3dgut_cc` (and `libicet_cc` for compositing) are built on first use into
  `TORCH_EXTENSIONS_DIR` (default `~/.cache/torch_extensions/<py>_<cu>/`). Separate checkouts share that cache by
  extension name; set `TORCH_EXTENSIONS_DIR` per checkout, and delete the build directory after changing CUDA/torch
  versions or when a native change does not seem to take effect. A build killed mid-way can leave a lock file there
  that makes later runs wait.
- **GPUs for GT.** VTK picks the EGL device from `VTK_EGL_DEVICE_INDEX` (`insitu.gt_render.setup_plotter`), not
  from `CUDA_VISIBLE_DEVICES`; the MPI dispatcher sets both per rank from `DISTRIBUTED_GPUS` (reversed list).
  `DISTRIBUTED_GPUS=0` puts every rank on GPU 0 (what the smoke test does).
- **CUDA toolkit.** `CUDA_HOME` / `CUDA_PATH` must point at the conda env when a system CUDA sets either of them
  (`conda env config vars set CUDA_HOME=$CONDA_PREFIX CUDA_PATH=$CONDA_PREFIX`, see the README); otherwise the system
  toolkit wins and the JIT builds against the wrong CUDA version.
- **Duplicated logic:** dataset-name parsing in Python (`insitu.naming`) and bash (`ds_*` in
  `experiments/polaris/lib/common.sh`), kept in step by `tests/unit/test_experiment_names.py`.

## 7. Testing and validation

- **CPU unit tests:** `python -m pytest tests/unit` (no GPU; `tests/unit/conftest.py` hides CUDA).
- **End-to-end smoke test:** `bash scripts/smoke_test.sh [WORK_DIR]` needs one GPU and `mpirun` (or `MPIRUN=...`).
  It builds a 64³ synthetic volume, two TF-weighted domains, 256 px GT, 600 iterations on two ranks, IceT render
  and composited metrics, then prints `RESULT: PASS` if every stage succeeded and the composited PSNR is at least
  `SMOKE_MIN_PSNR` (30 dB). `SMOKE_RES`, `SMOKE_VIEWS`, `SMOKE_POINTS`, `SMOKE_ITERS` and `SMOKE_GPU` adjust it.
  The work directory must be outside the repository.
- **Comparing against a reference run:** `tests/regression/compare_golden.py {prep,gt,render,train} REFERENCE
  CANDIDATE` compares two run trees with per-stage tolerances (see `tests/regression/README.md`). Useful after a
  change that might alter results.
