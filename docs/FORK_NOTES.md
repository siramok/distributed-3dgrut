# Fork notes

This branch of the fork is based on [nv-tlabs/3dgrut](https://github.com/nv-tlabs/3dgrut) **v2.0.0**, upstream
commit **`dfd3d54`** (2026-11-06, "fix(export): keep PCA sample indices in range for large scenes"). The fork was
first written against upstream `16b7b19` (2025-10-20), the base of the code used for the paper; this branch carries
the same additions, re-applied to v2.0.0's structure. This file lists what the fork adds to and changes in
`dfd3d54`. How the fork's code is organized is described in [ARCHITECTURE.md](ARCHITECTURE.md). To see the exact
differences:

```bash
git remote add upstream https://github.com/nv-tlabs/3dgrut.git
git fetch upstream
git diff dfd3d54 -- <path>
```

## What the fork adds (new files)

| Path | Purpose |
|---|---|
| `insitu/` | Shared code of the volume pipeline: volume I/O, transfer function, decomposition, init points, cameras, GT renderer, COLMAP export, MPI/GPU launch helpers, training-override builder, IceT compositing extension |
| `scripts/` (fork files) | Command-line tools of the pipeline (prepare, init points, GT, train, render/composite, metrics, MCMC budgets, smoke test) and `install_volume_deps.sh` (volume extra, Open MPI / mpi4py, layered-IceT). Upstream's own scripts in `scripts/` are unchanged |
| `experiments/` | Paper-reproduction layer: drivers, Polaris/PBS wrappers, benchmarks, analysis and plotting |
| `configs/apps/volume_*.yaml` | Volume training configs (GS and MCMC, cold start and warm start) |
| `tests/unit/`, `tests/regression/`, `pytest.ini` | CPU unit tests of the fork's code; a tool that compares a run tree against a reference run tree with tolerances |
| `docs/` | This file, the architecture overview and notes on reproducing the paper |
| `CITATION.cff`, `assets/sewell2026.bib`, `assets/bluntfin_4domains.png` | Citation of the paper, README figure |

## Upstream files the fork modifies

| File | Why |
|---|---|
| `threedgut_tracer/src/splatRaster.cpp`, `threedgut_tracer/include/3dgut/splatRaster.h` | Pass the domain AABB (host floats) to the rasterizer's existing `objectAABB` for render-time fragment clipping (forward only; the backward keeps ±1e6) |
| `threedgut_tracer/tracer.py` | Pass `object_bbox` to the rasterizer (cached host copy) |
| `threedgrut/model/model.py` | `object_bbox` on the model and in checkpoints (±1e6 default, tolerant on load), checkpoints without optimizer state load (interval checkpoints), PLY subsampling at init (`max_points`, MCMC budgets), zero-distance clamp in the KNN scale init |
| `threedgrut/render.py` | `render_outputs` (forward pass plus upstream's decoder/background/post-processing, with the premultiplied `pred_rgb_raw` / `pred_opacity_raw` before the background, for compositing), `complete_legacy_config` (renders checkpoints whose config predates v2.0.0, e.g. the paper's), `Renderer.from_ply` (render a domain's PLY with its AABB from `bbox.json` / `metadata.json`), per-domain test pass writing `phase1-*.json` (`volume_eval`), opt-in IceT compositing (`render_all(composite=True)`, `phase2-*.json`), `compositing_bbox` override for the culling benchmark. Upstream's test pass is unchanged (`_render_all_upstream`) |
| `threedgrut/trainer.py` | Init-PLY selection (`init_ply`) and PLY subsampling (`initialization.num_gaussians`), run-dir name from `object_name_override`, interval checkpoints (no optimizer state) with a timing log, opt-in PSNR-target early stopping, densification/prune event log (`densification_events.jsonl`) and training-speed log (`training_speed.jsonl`, written at validation passes only, so never by volume runs: their configs set `val_frequency: 999999`), per-domain test pass for volume runs (`render_local`) |
| `threedgrut/strategy/mcmc.py` | Optional scene-extent normalization of the perturbation noise; guard for an empty alive set; cap logging |
| `threedgrut/optimizers/setup_optimizers.py` | Use the conda g++ and CUDA stubs only inside a conda env |
| `threedgrut/utils/misc.py` | Optional run-name timestamp (`run_name_timestamp`) |
| `threedgrut/utils/logger.py` | Markup-safe log messages (`[rank …]` prefixes are printed literally) |
| `train.py` | Training body moved into `run_training_with_conf(conf)` (the Hydra `main` calls it), so that `scripts/train_domains.py` can train in-process with a composed config |
| `configs/base_gs.yaml` | New keys: `object_name_override`, `run_name_timestamp`, `volume_eval`, `init_ply`, `early_stopping.*`, `interval_checkpoint.*` |
| `configs/strategy/mcmc.yaml` | `perturb.normalize_by_scene_extent` (default off) |
| `configs/initialization/fused_point_cloud.yaml` | `num_gaussians` (subsample the init PLY; 0 = off) |
| `pyproject.toml` | Package `insitu`; optional extra `volume` (pyvista, scipy, psutil, matplotlib) |
| `.gitmodules` | Adds `thirdparty/layered-icet` |
| `ATTRIBUTIONS.md` | Layered-IceT license |
| `.gitignore` | Run/data directories, site configuration, tool caches |
| `README.md` | The fork's documentation above upstream's README, which follows unchanged |

Removed relative to upstream: `.github/workflows/ci.yaml` (upstream CI; not set up for this fork) and two Git-LFS
GIFs under `assets/` (`nvidia-hq.gif`, `playground_glass.gif`; decorative, not referenced by the README).

Unchanged upstream components: 3DGRT (`threedgrt_tracer/`), the playground (`threedgrut_playground/`,
`playground.py`), datasets, strategies other than MCMC, Neural Harmonic Textures, post-processing (PPISP), the export
tooling (`threedgrut/export/`, `tools/`), `render.py`, `validate.py`, the install scripts (`install_env_uv.sh`,
`scripts/create_conda.sh`, ...) and the third-party submodules (`thirdparty/tiny-cuda-nn` and
`threedgrt_tracer/dependencies/optix-dev` at upstream's pins).

## How the fork's features map onto v2.0.0

- **Model outputs.** In v2.0.0 the model's forward pass returns the blended features (`pred_features`) without the
  background; callers apply the feature decoder (NHT), the background and post-processing (`apply_*` in
  `threedgrut/utils/render.py`). The fork's raw premultiplied outputs therefore moved from the 3DGUT tracer to
  `threedgrut.render.render_outputs`, which every fork caller (per-domain test pass, compositing, metrics scripts,
  benchmarks) uses; it also returns the final image as `pred_rgb`.
- **Fragment clipping** uses the same mechanism as before (the `objectAABB` of the render parameters, which v2.0.0
  still hardcodes to ±1e6): the domain AABB clips the fragments of every forward path of the 3DGUT K-buffer
  renderer (`evalKBuffer`, used with and without a K-buffer, and the fine-grained load-balanced path). Upstream has no
  object bounding box or render-time clipping of its own.
- **Training loop.** v2.0.0 moved the iteration body into `Trainer3DGRUT.run_train_iter`; densification logging and
  interval checkpoints are there, and the early-stopping check runs after each iteration in `run_train_pass`. The
  early-stopping PSNR uses the same output pipeline as upstream's validation pass.
- **Checkpoints from the 16b7b19-based code** (including the paper's) load: their config is completed with v2.0.0's
  defaults (`complete_legacy_config`) and v2.0.0's checkpoint loader accepts the older tensor layout.
- **INGP export** was removed upstream, so the volume configs no longer set `export_ingp`.

Not supported: `Renderer.from_ply` and the composited/clipped volume pipeline cover spherical-harmonics 3DGUT models
only (upstream's `MixtureOfGaussians.init_from_ply` is SH-only, so Neural Harmonic Textures models cannot be rendered
per domain from their PLY), and neither `from_ply` nor composited rendering applies post-processing (PPISP or
linear-to-sRGB); both raise `NotImplementedError` for a config with `post_processing.method` set. 3DGRT ignores
`object_bbox`, as before.

## Third-party additions

`thirdparty/layered-icet` ([plhempel/layered-icet](https://github.com/plhempel/layered-icet) @ `6d6f62b`,
BSD-3-Clause), a fork of the IceT sort-last compositing library, built by `scripts/install_volume_deps.sh` (or
`experiments/polaris/setup_env.sh`) and linked only by the compositing extension in `insitu/compositing/`.
