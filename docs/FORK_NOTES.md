# Fork notes

This repository is a fork of [nv-tlabs/3dgrut](https://github.com/nv-tlabs/3dgrut) at upstream commit
**`16b7b19`** (2025-10-20, "Use fused instead of accumulated in terms of wording"). It was not rebased onto later
upstream commits. This file lists what the fork adds to and changes in that commit. How the fork's code is organized
is described in [ARCHITECTURE.md](ARCHITECTURE.md). To see the exact differences:

```bash
git remote add upstream https://github.com/nv-tlabs/3dgrut.git
git fetch upstream
git diff 16b7b19 -- <path>
```

## What the fork adds (new files)

| Path | Purpose |
|---|---|
| `insitu/` | Shared code of the volume pipeline: volume I/O, transfer function, decomposition, init points, cameras, GT renderer, COLMAP export, MPI/GPU launch helpers, training-override builder, IceT compositing extension |
| `scripts/` | Command-line tools of the pipeline (prepare, init points, GT, train, render/composite, metrics, MCMC budgets, smoke test) |
| `experiments/` | Paper-reproduction layer: drivers, Polaris/PBS wrappers, benchmarks, analysis and plotting |
| `configs/apps/volume_*.yaml` | Volume training configs (GS and MCMC, cold start and warm start) |
| `tests/regression/` | Tool that compares a run tree against a reference run tree with tolerances |
| `docs/` | This file, the architecture overview and notes on reproducing the paper |
| `CITATION.cff`, `assets/sewell2026.bib` | Citation of the paper |

## Upstream files the fork modifies

| File | Why |
|---|---|
| `threedgut_tracer/src/splatRaster.cpp`, `threedgut_tracer/include/3dgut/splatRaster.h` | Pass the domain AABB (host floats) to the rasterizer's existing `objectAABB` for render-time fragment clipping (forward only; the backward keeps ±1e6) |
| `threedgut_tracer/tracer.py` | Pass `object_bbox` to the rasterizer (cached host copy) and expose `pred_rgb_raw` / `pred_opacity_raw` (premultiplied, before background) for IceT compositing |
| `threedgrut/model/model.py` | `object_bbox` on the model and in checkpoints (±1e6 default, tolerant on load), checkpoints without optimizer state load (interval checkpoints), PLY subsampling at init (MCMC budgets), zero-distance clamp in the KNN scale init |
| `threedgrut/render.py` | `Renderer.from_ply` (render a domain's PLY with its AABB from `bbox.json` / `metadata.json`), per-domain test pass writing `phase1-*.json`, opt-in IceT compositing (`render_all(composite=True)`, `phase2-*.json`), `compositing_bbox` override for the culling benchmark |
| `threedgrut/trainer.py` | Init-PLY selection (`init_ply`) and PLY subsampling (`initialization.num_gaussians`), run-dir name from `object_name_override`, interval checkpoints (no optimizer state) with a timing log, opt-in PSNR-target early stopping, densification/prune event log (`densification_events.jsonl`) and training-speed log (`training_speed.jsonl`, written at validation passes only, so never by volume runs: their configs set `val_frequency: 999999`), `torch.load(..., weights_only=False)` for `resume`, per-domain test pass for volume runs (`render_local`) |
| `threedgrut/strategy/mcmc.py` | Optional scene-extent normalization of the perturbation noise; guard for an empty alive set; cap logging |
| `threedgrut/optimizers/setup_optimizers.py` | Use the conda g++ and CUDA stubs only inside a conda env |
| `threedgrut/utils/misc.py` | Optional run-name timestamp (`run_name_timestamp`) |
| `threedgrut/utils/logger.py` | Markup-safe log messages (`[rank …]` prefixes are printed literally) |
| `train.py` | Training body moved into `run_training_with_conf(conf)` (the Hydra `main` calls it), so that `scripts/train_domains.py` can train in-process with a composed config |
| `configs/base_gs.yaml` | New keys: `object_name_override`, `run_name_timestamp`, `volume_eval`, `init_ply`, `early_stopping.*`, `interval_checkpoint.*` |
| `configs/strategy/mcmc.yaml` | `perturb.normalize_by_scene_extent` (default off) |
| `configs/initialization/fused_point_cloud.yaml` | `num_gaussians` (subsample the init PLY; 0 = off) |
| `setup.py` | Package `insitu` |
| `requirements.txt` | Pipeline dependencies (pyvista, scipy, psutil, matplotlib, mpi4py); kornia < 0.8 (torch 2.1) |
| `install_env.sh` | Self-contained conda env incl. Open MPI, mpi4py and layered-IceT; pins the torch stack while pip resolves |
| `.gitmodules` | Adds `thirdparty/layered-icet` |
| `ATTRIBUTIONS.md` | Layered-IceT license |
| `.gitignore` | Run/data directories, site configuration, tool caches |

Removed relative to upstream: `.github/workflows/ci.yaml` (upstream CI; not set up for this fork) and the two
Git-LFS GIFs under `assets/` (decorative, referenced only by the upstream part of the README).

Unchanged upstream components: 3DGRT (`threedgrt_tracer/`), the playground (`threedgrut_playground/`,
`playground.py`), COLMAP / ScanNet++ / cuSFM datasets, USD export, `render.py`, and the third-party submodules
(`thirdparty/tiny-cuda-nn` and `threedgrt_tracer/dependencies/optix-dev` at upstream's pins).

## Third-party additions

`thirdparty/layered-icet` ([plhempel/layered-icet](https://github.com/plhempel/layered-icet), BSD-3-Clause), a
fork of the IceT sort-last compositing library, built by `install_env.sh` (or `experiments/polaris/setup_env.sh`)
and linked only by the compositing extension in `insitu/compositing/`.
