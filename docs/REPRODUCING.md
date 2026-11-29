# Reproducing the paper

[experiments/README.md](../experiments/README.md) maps each experiment of the paper to the commands that run it, on
ALCF Polaris or on a single machine. Expect numbers close to, but not identical with, the paper's: training is
nondeterministic (see "Known limitations"), and the code differs from the version used for the paper in a few ways
that can affect results or the outputs you compare. Those differences are listed below.

## Base: upstream v2.0.0

This branch is based on upstream 3DGRUT v2.0.0 (`dfd3d54`, PyTorch 2.8 / CUDA 12.8 by default) instead of `16b7b19`
(PyTorch 2.1 / CUDA 11.8), the base of the paper's code (the `paper` branch). Results can differ slightly
from those of the `paper` branch. Measured on small test volumes (a 64³ synthetic volume and Blunt Fin, 512² GT, 3,000
iterations, RTX 3060 Laptop GPU), with the same view count, masks and compositing order as the `paper`
branch; the later changes to those are listed in the next section:

- **Data preparation:** decomposition bounds, `data.vti`, `random.ply` and the GT images are identical; load-balance
  statistics in `metadata.json` differ in the 7th significant digit and camera matrices in `transforms_*.json` by
  at most 2e-16 (NumPy 2 instead of 1.26).
- **Rendering the same models** (trained with the `paper` branch): full-volume and composited PSNR within 0.0005 dB,
  SSIM unchanged, LPIPS up to 0.002 higher (PyTorch/torchmetrics versions); rendered images differ by at most 3/255
  on a few hundred pixels, except 4 pixels of one composited view (18/255).
- **Fresh training:** within the run-to-run variation below (GS: −0.5 to +0.6 dB; two-domain MCMC: −0.1 to
  +0.6 dB composited; single-domain MCMC: 37.7–40.7 dB over three runs, against 37.8 and 38.3 dB). Training was about
  15% slower in wall-clock time on the test GPU.

## Differences from the code used for the paper

- **Opacity function of the decomposition and the init points.** The TF-weighted decomposition and the visibility
  test of the init-point sampler use exactly the opacity function of the GT renderer (`insitu/tf.py`). The GT
  renderer builds a 256-entry opacity table from `tf.json`'s `opacity_points` over `value_range`, and VTK spreads
  that table over the data range (`clim` = data min/max), stores it as uint8 with alpha capped at 0.998, and
  interpolates linearly. When `value_range` equals the data range this matches the control points; when it does not,
  the effective control points are shifted and scaled. The GT renderer is the one used for the paper. On datasets
  whose data range differs from `value_range`, domain bounds, load balance and every `random.ply` can differ from
  the paper's.
- **Deterministic init points for large volumes.** With `--parallel` (volumes over 100M cells), visible-voxel
  chunks are collected in submission order, so `random.ply` is identical between runs and between serial and
  parallel generation. The `random.ply` files of the paper's large datasets cannot be regenerated bit for bit.
- **GT view count.** `scripts/render_ground_truth.py --views` defaults to 300, and the six axis-aligned views are
  always added: 306 views, as the paper states. The `paper` branch dropped an axis view when it or its opposite lay
  within ~2.5° of a Fibonacci view, which at 300 views drops ±Y (304 views).
- **No surface or depth maps.** GT preparation no longer extracts `surface.vtp` or renders depth maps; training never
  read them.
- **Training loss mask.** GT masks (`r_<k>_mask.png`) are opt-in (`--generate-masks`); without them the training loss
  covers the full image, like the evaluation. The `paper` branch wrote masks by default, so its training loss
  ignored pixels with alpha below 15/255. On Blunt Fin (4 domains, 512² GT, three runs each), composited PSNR was
  51.50–51.68 dB masked and 51.30–51.80 dB unmasked for GS, and 46.67–46.97 dB masked and 46.78–47.51 dB unmasked for
  MCMC.
- **Compositing order.** Domains are blended front to back in an order derived from the bisection tree: at each split
  plane the half that contains the camera comes first, which is exact for the axis-aligned boxes of the
  decomposition. The `paper` branch sorted domains by the distance from the camera to each domain's centre, which
  can put a farther domain in front of a nearer one. On Blunt Fin, that order was wrong for 2 of 304 views at
  2 domains, 87 at 4, 252 at 8, and every view at 16 or more. Re-compositing the same GS models over the 31 test
  views, the exact order raised mean composited PSNR from 51.06 to 51.07 dB at 4 domains, 49.97 to 50.26 dB at
  8 domains and 49.48 to 49.58 dB at 16 domains; the largest gain in a single view was 2.8 dB (8 domains). A few
  views scored up to 0.06 dB lower with the exact order, since the trained domains do not match the GT exactly.
- **IceT input.** Each rank passes IceT only the rectangle of its frame that has non-zero pixels, from a reused
  pinned host buffer, and no depth buffer. Composited images are the same; on a 2-domain 512² test (synthetic GS),
  the IceT call went from 599 to 782 FPS and the full frame from 122 to 147 FPS.
- **FPS columns.** `collect_results.py` reports `frame_fps` (render, copy and composite of a whole frame) next to
  `composite_fps`. For split runs `composite_fps` times the IceT call alone, as in the `paper` branch; for full runs
  both are the full frame rate.
- **MCMC budget allocation.** The global budget is divided equally among domains by default
  (`scripts/mcmc_budgets.py allocate --allocation naive`, `run_benchmark.sh` budget mode `naive-budget`), as the paper
  describes; entropy-weighted allocation is an option. The `paper` branch defaulted to entropy weighting.
- **No MCMC relocation.** `configs/apps/volume_mcmc_3dgut.yaml` sets `strategy.relocate.start_iteration: -1`, so
  Gaussians below `strategy.opacity_threshold` (0.005) are no longer moved onto live ones; new Gaussians are still
  added up to the budget. The `paper` branch relocated every 100 iterations up to iteration 20,000. Translucent
  volumes are represented by faint Gaussians (median opacity about 2% in the GS models), and the relocation kept
  disturbing them. On 2-domain tests (512² GT, 100k-Gaussian cap), composited PSNR at the default 5,000 iterations
  was 53.39 dB without relocation against 49.01 dB with it (synthetic 64³), and 50.71 dB against 48.38 dB (Blunt
  Fin); training to 15,000 iterations took about 35% less time. Lowering the threshold to 0.0005 instead gave
  50.55 and 48.99 dB. Without relocation most Gaussians end with opacity below 0.005 (96–98% in these tests), so
  the effective model is much smaller than the budget. The time-series fine-tuning config
  (`volume_mcmc_3dgut_warmstart.yaml`) still relocates; it was not tested without it.
- **Time-series fine-tuning.** GS timesteps after T0 always fine-tune with
  `configs/apps/volume_gs_3dgut_warmstart.yaml` (4,000 iterations), in every driver mode (full or split, one or
  several timesteps per job), and `--ws-iterations` overrides the length in every mode.
- **SSIM and LPIPS curves.** The plotting tools draw SSIM and LPIPS from the same composited interval metrics as
  PSNR (`composited_metrics.csv`, or `interval_metrics.csv` for full runs), not from per-domain TensorBoard values.
- **Interval checkpoints** omit optimizer state (`interval_checkpoint.save_optimizer: false`), so they are about a
  third of the size. Metrics computed from them are the same.
- **Render times.** The domain AABB is passed to the 3DGUT rasterizer as host floats, which saves one
  device-to-host synchronization per frame. Images are identical; FPS can be slightly higher than in the paper.
- **Input conversion.** A point-data `data.vti` becomes one cell per point, and a `data.vtu` is resampled at the
  voxel centres of a `--grid-n`³ grid (default 512³) regardless of `--splits`; the code used for the paper sampled
  a VTU at 256³ with the default options (`--grid-n 256` gives that size). An NPZ volume applies `volume.json` along
  the same axes as a RAW volume. RAW input is converted exactly as for the paper.

## Known limitations

- **Run-to-run variation.** Training is unseeded (apart from upstream's seeded Gaussian initialization,
  `seed_initialization`; the MCMC subsampling of the init PLY is not seeded) and the 3DGUT backward pass is
  nondeterministic; the GT renderer
  (VTK GPU ray casting) is not bit-reproducible either (a few pixels differ by one level). In tests on small volumes,
  repeated runs differed by up to ~0.5 dB composited PSNR for GS and ~1 dB for MCMC, and by up to ~1.6 dB on
  individual domains. Single-domain MCMC runs vary most (36.6–39.2 dB across three runs of a 64³ synthetic volume).
  Compare with tolerances.
- **TF stretched over the data range.** The GT renderer spreads the opacity table over the data range rather than
  over `value_range` (see above). This is kept so that GT renders match the paper's.
- **MCMC budget of full time-series runs.** For full-volume MCMC time-series runs the global budget is looked up in
  `<series>-N/domain_budgets.json`, but time-series splits are named `<series>-T<k>-N`, so these runs train with the
  config's cap, as in the paper.
- **Wall time in `composited_metrics.csv`** is domain 0's training wall time at each step, as in the paper's
  early-termination analysis. The slowest domain bounds the actual time to solution, so these times (and the savings
  reported by `analyze_early_stopping.py`) can be optimistic when domains train at different speeds.
- **Polaris job scripts.** The Polaris job scripts have been tested with a dry run but not rerun on Polaris since
  they were restructured. The local path (`mpirun`) is the one the repository tests.
