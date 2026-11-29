# Reproducing the paper

[experiments/README.md](../experiments/README.md) maps each experiment of the paper to the commands that run it, on
ALCF Polaris or on a single machine. Expect numbers close to, but not identical with, the paper's: training is
nondeterministic (see "Known limitations"), and the code differs from the version used for the paper in a few ways
that can affect results or the outputs you compare. Those differences are listed below.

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
- **GT view count.** `scripts/render_ground_truth.py --views` defaults to 300, the paper's setting. The six
  axis-aligned views are added, except that an axis view is dropped when it or its opposite lies within ~2.5° of a
  Fibonacci view; at 300 views this drops ±Y, so 304 views are rendered (the paper states 306).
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

- **Run-to-run variation.** Training is unseeded and the 3DGUT backward pass is nondeterministic; the GT renderer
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
