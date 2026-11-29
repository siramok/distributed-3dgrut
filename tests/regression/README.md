# Run-tree regression checks

`compare_golden.py` compares the outputs of a pipeline run (the *candidate*) against a stored *reference* run of
the same test case, with per-stage tolerances. Use it after any change that could alter results.

## What a reference tree is

A reference tree is a copy of one test case's work tree:

```
<reference>/<case>/
  data/   output of the data-preparation stages: data.vti, metadata.json, random.ply, surface.vtp,
          transforms_*.json, train/val/test PNGs and masks, bbox.json, COLMAP sparse/0/*
  runs/   training and evaluation output: ckpt_last.pt, export_last.ply, interval_checkpoints/,
          phase1-/phase2-metrics.json, interval_metrics.csv / composited_metrics.csv, renders, timing.jsonl
```

Produce one by running the pipeline on a small volume (for example the synthetic volume from
`scripts/smoke_test.sh`, or a small public dataset) into a work directory, then copying that directory somewhere it
will not be overwritten:

```bash
cp -a ~/work/bluntfin ~/reference/bluntfin
```

Record the exact commands next to it. To compare, rerun the same commands with the code under test into a different
work directory.

## Check levels

| Level | Use it for | Rule |
|---|---|---|
| `prep` | decomposition and init points | exact: `metadata.json` (volatile keys such as timings are ignored), domain bounds, hashes of `data.vti`, `random.ply`, `surface.vtp`, `tf.json`, `size.json` |
| `gt` | ground-truth rendering | exact: `transforms_*.json`, `bbox.json`, COLMAP `cameras.txt`/`images.txt`; numeric (1e-6) for `points3D*.txt`; near-exact for GT PNGs (per-pixel \|diff\| <= 1 on at most 1e-4 of the pixels) |
| `render` | re-rendering the *same* reference model with the code under test | near-exact: rendered PNGs \|diff\| <= 1/255, metric JSON PSNR delta <= 0.01 dB |
| `train` | freshly trained models | tolerance: metric JSON and final CSV PSNR within `--psnr-tol` dB (default 0.3), Gaussian count within `--count-tol` (default 5%) |

The GT renderer (VTK GPU ray casting) is not bit-reproducible: two renders of the same volume differ in a handful
of pixels by one level. The 3DGUT backward pass is nondeterministic, so two trainings with identical inputs differ
too; set the `train` tolerances from the run-to-run spread you measure on your machine.

## Usage

```bash
python tests/regression/compare_golden.py prep   REFERENCE CANDIDATE
python tests/regression/compare_golden.py gt     REFERENCE CANDIDATE
python tests/regression/compare_golden.py render REFERENCE CANDIDATE --include 'runs/<experiment>/*'
python tests/regression/compare_golden.py train  REFERENCE CANDIDATE --psnr-tol 0.3 --count-tol 0.05
```

`--include GLOB` (repeatable) restricts the comparison to matching relative paths. `-v` prints passing checks too.
The exit status is 0 only if every check passes. Files present only in the candidate are ignored, and files
missing from the candidate count as failures.
