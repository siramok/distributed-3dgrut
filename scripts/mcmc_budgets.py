#!/usr/bin/env python3
"""MCMC Gaussian budgets from the rendered ground-truth images.

Subcommands
-----------
allocate
    Split a global Gaussian budget over the ``domain_*`` of one split dataset and write
    ``<dataset>-N/domain_budgets.json``, which ``scripts/train_domains.py`` reads for MCMC configs
    (``insitu.training``: ``--budget-per-domain`` > domain_budgets.json > config default, times
    ``--budget-scale``).

      naive (default)    ceil(global_budget / n_domains) per domain (the global budget split equally),
                         no image loading. Output: domain_budgets.json.
      entropy            proportional to each domain's mean GT image entropy (Shannon entropy of the
                         grayscale histogram), with a per-domain floor (--min-budget); the budgets sum to
                         exactly --global-budget. Output: domain_budgets.json as well.

    The ``allocation`` key of the file's metadata records which one wrote it. --output writes elsewhere (training
    then does not see it). An existing output file is an error unless --force is given (then it is replaced).

estimate
    Estimate the Gaussian budget of datasets from their GT training images (train/, *_mask images
    skipped, every N-th image sampled). Each method is auto-calibrated from the first dataset that has a
    known actual Gaussian count (export_last.ply under --runs-dir, else a built-in count); the "implied
    scale spread" (max/min across datasets) measures how consistent a method is (1.0x = ideal).

      M1  image complexity      alpha * coverage + (1 - alpha) * mean |grad I| / sqrt(2)
      M2  cross-view variance   mean per-pixel variance across the sampled views / 0.25
      M3  spectral energy       mean fraction of FFT energy beyond --freq-high-fraction * max radius
      M4  sqrt(M2 * M3)         the estimate reported in the summary and used by --write-budgets

    Split datasets (``domain_*/train/``) sum the per-domain raw values; their M4 estimate is multiplied by
    N^(split_beta - 1). With --write-budgets, every split dataset gets ``allocate`` (entropy) with its M4
    estimate as the global budget.

Examples
--------
    python scripts/mcmc_budgets.py allocate --dataset-path data/chameleon-4 --global-budget 400000
    python scripts/mcmc_budgets.py allocate --dataset-path data/chameleon-4 --global-budget 400000 --allocation entropy \
        --force                                                # replace the equal split written above
    python scripts/mcmc_budgets.py estimate                       # auto-discovered base datasets under data/
    python scripts/mcmc_budgets.py estimate --datasets skull --verbose
    python scripts/mcmc_budgets.py estimate --include-split --max-split 32 --write-budgets
    python scripts/mcmc_budgets.py estimate --image-scale 9.6e5 --crossvar-scale 2e6   # fixed scales
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

import argparse
import json
import math
import re
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from insitu.launch import list_domain_dirs
from insitu.naming import strip_timestep
from insitu.training import BUDGETS_FILE

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def split_images(split_dir: Path, exts=IMAGE_EXTS) -> List[Path]:
    """Sorted GT images (suffix in ``exts``) of one split folder, without ``*_mask`` images; [] if missing."""
    if not split_dir.is_dir():
        return []
    return sorted(p for p in split_dir.iterdir() if p.suffix.lower() in exts and not p.stem.endswith("_mask"))


# ============================================================================
# allocate: per-domain budgets from GT image entropy
# ============================================================================

def image_entropy(img_path: Path) -> float:
    """Shannon entropy (bits, 0..8) of the 256-bin grayscale histogram of one image."""
    arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.uint8).ravel()
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    nz = probs[probs > 0]  # only non-zero bins (log 0)
    return float(-np.sum(nz * np.log2(nz)))


def domain_entropy(domain_dir: Path, split: str) -> Tuple[float, int]:
    """(mean entropy, image count) over the PNG images of a domain's ``split`` folder ("all": train+val+test)."""
    splits = ("train", "val", "test") if split == "all" else (split,)
    images = [p for s in splits for p in split_images(domain_dir / s, exts=(".png",))]
    if not images:
        return 0.0, 0
    return float(np.mean([image_entropy(p) for p in images])), len(images)


def allocate_budgets(entropies: Dict[str, float], global_budget: int, min_budget: int) -> Dict[str, int]:
    """Distribute ``global_budget`` Gaussians over the domains proportionally to their entropy.

    Iterative proportional allocation with a floor: each pass fixes the domains whose share falls below
    ``min_budget`` and redistributes the rest (so many floored domains can never push the total above
    ``global_budget``). Rounding residuals go to the highest-entropy domain; the sum is exactly
    ``global_budget``. All-zero entropies give a uniform split (residual to the first domain).
    """
    domain_names = sorted(entropies.keys())
    n = len(domain_names)
    if n == 0:
        return {}

    if sum(entropies[d] for d in domain_names) == 0.0:
        base = global_budget // n
        budgets = {d: base for d in domain_names}
        residual = global_budget - base * n
        if residual > 0:
            budgets[domain_names[0]] += residual
        return budgets

    budgets: Dict[str, int] = {}
    remaining_budget = global_budget
    remaining = list(domain_names)
    while remaining:
        total_ent = sum(entropies[d] for d in remaining)
        if total_ent == 0.0:
            base = remaining_budget // len(remaining)
            for d in remaining:
                budgets[d] = base
            residual = remaining_budget - base * len(remaining)
            if residual > 0:
                budgets[remaining[0]] += residual
            break

        raw = {d: remaining_budget * entropies[d] / total_ent for d in remaining}
        floored = [d for d in remaining if raw[d] < min_budget]

        if not floored or min_budget * len(floored) > remaining_budget:
            # All remaining domains are above the floor, or the floor cannot be honoured within the
            # remaining budget: allocate proportionally.
            for d in remaining:
                budgets[d] = int(round(raw[d]))
            residual = remaining_budget - sum(budgets[d] for d in remaining)
            if residual != 0:
                budgets[max(remaining, key=lambda d: entropies[d])] += residual
            break

        for d in floored:
            budgets[d] = min_budget
        remaining_budget -= min_budget * len(floored)
        remaining = [d for d in remaining if d not in set(floored)]

    return budgets


def compute_budgets(
    dataset_path: Path,
    global_budget: int,
    split: str = "train",
    min_budget: int = 1000,
    output: Optional[Path] = None,
    allocation: str = "naive",
    force: bool = False,
) -> Dict[str, int]:
    """Compute and write the per-domain budgets of the split dataset ``dataset_path``; returns them.

    ``output`` defaults to ``dataset_path/domain_budgets.json``, the file training reads, for both allocations.
    An existing output raises FileExistsError unless ``force`` (then it is replaced). ``split`` / ``min_budget``
    apply to the entropy allocation only.
    """
    dataset_path = dataset_path.resolve()
    if not dataset_path.is_dir():
        raise ValueError(f"Dataset path does not exist or is not a directory: {dataset_path}")

    out_path = output or (dataset_path / BUDGETS_FILE)
    if out_path.exists() and not force:
        raise FileExistsError(f"{out_path} already exists; pass --force to overwrite it")

    domains = list_domain_dirs(dataset_path)
    if not domains:
        raise ValueError(f"No domain_* subdirectories found under: {dataset_path}")

    print(f"[info] Found {len(domains)} domains under {dataset_path}")
    print(f"[info] Global budget: {global_budget:,}  |  allocation: {allocation}")

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "global_budget": global_budget,
        "allocation": allocation,
    }
    if allocation == "naive":
        per_domain = math.ceil(global_budget / len(domains))
        budgets: Dict[str, int] = {d.name: per_domain for d in domains}
        print(f"[info] Naive allocation: {per_domain:,} Gaussians per domain "
              f"(ceil({global_budget:,} / {len(domains)}))")
        print(f"\n[info] Allocated budgets (sum = {sum(budgets.values()):,}):")
        for d in sorted(budgets):
            print(f"  {d}: {budgets[d]:>8,}  ({budgets[d] / global_budget * 100:.1f}%)")
        payload = {"metadata": {**metadata, "num_domains": len(domains)}, "budgets": budgets}
    else:
        print(f"[info] split: {split}  |  min_budget: {min_budget:,}")
        entropies: Dict[str, float] = {}
        image_counts: Dict[str, int] = {}
        for domain_dir in domains:
            mean_h, n_imgs = domain_entropy(domain_dir, split)
            entropies[domain_dir.name] = mean_h
            image_counts[domain_dir.name] = n_imgs
            print(f"  {domain_dir.name}: {n_imgs} images, H = {mean_h:.4f} bits")

        empty = [d for d, n in image_counts.items() if n == 0]
        if empty:
            mean_h = float(np.mean([h for h in entropies.values() if h > 0] or [0.0]))
            for d in empty:
                print(f"  [warn] {d} has no images in split '{split}'; assigning mean entropy {mean_h:.4f}")
                entropies[d] = mean_h

        budgets = allocate_budgets(entropies, global_budget, min_budget)
        print(f"\n[info] Allocated budgets (sum = {sum(budgets.values()):,}):")
        for d in sorted(budgets):
            print(f"  {d}: {budgets[d]:>8,}  ({budgets[d] / global_budget * 100:.1f}%,  H = {entropies[d]:.4f})")
        assert sum(budgets.values()) == global_budget, (
            f"Budget sum {sum(budgets.values())} != global_budget {global_budget}"
        )
        payload = {
            "metadata": {**metadata, "split": split, "min_budget": min_budget, "num_domains": len(domains)},
            "budgets": budgets,
            "entropies": {d: round(entropies[d], 6) for d in sorted(entropies)},
            "image_counts": image_counts,
        }

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\n[info] Wrote domain budgets to: {out_path}")
    return budgets


# ============================================================================
# estimate: image-based budget estimation (methods M1-M4)
# ============================================================================

def collect_train_images(dataset_dir: Path) -> List[Path]:
    """Training images of a full dataset (``train/``) or of all domains of a split dataset (``domain_*/train/``,
    numeric domain order)."""
    if (dataset_dir / "train").is_dir():
        return split_images(dataset_dir / "train")
    return [p for dom in list_domain_dirs(dataset_dir) for p in split_images(dom / "train")]


def _sample(dataset_dir: Path, img_files: Optional[List[Path]], sample_every: int, tag: str,
            verbose: bool, what: str = "images") -> List[Path]:
    if img_files is None:
        img_files = collect_train_images(dataset_dir)
    if not img_files:
        raise RuntimeError(f"No training images found under {dataset_dir}")
    sampled = img_files[::sample_every]
    if verbose:
        print(f"[{tag}] {len(img_files)} {what}, sampling every {sample_every} → {len(sampled)}")
    return sampled


def _scaled(scale: Optional[float], raw_value: float, tag: str, verbose: bool) -> Tuple[int, float]:
    """(estimate, raw value); the estimate is 0 without a scale."""
    if scale is None:
        return 0, raw_value
    estimate = int(round(scale * raw_value))
    if verbose:
        print(f"[{tag}] Scale: {scale:.4f}  Estimate: {estimate:,}")
    return estimate, raw_value


def _gray(img_path: Path) -> np.ndarray:
    """Grayscale image as float64 in [0, 1]."""
    return np.asarray(Image.open(img_path).convert("L"), dtype=np.float64) / 255.0


def estimate_from_images(
    dataset_dir: Path,
    scale: Optional[float],
    sample_every: int = 10,
    noise_floor: float = 0.01,
    alpha: float = 0.5,
    verbose: bool = False,
    img_files: Optional[List[Path]] = None,
) -> Tuple[int, float]:
    """M1, image complexity: ``alpha * mean coverage + (1 - alpha) * mean gradient density``.

    coverage = fraction of pixels above ``noise_floor``; gradient density = mean |grad I| over all pixels
    (flat background counts as 0) / sqrt(2), the maximum per-pixel gradient of a [0, 1] image.
    """
    sampled = _sample(dataset_dir, img_files, sample_every, "images", verbose, what="training images")
    coverages = []
    grad_densities = []
    for img_path in sampled:
        arr = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0
        visible = arr > noise_floor
        coverages.append(float(visible.mean()))
        if visible.any():
            gy, gx = np.gradient(arr.astype(np.float64))
            grad_densities.append(float(np.sqrt(gx**2 + gy**2).mean()) / (2**0.5))
        else:
            grad_densities.append(0.0)

    mean_coverage = float(np.mean(coverages))
    mean_grad = float(np.mean(grad_densities))
    raw_value = alpha * mean_coverage + (1.0 - alpha) * mean_grad
    if verbose:
        print(f"[images] mean_coverage={mean_coverage:.6f}  mean_grad_density={mean_grad:.6f}  "
              f"alpha={alpha:.2f}  raw_value={raw_value:.6e}")
    return _scaled(scale, raw_value, "images", verbose)


def estimate_crossview_variance(
    dataset_dir: Path,
    scale: Optional[float],
    sample_every: int = 10,
    noise_floor: float = 0.01,
    verbose: bool = False,
    img_files: Optional[List[Path]] = None,
) -> Tuple[int, float]:
    """M2, cross-view variance: mean per-pixel variance across the sampled views (0..0.25) / 0.25.

    A pixel that looks different from different angles indicates complex 3-D structure. Welford's online
    algorithm keeps memory constant. ``noise_floor`` is accepted for a uniform signature and unused.
    """
    sampled = _sample(dataset_dir, img_files, sample_every, "crossvar", verbose)
    count = 0
    mean_map = None
    M2_map = None
    for img_path in sampled:
        arr = _gray(img_path)
        count += 1
        if mean_map is None:
            mean_map = np.zeros_like(arr)
            M2_map = np.zeros_like(arr)
        delta = arr - mean_map
        mean_map += delta / count
        M2_map += delta * (arr - mean_map)

    raw_value = 0.0 if count < 2 or M2_map is None else float((M2_map / count).mean()) / 0.25
    if verbose:
        print(f"[crossvar] {count} images processed  raw_value={raw_value:.6e}")
    return _scaled(scale, raw_value, "crossvar", verbose)


def estimate_from_frequency(
    dataset_dir: Path,
    scale: Optional[float],
    sample_every: int = 10,
    high_freq_fraction: float = 0.5,
    verbose: bool = False,
    img_files: Optional[List[Path]] = None,
) -> Tuple[int, float]:
    """M3, spectral energy: mean fraction of the 2-D FFT magnitude beyond ``high_freq_fraction`` x the maximum
    radius (0.5 = the outer half by radius, ~75% of the frequency bins). Fine-detail datasets score higher.
    All images must share the first image's size."""
    sampled = _sample(dataset_dir, img_files, sample_every, "freq", verbose)
    H, W = np.asarray(Image.open(sampled[0]).convert("L"), dtype=np.float32).shape
    cy, cx = H // 2, W // 2
    y_idx, x_idx = np.ogrid[:H, :W]
    r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    high_mask = r > (high_freq_fraction * float(min(cy, cx)))

    fractions = []
    for img_path in sampled:
        mag = np.abs(np.fft.fftshift(np.fft.fft2(_gray(img_path))))
        total = mag.sum()
        fractions.append(0.0 if total == 0.0 else float(mag[high_mask].sum() / total))

    raw_value = float(np.mean(fractions))
    if verbose:
        print(f"[freq] high_freq_threshold={high_freq_fraction:.2f}  raw_value={raw_value:.6e}")
    return _scaled(scale, raw_value, "freq", verbose)


def read_ply_gaussian_count(ply_path: Path) -> Optional[int]:
    """N from the ``element vertex N`` line of a PLY header (the body is not read); None if unavailable."""
    if not ply_path.is_file():
        return None
    try:
        with open(ply_path, "rb") as fh:
            for _ in range(200):  # header is never longer than this
                raw_line = fh.readline()
                if not raw_line:
                    break
                line = raw_line.decode("ascii", errors="replace").strip()
                if line == "end_header":
                    break
                m = re.match(r"element\s+vertex\s+(\d+)", line)
                if m:
                    return int(m.group(1))
    except OSError:
        pass
    return None


_BASE_DATASETS = ("skull", "chameleon", "kingsnake", "richtmyer")

# Final Gaussian counts of the paper's GS runs (30K steps, random init, early stopping on, 1 node): the
# calibration fallback when --runs-dir has no export_last.ply for a dataset. A second copy of these counts (plus jht)
# is GLOBAL_BUDGETS in experiments/polaris/datasets.sh, which is the one the job scripts use for
# --budget-mode naive-budget; keep the two in sync.
_KNOWN_ACTUAL_COUNTS: Dict[str, int] = {
    "skull":     135_503,
    "chameleon": 130_522,
    "kingsnake": 211_439,
    "richtmyer": 578_878,
}


def get_actual_count(runs_dir: Path, dataset_name: str, verbose: bool = False) -> Optional[int]:
    """Final Gaussian count of a trained run: ``runs_dir/<name>/export_last.ply``, or the sum over
    ``runs_dir/<name>/domain_*/export_last.ply`` for a split dataset, else the built-in count of the base name."""
    run_path = runs_dir / dataset_name
    domain_dirs = list_domain_dirs(run_path)
    if domain_dirs:
        counts = [read_ply_gaussian_count(dd / "export_last.ply") for dd in domain_dirs]
        if all(n is not None for n in counts):
            total = sum(counts)
            if verbose:
                print(f"[actual] {dataset_name}: {total:,} (sum of {len(domain_dirs)} domains)")
            return total

    n = read_ply_gaussian_count(run_path / "export_last.ply")
    if n is not None:
        if verbose:
            print(f"[actual] {dataset_name}: {n:,} (full dataset)")
        return n

    base = strip_timestep(dataset_name)
    n = _KNOWN_ACTUAL_COUNTS.get(base)
    if n is not None and verbose:
        print(f"[actual] {dataset_name}: {n:,} (built-in fallback for '{base}')")
    return n


def _split_n(name: str) -> int:
    m = re.search(r"-(\d+)$", name)
    return int(m.group(1)) if m else 0


def discover_datasets(data_root: Path, include_split: bool = False) -> List[str]:
    """Dataset names under ``data_root``: the paper's base datasets if present, else every directory without a
    ``-N`` suffix; with ``include_split`` also the ``-N`` split datasets (by base name, then N)."""
    found = [name for name in _BASE_DATASETS if (data_root / name).is_dir()]
    if not found:
        found = [p.name for p in sorted(data_root.iterdir()) if p.is_dir() and not re.search(r"-\d+$", p.name)]
    if include_split:
        split_dirs = [p for p in data_root.iterdir()
                      if p.is_dir() and re.search(r"-\d+$", p.name) and p.name not in found]
        split_dirs.sort(key=lambda p: (re.sub(r"-\d+$", "", p.name), _split_n(p.name)))
        found.extend(p.name for p in split_dirs)
    return found


def _domain_dirs(dataset_dir: Path) -> List[Path]:
    """domain_<i> subdirectories in numeric order, or [] for a full dataset (``train/`` present)."""
    if (dataset_dir / "train").is_dir():
        return []
    return list_domain_dirs(dataset_dir)


def _write_domain_budgets(dataset_dir: Path, ds_name: str, global_budget: int, force: bool) -> None:
    """``allocate`` (entropy, train split, min 1000) with ``global_budget`` into dataset_dir/domain_budgets.json."""
    out_path = dataset_dir / BUDGETS_FILE
    if out_path.exists() and not force:
        print(f"[write-budgets] {ds_name}: {out_path.name} already exists; "
              f"skipping (use --force-budgets to overwrite)")
        return

    print(f"[write-budgets] {ds_name}: computing entropy-weighted budgets (global={global_budget:,}) ...")
    try:
        budgets = compute_budgets(dataset_path=dataset_dir, global_budget=global_budget, split="train",
                                  min_budget=1000, output=out_path, allocation="entropy", force=force)
        print(f"[write-budgets] {ds_name}: wrote {len(budgets)} domains "
              f"(sum={sum(budgets.values()):,}) → {out_path}")
    except Exception as exc:
        print(f"[write-budgets] {ds_name}: ERROR: {exc}")


def _raw_values(directory: Path, img_files: List[Path], args, verbose: bool, label: str):
    """(M1, M2, M3) raw values of one dataset or domain; None for a method that failed."""
    def attempt(tag, fn, **kw):
        try:
            return fn(directory, scale=None, verbose=verbose, img_files=img_files, **kw)[1]
        except Exception as exc:
            print(f"[{tag}] {label}: {exc}")
            return None
    return (
        attempt("M1", estimate_from_images, sample_every=args.image_sample_every,
                noise_floor=args.noise_floor, alpha=args.image_alpha),
        attempt("M2", estimate_crossview_variance, sample_every=args.crossvar_sample_every,
                noise_floor=args.noise_floor),
        attempt("M3", estimate_from_frequency, sample_every=args.freq_sample_every,
                high_freq_fraction=args.freq_high_fraction),
    )


def _fmt(n: Optional[int]) -> str:
    return f"{n:>10,}" if n is not None else f"{'N/A':>10}"


def _ratio(estimate: Optional[int], actual: Optional[int]) -> str:
    if estimate is None or actual is None or actual == 0:
        return f"{'—':>8}"
    return f"{estimate / actual:>8.2f}x"


def _repo_path(p: str) -> Path:
    """Relative --data-root / --runs-dir are relative to the repository root (not the cwd)."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def run_estimate(args) -> int:
    data_root = _repo_path(args.data_root)
    runs_dir = _repo_path(args.runs_dir)

    datasets = args.datasets or discover_datasets(data_root, include_split=args.include_split)
    if args.include_split and args.max_split is not None:
        datasets = [d for d in datasets if _split_n(d) <= args.max_split]
    if not datasets:
        print("[error] No datasets found.  Use --datasets or check --data-root.")
        return 1

    def _scale_disp(v):
        return str(v) if v is not None else "auto-calibrate"

    print(f"\n[config] data_root             : {data_root}")
    print(f"[config] runs_dir              : {runs_dir}")
    print(f"[config] datasets              : {', '.join(datasets)}")
    print(f"[config] noise_floor           : {args.noise_floor}")
    print(f"[config] M1 image_alpha        : {args.image_alpha}")
    print(f"[config] M1 image_sample_every : {args.image_sample_every}")
    print(f"[config] M1 image_scale        : {_scale_disp(args.image_scale)}")
    print(f"[config] M2 crossvar_sample_ev : {args.crossvar_sample_every}")
    print(f"[config] M2 crossvar_scale     : {_scale_disp(args.crossvar_scale)}")
    print(f"[config] M3 freq_sample_every  : {args.freq_sample_every}")
    print(f"[config] M3 freq_high_fraction : {args.freq_high_fraction}")
    print(f"[config] M3 freq_scale         : {_scale_disp(args.freq_scale)}")
    print(f"[config] M4 combined_scale     : {_scale_disp(args.combined_scale)}")
    print(f"[config] split_beta            : {args.split_beta}")
    print(f"[config] include_split         : {args.include_split}")
    if args.include_split:
        print(f"[config] max_split             : {args.max_split}")
    print()

    rows: List[dict] = []
    image_scale: Optional[float] = args.image_scale
    crossvar_scale: Optional[float] = args.crossvar_scale
    freq_scale: Optional[float] = args.freq_scale
    combined_scale: Optional[float] = args.combined_scale

    for ds_name in datasets:
        dataset_dir = data_root / ds_name
        if not dataset_dir.is_dir():
            print(f"[skip] {ds_name}: directory not found at {dataset_dir}")
            continue

        print(f"{'='*60}")
        print(f"[dataset] {ds_name}")
        print(f"{'='*60}")
        t0 = time.time()

        domains = _domain_dirs(dataset_dir)
        is_split = len(domains) > 0
        domain_raws: list = []  # (name, v_img, v_cv, v_freq) per domain

        if is_split:
            # Each domain independently, then summed (a failed method makes the sum unavailable). The scales
            # are not calibrated here; they come from an earlier base-dataset row.
            if args.verbose:
                print(f"[split] {len(domains)} domains found")
            sums = [0.0, 0.0, 0.0]
            for dom in domains:
                dom_imgs = collect_train_images(dom)
                if not dom_imgs:
                    if args.verbose:
                        print(f"[split] {dom.name}: no images, skipping")
                    continue
                vals = _raw_values(dom, dom_imgs, args, verbose=False, label=dom.name)
                sums = [None if s is None or v is None else s + v for s, v in zip(sums, vals)]
                domain_raws.append((dom.name, *vals))
            raw_img, raw_cv, raw_freq = sums
        else:
            all_imgs = collect_train_images(dataset_dir)
            if not all_imgs:
                print(f"[skip] {ds_name}: no training images found")
                continue
            raw_img, raw_cv, raw_freq = _raw_values(dataset_dir, all_imgs, args, verbose=args.verbose, label=ds_name)

        actual = get_actual_count(runs_dir, ds_name, verbose=args.verbose)

        # Auto-calibrate each method independently from the first dataset with a known actual count
        if image_scale is None and actual is not None and raw_img is not None and raw_img > 0:
            image_scale = actual / raw_img
            print(f"[M1] Auto-calibrated scale: {image_scale:.6e}  (actual={actual:,}, raw={raw_img:.6e})")
        if crossvar_scale is None and actual is not None and raw_cv is not None and raw_cv > 0:
            crossvar_scale = actual / raw_cv
            print(f"[M2] Auto-calibrated scale: {crossvar_scale:.6e}  (actual={actual:,}, raw={raw_cv:.6e})")
        if freq_scale is None and actual is not None and raw_freq is not None and raw_freq > 0:
            freq_scale = actual / raw_freq
            print(f"[M3] Auto-calibrated scale: {freq_scale:.6e}  (actual={actual:,}, raw={raw_freq:.6e})")

        # M4: geometric mean of M2 and M3
        raw_comb = (float(np.sqrt(raw_cv * raw_freq))
                    if raw_cv is not None and raw_freq is not None and raw_cv > 0 and raw_freq > 0 else None)

        # Effective budget fraction N^(beta-1): 1.0 for full datasets (N=1)
        n_domains = len(domains) if is_split else 1
        effective_fraction = n_domains ** (args.split_beta - 1.0)

        if combined_scale is None and actual is not None and raw_comb is not None and raw_comb > 0:
            combined_scale = actual / raw_comb
            print(f"[M4] Auto-calibrated scale: {combined_scale:.6e}  (actual={actual:,}, raw={raw_comb:.6e})")

        est_img = int(round(image_scale * raw_img)) if image_scale is not None and raw_img is not None else None
        est_cv = int(round(crossvar_scale * raw_cv)) if crossvar_scale is not None and raw_cv is not None else None
        est_freq = int(round(freq_scale * raw_freq)) if freq_scale is not None and raw_freq is not None else None
        est_comb = (int(round(effective_fraction * combined_scale * raw_comb))
                    if combined_scale is not None and raw_comb is not None else None)

        rows.append({
            "dataset": ds_name,
            "est_img": est_img, "raw_img": raw_img,
            "est_cv": est_cv, "raw_cv": raw_cv,
            "est_freq": est_freq, "raw_freq": raw_freq,
            "est_comb": est_comb, "raw_comb": raw_comb,
            "actual": actual,
        })

        if domain_raws and combined_scale is not None:
            print(f"  Per-domain M4 estimates ({ds_name}, N={n_domains}, fraction={effective_fraction:.3f}):")
            for dname, vi, vc, vf in domain_raws:
                if vc is not None and vf is not None and vc > 0 and vf > 0:
                    dom_est = int(round(effective_fraction * combined_scale * float(np.sqrt(vc * vf))))
                    print(f"    {dname:<12}  M4={_fmt(dom_est)}")
                else:
                    print(f"    {dname:<12}  M4=N/A")
            print()

        if args.write_budgets and is_split and est_comb is not None and est_comb > 0:
            _write_domain_budgets(dataset_dir, ds_name, est_comb, args.force_budgets)

        print(f"[done] {ds_name} in {time.time() - t0:.1f}s")
        print()

    if not rows:
        print("[error] No datasets processed.")
        return 1

    # Summary table
    col_w = max(len(r["dataset"]) for r in rows) + 2
    hdr = f"{'Dataset':<{col_w}}  {'M4-Budget':>12} {'M4/Act':>7}  {'Actual':>12}"
    sep = "-" * len(hdr)
    print("\n" + sep)
    print(f"  GAUSSIAN BUDGET ESTIMATION  (M4=sqrt(crossvar×freq), split_beta={args.split_beta}, "
          f"fraction=N^(beta-1))")
    print(sep)
    print(hdr)
    print(sep)
    for r in rows:
        print(f"{r['dataset']:<{col_w}}  {_fmt(r['est_comb']):>12}{_ratio(r['est_comb'], r['actual'])}"
              f"  {_fmt(r['actual']):>12}")
    print(sep)

    # M4 raw values and implied scales
    vals = [(r["dataset"], r["raw_comb"], r["actual"]) for r in rows if r["raw_comb"] is not None]
    if vals:
        print(f"\n  M4 — geometric mean of M2 and M3  sqrt(crossvar × freq)  (split_beta={args.split_beta}):")
        implied = [a / v for _, v, a in vals if a is not None and v > 0]
        for ds, v, a in vals:
            imp = f"{a/v:.3e}" if (a is not None and v > 0) else "   N/A   "
            print(f"    {ds:<{col_w-2}} raw={v:.6e}  implied_scale={imp}")
        if len(implied) > 1:
            print(f"    implied-scale spread (max/min): {max(implied) / min(implied):.2f}x  <-- lower is better")
        if combined_scale is not None:
            print(f"    calibrated scale used: {combined_scale:.6e}")

    print(f"\n  Parameters: --noise-floor {args.noise_floor}  --freq-high-fraction {args.freq_high_fraction}  "
          f"--split-beta {args.split_beta}")
    print()
    return 0


def run_allocate(args, ap: argparse.ArgumentParser) -> int:
    if args.global_budget <= 0:
        ap.error("--global-budget must be a positive integer")
    if args.min_budget < 0:
        ap.error("--min-budget must be >= 0")
    try:
        compute_budgets(dataset_path=args.dataset_path, global_budget=args.global_budget, split=args.split,
                        min_budget=args.min_budget, output=args.output, allocation=args.allocation,
                        force=args.force)
    except (ValueError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


def build_arg_parser() -> Tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True, metavar="{allocate,estimate}")

    al = sub.add_parser("allocate", help="split a global budget over the domains of one split dataset",
                        description="Write <dataset>-N/domain_budgets.json (read by train_domains.py for MCMC "
                                    "configs) for the domain_* subdirectories of --dataset-path.",
                        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    al.add_argument("--dataset-path", type=Path, required=True,
                    help="Split dataset directory containing domain_* subdirectories (e.g. data/chameleon-4).")
    al.add_argument("--global-budget", type=int, required=True,
                    help="Total Gaussian capacity to distribute across all domains.")
    al.add_argument("--split", choices=["train", "val", "test", "all"], default="train",
                    help="GT image split used for the entropy.")
    al.add_argument("--min-budget", type=int, default=1000,
                    help="Minimum Gaussian allocation per domain (entropy allocation).")
    al.add_argument("--output", type=Path, default=None,
                    help="Output JSON file. Default: <dataset-path>/domain_budgets.json (the file training reads), "
                         "for either allocation.")
    al.add_argument("--force", action="store_true",
                    help="Overwrite an existing output file (default: refuse and exit 1).")
    al.add_argument("--allocation", choices=["naive", "entropy"], default="naive",
                    help="'entropy': proportional to GT image entropy; 'naive': ceil(global_budget / n_domains) each.")

    es = sub.add_parser("estimate", help="estimate budgets from GT training images (M1-M4)",
                        description="Estimate the Gaussian budget of datasets from their GT training images; "
                                    "see the module help (mcmc_budgets.py --help) for the methods.")
    es.add_argument("--data-root", default="data",
                    help="Directory containing the dataset folders; relative paths are relative to the "
                         "repository root (default: data).")
    es.add_argument("--runs-dir", default="runs/strategy-gs-es-on-random-1-nodes",
                    help="Completed GS runs (<name>/export_last.ply) used for calibration and comparison; "
                         "relative to the repository root unless absolute.")
    es.add_argument("--datasets", nargs="+", metavar="NAME",
                    help="Dataset name(s) to process. Default: auto-discover base datasets.")
    es.add_argument("--noise-floor", type=float, default=0.01,
                    help="Normalised pixel intensity treated as background (default: 0.01).")
    es.add_argument("--image-scale", type=float, default=None,
                    help="Explicit scale for M1 (disables auto-calibration).")
    es.add_argument("--image-alpha", type=float, default=0.5,
                    help="M1 weight [0,1] on coverage vs gradient density (default: 0.5).")
    es.add_argument("--image-sample-every", type=int, default=10, help="M1: sample every N-th image (default: 10).")
    es.add_argument("--crossvar-scale", type=float, default=None,
                    help="Explicit scale for M2 (disables auto-calibration).")
    es.add_argument("--crossvar-sample-every", type=int, default=10,
                    help="M2: sample every N-th image (default: 10).")
    es.add_argument("--freq-scale", type=float, default=None,
                    help="Explicit scale for M3 (disables auto-calibration).")
    es.add_argument("--freq-sample-every", type=int, default=10, help="M3: sample every N-th image (default: 10).")
    es.add_argument("--freq-high-fraction", type=float, default=0.5,
                    help="M3 radial frequency threshold (fraction of the max radius, default: 0.5).")
    es.add_argument("--combined-scale", type=float, default=None,
                    help="Explicit scale for M4 = sqrt(M2*M3) (disables auto-calibration).")
    es.add_argument("--include-split", action="store_true",
                    help="Also process the split datasets (e.g. skull-2, ..., skull-128).")
    es.add_argument("--max-split", type=int, default=32,
                    help="With --include-split: only split datasets with at most this many domains (default: 32).")
    es.add_argument("--split-beta", type=float, default=1.0,
                    help="Sub-linear scaling exponent for split datasets: the M4 estimate of a split with N "
                         "domains is multiplied by N^(split_beta - 1) (beta=0.8: 0.87 at N=2, ~0.50 at N=32). "
                         "Default 1.0 (no scaling); use --budget-scale at training time instead.")
    es.add_argument("--write-budgets", action="store_true",
                    help="For each split dataset, write domain_budgets.json (`allocate`, entropy) with the M4 "
                         "estimate as the global budget; read by scripts/train_domains.py for MCMC configs.")
    es.add_argument("--force-budgets", action="store_true",
                    help="Overwrite existing domain_budgets.json files (default: skip if present).")
    es.add_argument("--verbose", "-v", action="store_true", help="Print per-step diagnostic messages.")
    return ap, al


def main(argv=None) -> int:
    ap, al = build_arg_parser()
    args = ap.parse_args(argv)
    if args.command == "allocate":
        return run_allocate(args, al)
    return run_estimate(args)


if __name__ == "__main__":
    sys.exit(main())
