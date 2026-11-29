#!/usr/bin/env python3
"""Compare a candidate pipeline run against a stored reference run.

A reference tree is a copy of a pipeline work tree for one test case (see tests/regression/README.md):

    <reference>/data/...   decomposition, init points, ground truth (output of the data-preparation stages)
    <reference>/runs/...   checkpoints, exported PLYs, renders, metric JSON/CSV, timing logs

The candidate is a tree with the same layout produced by the code under test. Files are matched by their path
relative to the tree root; files that exist only in the candidate are ignored.

Check levels (sub-commands):

  prep    exact: metadata.json (minus volatile keys), domain bounds, data.vti / random.ply / surface.vtp hashes,
          tf.json, size.json
  gt      exact: transforms_*.json, bbox.json, COLMAP cameras/images; numeric (1e-6) for COLMAP points3D*.txt;
          near-exact for GT images (per-pixel |diff| <= --png-max-diff on at most --png-max-frac of the pixels;
          VTK GPU ray casting is not bit-reproducible on every run)
  render  near-exact, for re-rendering or re-evaluating the SAME reference model with the code under test:
          rendered PNGs (|diff| <= 1/255), metric JSONs and every row of metric CSVs (PSNR delta <= 0.01 dB)
  train   tolerance, for freshly trained models (the 3DGUT backward pass is nondeterministic): metric JSONs and the
          last row of interval/composited metric CSVs within --psnr-tol dB, Gaussian counts within --count-tol

Exit status is 0 when every check passes, 1 otherwise.

Examples:
    python tests/regression/compare_golden.py prep  ~/reference/bluntfin ~/work/bluntfin
    python tests/regression/compare_golden.py train ~/reference/bluntfin ~/work/bluntfin --include 'runs/<experiment>/*'
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Keys whose values legitimately change between identical runs.
VOLATILE_KEYS = {"complexity"}  # unseeded statistics that some metadata.json files carry; ignored
VOLATILE_SUBSTRINGS = ("time", "_sec", "timestamp", "date", "elapsed", "fps", "_ms")

METRIC_JSONS = ("phase1-metrics.json", "phase2-metrics.json")


class Report:
    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.n_pass = 0
        self.failures: list[str] = []

    def ok(self, msg: str) -> None:
        self.n_pass += 1
        if self.verbose:
            print(f"PASS {msg}")

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"FAIL {msg}")

    def check(self, cond: bool, msg: str) -> None:
        (self.ok if cond else self.fail)(msg)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_volatile(obj):
    if isinstance(obj, dict):
        return {
            k: strip_volatile(v)
            for k, v in obj.items()
            if k not in VOLATILE_KEYS and not any(s in k.lower() for s in VOLATILE_SUBSTRINGS)
        }
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


EXCLUDES: list[re.Pattern] = []  # set from --exclude


def find(root: Path, pattern: str, includes: list[str]) -> list[Path]:
    """Relative paths under root matching a filename glob, any --include glob (if given) and no --exclude regex."""
    out = []
    for dirpath, _dirs, files in os.walk(root, followlinks=True):
        for name in files:
            if not fnmatch.fnmatch(name, pattern):
                continue
            rel = (Path(dirpath) / name).relative_to(root)
            if includes and not any(fnmatch.fnmatch(str(rel), inc) for inc in includes):
                continue
            if any(rx.search(str(rel)) for rx in EXCLUDES):
                continue
            out.append(rel)
    return sorted(out)


def paired(rep: Report, golden: Path, cand: Path, pattern: str, includes: list[str]):
    for rel in find(golden, pattern, includes):
        c = cand / rel
        if not c.is_file():
            rep.fail(f"{rel}: missing in candidate")
            continue
        yield rel, golden / rel, c


def load_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path)).astype(np.int32)


def compare_png(rep: Report, rel, g: Path, c: Path, max_diff: int, max_frac: float) -> None:
    a, b = load_png(g), load_png(c)
    if a.shape != b.shape:
        rep.fail(f"{rel}: shape {a.shape} != {b.shape}")
        return
    d = np.abs(a - b)
    if d.ndim == 3:
        d = d.max(axis=-1)
    over = int((d > max_diff).sum())
    changed = int((d > 0).sum())
    frac = changed / d.size
    ok = over == 0 and frac <= max_frac
    rep.check(ok, f"{rel}: max|diff|={int(d.max())} changed={changed}px ({frac:.2e})")


def ply_vertex_count(path: Path) -> int:
    with open(path, "rb") as f:
        for _ in range(64):
            line = f.readline().decode("ascii", "replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
            if line == "end_header":
                break
    raise ValueError(f"no vertex count in {path}")


def last_csv_row(path: Path) -> dict:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def numeric_text_equal(g: Path, c: Path, atol: float) -> tuple[bool, str]:
    ga = [ln.split() for ln in g.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    ca = [ln.split() for ln in c.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if len(ga) != len(ca):
        return False, f"{len(ga)} vs {len(ca)} rows"
    worst = 0.0
    for lg, lc in zip(ga, ca):
        if len(lg) != len(lc):
            return False, "column count differs"
        for x, y in zip(lg, lc):
            if x == y:
                continue
            try:
                worst = max(worst, abs(float(x) - float(y)))
            except ValueError:
                return False, f"token {x!r} != {y!r}"
    return worst <= atol, f"max abs diff {worst:.2e}"


# ---------------------------------------------------------------------------------------------------------------


def check_prep(rep: Report, g: Path, c: Path, inc: list[str]) -> None:
    for rel, gp, cp in paired(rep, g, c, "metadata.json", inc):
        gj, cj = strip_volatile(json.loads(gp.read_text())), strip_volatile(json.loads(cp.read_text()))
        rep.check(gj == cj, f"{rel}: metadata (volatile keys ignored)")
        gd, cd = gj.get("domains", {}), cj.get("domains", {})
        for k in sorted(set(gd) | set(cd)):
            gb = (gd.get(k) or {}).get("core_bounds"), (gd.get(k) or {}).get("expanded_bounds")
            cb = (cd.get(k) or {}).get("core_bounds"), (cd.get(k) or {}).get("expanded_bounds")
            rep.check(gb == cb, f"{rel}: domain {k} bounds {gb} vs {cb}")
    for pattern in ("data.vti", "random.ply", "surface.vtp", "tf.json", "size.json"):
        for rel, gp, cp in paired(rep, g, c, pattern, inc):
            rep.check(sha256(gp) == sha256(cp), f"{rel}: sha256")


def check_gt(rep: Report, g: Path, c: Path, inc: list[str], max_diff: int, max_frac: float) -> None:
    for pattern in ("transforms_*.json", "bbox.json"):
        for rel, gp, cp in paired(rep, g, c, pattern, inc):
            rep.check(json.loads(gp.read_text()) == json.loads(cp.read_text()), f"{rel}: json equal")
    for pattern in ("cameras.txt", "images.txt"):
        for rel, gp, cp in paired(rep, g, c, pattern, inc):
            rep.check(gp.read_bytes() == cp.read_bytes(), f"{rel}: bytes equal")
    for rel, gp, cp in paired(rep, g, c, "points3D*.txt", inc):
        ok, msg = numeric_text_equal(gp, cp, 1e-6)
        rep.check(ok, f"{rel}: {msg}")
    gt_inc = inc or ["data*/*"]
    for rel, gp, cp in paired(rep, g, c, "r_*.png", gt_inc):
        compare_png(rep, rel, gp, cp, max_diff, max_frac)


def check_metric_jsons(rep: Report, g: Path, c: Path, inc: list[str], psnr_tol: float, other_tol: float) -> None:
    for name in METRIC_JSONS:
        for rel, gp, cp in paired(rep, g, c, name, inc):
            gj, cj = json.loads(gp.read_text()), json.loads(cp.read_text())
            for key, tol in (("mean_psnr", psnr_tol), ("mean_ssim", other_tol), ("mean_lpips", other_tol)):
                if key in gj:
                    if key not in cj:
                        rep.fail(f"{rel}: {key} missing")
                        continue
                    delta = cj[key] - gj[key]
                    rep.check(abs(delta) <= tol, f"{rel}: {key} {gj[key]:.4f} -> {cj[key]:.4f} (delta {delta:+.4f})")


def check_metric_csvs_rowwise(rep: Report, g: Path, c: Path, inc: list[str], psnr_tol: float, other_tol: float) -> None:
    """Every row of interval/composited metric CSVs (same checkpoints re-evaluated)."""
    for pattern in ("interval_metrics.csv", "composited_metrics.csv"):
        for rel, gp, cp in paired(rep, g, c, pattern, inc):
            with open(gp, newline="") as f:
                grows = {r["step"]: r for r in csv.DictReader(f)}
            with open(cp, newline="") as f:
                crows = {r["step"]: r for r in csv.DictReader(f)}
            if set(grows) != set(crows):
                rep.fail(f"{rel}: steps {sorted(grows)} vs {sorted(crows)}")
                continue
            worst = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
            for step, gr in grows.items():
                for key in worst:
                    if key in gr and gr[key] != "":
                        worst[key] = max(worst[key], abs(float(crows[step][key]) - float(gr[key])))
            ok = worst["psnr"] <= psnr_tol and worst["ssim"] <= other_tol and worst["lpips"] <= other_tol
            rep.check(ok, f"{rel}: {len(grows)} rows, max |delta| psnr={worst['psnr']:.4f} "
                          f"ssim={worst['ssim']:.5f} lpips={worst['lpips']:.5f}")


def check_render(rep: Report, g: Path, c: Path, inc: list[str]) -> None:
    check_metric_jsons(rep, g, c, inc, psnr_tol=0.01, other_tol=1e-3)
    check_metric_csvs_rowwise(rep, g, c, inc, psnr_tol=0.01, other_tol=1e-3)
    render_inc = inc or ["runs/*"]
    for rel, gp, cp in paired(rep, g, c, "*.png", render_inc):
        if "/renders/" in str(rel) or "/composited/" in str(rel):
            compare_png(rep, rel, gp, cp, max_diff=1, max_frac=1.0)


def check_train(rep: Report, g: Path, c: Path, inc: list[str], psnr_tol: float, count_tol: float) -> None:
    check_metric_jsons(rep, g, c, inc, psnr_tol=psnr_tol, other_tol=max(0.01, psnr_tol / 30))
    for pattern in ("interval_metrics.csv", "composited_metrics.csv"):
        for rel, gp, cp in paired(rep, g, c, pattern, inc):
            gr, cr = last_csv_row(gp), last_csv_row(cp)
            if "psnr" in gr and "psnr" in cr:
                delta = float(cr["psnr"]) - float(gr["psnr"])
                rep.check(abs(delta) <= psnr_tol, f"{rel}: final psnr {gr['psnr']} -> {cr['psnr']} ({delta:+.3f})")
            else:
                rep.fail(f"{rel}: no psnr column / rows")
    for rel, gp, cp in paired(rep, g, c, "export_last.ply", inc):
        gn, cn = ply_vertex_count(gp), ply_vertex_count(cp)
        rel_diff = (cn - gn) / max(gn, 1)
        rep.check(abs(rel_diff) <= count_tol, f"{rel}: gaussians {gn} -> {cn} ({rel_diff:+.1%})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("level", choices=["prep", "gt", "render", "train"])
    ap.add_argument("golden", type=Path, metavar="REFERENCE", help="Reference work tree.")
    ap.add_argument("candidate", type=Path, metavar="CANDIDATE", help="Work tree produced by the code under test.")
    ap.add_argument("--include", action="append", default=[],
                    help="Only compare files whose relative path matches this glob (repeatable).")
    ap.add_argument("--exclude", action="append", default=[], metavar="REGEX",
                    help="Skip files whose relative path matches this regular expression (repeatable).")
    ap.add_argument("--png-max-diff", type=int, default=1, help="gt: max per-pixel |diff| (uint8 levels).")
    ap.add_argument("--png-max-frac", type=float, default=1e-4, help="gt: max fraction of changed pixels.")
    ap.add_argument("--psnr-tol", type=float, default=0.3, help="train: PSNR tolerance in dB.")
    ap.add_argument("--count-tol", type=float, default=0.05, help="train: relative Gaussian-count tolerance.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Also print passing checks.")
    args = ap.parse_args()

    for p in (args.golden, args.candidate):
        if not p.is_dir():
            ap.error(f"not a directory: {p}")
    EXCLUDES.extend(re.compile(x) for x in args.exclude)
    rep = Report(args.verbose)
    if args.level == "prep":
        check_prep(rep, args.golden, args.candidate, args.include)
    elif args.level == "gt":
        check_gt(rep, args.golden, args.candidate, args.include, args.png_max_diff, args.png_max_frac)
    elif args.level == "render":
        check_render(rep, args.golden, args.candidate, args.include)
    else:
        check_train(rep, args.golden, args.candidate, args.include, args.psnr_tol, args.count_tol)

    total = rep.n_pass + len(rep.failures)
    status = "PASS" if not rep.failures else "FAIL"
    print(f"[{args.level}] {status}: {rep.n_pass}/{total} checks passed")
    if total == 0:
        print("[warn] no files matched; check the paths and --include patterns")
        return 1
    return 0 if not rep.failures else 1


if __name__ == "__main__":
    sys.exit(main())
