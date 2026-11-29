"""Helpers shared by the analysis tools and the plotting package.

Everything that more than one tool needs lives here, so there is exactly one implementation of:

* reading a PLY header (Gaussian count),
* reading ``timing.jsonl``,
* reading PSNR / SSIM / LPIPS from the metric JSON and CSV files that the training pipeline writes,
* parsing experiment-folder and dataset-folder names,
* simulating early stopping on an interval-metrics curve.

Run layout these helpers assume (``<runs-dir>`` is the ``--runs-dir`` of the tools)::

    <runs-dir>/<experiment>/<dataset>[-<N>]/              full run (no -N) or split run (N domains)
        timing.jsonl, composited_metrics.csv, interval_metrics.csv, benchmark-results.json, ...
        domain_<i>/ ckpt_last.pt export_last.ply timing.jsonl phase1-metrics.json phase2-metrics.json ...

Experiment folder names (built by ``exp_name`` in ``experiments/polaris/lib/common.sh``; the paper's run trees also
contain ``es-off`` names and names without the warm-start token)::

    strategy-<gs|mcmc>-es-<on|off|target>[-<init>][-scap][-naive-budget][-scale<s>][-<ws>]-<N>-nodes[-old]

    es     on: default full-schedule runs | off: --no-early-stopping runs (paper's run trees) |
           target: runs that stop at the target PSNR
    init   importance | imp | random | uniform | bbox   (random is the default; imp/bbox are alternative spellings)
    -scap  the data was prepared with --scale-cap (capped initial Gaussian scales)
    ws     nows | ws[<iters>] | wst0[<iters>]            (absent in some names of the paper's run trees)
    -old   marks a manually preserved earlier run of the same experiment

Dataset folder names (parsed with ``insitu.naming``; ``<res>`` is ``2K`` or ``4K``)::

    <base>[<res>][-T<k>][-<N>]       e.g. skull, skull-4, skull2K-4, jht-T3, jht-T3-8
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from insitu.naming import split_name, strip_resolution_suffix, strip_timestep, timestep_index

# --------------------------------------------------------------------------------------------------
# Experiment-folder names
# --------------------------------------------------------------------------------------------------

EXPERIMENT_RE = re.compile(
    r"^strategy-(?P<strategy>gs|mcmc)-es-(?P<es>on|off|target)"
    r"(?:-(?P<init>importance|imp|random|uniform|bbox))?"
    r"(?P<scap>-scap)?"
    r"(?P<naive>-naive-budget)?"
    r"(?:-scale(?P<scale>\d+(?:\.\d+)?))?"
    r"(?:-(?P<ws>nows|wst0(?P<wst0_iters>\d*)|ws(?P<ws_iters>\d*)))?"
    r"-(?P<nodes>\d+)-nodes"
    r"(?P<old>-old)?$"
)

_INIT_ALIASES = {"imp": "importance", "bbox": "uniform"}

# Generic "<anything>-<N>-nodes" suffix; also used for the Grendel-GS experiment names.
_NODES_SUFFIX_RE = re.compile(r"^(?P<base>.+)-(?P<nodes>\d+)-nodes?$")


@dataclass(frozen=True)
class ExperimentName:
    """Parsed ``strategy-...-N-nodes`` experiment folder name."""

    name: str
    strategy: str  # "gs" | "mcmc"
    early_stopping: str  # "on" (default full schedule) | "off" (--no-early-stopping runs of the paper's run trees)
    #                       | "target" (PSNR-target stop)
    init_ply: str  # "importance" | "random" | "uniform"
    scale_cap: bool  # -scap: data prepared with --scale-cap
    budget: str  # "entropy" | "naive"
    budget_scale: Optional[float]  # value of -scale<s>, None when absent
    warmstart: str  # "" (not recorded) | "nows" | "ws" | "wst0"
    ws_iterations: Optional[int]  # iterations of the warm-start fine-tune when recorded
    nodes: int
    legacy_old: bool  # folder name ends in -old

    @property
    def base(self) -> str:
        """The name without the ``-N-nodes[-old]`` suffix (equal for runs that differ only in node count)."""
        return split_nodes_suffix(self.name.removesuffix("-old"))[0]

    @property
    def is_warmstart(self) -> bool:
        return self.warmstart in ("ws", "wst0")


def parse_experiment_name(name: str) -> Optional[ExperimentName]:
    """Parse an experiment folder name; None if it does not follow the ``strategy-...`` convention."""
    m = EXPERIMENT_RE.match(name)
    if not m:
        return None
    ws = m.group("ws") or ""
    ws_kind = "nows" if ws == "nows" else ("wst0" if ws.startswith("wst0") else ("ws" if ws else ""))
    iters = m.group("wst0_iters") if ws_kind == "wst0" else m.group("ws_iters")
    init = m.group("init") or "random"
    return ExperimentName(
        name=name,
        strategy=m.group("strategy"),
        early_stopping=m.group("es"),
        init_ply=_INIT_ALIASES.get(init, init),
        scale_cap=bool(m.group("scap")),
        budget="naive" if m.group("naive") else "entropy",
        budget_scale=float(m.group("scale")) if m.group("scale") else None,
        warmstart=ws_kind,
        ws_iterations=int(iters) if iters else None,
        nodes=int(m.group("nodes")),
        legacy_old=bool(m.group("old")),
    )


_WARMSTART_PREFERENCE = {"": 0, "ws": 1, "nows": 2, "wst0": 3}


def sort_by_warmstart_preference(paths) -> list:
    """Experiment folders sorted for "first match wins" lookups: no warm-start token, then ``-ws``, then ``-nows``,
    then ``-wst0`` (unparsable names last), folder name order within each group. For base (non-time-series)
    datasets these variants train the same thing; the order keeps the earlier preference (plain before ``-ws``)."""
    def key(p):
        exp = parse_experiment_name(Path(p).name)
        return (_WARMSTART_PREFERENCE.get(exp.warmstart, 9) if exp else 99, Path(p).name)
    return sorted(paths, key=key)


def split_nodes_suffix(name: str) -> tuple[str, int]:
    """``"strategy-gs-es-on-random-4-nodes"`` -> ``("strategy-gs-es-on-random", 4)``; (name, 1) if no suffix."""
    m = _NODES_SUFFIX_RE.match(name)
    if m:
        return m.group("base"), int(m.group("nodes"))
    return name, 1


# --------------------------------------------------------------------------------------------------
# Dataset-folder names
# --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetName:
    """Parsed dataset folder name ``<base>[<res>][-T<k>][-<N>]`` (grammar: ``insitu.naming``)."""

    folder: str
    name: str  # folder without the domain count: "skull", "skull2K", "jht-T3"
    num_domains: int  # 1 for a full (unsplit) run
    is_split: bool
    base: str  # "skull" (no resolution, no timestep)
    resolution: str  # "" or "2K" / "4K" (the suffixes insitu.naming.strip_resolution_suffix recognizes)
    timestep: Optional[int]  # k of -T<k>, None if not a time series

    @property
    def series_name(self) -> str:
        """Name without the ``-T<k>`` timestep: ``jht-T3`` -> ``jht`` (``name`` for non-time-series)."""
        return f"{self.base}{self.resolution}"

    @property
    def is_old(self) -> bool:
        return self.folder.endswith("-old")


def parse_dataset_name(folder: str) -> DatasetName:
    """Split a dataset folder name into base / resolution / timestep / domain count with ``insitu.naming``.

    Examples: ``skull`` -> full; ``skull-4`` -> 4 domains; ``skull2K-4`` -> res 2K, 4 domains;
    ``jht-T3`` -> timestep 3; ``jht-T3-8`` -> timestep 3, 8 domains.

    Only ``2K`` / ``4K`` count as resolution suffixes: ``blobs512`` (512 px GT) and a view-count variant such as
    ``skull100`` parse as base datasets of that name. Names alone cannot tell a view-count variant from a dataset
    whose name ends in digits; on disk, ``insitu.naming.views_variant_base`` recognizes it by its ``data.vti``
    symlink. The run trees these tools read hold no such symlink, so a variant's runs are reported under the
    variant's own name, never merged into (or mistaken for) the base dataset's runs.
    """
    name, count = split_name(folder)
    series = strip_timestep(name)
    base, resolution = strip_resolution_suffix(series)
    return DatasetName(
        folder=folder,
        name=name,
        num_domains=int(count) if count is not None else 1,
        is_split=count is not None,
        base=base,
        resolution=resolution or "",
        timestep=timestep_index(name),
    )


# --------------------------------------------------------------------------------------------------
# File readers
# --------------------------------------------------------------------------------------------------


def read_json(path: Path) -> Optional[dict]:
    """Parsed JSON object, or None if the file is missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_jsonl(path: Path) -> list[dict]:
    """All JSON-lines records of a file (empty list if missing); malformed lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records


def read_timing_event(path: Path, event: str) -> Optional[dict]:
    """First ``timing.jsonl`` record with ``"event": event`` (e.g. ``distributed_train_total``, ``train``)."""
    for record in read_jsonl(path):
        if record.get("event") == event:
            return record
    return None


def read_event_seconds(path: Path, event: str = "distributed_train_total") -> Optional[float]:
    """``elapsed_sec`` of a ``timing.jsonl`` event, None if absent."""
    record = read_timing_event(path, event)
    if record is None or "elapsed_sec" not in record:
        return None
    try:
        return float(record["elapsed_sec"])
    except (TypeError, ValueError):
        return None


def read_ply_vertex_count(path: Path) -> Optional[int]:
    """``element vertex N`` from a PLY header without loading the file; None if unreadable."""
    try:
        with open(path, "rb") as f:
            for raw in f:
                line = raw.decode("ascii", errors="ignore").strip()
                if line.startswith("element vertex"):
                    return int(line.split()[-1])
                if line == "end_header":
                    break
    except (OSError, ValueError):
        pass
    return None


def count_gaussians(run_dir: Path) -> Optional[int]:
    """Gaussians in a run: ``export_last.ply`` at the root (full run) or summed over ``domain_*/`` (split run)."""
    run_dir = Path(run_dir)
    root_ply = run_dir / "export_last.ply"
    if root_ply.exists():
        return read_ply_vertex_count(root_ply)
    total, found = 0, False
    for domain_dir in sorted(run_dir.glob("domain_*")):
        ply = domain_dir / "export_last.ply"
        if ply.exists():
            n = read_ply_vertex_count(ply)
            if n is not None:
                total += n
                found = True
    return total if found else None


def read_composited_metrics(split_run_dir: Path) -> dict:
    """Composited quality of a split run: ``domain_0/phase2-metrics.json``.

    (``phase2-metrics.json`` is the IceT-composited render evaluation, written next to domain_0.) Falls back
    to ``domain_0/phase1-metrics.json`` when no phase2 file has a PSNR. Returns a dict with ``mean_psnr``,
    ``mean_ssim``, ``mean_lpips`` (values None when missing).
    """
    metrics: dict = {}
    for fname in ("phase2-metrics.json", "phase1-metrics.json"):
        path = Path(split_run_dir) / "domain_0" / fname
        if path.exists():
            metrics = read_json(path) or {}
            if metrics.get("mean_psnr") is not None:
                break
    return {k: metrics.get(k) for k in ("mean_psnr", "mean_ssim", "mean_lpips")}


def read_psnr(split_run_dir: Path) -> Optional[float]:
    """Composited PSNR of a split run (see :func:`read_composited_metrics`)."""
    value = read_composited_metrics(split_run_dir)["mean_psnr"]
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def read_metrics_csv_raw(path: Path) -> list[dict]:
    """Rows of ``composited_metrics.csv`` / ``interval_metrics.csv`` as written (strings)."""
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_metrics_csv(path: Path, missing: Optional[float] = 0.0) -> list[dict]:
    """Typed rows (``step`` int, the rest float) of an interval/composited metrics CSV, sorted by step.

    ``ssim`` / ``lpips`` are ``missing`` when the column is absent (0.0, as analyze_early_stopping.py always did;
    the plotting package passes None and draws no figure for that metric). Raises KeyError/ValueError on a
    malformed file (missing step/wall_time_sec/psnr column, non-numeric cell).
    """
    records = []
    for row in read_metrics_csv_raw(path):
        records.append({
            "step": int(row["step"]),
            "wall_time_sec": float(row["wall_time_sec"]),
            "psnr": float(row["psnr"]),
            "ssim": float(row["ssim"]) if "ssim" in row else missing,
            "lpips": float(row["lpips"]) if "lpips" in row else missing,
        })
    records.sort(key=lambda r: r["step"])
    return records


# --------------------------------------------------------------------------------------------------
# Early-stopping simulation
# --------------------------------------------------------------------------------------------------


def simulate_early_stopping(
    records: Sequence[dict],
    patience: int,
    metric: str = "psnr",
    mode: str = "max",
    min_delta: float = 0.0,
) -> tuple[Optional[int], float, float, Optional[int]]:
    """Replay patience-based early stopping on checkpoint records (sorted by step).

    Training "stops" at the first checkpoint where ``patience`` consecutive checks failed to improve on the
    best value by more than ``min_delta``; if that never happens, at the last checkpoint.

    Returns ``(stop_step, best_value, stop_wall_time_sec, best_step)`` (``(0, 0.0, 0.0, None)`` for no records).
    """
    if not records:
        return (0, 0.0, 0.0, None)
    best_value = best_step = None
    bad_count = 0
    stop = None
    for rec in records:
        value = rec[metric]
        if best_value is None:
            improved = True
        elif mode == "max":
            improved = value > best_value + min_delta
        else:
            improved = value < best_value - min_delta
        if improved:
            best_value, best_step, bad_count = value, rec["step"], 0
        else:
            bad_count += 1
        if bad_count >= patience:
            stop = rec
            break
    if stop is None:
        stop = records[-1]
    return (stop["step"], best_value or 0.0, stop["wall_time_sec"], best_step)


def first_reaching(records: Sequence[dict], threshold: float, metric: str = "psnr") -> tuple[Optional[float], Optional[float]]:
    """``(wall_time_sec, value)`` of the first checkpoint with ``metric >= threshold``; ``(None, None)`` if none."""
    for rec in records:
        if rec[metric] >= threshold:
            return rec["wall_time_sec"], rec[metric]
    return None, None
