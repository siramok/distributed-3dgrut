"""Data classes describing the training runs the plots are built from."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ----------------------------------------------------------------------------------------------
# Per-run measurements
# ----------------------------------------------------------------------------------------------


@dataclass
class TensorBoardData:
    """Scalar series of one TensorBoard tag, merged over all event files of a run directory."""

    steps: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    wall_times: list[float] = field(default_factory=list)  # Unix timestamps


@dataclass
class IntervalMetricsData:
    """Rows of ``interval_metrics.csv`` (full runs) or ``composited_metrics.csv`` (split runs)."""

    steps: list[int] = field(default_factory=list)
    wall_times: list[float] = field(default_factory=list)  # elapsed seconds since the start of training
    psnr: list[float] = field(default_factory=list)
    ssim: list[float] = field(default_factory=list)
    lpips: list[float] = field(default_factory=list)

    def has_data(self) -> bool:
        return len(self.steps) > 0

    def series(self, metric: str, x: str) -> tuple[np.ndarray, np.ndarray]:
        """``(x, metric)`` arrays; ``metric`` is psnr/ssim/lpips, ``x`` is "iterations" or "time"."""
        xs = self.steps if x == "iterations" else self.wall_times
        return np.array(xs), np.array(getattr(self, metric))

    def records(self) -> list[dict]:
        """Rows as dicts, the format :func:`experiments.analysis.common.simulate_early_stopping` takes."""
        n = len(self.steps)
        ssim = self.ssim or [0.0] * n  # a metric missing from the CSV (empty list) reads as 0.0 here
        lpips = self.lpips or [0.0] * n
        return [
            {"step": s, "wall_time_sec": t, "psnr": p, "ssim": ss, "lpips": lp}
            for s, t, p, ss, lp in zip(self.steps, self.wall_times, self.psnr, ssim, lpips)
        ]


@dataclass
class TrainingMetrics:
    """Quality metrics from phase1-metrics.json (one model) or phase2-metrics.json (composited)."""

    mean_psnr: float = 0.0
    std_psnr: float = 0.0
    mean_ssim: float = 0.0
    mean_lpips: float = 0.0


@dataclass
class TimingData:
    """Timing information for a training run."""

    create_gt_sec: float = 0.0  # total GT creation time (ply + render)
    train_sec: float = 0.0
    render_sec: float = 0.0  # GT image rendering time
    ply_generation_sec: float = 0.0  # init-PLY generation time


@dataclass
class TrainingSpeedRecord:
    """One record of training_speed.jsonl (aggregated per validation interval)."""

    validation_step: int
    iter_per_sec: float
    num_gaussians_end: int
    num_densify_events: int
    num_prune_events: int
    total_gaussian_delta: int


@dataclass
class DensificationEvent:
    """One record of densification_events.jsonl."""

    step: int
    event_type: str  # "densify" or "prune"
    num_gaussians_after: int
    gaussian_delta: int


@dataclass
class DensificationData:
    """Densification tracking data for a training run."""

    training_speed: list[TrainingSpeedRecord] = field(default_factory=list)
    densification_events: list[DensificationEvent] = field(default_factory=list)

    def has_data(self) -> bool:
        return len(self.training_speed) >= 2 or len(self.densification_events) >= 2


# ----------------------------------------------------------------------------------------------
# Runs and experiments
# ----------------------------------------------------------------------------------------------


@dataclass
class DomainRun:
    """One domain of a split run."""

    domain_id: int
    path: Path
    timing: Optional[TimingData] = None
    tensorboard_data: dict[str, TensorBoardData] = field(default_factory=dict)
    densification_data: Optional[DensificationData] = None


@dataclass
class DatasetRun:
    """One run of a dataset: a full run (``domains`` empty) or a split run into ``num_domains`` domains."""

    dataset_name: str  # name without the -N domain count (e.g. "chameleon", "jht-T3")
    run_path: Path
    is_decomposed: bool
    num_domains: int = 1

    # Full run
    full_timing: Optional[TimingData] = None
    full_metrics: Optional[TrainingMetrics] = None
    full_tensorboard: dict[str, TensorBoardData] = field(default_factory=dict)
    full_render_fps: float = 0.0
    full_densification_data: Optional[DensificationData] = None
    full_interval_metrics: Optional[IntervalMetricsData] = None

    # Split run
    domains: list[DomainRun] = field(default_factory=list)
    distributed_train_sec: float = 0.0  # distributed_train_total of the top-level timing.jsonl
    decomposed_gt_sec: float = 0.0  # max GT time over the domains (from the data dir)
    decomposed_ply_sec: float = 0.0  # max PLY generation time over the domains
    decomposed_render_sec: float = 0.0  # max GT render time over the domains
    decomposed_render_fps: float = 0.0  # composited render FPS (phase2)
    composited_metrics: Optional[TrainingMetrics] = None  # domain_0/phase2-metrics.json
    composited_interval_metrics: Optional[IntervalMetricsData] = None

    @property
    def label(self) -> str:
        return f"{self.num_domains} domains" if self.is_decomposed else "Full"

    @property
    def sort_key(self) -> tuple[bool, int]:
        """Full runs first, then by domain count."""
        return (self.is_decomposed, self.num_domains)

    @property
    def train_sec(self) -> Optional[float]:
        """Training time; None for a full run without timing data."""
        if self.is_decomposed:
            return self.distributed_train_sec
        return self.full_timing.train_sec if self.full_timing else None

    @property
    def metrics(self) -> Optional[TrainingMetrics]:
        return self.composited_metrics if self.is_decomposed else self.full_metrics

    @property
    def render_fps(self) -> float:
        return self.decomposed_render_fps if self.is_decomposed else self.full_render_fps

    @property
    def interval_metrics(self) -> Optional[IntervalMetricsData]:
        return self.composited_interval_metrics if self.is_decomposed else self.full_interval_metrics


@dataclass
class Experiment:
    """One experiment folder (e.g. ``strategy-gs-es-on-random-ws-4-nodes``)."""

    name: str
    path: Path
    init_ply: str = "random"  # init-PLY variant of the experiment (selects the per-variant PLY timing)
    dataset_runs: dict[str, list[DatasetRun]] = field(default_factory=dict)  # dataset name -> runs

    def sorted_runs(self, dataset_name: str) -> list[DatasetRun]:
        return sorted(self.dataset_runs.get(dataset_name, []), key=lambda r: r.sort_key)


@dataclass
class TimestepRun:
    """One timestep of a time series (e.g. jht-T0)."""

    timestep: int
    dataset_name: str  # including the timestep, e.g. "jht-T0"
    base_name: str  # without the timestep, e.g. "jht"
    dataset_run: Optional[DatasetRun] = None
    warm_start_ply: Optional[str] = None  # warm-start PLY recorded in .training_complete, if any


@dataclass
class TimeSeriesGroup:
    """A complete time series at one decomposition level (e.g. jht, or jht-4 for 4 domains)."""

    base_name: str
    timesteps: list[TimestepRun] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------
# Grendel-GS baseline
# ----------------------------------------------------------------------------------------------


@dataclass
class GrendelDatasetRun:
    """One Grendel-GS dataset run (full: num_domains = 1, decomposed: num_domains > 1)."""

    dataset_name: str  # without the -N suffix
    run_path: Path
    is_decomposed: bool
    num_domains: int = 1
    train_sec: float = 0.0
    mean_psnr: float = 0.0
    mean_ssim: float = 0.0
    mean_lpips: float = 0.0


@dataclass
class GrendelExperiment:
    """A Grendel-GS / RetinaGS experiment folder (e.g. grendel-gs-1-nodes).

    ``method`` is 'grendel-gs' (data-parallel), 'scivis-gs-allgpu' (Grendel with domain decomposition)
    or 'retinags' (model-parallel).
    """

    name: str
    path: Path
    method: str = "grendel-gs"
    dataset_runs: dict[str, list[GrendelDatasetRun]] = field(default_factory=dict)
