"""Loading of run directories: metric files, timing, densification logs, TensorBoard scalars."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.analysis import common
from experiments.plotting.model import (
    DatasetRun,
    DensificationData,
    DensificationEvent,
    DomainRun,
    Experiment,
    GrendelDatasetRun,
    GrendelExperiment,
    IntervalMetricsData,
    TensorBoardData,
    TimingData,
    TrainingMetrics,
    TrainingSpeedRecord,
)

# Scalar tags the plots read (the final Gaussian count of the summary table).
TB_TAGS = ("num_particles/train",)

# TensorBoard keeps `size_guidance[kind]` events of each kind; 0 means "keep all". Scalars are kept in full,
# the other kinds are limited to one event so that images/histograms/tensors are effectively not loaded.
_TB_SIZE_GUIDANCE = {
    "scalars": 0,
    "images": 1,
    "audio": 1,
    "histograms": 1,
    "compressedHistograms": 1,
    "tensors": 1,
}


# ----------------------------------------------------------------------------------------------
# Single files
# ----------------------------------------------------------------------------------------------


def load_interval_metrics_csv(path: Path) -> Optional[IntervalMetricsData]:
    """Load ``interval_metrics.csv`` / ``composited_metrics.csv``; None if missing, empty or malformed."""
    if not path.exists():
        return None
    try:
        records = common.read_metrics_csv(path, missing=None)
    except (KeyError, ValueError) as e:
        print(f"Warning: Error parsing {path}: {e}")
        return None

    def column(key):  # empty when the CSV has no such column: no curve / figure for that metric
        values = [r[key] for r in records]
        return [] if any(v is None for v in values) else values

    data = IntervalMetricsData(
        steps=[r["step"] for r in records],
        wall_times=[r["wall_time_sec"] for r in records],
        psnr=[r["psnr"] for r in records],
        ssim=column("ssim"),
        lpips=column("lpips"),
    )
    return data if data.has_data() else None


def parse_metrics_json(data: Optional[dict]) -> Optional[TrainingMetrics]:
    """Parse a metrics JSON dict into TrainingMetrics."""
    if data is None:
        return None
    return TrainingMetrics(
        mean_psnr=data.get("mean_psnr", 0.0),
        std_psnr=data.get("std_psnr", 0.0),
        mean_ssim=data.get("mean_ssim", 0.0),
        mean_lpips=data.get("mean_lpips", 0.0),
    )


def extract_densification_data(run_path: Path) -> Optional[DensificationData]:
    """Densification tracking data from training_speed.jsonl and densification_events.jsonl (None if too sparse)."""
    data = DensificationData()
    for r in common.read_jsonl(run_path / "training_speed.jsonl"):
        data.training_speed.append(TrainingSpeedRecord(
            validation_step=r.get("validation_step", 0),
            iter_per_sec=r.get("iter_per_sec", 0.0),
            num_gaussians_end=r.get("num_gaussians_end", 0),
            num_densify_events=r.get("num_densify_events", 0),
            num_prune_events=r.get("num_prune_events", 0),
            total_gaussian_delta=r.get("total_gaussian_delta", 0),
        ))
    for r in common.read_jsonl(run_path / "densification_events.jsonl"):
        data.densification_events.append(DensificationEvent(
            step=r.get("step", 0),
            event_type=r.get("event_type", ""),
            num_gaussians_after=r.get("num_gaussians_after", 0),
            gaussian_delta=r.get("gaussian_delta", 0),
        ))
    data.densification_events.sort(key=lambda e: e.step)
    return data if data.has_data() else None


# ----------------------------------------------------------------------------------------------
# TensorBoard
# ----------------------------------------------------------------------------------------------


class _Progress:
    """Thread-safe "n/total" counter printed on one line."""

    def __init__(self, label: str, total: int):
        self.label, self.total, self.count = label, total, 0
        self._lock = threading.Lock()

    def step(self) -> None:
        with self._lock:
            self.count += 1
            print(f"\r{self.label}: {self.count}/{self.total}", end="", flush=True)
            if self.count == self.total:
                print()


def extract_tensorboard_data(event_dir: Path, tags: tuple[str, ...] = TB_TAGS) -> dict[str, TensorBoardData]:
    """Scalar series of ``tags`` from the NEWEST ``events.out.tfevents.*`` file in ``event_dir``.

    Run folders have no timestamp, so a repeated run writes a second event file next to the one of an earlier
    attempt; only the newest file (largest name: the creation timestamp follows ``events.out.tfevents.``) is
    read, as plot_experiments.py did, so a stale attempt cannot leak into the final values.
    """
    event_files = sorted(event_dir.glob("events.out.tfevents.*"), key=lambda f: f.name, reverse=True)
    if not event_files:
        return {}
    result = {}
    try:
        ea = EventAccumulator(str(event_files[0]), size_guidance=_TB_SIZE_GUIDANCE)
        ea.Reload()
        available = ea.Tags().get("scalars", [])
        for tag in tags:
            if tag in available:
                events = ea.Scalars(tag)
                result[tag] = TensorBoardData(
                    steps=[e.step for e in events],
                    values=[e.value for e in events],
                    wall_times=[e.wall_time for e in events],
                )
    except Exception as e:  # corrupt/truncated event file
        print(f"\nWarning: Failed to load tensorboard data from {event_dir}: {e}")
    return result


# ----------------------------------------------------------------------------------------------
# In-situ-3DGRUT runs
# ----------------------------------------------------------------------------------------------


def _ply_seconds(ply_timing: Optional[dict], gt_timing: Optional[dict], init_ply: str) -> Optional[float]:
    """Init-PLY generation time: the variant's time, else the total from ply_timing.json, else gt_timing.json."""
    per_variant = {}
    if ply_timing and "ply_per_variant_sec" in ply_timing:
        per_variant = ply_timing["ply_per_variant_sec"]
    elif gt_timing and "ply_per_variant_sec" in gt_timing:
        per_variant = gt_timing["ply_per_variant_sec"]
    if init_ply in per_variant:
        return per_variant[init_ply]
    if ply_timing and "ply_generation_sec" in ply_timing:
        return ply_timing["ply_generation_sec"]
    if gt_timing and "ply_generation_sec" in gt_timing:
        return gt_timing["ply_generation_sec"]
    return None


def _first_fps(render_json: dict, keys: tuple[str, ...]) -> Optional[float]:
    """Value of the first present FPS key of a render-timing JSON, None if none is present."""
    for key in keys:
        if render_json.get(key) is not None:
            return render_json[key]
    return None


def extract_full_dataset_run(run_path: Path, dataset_name: str, data_dir: Path, init_ply: str = "random",
                             skip_tensorboard: bool = False) -> DatasetRun:
    """Load a full (non-split) run. ``skip_tensorboard``: TensorBoard data is loaded later, in parallel."""
    run = DatasetRun(dataset_name=dataset_name, run_path=run_path, is_decomposed=False, num_domains=1)

    timing_json = common.read_json(run_path / "phase1-full-timing.json")
    if timing_json:
        run.full_timing = TimingData(
            create_gt_sec=timing_json.get("full_create_gt_sec", 0.0),
            train_sec=timing_json.get("full_train_sec", 0.0),
        )

    # GT / PLY timing of the dataset (data directory)
    gt_timing = common.read_json(data_dir / dataset_name / "gt_timing.json")
    ply_timing = common.read_json(data_dir / dataset_name / "ply_timing.json")
    if gt_timing or ply_timing:
        if run.full_timing is None:
            run.full_timing = TimingData()
        run.full_timing.ply_generation_sec = _ply_seconds(ply_timing, gt_timing, init_ply) or 0.0
        if gt_timing:
            run.full_timing.render_sec = gt_timing.get("render_sec", 0.0)
            if run.full_timing.create_gt_sec == 0.0:  # not set by phase1-full-timing.json
                run.full_timing.create_gt_sec = gt_timing.get("create_gt_sec", 0.0)

    # pure_render_fps (model inference only) is preferred over render_fps
    render_json = common.read_json(run_path / "phase1-render-timing.json")
    if render_json:
        fps = _first_fps(render_json, ("pure_render_fps", "render_fps"))
        if fps is None and render_json.get("render_elapsed_sec", 0) > 0 and render_json.get("num_frames", 0) > 0:
            fps = render_json["num_frames"] / render_json["render_elapsed_sec"]
        run.full_render_fps = fps or 0.0

    run.full_metrics = parse_metrics_json(common.read_json(run_path / "phase1-metrics.json"))
    if not skip_tensorboard:
        run.full_tensorboard = extract_tensorboard_data(run_path)
    run.full_densification_data = extract_densification_data(run_path)
    run.full_interval_metrics = load_interval_metrics_csv(run_path / "interval_metrics.csv")
    return run


def extract_decomposed_dataset_run(run_path: Path, dataset_name: str, num_domains: int, data_dir: Path,
                                   init_ply: str = "random", skip_tensorboard: bool = False) -> DatasetRun:
    """Load a split run (``dataset_name`` without the -N suffix). Per-domain GT/PLY times are maxima over domains."""
    run = DatasetRun(dataset_name=dataset_name, run_path=run_path, is_decomposed=True, num_domains=num_domains)

    total = common.read_timing_event(run_path / "timing.jsonl", "distributed_train_total")
    if total:
        run.distributed_train_sec = total.get("elapsed_sec", 0.0)

    # GT creation / PLY / render time from the data directory (max across domains)
    gt_times, ply_times, render_times = [], [], []
    for domain_id in range(num_domains):
        domain_data_dir = data_dir / f"{dataset_name}-{num_domains}" / f"domain_{domain_id}"
        gt_timing = common.read_json(domain_data_dir / "gt_timing.json")
        ply_timing = common.read_json(domain_data_dir / "ply_timing.json")
        if gt_timing:
            if "create_gt_sec" in gt_timing:
                gt_times.append(gt_timing["create_gt_sec"])
            if "render_sec" in gt_timing:
                render_times.append(gt_timing["render_sec"])
        ply_sec = _ply_seconds(ply_timing, gt_timing, init_ply)
        if ply_sec is not None:
            ply_times.append(ply_sec)
    run.decomposed_gt_sec = max(gt_times, default=0.0)
    run.decomposed_ply_sec = max(ply_times, default=0.0)
    run.decomposed_render_sec = max(render_times, default=0.0)

    for domain_id in range(num_domains):
        domain_path = run_path / f"domain_{domain_id}"
        if not domain_path.exists():
            continue
        domain = DomainRun(domain_id=domain_id, path=domain_path)

        train = common.read_timing_event(domain_path / "timing.jsonl", "train")
        if train:
            domain.timing = TimingData(train_sec=train.get("elapsed_sec", 0.0))

        if domain_id == 0:
            # phase2 = IceT-composited evaluation, stored next to domain_0
            run.composited_metrics = parse_metrics_json(common.read_json(domain_path / "phase2-metrics.json"))
            run.composited_interval_metrics = load_interval_metrics_csv(run_path / "composited_metrics.csv")

            render_json = common.read_json(domain_path / "phase2-render-timing.json")
            if render_json:
                fps = _first_fps(render_json, ("composite_fps", "render_fps"))
                if fps is None and render_json.get("render_elapsed_sec", 0) > 0:
                    num_frames = render_json.get("num_frames") or render_json.get("composite_frames", 0)
                    if num_frames > 0:
                        fps = num_frames / render_json["render_elapsed_sec"]
                run.decomposed_render_fps = fps or 0.0

        if not skip_tensorboard:
            domain.tensorboard_data = extract_tensorboard_data(domain_path)
        domain.densification_data = extract_densification_data(domain_path)
        run.domains.append(domain)
    return run


def discover_experiments(runs_dir: Path, data_dir: Path, num_workers: int = 8) -> list[Experiment]:
    """Load every experiment folder of ``runs_dir`` (and its dataset runs); TensorBoard data in parallel."""
    experiments: list[Experiment] = []
    if not runs_dir.exists():
        print(f"Warning: Runs directory {runs_dir} does not exist")
        return experiments

    print("Phase 1: Discovering experiments and loading metadata...")
    tb_paths: list[tuple[str, Path]] = []  # (key, directory with event files)

    for exp_path in sorted(runs_dir.iterdir()):
        if not exp_path.is_dir():
            continue
        parsed = common.parse_experiment_name(exp_path.name)
        experiment = Experiment(name=exp_path.name, path=exp_path, init_ply=parsed.init_ply if parsed else "random")

        for dataset_path in sorted(exp_path.iterdir()):
            if not dataset_path.is_dir():
                continue
            ds = common.parse_dataset_name(dataset_path.name)
            runs = experiment.dataset_runs.setdefault(ds.name, [])
            if ds.is_split:
                run = extract_decomposed_dataset_run(dataset_path, ds.name, ds.num_domains, data_dir,
                                                     experiment.init_ply, skip_tensorboard=True)
                tb_paths += [(f"{experiment.name}:{ds.name}:{ds.num_domains}:domain_{d.domain_id}", d.path)
                             for d in run.domains]
            else:
                run = extract_full_dataset_run(dataset_path, ds.name, data_dir, experiment.init_ply,
                                               skip_tensorboard=True)
                tb_paths.append((f"{experiment.name}:{ds.name}:full", run.run_path))
            runs.append(run)

        if experiment.dataset_runs:
            experiments.append(experiment)

    if tb_paths:
        print(f"Phase 2: Loading TensorBoard data from {len(tb_paths)} directories ({num_workers} workers)...")
        progress = _Progress("Loading TensorBoard data", len(tb_paths))

        def load(item):
            key, event_dir = item
            data = extract_tensorboard_data(event_dir)
            progress.step()
            return key, data

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(load, item) for item in tb_paths]
            tb_results = dict(f.result() for f in as_completed(futures))

        for experiment in experiments:
            for name, runs in experiment.dataset_runs.items():
                for run in runs:
                    if run.is_decomposed:
                        for domain in run.domains:
                            key = f"{experiment.name}:{name}:{run.num_domains}:domain_{domain.domain_id}"
                            domain.tensorboard_data = tb_results.get(key, {})
                    else:
                        run.full_tensorboard = tb_results.get(f"{experiment.name}:{name}:full", {})
    return experiments


# ----------------------------------------------------------------------------------------------
# Grendel-GS runs
# ----------------------------------------------------------------------------------------------


def _find_grendel_test_output_dir(run_path: Path) -> Optional[Path]:
    """``test/ours_<iteration>`` directory with the highest iteration."""
    ours_dirs = list((run_path / "test").glob("ours_*")) if (run_path / "test").exists() else []
    if not ours_dirs:
        return None
    return max(ours_dirs, key=lambda d: int(d.name.split("_")[1]) if d.name.split("_")[1].isdigit() else 0)


def extract_grendel_dataset_run(run_path: Path, dataset_name: str, is_decomposed: bool, num_domains: int) -> GrendelDatasetRun:
    """Load one Grendel-GS dataset run (timing.json plus test/ours_*/phase1-metrics.json)."""
    run = GrendelDatasetRun(dataset_name=dataset_name, run_path=run_path, is_decomposed=is_decomposed,
                            num_domains=num_domains)
    timing_json = common.read_json(run_path / "timing.json")
    if timing_json:
        run.train_sec = timing_json.get("train_sec", 0.0)
    test_output_dir = _find_grendel_test_output_dir(run_path)
    if test_output_dir:
        metrics_json = common.read_json(test_output_dir / "phase1-metrics.json")
        if metrics_json:
            run.mean_psnr = metrics_json.get("mean_psnr", 0.0)
            run.mean_ssim = metrics_json.get("mean_ssim", 0.0)
            run.mean_lpips = metrics_json.get("mean_lpips", 0.0)
    return run


def grendel_method_from_name(exp_name: str) -> str:
    """'scivis-gs-allgpu', 'retinags' or (default) 'grendel-gs' from the experiment folder name."""
    if exp_name.startswith("scivis-gs-allgpu"):
        return "scivis-gs-allgpu"
    if exp_name.startswith("retinags"):
        return "retinags"
    return "grendel-gs"


def discover_grendel_experiments(runs_dir: Path) -> list[GrendelExperiment]:
    """Load every Grendel-GS experiment folder of ``runs_dir``."""
    experiments: list[GrendelExperiment] = []
    if not runs_dir.exists():
        print(f"Warning: Grendel-GS runs directory {runs_dir} does not exist")
        return experiments
    for exp_path in sorted(runs_dir.iterdir()):
        if not exp_path.is_dir():
            continue
        experiment = GrendelExperiment(name=exp_path.name, path=exp_path, method=grendel_method_from_name(exp_path.name))
        for dataset_path in sorted(exp_path.iterdir()):
            if not dataset_path.is_dir():
                continue
            ds = common.parse_dataset_name(dataset_path.name)
            experiment.dataset_runs.setdefault(ds.name, []).append(
                extract_grendel_dataset_run(dataset_path, ds.name, ds.is_split, ds.num_domains))
        if experiment.dataset_runs:
            experiments.append(experiment)
    return experiments
