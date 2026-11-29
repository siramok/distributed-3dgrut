"""
experiments/benchmarks/benchmark_render.py - Performance benchmarking for 3DGS rendering.

Unlike scripts/render_domains.py which focuses on quality metrics (PSNR/SSIM/LPIPS),
this script measures raw rendering throughput with:

  - A configurable warmup period to reach GPU steady-state before recording
  - Many render frames (cycling available views) for stable FPS estimates
  - Per-frame latency percentiles (p50, p90, p99)
  - IceT compositing timing for distributed (MPI) mode

Single-process usage (full dataset or merged PLY):
  python experiments/benchmarks/benchmark_render.py \\
      --ply runs/exp/skull/export_last.ply \\
      --checkpoint runs/exp/skull/ckpt_last.pt \\
      --full-dataset data/skull \\
      --warmup-frames 50 --num-frames 500 \\
      --out-dir runs/exp/skull

Distributed usage (split dataset, one domain per MPI rank):
  mpiexec -n 4 experiments/polaris/set_gpu_per_rank.sh python experiments/benchmarks/benchmark_render.py \\
      --model-root runs/exp/skull-4 \\
      --full-dataset data/skull \\
      --data-root data/skull-4 \\
      --warmup-frames 50 --num-frames 500 \\
      --out-dir runs/exp/skull-4

Output (per domain, and aggregated on rank 0):
  benchmark-results.json  - FPS, latency percentiles, config
"""

import argparse
import json
import os
import sys
import time
from itertools import cycle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.compositing import CompositeOrder, RGBAStager, gather_domain_boxes, icet_composite
from insitu.launch import (
    abort_parallel_job,
    assign_gpu,
    discover_domains,
    gpu_ids_from_env,
    init_mpi_if_launched,
    rank_log,
    run_mpi_main,
    torch_gpu_count,
)

# ---------------------------------------------------------------------------
# MPI globals (populated in main)
# ---------------------------------------------------------------------------
COMM = None
RANK = 0
SIZE = 1
MPI_AVAILABLE = False
_ASSIGNED_GPU = 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Throughput benchmark for trained 3DGS models (PLY-based).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Input ---
    ap.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Folder containing domain_* subdirectories, each with export_last.ply. "
             "Use this for distributed (MPI) benchmarks over a split dataset.",
    )
    ap.add_argument(
        "--ply",
        type=Path,
        default=None,
        help="Direct path to a single export_last.ply (single-process mode).",
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to ckpt_last.pt. "
             "When used without --ply, loads the full model from the checkpoint "
             "(single-process, full-dataset mode). "
             "When used with --ply, provides config/metadata only (PLY supplies Gaussians). "
             "If omitted with --ply, inferred from the PLY's parent directory.",
    )
    ap.add_argument(
        "--full-dataset",
        type=str,
        default="",
        help="Path to the full (non-decomposed) dataset. Used for camera views.",
    )
    ap.add_argument(
        "--data-root",
        type=str,
        default="",
        help="Path to the decomposed data root (e.g. data/skull-4) containing "
             "domain_*/bbox.json files. Required in distributed mode.",
    )

    # --- Benchmark parameters ---
    ap.add_argument(
        "--warmup-frames",
        type=int,
        default=50,
        help="Number of frames to render before timing begins (discarded).",
    )
    ap.add_argument(
        "--num-frames",
        type=int,
        default=500,
        help="Number of frames to time after warmup.",
    )
    ap.add_argument(
        "--no-compositing",
        action="store_true",
        help="Skip IceT compositing in MPI mode (benchmark local render only).",
    )

    # --- Output ---
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to write benchmark-results.json. "
             "Defaults to <model-root>/benchmark or <ply-parent>/benchmark.",
    )

    return ap.parse_args()


# ---------------------------------------------------------------------------
# Utilities (mirrors scripts/render_domains.py)
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    rank_log(msg, RANK, SIZE, _ASSIGNED_GPU)


def _summarize(times_sec: List[float]) -> Dict[str, Any]:
    """Return a dict of FPS/latency summary stats from a list of per-frame seconds."""
    arr = np.array(times_sec, dtype=np.float64)
    total_sec = float(arr.sum())
    n = len(arr)
    fps = float(n / total_sec) if total_sec > 0 else 0.0
    return {
        "num_frames": n,
        "total_benchmark_sec": total_sec,
        "fps": fps,
        "mean_ms": float(arr.mean() * 1000),
        "std_ms": float(arr.std() * 1000),
        "min_ms": float(arr.min() * 1000),
        "p50_ms": float(np.percentile(arr, 50) * 1000),
        "p90_ms": float(np.percentile(arr, 90) * 1000),
        "p99_ms": float(np.percentile(arr, 99) * 1000),
        "max_ms": float(arr.max() * 1000),
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_renderer(
    ply_path: Path,
    full_dataset_path: str,
    data_root: str,
    checkpoint_path: Optional[Path],
) -> Any:
    """Load a Renderer from a PLY file. Returns threedgrut.render.Renderer instance."""
    from threedgrut.render import Renderer

    out_dir = str(ply_path.parent / "_benchmark_tmp")
    os.makedirs(out_dir, exist_ok=True)

    return Renderer.from_ply(
        ply_path=str(ply_path),
        out_dir=out_dir,
        path=full_dataset_path or "",
        save_gt=False,
        checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
        computes_extra_metrics=False,
        data_root=data_root or "",
    )


def _load_renderer_from_checkpoint(
    checkpoint_path: Path,
    full_dataset_path: str,
) -> Any:
    """Load a Renderer directly from a checkpoint (full-dataset, no PLY)."""
    from threedgrut.render import Renderer

    out_dir = str(checkpoint_path.parent / "_benchmark_tmp")
    os.makedirs(out_dir, exist_ok=True)

    return Renderer.from_checkpoint(
        checkpoint_path=str(checkpoint_path),
        out_dir=out_dir,
        path=full_dataset_path or "",
        save_gt=False,
        computes_extra_metrics=False,
    )


# ---------------------------------------------------------------------------
# Benchmark loop helpers
# ---------------------------------------------------------------------------

def _run_warmup(renderer: Any, warmup_frames: int) -> None:
    """Render warmup_frames images, discarding results, ending with a CUDA sync."""
    frame_iter = cycle(renderer.dataloader)
    log(f"warming up ({warmup_frames} frames)...")
    with torch.no_grad():
        for _ in range(warmup_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)
            renderer.render_outputs(gpu_batch)
    torch.cuda.synchronize()
    log("warmup complete")


def _run_timed_local(renderer: Any, num_frames: int) -> List[float]:
    """
    Render num_frames images with CUDA-accurate per-frame timing.

    Views are cycled from the test dataloader. No images are saved and no
    quality metrics are computed — pure throughput measurement.

    Returns a list of per-frame wall-clock times in seconds.
    """
    frame_iter = cycle(renderer.dataloader)
    frame_times: List[float] = []

    with torch.no_grad():
        for i in range(num_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            renderer.render_outputs(gpu_batch)
            torch.cuda.synchronize()
            t1 = time.perf_counter()

            frame_times.append(t1 - t0)

            if (i + 1) % 100 == 0:
                recent = _summarize(frame_times[-100:])
                log(f"frame {i + 1}/{num_frames}  "
                    f"fps={recent['fps']:.1f}  "
                    f"p50={recent['p50_ms']:.1f}ms  "
                    f"p99={recent['p99_ms']:.1f}ms")

    return frame_times


def _run_timed_distributed(
    renderer: Any,
    num_frames: int,
    mpi_comm: Any,
    mpi_rank: int,
    mpi_size: int,
    skip_compositing: bool,
) -> Tuple[List[float], List[float], List[float]]:
    """
    Render num_frames images in distributed mode with optional IceT compositing.

    Before the timed loop this function:
      1. Precomputes the exact front-to-back composite order of every test view
         (CompositeOrder; the domain boxes are gathered once).
      2. Composites one real frame, which initializes the IceT context and allocates the
         reused pinned buffer (RGBAStager), so the first timed frame pays no setup cost.
    Per frame, only the rectangle of visible pixels is copied to the CPU and composited.

    Per-frame timing strategy:
      - "render time": local model inference only (CUDA-synced, per-rank)
      - "composite time": IceT compositing wall time (rank 0 only; 0 if skipped)
      - "frame time": barrier-synced wall clock from start of render to end of
                      composite (= max render across ranks + composite overhead)

    Returns:
      frame_times_sec:      per-frame end-to-end wall time (all ranks measure)
      render_times_sec:     per-frame local render time only (CUDA-synced, per-rank)
      composite_times_sec:  per-frame composite time (non-empty on rank 0 only)
    """
    num_views = len(renderer.dataset)
    domain_bbox = renderer.model.object_bbox

    # ------------------------------------------------------------------
    # Step 1: Precompute the exact front-to-back composite order of every view
    # (domain boxes gathered once; no collective per view or frame).
    # ------------------------------------------------------------------
    composite_orders: List[torch.Tensor] = []
    stager = RGBAStager()

    if not skip_compositing:
        orderer = CompositeOrder(gather_domain_boxes(mpi_comm, domain_bbox))
        if mpi_rank == 0:
            log(f"precomputing composite orders for {num_views} dataset views "
                f"({'exact' if orderer.exact else 'centroid distance: boxes not separable'})...")
        with torch.no_grad():
            for batch in renderer.dataloader:
                gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)
                composite_orders.append(orderer(gpu_batch.T_to_world[0, :3, 3]))

        # Step 2: Warm up IceT with a real frame: builds/loads the extension, triggers the lazy C++ context
        # initialization and allocates the stager's pinned buffer, so the first timed frame pays none of it.
        with torch.no_grad():
            sample_gpu = renderer.dataset.get_gpu_batch_with_intrinsics(next(iter(renderer.dataloader)))
            sample_out = renderer.render_outputs(sample_gpu)
            rgba_pinned, viewport = stager.stage(sample_out["pred_rgb_raw"], sample_out["pred_opacity_raw"])
        icet_composite(rgba_pinned, composite_orders[0], 0, viewport)
        mpi_comm.Barrier()
        if mpi_rank == 0:
            log("IceT context initialized; starting timed loop")

    frame_iter = cycle(renderer.dataloader)
    frame_times: List[float] = []
    render_times: List[float] = []
    composite_times: List[float] = []

    with torch.no_grad():
        for i in range(num_frames):
            batch = next(frame_iter)
            gpu_batch = renderer.dataset.get_gpu_batch_with_intrinsics(batch)

            # --- Barrier so all ranks start the frame together ---
            mpi_comm.Barrier()
            torch.cuda.synchronize()
            frame_t0 = time.perf_counter()

            outputs = renderer.render_outputs(gpu_batch)

            torch.cuda.synchronize()
            render_t1 = time.perf_counter()
            render_times.append(render_t1 - frame_t0)

            # --- Optional IceT compositing ---
            if not skip_compositing:
                # Use precomputed composite order — no per-frame allgather.
                order = composite_orders[i % num_views]

                # Copy the visible rectangle into the pinned buffer (synchronized before IceT reads it)
                rgba_pinned, viewport = stager.stage(outputs["pred_rgb_raw"], outputs["pred_opacity_raw"])

                comp_t0 = time.perf_counter()
                icet_composite(rgba_pinned, order, 0, viewport)
                comp_t1 = time.perf_counter()

                if mpi_rank == 0:
                    composite_times.append(comp_t1 - comp_t0)

            # --- Barrier so all ranks finish the frame together ---
            mpi_comm.Barrier()
            frame_t1 = time.perf_counter()
            frame_times.append(frame_t1 - frame_t0)

            if (i + 1) % 100 == 0 and mpi_rank == 0:
                recent_frame = _summarize(frame_times[-100:])
                recent_render = _summarize(render_times[-100:])
                log(f"frame {i + 1}/{num_frames}  "
                    f"fps={recent_frame['fps']:.1f}  "
                    f"render_p50={recent_render['p50_ms']:.1f}ms  "
                    f"frame_p50={recent_frame['p50_ms']:.1f}ms")

    return frame_times, render_times, composite_times


def _write_results(
    out_dir: Path,
    results: Dict[str, Any],
    filename: str = "benchmark-results.json",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    with path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[benchmark] wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# Single-process benchmark (--ply mode)
# ---------------------------------------------------------------------------

def benchmark_single(
    ply_path: Optional[Path],
    full_dataset_path: str,
    data_root: str,
    checkpoint_path: Optional[Path],
    warmup_frames: int,
    num_frames: int,
    out_dir: Optional[Path],
) -> int:
    """Benchmark a single model (PLY-based or checkpoint-based)."""
    if ply_path is not None:
        if not ply_path.is_file():
            print(f"[error] PLY not found: {ply_path}", file=sys.stderr)
            return 1
        print(f"[benchmark] Loading model from PLY: {ply_path}", flush=True)
        renderer = _load_renderer(ply_path, full_dataset_path, data_root, checkpoint_path)
        source_label = str(ply_path)
    elif checkpoint_path is not None:
        if not checkpoint_path.is_file():
            print(f"[error] Checkpoint not found: {checkpoint_path}", file=sys.stderr)
            return 1
        print(f"[benchmark] Loading model from checkpoint: {checkpoint_path}", flush=True)
        renderer = _load_renderer_from_checkpoint(checkpoint_path, full_dataset_path)
        source_label = str(checkpoint_path)
    else:
        print("[error] Either --ply or --checkpoint must be provided.", file=sys.stderr)
        return 1

    num_views = len(renderer.dataset)
    print(f"[benchmark] Dataset views available: {num_views}", flush=True)
    print(f"[benchmark] Warmup frames: {warmup_frames}  Benchmark frames: {num_frames}", flush=True)

    _run_warmup(renderer, warmup_frames)
    frame_times = _run_timed_local(renderer, num_frames)

    stats = _summarize(frame_times)
    results = {
        "mode": "single",
        "source": source_label,
        "full_dataset": full_dataset_path,
        "num_views_in_dataset": num_views,
        "warmup_frames": warmup_frames,
        **stats,
    }

    print(
        f"\n[benchmark] Results:\n"
        f"  FPS:       {stats['fps']:.2f}\n"
        f"  mean:      {stats['mean_ms']:.2f} ms\n"
        f"  p50:       {stats['p50_ms']:.2f} ms\n"
        f"  p90:       {stats['p90_ms']:.2f} ms\n"
        f"  p99:       {stats['p99_ms']:.2f} ms",
        flush=True,
    )

    if out_dir is None:
        parent = ply_path.parent if ply_path is not None else checkpoint_path.parent  # type: ignore[union-attr]
        out_dir = parent
    _write_results(out_dir, results)
    return 0


# ---------------------------------------------------------------------------
# Distributed benchmark (--model-root mode)
# ---------------------------------------------------------------------------

def benchmark_domain(
    domain_dir: Path,
    full_dataset_path: str,
    data_root: str,
    warmup_frames: int,
    num_frames: int,
    out_dir: Optional[Path],
    mpi_comm: Any,
    mpi_rank: int,
    mpi_size: int,
    skip_compositing: bool,
) -> int:
    # A failure here leaves the other ranks waiting in the barriers / composite collectives of the timed loop:
    # abort the job (abort_parallel_job returns only for a single rank).
    ply_path = domain_dir / "export_last.ply"
    if not ply_path.is_file():
        log(f"export_last.ply not found in {domain_dir}")
        abort_parallel_job(f"[rank {mpi_rank:02d}] export_last.ply not found in {domain_dir}; aborting the job")
        return 1

    log(f"loading model from {domain_dir.name}")
    try:
        renderer = _load_renderer(ply_path, full_dataset_path, data_root, checkpoint_path=None)
    except Exception as e:
        log(f"failed to load renderer for {domain_dir.name}: {e}")
        abort_parallel_job(f"[rank {mpi_rank:02d}] failed to load {domain_dir.name}; aborting the job")
        return 1

    num_views = len(renderer.dataset)
    if mpi_rank == 0:
        print(f"[benchmark] Dataset views: {num_views}  "
              f"Warmup: {warmup_frames}  Benchmark: {num_frames}", flush=True)

    _run_warmup(renderer, warmup_frames)

    frame_times, render_times, composite_times = _run_timed_distributed(
        renderer=renderer,
        num_frames=num_frames,
        mpi_comm=mpi_comm,
        mpi_rank=mpi_rank,
        mpi_size=mpi_size,
        skip_compositing=skip_compositing,
    )

    # Only rank 0 writes results (it has composite_times too)
    if mpi_rank == 0:
        frame_stats = _summarize(frame_times)
        render_stats = _summarize(render_times)

        results: Dict[str, Any] = {
            "mode": "distributed",
            "mpi_size": mpi_size,
            "model_root": str(domain_dir.parent),
            "full_dataset": full_dataset_path,
            "data_root": data_root,
            "num_views_in_dataset": num_views,
            "warmup_frames": warmup_frames,
            "compositing_enabled": not skip_compositing,
            # End-to-end frame timing (render + composite + barrier overhead)
            "frame": frame_stats,
            # Local render-only timing (CUDA-synced, does not include composite/barrier)
            "render": render_stats,
        }

        if not skip_compositing and composite_times:
            comp_stats = _summarize(composite_times)
            results["composite"] = comp_stats

        if out_dir is None:
            out_dir = domain_dir.parent

        print(
            f"\n[benchmark] End-to-end results ({mpi_size} ranks):\n"
            f"  FPS:        {frame_stats['fps']:.2f}\n"
            f"  frame mean: {frame_stats['mean_ms']:.2f} ms\n"
            f"  frame p50:  {frame_stats['p50_ms']:.2f} ms\n"
            f"  frame p90:  {frame_stats['p90_ms']:.2f} ms\n"
            f"  frame p99:  {frame_stats['p99_ms']:.2f} ms\n"
            f"  render mean:{render_stats['mean_ms']:.2f} ms  (local render only)",
            flush=True,
        )
        if not skip_compositing and composite_times:
            cs = results["composite"]
            print(
                f"  composite mean: {cs['mean_ms']:.2f} ms  "
                f"p99: {cs['p99_ms']:.2f} ms",
                flush=True,
            )

        _write_results(out_dir, results)

    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: argparse.Namespace) -> int:
    global COMM, RANK, SIZE, MPI_AVAILABLE, _ASSIGNED_GPU

    # --- MPI setup (mirrors scripts/render_domains.py) ---
    COMM, RANK, SIZE, MPI_AVAILABLE = init_mpi_if_launched()

    # --- GPU assignment ---
    _ASSIGNED_GPU = assign_gpu(RANK, gpu_ids_from_env(lambda: torch_gpu_count(max(1, SIZE))))

    # --- Validate args ---
    if args.ply is not None and args.model_root is not None:
        print("[error] Specify --ply OR --model-root, not both.", file=sys.stderr)
        return 1

    if args.ply is None and args.model_root is None and args.checkpoint is None:
        print(
            "[error] Specify --ply (PLY single-process), --checkpoint (checkpoint single-process), "
            "or --model-root (distributed).",
            file=sys.stderr,
        )
        return 1

    # --- Single-process mode (checkpoint-only, no PLY) ---
    if args.ply is None and args.model_root is None and args.checkpoint is not None:
        if MPI_AVAILABLE and SIZE > 1:
            print("[warn] --checkpoint mode is single-process; ignoring MPI context.", flush=True)
        return benchmark_single(
            ply_path=None,
            full_dataset_path=args.full_dataset,
            data_root=args.data_root,
            checkpoint_path=args.checkpoint.resolve(),
            warmup_frames=args.warmup_frames,
            num_frames=args.num_frames,
            out_dir=args.out_dir,
        )

    # --- Single-process mode (PLY) ---
    if args.ply is not None:
        if MPI_AVAILABLE and SIZE > 1:
            print("[warn] --ply mode is single-process; ignoring MPI context.", flush=True)
        return benchmark_single(
            ply_path=args.ply.resolve(),
            full_dataset_path=args.full_dataset,
            data_root=args.data_root,
            checkpoint_path=args.checkpoint.resolve() if args.checkpoint else None,
            warmup_frames=args.warmup_frames,
            num_frames=args.num_frames,
            out_dir=args.out_dir,
        )

    # --- Distributed mode (--model-root) ---
    model_root = args.model_root.resolve()

    # Discover domains on rank 0, then broadcast
    if RANK == 0:
        try:
            domains = discover_domains(model_root)
            print(f"[benchmark] Found {len(domains)} domains under {model_root}", flush=True)
        except Exception as exc:
            print(f"[error] {exc}", file=sys.stderr, flush=True)
            domains = []
    else:
        domains = []

    if MPI_AVAILABLE and COMM is not None:
        domains = COMM.bcast(domains, root=0)

    if not domains:
        print("[benchmark] No domains found; exiting.", flush=True)
        return 1

    if len(domains) != SIZE:
        if RANK == 0:
            print(
                f"[warn] {len(domains)} domains but {SIZE} MPI ranks. "
                f"Each rank will benchmark its assigned domain independently.",
                flush=True,
            )

    # Each rank handles its assigned domain (round-robin if mismatched)
    my_domains = [d for i, d in enumerate(domains) if i % SIZE == RANK]

    if not my_domains:
        log("no assigned domain; idle")  # still joins the failure allreduce below

    # For typical use, one domain per rank. If multiple assigned, benchmark
    # each sequentially. In MPI mode, all ranks must call benchmark_domain
    # together (for the barriers), so we benchmark domain by domain in lockstep.
    total_failures = 0

    # If there's a mismatch between domain count and rank count, we fall back
    # to single-process local timing for each domain (no distributed composite).
    use_distributed = MPI_AVAILABLE and SIZE > 1 and len(domains) == SIZE

    if use_distributed:
        # One domain per rank: benchmark together with IceT compositing
        assert len(my_domains) == 1
        rc = benchmark_domain(
            domain_dir=my_domains[0],
            full_dataset_path=args.full_dataset,
            data_root=args.data_root,
            warmup_frames=args.warmup_frames,
            num_frames=args.num_frames,
            out_dir=args.out_dir,
            mpi_comm=COMM,
            mpi_rank=RANK,
            mpi_size=SIZE,
            skip_compositing=args.no_compositing,
        )
        total_failures += rc
    else:
        # Fallback: each rank benchmarks its domains independently (no compositing)
        if RANK == 0 and MPI_AVAILABLE:
            print("[warn] Domain/rank count mismatch — running local-only benchmarks.", flush=True)
        for domain_dir in my_domains:
            rc = benchmark_single(
                ply_path=domain_dir / "export_last.ply",
                full_dataset_path=args.full_dataset,
                data_root=args.data_root,
                checkpoint_path=None,
                warmup_frames=args.warmup_frames,
                num_frames=args.num_frames,
                out_dir=(args.out_dir / domain_dir.name) if args.out_dir else None,
            )
            total_failures += rc

    if MPI_AVAILABLE and COMM is not None:
        from mpi4py import MPI  # type: ignore
        total_failures = COMM.allreduce(total_failures, op=MPI.SUM)
        COMM.Barrier()

    if RANK == 0:
        print(f"[benchmark] done. failures={total_failures}", flush=True)

    return 0 if total_failures == 0 else 1


def cli() -> int:
    args = parse_args()

    t0 = time.time()
    exit_code = main(args)
    if exit_code != 0:
        return exit_code  # exit_mpi aborts the job (no trailing collective)

    if MPI_AVAILABLE and COMM is not None:
        COMM.Barrier()

    t1 = time.time()
    if RANK == 0:
        elapsed = t1 - t0
        h = int(elapsed // 3600)
        m = int((elapsed % 3600) // 60)
        s = elapsed % 60
        print(f"[benchmark] total elapsed: {h:02d}:{m:02d}:{s:05.2f} (hh:mm:ss)", flush=True)
    return 0


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(cli)
