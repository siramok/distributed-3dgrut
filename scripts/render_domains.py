"""Render the trained domains of a decomposed dataset, one MPI rank per domain, IceT-composited when N > 1.

Usage:
    mpirun -np N python scripts/render_domains.py runs/<exp>/<name>-N --full-dataset data/<name> \
        --data-root data/<name>-N
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.launch import (
    abort_parallel_job,
    assign_gpu,
    discover_domains,
    format_hms,
    gpu_ids_from_env,
    init_mpi_if_launched,
    rank_log,
    run_mpi_main,
    torch_gpu_count,
)

COMM = None
RANK = 0
SIZE = 1
MPI_AVAILABLE = False
_ASSIGNED_GPU = 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Distributed domain-wise renderer for trained 3DGS models (PLY-based).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument("model_root", type=Path,
                    help="Folder containing domain_* subdirectories, each with export_last.ply")
    ap.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Root directory where per-domain render outputs will be written. If omitted, writes to <domain>/composited.",
    )
    ap.add_argument(
        "--full-dataset",
        type=str,
        default="",
        help="Path to full ground-truth dataset to use for camera views and GT images. Overrides checkpoint path.",
    )
    ap.add_argument("--no-save-gt", action="store_true", help="If set, do not save ground truth images during rendering.")
    ap.add_argument("--no-extra-metrics", action="store_true", help="If set, skip computing SSIM/LPIPS metrics.")
    ap.add_argument(
        "--data-root",
        type=str,
        default="",
        help="Decomposed data root (e.g. data/skull-2) whose domain_<i>/ hold the clipping bounds (bbox.json, else "
             "metadata.json core_bounds). Default: the training data path stored in each checkpoint. A domain "
             "without bounds is an error.",
    )

    return ap.parse_args()


def log(msg: str) -> None:
    rank_log(msg, RANK, SIZE, _ASSIGNED_GPU)


def find_export_ply(domain_dir: Path) -> Path:
    ply = domain_dir / "export_last.ply"
    if not ply.is_file():
        raise FileNotFoundError(f"Missing export_last.ply in {domain_dir}")
    return ply


def run_render_for_domain(
    domain_dir: Path,
    out_root: Optional[Path],
    full_dataset_path: Optional[str],
    save_gt: bool,
    compute_extra_metrics: bool,
    data_root: str = "",
    composite: bool = False,
) -> int:
    from threedgrut.render import Renderer

    try:
        ply_path = find_export_ply(domain_dir)
    except Exception as e:
        log(f"render {domain_dir.name}: failed to find export_last.ply: {e}")
        return 1

    out_dir = (out_root / domain_dir.name) if out_root is not None else (domain_dir / "composited")
    out_dir.mkdir(parents=True, exist_ok=True)

    ply_str = str(ply_path)
    out_dir_str = str(out_dir)
    path_str = full_dataset_path or ""

    log(f"render {domain_dir.name}: ply={ply_str} out_dir={out_dir_str} path={path_str or '<from-ckpt>'}")

    try:
        renderer = Renderer.from_ply(
            ply_path=ply_str,
            path=path_str,
            out_dir=out_dir_str,
            save_gt=save_gt,
            computes_extra_metrics=compute_extra_metrics,
            data_root=data_root,
        )
        renderer.render_all(composite=composite)
    except Exception as e:
        log(f"render {domain_dir.name}: failed during rendering: {e}")
        return 1

    log(f"render {domain_dir.name}: done")
    return 0


def main(args: argparse.Namespace) -> int:
    """Main entry point for distributed rendering."""
    global COMM, RANK, SIZE, MPI_AVAILABLE, _ASSIGNED_GPU

    model_root = args.model_root.resolve()
    out_root = args.out_root.resolve() if args.out_root else None
    if out_root is not None:
        out_root.mkdir(parents=True, exist_ok=True)

    full_dataset_path = args.full_dataset or None
    data_root = args.data_root or ""
    save_gt = not args.no_save_gt
    compute_extra_metrics = not args.no_extra_metrics

    COMM, RANK, SIZE, MPI_AVAILABLE = init_mpi_if_launched()

    # GPU ids in reverse order (rank 0 gets the last GPU); pin this rank to its GPU
    gpus = gpu_ids_from_env(lambda: torch_gpu_count(max(1, SIZE)))
    _ASSIGNED_GPU = assign_gpu(RANK, gpus)

    if RANK == 0:
        try:
            domains = discover_domains(model_root)
        except Exception as e:
            print(f"[rank 00] {e}", file=sys.stderr, flush=True)
            domains = []
    else:
        domains = []

    if MPI_AVAILABLE and COMM is not None:
        domains = COMM.bcast(domains, root=0)

    if not domains:
        if RANK == 0:
            print("[summary:render] no domains to render", flush=True)
        return 1

    if SIZE > 1 and len(domains) != SIZE:
        # Compositing needs exactly one domain per rank (every rank joins every composite)
        if RANK == 0:
            print(f"[error] {len(domains)} domains but {SIZE} MPI ranks: run one rank per domain", flush=True)
        return 1

    my_domains = [d for i, d in enumerate(domains) if i % SIZE == RANK]
    log(f"assigned {len(my_domains)} domains: {[d.name for d in my_domains]}")

    local_failures = 0
    for d in my_domains:
        rc = run_render_for_domain(
            domain_dir=d,
            out_root=out_root,
            full_dataset_path=full_dataset_path,
            save_gt=save_gt,
            compute_extra_metrics=compute_extra_metrics,
            data_root=data_root,
            composite=MPI_AVAILABLE and SIZE > 1,
        )
        if rc != 0:
            # With several ranks the others are (or will be) waiting in the per-view composite collectives
            # (composite_order allgather, IceT) for this rank: abort the job instead of hanging.
            abort_parallel_job(f"[rank {RANK:02d}] render {d.name} failed; aborting the job")
            local_failures += 1

    if MPI_AVAILABLE and COMM is not None:
        from mpi4py import MPI  # type: ignore
        total_failures = COMM.allreduce(local_failures, op=MPI.SUM)
        COMM.Barrier()
    else:
        total_failures = local_failures

    if RANK == 0:
        ok = len(domains) - total_failures
        print(
            f"[summary:render] total domains: {len(domains)} | succeeded: {ok} | failed: {total_failures}",
            flush=True,
        )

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
        print(f"[summary:time] elapsed: {format_hms(elapsed)} (hh:mm:ss)", flush=True)
    return 0


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(cli)
