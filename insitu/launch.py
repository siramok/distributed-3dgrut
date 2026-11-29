"""Process launch helpers shared by the pipeline scripts: GPU selection, MPI start-up, domain
discovery, rank-prefixed logging and JSONL timing records.

Nothing here touches MPI or CUDA at import time; MPI is initialized only by the ``init_mpi*``
functions, which only the MPI scripts call (after argument parsing, so ``--help`` never starts MPI).
``init_mpi`` also arranges a clean ``MPI_Finalize`` at interpreter exit (``finalize_mpi``).
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from insitu.compositing import _MPI_LAUNCHER_ENV_KEYS, launched_under_mpi
from insitu.naming import domain_index

# ─────────────────────────────────────────────────────────────────────────────
# GPUs
# ─────────────────────────────────────────────────────────────────────────────


def torch_gpu_count(default: int) -> int:
    """``torch.cuda.device_count()``, or ``default`` if torch cannot be imported/queried."""
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return default


def torch_or_nvidia_smi_gpu_count(default: int) -> int:
    """``torch.cuda.device_count()``; if torch fails, the number of GPUs ``nvidia-smi`` lists; else ``default``."""
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        # Fallback: try nvidia-smi
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                indices = [x.strip() for x in result.stdout.strip().split("\n") if x.strip()]
                return len(indices)
        except Exception:
            pass
        return default


def gpu_ids_from_env(gpu_count: Callable[[], int]) -> List[int]:
    """GPU ids for round-robin rank assignment, in REVERSED order (rank 0 gets the last GPU).

    Read from ``DISTRIBUTED_GPUS``, else ``CUDA_VISIBLE_DEVICES`` (comma-separated, non-integer
    entries ignored); if neither yields an id, ``range(gpu_count())``.
    """
    spec = os.environ.get("DISTRIBUTED_GPUS") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    toks = [t.strip() for t in spec.split(",") if t.strip()]
    gpus: List[int] = []
    for t in toks:
        try:
            gpus.append(int(t))
        except ValueError:
            pass
    if not gpus:
        gpus = list(range(gpu_count()))
    return list(reversed(gpus))


def assign_gpu(rank: int, gpus: List[int], export: bool = True) -> int:
    """``gpus[rank % len(gpus)]``; with ``export`` also pins the process to it via CUDA_VISIBLE_DEVICES.

    Without any GPU (empty ``gpus``, e.g. ``CUDA_VISIBLE_DEVICES=""``) returns -1 and leaves the
    environment untouched.
    """
    if not gpus:
        return -1
    gpu = gpus[rank % len(gpus)]
    if export:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return gpu


# ─────────────────────────────────────────────────────────────────────────────
# MPI
# ─────────────────────────────────────────────────────────────────────────────


_FINALIZE_REGISTERED = False


def finalize_mpi() -> None:
    """``MPI_Finalize`` if MPI is initialized and not yet finalized (idempotent; registered by ``init_mpi``).

    Runs as an ``atexit`` handler, i.e. after the script's ``main`` returned or ``sys.exit`` was
    called on every rank, hence after the last collective (including every IceT composite: the IceT
    extension keeps its context/communicator in function-local statics that are plain handles, are
    never destroyed and make no MPI call after this point). Pending CUDA work is synchronized first.
    """
    try:
        from mpi4py import MPI
    except Exception:
        return
    if not MPI.Is_initialized() or MPI.Is_finalized():
        return
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        except Exception:
            pass
    sys.stdout.flush()
    sys.stderr.flush()
    MPI.Finalize()


def _abort_on_uncaught_exception(exc_type, exc, tb, _previous_hook=sys.excepthook) -> None:
    """Print the traceback, then ``MPI_Abort`` the job so the other ranks do not wait forever (in a
    collective or in ``MPI_Finalize``) for a rank that died."""
    _previous_hook(exc_type, exc, tb)
    try:
        from mpi4py import MPI

        if MPI.Is_initialized() and not MPI.Is_finalized() and MPI.COMM_WORLD.Get_size() > 1:
            sys.stderr.flush()
            MPI.COMM_WORLD.Abort(1)
    except Exception:
        pass


def _exit_status(code) -> int:
    """``sys.exit`` semantics: None -> 0, int -> int, anything else is printed and gives 1."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr, flush=True)
    return 1


def exit_mpi(code=0):
    """Exit an MPI entry point with ``code``.

    0: normal ``sys.exit(0)`` (``finalize_mpi`` runs at exit). Non-zero with more than one rank:
    ``MPI_Abort(code)`` on COMM_WORLD, because finalizing would block this rank in ``MPI_Finalize``
    while peers wait in a collective for it (the job then fails promptly with a non-zero status
    instead of hanging). Without MPI (or a single rank): plain ``sys.exit(code)``.
    """
    code = _exit_status(code)
    if code != 0:
        try:
            from mpi4py import MPI

            if MPI.Is_initialized() and not MPI.Is_finalized() and MPI.COMM_WORLD.Get_size() > 1:
                sys.stdout.flush()
                sys.stderr.flush()
                MPI.COMM_WORLD.Abort(code)
        except ImportError:
            pass
    sys.exit(code)


def abort_parallel_job(msg: str, code: int = 1) -> None:
    """A rank-local failure in a stage whose ranks meet in collectives (compositing, per-step allgathers): print
    ``msg`` and ``MPI_Abort`` the job if MPI runs with more than one rank, because the other ranks would otherwise
    hang in (or desynchronize) the next collective. Returns only without MPI or with a single rank, so that a
    single-process caller can count the failure and go on. MPI is never initialized here."""
    print(msg, file=sys.stderr, flush=True)
    mpi = sys.modules.get("mpi4py.MPI")  # imported (and initialized) only by the MPI paths
    if mpi is not None and mpi.Is_initialized() and not mpi.Is_finalized() and mpi.COMM_WORLD.Get_size() > 1:
        sys.stdout.flush()
        sys.stderr.flush()
        mpi.COMM_WORLD.Abort(code)


def run_mpi_main(main, *args, **kwargs):
    """Run an MPI script's ``main`` and leave through ``exit_mpi`` with its return value or the code
    of any ``SystemExit`` it raised (uncaught exceptions abort the job via the excepthook)."""
    try:
        code = main(*args, **kwargs)
    except SystemExit as exc:
        code = exc.code
    exit_mpi(code)


def init_mpi():
    """Initialize MPI (mpi4py) and return the ``MPI`` module.

    mpi4py's own exit-time finalization is disabled (``rc.finalize = False``) in favour of
    ``finalize_mpi``, registered once with ``atexit``, so every rank calls ``MPI_Finalize`` exactly
    once at a well-defined point and ``mpirun`` exits 0 on success. An uncaught exception on any
    rank aborts the whole job (``MPI_Abort``) instead of leaving the others hanging.
    """
    global _FINALIZE_REGISTERED
    import mpi4py

    mpi4py.rc.finalize = False
    from mpi4py import MPI

    if not _FINALIZE_REGISTERED:
        atexit.register(finalize_mpi)
        sys.excepthook = _abort_on_uncaught_exception
        _FINALIZE_REGISTERED = True
    return MPI


def init_mpi_if_launched() -> Tuple[Optional[object], int, int, bool]:
    """(comm, rank, size, True) with MPI_COMM_WORLD if the process was started by an MPI launcher
    (``launched_under_mpi``), else ``(None, 0, 1, False)`` (single process, MPI never touched).

    Under a launcher, a failure to import or initialize mpi4py raises RuntimeError: falling back to one
    process per rank would run N independent copies of the job, each writing the same outputs.
    """
    if not launched_under_mpi():
        return None, 0, 1, False
    try:
        MPI = init_mpi()
        comm = MPI.COMM_WORLD
        return comm, comm.Get_rank(), comm.Get_size(), True
    except Exception as exc:
        launcher_vars = ", ".join(k for k in _MPI_LAUNCHER_ENV_KEYS if os.environ.get(k))
        raise RuntimeError(
            f"started by an MPI launcher ({launcher_vars} set) but mpi4py failed to import or initialize MPI: "
            f"{exc}. Fix the MPI installation, or unset those variables to run a single process."
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# Domains
# ─────────────────────────────────────────────────────────────────────────────


def list_domain_dirs(root: Path) -> List[Path]:
    """``root/domain_<i>`` directories sorted by the integer ``i`` (domain_2 before domain_10); [] if
    ``root`` does not exist. Entries not named ``domain_<digits>`` are ignored.

    This order is the rank <-> domain contract of every stage: training, rendering, compositing, metrics
    and benchmarks run one rank per domain, rank ``i`` taking list entry ``i``.
    """
    if not root.exists():
        return []
    return sorted(
        (p for p in root.iterdir() if p.is_dir() and domain_index(p.name) is not None),
        key=lambda p: domain_index(p.name),
    )


def discover_domains(root: Path) -> List[Path]:
    """Like ``list_domain_dirs`` but raises if ``root`` is missing or has no domain_<i> subdirectory."""
    if not root.exists():
        raise FileNotFoundError(f"Domain root not found: {root}")
    doms = list_domain_dirs(root)
    if not doms:
        raise RuntimeError(f"No 'domain_*' subdirectories found under {root}")
    return doms


# ─────────────────────────────────────────────────────────────────────────────
# Logging and timing
# ─────────────────────────────────────────────────────────────────────────────


def rank_log(msg: str, rank: int, size: int, gpu) -> None:
    """Print ``[rank RR/SS][gpu G] msg`` (flushed)."""
    print(f"[rank {rank:02d}/{size:02d}][gpu {gpu}] {msg}", flush=True)


def format_hms(elapsed: float) -> str:
    """Seconds as ``HH:MM:SS.ss``."""
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = elapsed % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, obj: dict) -> None:
    """Append ``obj`` as one sorted-key JSON line to ``path`` (fsync'ed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, sort_keys=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def timed_block(event: str, timing_path: Path, base: dict, fn):
    """Run ``fn()`` (returns an int rc) and append ``base`` + event/start/end/elapsed/rc to ``timing_path``."""
    t0 = time.perf_counter()
    start_iso = utc_now_iso()
    rc = fn()
    t1 = time.perf_counter()
    end_iso = utc_now_iso()

    payload = dict(base)
    payload.update({
        "event": event,
        "start_utc": start_iso,
        "end_utc": end_iso,
        "elapsed_sec": float(t1 - t0),
        "rc": int(rc),
    })
    append_jsonl(timing_path, payload)
    return rc
