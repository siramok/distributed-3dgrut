"""Train every domain of a decomposed dataset, one MPI rank per domain (Hydra config + overrides: insitu.training).

Usage:
    mpirun -np N python scripts/train_domains.py data/<name>-N --runs-root runs/<exp>/<name>-N \
        --config-name apps/volume_gs_3dgut --init-ply random.ply [--override KEY=VALUE ...]
"""
import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.launch import (
    append_jsonl,
    assign_gpu,
    discover_domains,
    format_hms,
    gpu_ids_from_env,
    init_mpi,
    rank_log,
    run_mpi_main,
    timed_block,
    torch_gpu_count,
    utc_now_iso,
)
from insitu.training import compose_domain_config, domain_overrides, resolve_domain_budget

# MPI and GPU state, set by init_runtime() (after argument parsing, so --help never starts MPI)
MPI = None
COMM = None
RANK = 0
SIZE = 1
_ASSIGNED_GPU = -1


def init_runtime() -> None:
    """Initialize MPI (finalized cleanly at exit, see insitu.launch.init_mpi) and pin this rank to
    its GPU (ids in reverse order: rank 0 gets the last GPU) before torch initializes CUDA."""
    global MPI, COMM, RANK, SIZE, _ASSIGNED_GPU
    MPI = init_mpi()
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
    _ASSIGNED_GPU = assign_gpu(RANK, gpu_ids_from_env(lambda: torch_gpu_count(max(1, SIZE))))


DEFAULT_LOCAL_CONFIG_NAME = "apps/volume_gs_3dgut.yaml"


def log(msg: str) -> None:
    rank_log(msg, RANK, SIZE, _ASSIGNED_GPU)

def timing_path_for_domain(runs_root: Path, domain_dir: Path) -> Path:
    return runs_root / domain_dir.name / "timing.jsonl"


def run_training_path(
    path_dir: Path,
    experiment_name: str,
    config_name: str,
    runs_root: Path,
    early_stopping_enabled: Optional[str] = None,
    warm_start_ply: Optional[Path] = None,
    init_ply: Optional[str] = None,
    budget_per_domain: Optional[int] = None,
    budget_scale: float = 1.0,
    ws_iterations: Optional[int] = None,
    extra_overrides: Sequence[str] = (),
) -> int:
    """Train one domain into <runs_root>/<domain> (overrides and budget: insitu.training).

    ``extra_overrides`` (``--override``) are appended after the driver's own overrides, so they win over them;
    the MCMC budget keys are applied last (see insitu.training.compose_domain_config).
    """
    from train import run_training_with_conf

    if warm_start_ply is not None:
        log(f"Warm-starting from PLY: {warm_start_ply}")
        if ws_iterations is not None:
            log(f"Warmstart iteration override: n_iterations={ws_iterations}")
    overrides = domain_overrides(
        path_dir,
        runs_root,
        early_stopping=early_stopping_enabled,
        init_ply=init_ply,
        warm_start_ply=warm_start_ply,
        ws_iterations=ws_iterations,
    ) + list(extra_overrides)
    try:
        budget = resolve_domain_budget(path_dir, budget_per_domain, budget_scale, log=log)
        cfg = compose_domain_config(
            config_name, overrides, budget, job_name=f"{experiment_name}_{path_dir.name}", log=log,
            budget_scale=budget_scale,
        )
    except Exception as e:
        log(f"train {path_dir.name}: exception during Hydra config composition: {e}")
        return 1

    try:
        run_training_with_conf(cfg)
        rc = 0
    except Exception as e:
        log(f"train {path_dir.name}: exception during training: {e}")
        rc = 1
    return rc


def default_runs_root(dataset_root: Path, experiment_name: Optional[str] = None) -> Path:
    """``<dataset_root>/../../runs/<dataset>``, or ``.../runs/<experiment>/<dataset>`` with an experiment name."""
    runs = dataset_root.parent.parent / "runs"
    if experiment_name:
        runs = runs / experiment_name
    return runs / dataset_root.name


def experiment_label(args: argparse.Namespace) -> str:
    """The experiment name recorded in timing.jsonl and the Hydra job name (default: the dataset name)."""
    return args.experiment_name or args.dataset_root.resolve().name


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Distributed domain-wise trainer: one MPI rank per domain_<i> of DATASET_ROOT. "
                    "Domain i is trained into <runs root>/domain_<i>/ (no timestamp, independent of "
                    "--experiment-name).",
    )
    ap.add_argument("dataset_root", type=Path, help="Folder containing domain_* subdirectories")
    ap.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Directory that receives domain_<i>/ run dirs and timing.jsonl. Default: "
             "<DATASET_ROOT>/../../runs/<dataset> without --experiment-name, "
             "<DATASET_ROOT>/../../runs/<experiment>/<dataset> with it.",
    )
    ap.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Experiment name: recorded as \"experiment\" in every timing.jsonl record, used in the "
             "Hydra job name and in the default --runs-root. It does not change the run dir "
             "layout under --runs-root. Default: the dataset name (DATASET_ROOT's basename).",
    )
    ap.add_argument("--early-stopping", type=str, choices=["true", "false"], default=None)
    ap.add_argument("--config-name", type=str, default=None)
    ap.add_argument(
        "--warm-start-ply-pattern",
        type=str,
        default=None,
        help="Pattern for warm-start PLY paths. Use {domain} as placeholder for domain name. "
             "E.g., 'runs/prev_exp/{domain}/export_last.ply'. A domain whose PLY is missing is not "
             "trained and counts as failed (exit status 1)."
    )
    ap.add_argument(
        "--init-ply",
        type=str,
        default=None,
        help="Initialization PLY filename inside each domain dir (e.g. random.ply). "
             "If not specified, uses default 'input.ply'."
    )
    ap.add_argument(
        "--budget-per-domain",
        type=int,
        default=None,
        help="MCMC configs only: Gaussian budget of every domain (e.g. the single-domain count / N). "
             "Precedence: --budget-per-domain, else the domain's entry in <DATASET_ROOT>/domain_budgets.json, "
             "else the config default; the result is multiplied by --budget-scale and set as "
             "strategy.add.max_n_gaussians and initialization.num_gaussians. GS configs get no budget."
    )
    ap.add_argument(
        "--budget-scale",
        type=float,
        default=1.0,
        help="Factor applied to the per-domain budget from --budget-per-domain or domain_budgets.json "
             "(default: 1.0). E.g. 0.8 caps each domain at 80%% of its budget. With an MCMC config and neither "
             "budget source, a value other than 1 is an error (the config default is never scaled)."
    )
    ap.add_argument(
        "--override",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra Hydra override for every domain run (repeatable), applied after the driver's own "
             "overrides (path, out_dir, experiment_name, object_name_override, init_ply, import_ply.*, "
             "early_stopping.enabled, n_iterations from --ws-iterations), e.g. --override n_iterations=500 "
             "--override interval_checkpoint.frequency=250. The MCMC budget keys from --budget-per-domain / "
             "domain_budgets.json are applied after these."
    )
    ap.add_argument(
        "--ws-iterations",
        type=int,
        default=None,
        help="Override n_iterations for domains that warm-start from --warm-start-ply-pattern "
             "(warm-start iteration ablation). Default: the config's n_iterations."
    )
    return ap


def resolve_runs_root(args: argparse.Namespace) -> Path:
    dataset_root = args.dataset_root.resolve()
    return args.runs_root.resolve() if args.runs_root else default_runs_root(dataset_root, args.experiment_name)


def main(args: argparse.Namespace) -> int:
    # 1. Resolve Paths and Configuration
    dataset_root = args.dataset_root.resolve()
    dataset_name = dataset_root.name
    experiment = experiment_label(args)

    # Ensure the base runs directory exists before any rank tries to log to it
    runs_root = resolve_runs_root(args)
    if RANK == 0:
        runs_root.mkdir(parents=True, exist_ok=True)

    COMM.Barrier()

    local_config_name = args.config_name if args.config_name else DEFAULT_LOCAL_CONFIG_NAME
    init_ply = args.init_ply  # e.g. "random.ply"

    # 2. Domain Discovery and Assignment
    if RANK == 0:
        try:
            domains = discover_domains(dataset_root)
        except Exception as e:
            print(f"[error] Failed to discover domains: {e}", file=sys.stderr, flush=True)
            domains = []
    else:
        domains = []

    domains = COMM.bcast(domains, root=0)

    if not domains:
        return 1

    num_domains = len(domains)
    if SIZE != num_domains:
        if RANK == 0:
            print(f"[config-error] MPI size ({SIZE}) must match domain count ({num_domains}).", file=sys.stderr, flush=True)
        return 1

    # One rank per domain: rank i trains domains[i] (list_domain_dirs order)
    my_domains = [domains[RANK]]

    # 3. Per-domain training
    local_failures = 0
    warm_start_pattern = args.warm_start_ply_pattern
    for d in my_domains:
        t_path = timing_path_for_domain(runs_root, d)
        t_path.parent.mkdir(parents=True, exist_ok=True)

        base_ctx = {
            "experiment": experiment,
            "dataset": dataset_name,
            "world_size": int(SIZE),
            "rank": int(RANK),
            "gpu": int(_ASSIGNED_GPU),
            "domain": d.name,
            "phase": "phase1",
        }

        # Resolve warm-start PLY path if pattern provided. A missing PLY fails the domain: training it from
        # --init-ply with the (short, low-LR) warm-start config into the warm-start run would be a silent cold start.
        warm_start_ply = None
        if warm_start_pattern:
            warm_start_ply = Path(warm_start_pattern.format(domain=d.name))
            if not warm_start_ply.is_file():
                log(f"[error] train {d.name}: warm-start PLY not found: {warm_start_ply}; domain not trained")
                local_failures += 1
                continue

        rc_tr = timed_block(
            event="train",
            timing_path=t_path,
            base=base_ctx,
            fn=lambda d=d, ws=warm_start_ply: run_training_path(
                path_dir=d,
                experiment_name=experiment,
                config_name=local_config_name,
                runs_root=runs_root,
                early_stopping_enabled=args.early_stopping,
                warm_start_ply=ws,
                init_ply=init_ply,
                budget_per_domain=args.budget_per_domain,
                budget_scale=args.budget_scale,
                ws_iterations=args.ws_iterations,
                extra_overrides=args.overrides,
            ),
        )
        if rc_tr != 0:
            local_failures += 1

    total_p1_fail = COMM.allreduce(local_failures, op=MPI.SUM)
    COMM.Barrier()

    if RANK == 0:
        print(f"[summary:phase1] Domains: {num_domains} | Success: {num_domains - total_p1_fail} | Failed: {total_p1_fail}", flush=True)

    return 0 if total_p1_fail == 0 else 1


def cli() -> int:
    args = build_arg_parser().parse_args()
    init_runtime()

    # Total process timing (wall clock)
    start_iso = utc_now_iso()
    t0 = time.perf_counter()

    exit_code = main(args)

    # Make sure all ranks finish work before measuring final time
    COMM.Barrier()

    t1 = time.perf_counter()
    end_iso = utc_now_iso()

    if RANK == 0:
        elapsed = t1 - t0
        print(f"[summary:time] elapsed: {format_hms(elapsed)} (hh:mm:ss)", flush=True)

        # Persist total runtime as JSONL under runs/<dataset>/timing.jsonl
        try:
            dataset_name = args.dataset_root.resolve().name
            run_timing_path = resolve_runs_root(args) / "timing.jsonl"
            append_jsonl(
                run_timing_path,
                {
                    "event": "distributed_train_total",
                    "experiment": experiment_label(args),
                    "dataset": dataset_name,
                    "world_size": int(SIZE),
                    "start_utc": start_iso,
                    "end_utc": end_iso,
                    "elapsed_sec": float(elapsed),
                    "exit_code": int(exit_code),
                },
            )
        except Exception as e:
            print(f"[rank 00][timing] failed to write total timing jsonl: {e}", file=sys.stderr, flush=True)

    # main() returns the same code on every rank (allreduce), so the Barrier above is safe.
    return exit_code


if __name__ == "__main__":
    # 0: MPI_Finalize at exit on every rank; non-zero: MPI_Abort (insitu.launch.exit_mpi)
    run_mpi_main(cli)
