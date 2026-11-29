"""Per-domain training configuration for the distributed training driver (scripts/train_domains.py):
the Hydra overrides of one domain run and the MCMC Gaussian budget, applied exactly once here.

Gaussian budget of a domain ``.../<dataset>-N/domain_<i>`` (MCMC configs only, i.e. configs that
declare ``strategy.add.max_n_gaussians``; GS configs never get budget keys):

1. ``budget_per_domain`` (``--budget-per-domain``), if given;
2. else ``budgets["domain_<i>"]`` from ``<dataset>-N/domain_budgets.json`` (``scripts/mcmc_budgets.py allocate``
   / ``estimate --write-budgets``), if the file and the entry exist;
3. else the config default.

The chosen value is multiplied by ``budget_scale`` (``--budget-scale``, default 1.0), rounded to
an int, and set as both ``strategy.add.max_n_gaussians`` and ``initialization.num_gaussians``.
A ``budget_scale`` other than 1 for an MCMC config without a budget from 1. or 2. is an error
(``compose_domain_config`` raises): the config default is never scaled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from insitu.naming import domain_index

# CONFIG_DIR is resolved relative to this package (<repo>/configs), so compose_domain_config relies
# on the repository layout: run from a checkout or an editable install (pass config_dir otherwise).
BUDGETS_FILE = "domain_budgets.json"
BUDGET_KEYS = ("strategy.add.max_n_gaussians", "initialization.num_gaussians")
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


@dataclass(frozen=True)
class DomainBudget:
    n_gaussians: int
    source: str  # human-readable origin, for the log


def resolve_domain_budget(
    domain_dir: Path,
    budget_per_domain: Optional[int] = None,
    budget_scale: float = 1.0,
    log=print,
) -> Optional[DomainBudget]:
    """The Gaussian budget of ``domain_dir`` (see the module docstring), or None for the config default.

    None also for directories not named ``domain_<i>``. Whether the config accepts a budget (MCMC)
    is decided by ``compose_domain_config``.
    """
    domain_dir = Path(domain_dir)
    if domain_index(domain_dir.name) is None:
        return None
    if budget_per_domain is not None:
        n = int(round(int(budget_per_domain) * budget_scale))
        return DomainBudget(n, f"--budget-per-domain {budget_per_domain} x {budget_scale}")
    budgets_file = domain_dir.parent / BUDGETS_FILE
    if not budgets_file.is_file():
        log(f"[budget] no --budget-per-domain and no {budgets_file}; using config default")
        return None
    try:
        budgets = json.loads(budgets_file.read_text(encoding="utf-8")).get("budgets", {})
    except Exception as exc:
        log(f"[budget] failed to load {budgets_file}: {exc}; using config default")
        return None
    cap = budgets.get(domain_dir.name)
    if cap is None:
        log(f"[budget] {domain_dir.name} not found in {budgets_file.name}; using config default")
        return None
    return DomainBudget(int(round(cap * budget_scale)), f"{budgets_file.name} x {budget_scale}")


def domain_overrides(
    domain_dir: Path,
    runs_root: Path,
    early_stopping: Optional[str] = None,
    init_ply: Optional[str] = None,
    warm_start_ply: Optional[Path] = None,
    ws_iterations: Optional[int] = None,
) -> List[str]:
    """Hydra overrides of one domain run (without the budget; see ``compose_domain_config``).

    The run dir is ``<runs_root>/<domain>``: ``out_dir=<runs_root>``, empty ``experiment_name``,
    ``object_name_override=<domain>`` (volume configs set ``run_name_timestamp: false``).
    With ``warm_start_ply`` the run starts from that PLY (``import_ply``; ``init_ply`` is then not
    set) and ``ws_iterations``, if given, overrides ``n_iterations``.
    """
    domain_dir = Path(domain_dir)
    overrides = [
        f"path={domain_dir}",
        f"out_dir={runs_root}",
        "experiment_name=",
    ]
    if early_stopping is not None:
        overrides.append(f"early_stopping.enabled={early_stopping}")
    overrides.append(f"object_name_override={domain_dir.name}")
    if warm_start_ply is not None:
        overrides += [
            "import_ply.enabled=true",
            f"import_ply.path={warm_start_ply}",
            "import_ply.init_global_step=0",
        ]
        if ws_iterations is not None:
            overrides.append(f"n_iterations={int(ws_iterations)}")
    elif init_ply is not None:
        overrides.append(f"init_ply={init_ply}")
    return overrides


def config_accepts_budget(cfg) -> bool:
    """True if the composed config declares ``strategy.add.max_n_gaussians`` (MCMC strategy)."""
    from omegaconf import OmegaConf

    missing = object()
    return OmegaConf.select(cfg, BUDGET_KEYS[0], default=missing) is not missing


def budget_overrides(cfg, budget: DomainBudget) -> List[str]:
    """``strategy.add.max_n_gaussians=N`` and ``initialization.num_gaussians=N`` (``++`` if the latter is undeclared)."""
    from omegaconf import OmegaConf

    missing = object()
    init_key = BUDGET_KEYS[1]
    init_prefix = "" if OmegaConf.select(cfg, init_key, default=missing) is not missing else "++"
    return [f"{BUDGET_KEYS[0]}={budget.n_gaussians}", f"{init_prefix}{init_key}={budget.n_gaussians}"]


def compose_domain_config(
    config_name: str,
    overrides: List[str],
    budget: Optional[DomainBudget] = None,
    job_name: str = "train",
    config_dir: Path = CONFIG_DIR,
    log=print,
    budget_scale: float = 1.0,
):
    """Compose ``config_name`` (e.g. ``apps/volume_mcmc_3dgut``) with ``overrides`` and, if the config
    accepts one, ``budget``; returns the DictConfig. Clears any global Hydra state first.

    Raises ValueError if ``budget_scale`` != 1 was requested (it is part of ``budget`` when there is one),
    ``budget`` is None and the config accepts a budget (nothing to scale)."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    config_stem = Path(config_name).with_suffix("").as_posix()
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_dir), job_name=job_name, version_base=None):
        cfg = compose(config_name=config_stem, overrides=overrides)
        if budget is None and budget_scale != 1.0 and config_accepts_budget(cfg):
            raise ValueError(
                f"--budget-scale {budget_scale} needs a budget to scale (--budget-per-domain or "
                f"{BUDGETS_FILE} next to the domain); refusing to train with the unscaled config default"
            )
        if budget is not None:
            if config_accepts_budget(cfg):
                cfg = compose(config_name=config_stem, overrides=overrides + budget_overrides(cfg, budget))
                log(f"[budget] max_n_gaussians=num_gaussians={budget.n_gaussians:,} ({budget.source})")
            else:
                log(f"[budget] {config_stem} has no strategy.add.max_n_gaussians (not MCMC); budget ignored")
    return cfg
