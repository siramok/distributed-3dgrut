"""insitu.training: per-domain Hydra overrides and the MCMC Gaussian budget, composed with the real configs."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from insitu import training as tr

MCMC = ["apps/volume_mcmc_3dgut", "apps/volume_mcmc_3dgut_warmstart"]
GS = ["apps/volume_gs_3dgut", "apps/volume_gs_3dgut_warmstart"]
MISSING = object()


def sel(cfg, key):
    return OmegaConf.select(cfg, key, default=MISSING)


@pytest.fixture
def split(tmp_path):
    """<tmp>/ds-4/domain_{0..3} with domain_budgets.json for domains 0, 1 and 3."""
    root = tmp_path / "ds-4"
    for i in range(4):
        (root / f"domain_{i}").mkdir(parents=True)
    (root / tr.BUDGETS_FILE).write_text(json.dumps({"budgets": {"domain_0": 1000, "domain_1": 2501, "domain_3": 7}}))
    return root


def quiet(_msg):
    pass


# ── budget precedence ────────────────────────────────────────────────────────


def test_budget_per_domain_wins_over_file(split):
    b = tr.resolve_domain_budget(split / "domain_0", budget_per_domain=5000, log=quiet)
    assert b.n_gaussians == 5000 and "--budget-per-domain" in b.source


def test_budget_from_file(split):
    assert tr.resolve_domain_budget(split / "domain_1", log=quiet).n_gaussians == 2501
    b = tr.resolve_domain_budget(split / "domain_1", budget_scale=0.5, log=quiet)
    assert b.n_gaussians == 1250  # round(1250.5) (banker's rounding of Python round)
    assert tr.BUDGETS_FILE in b.source


def test_budget_scale_applies_to_per_domain(split):
    assert tr.resolve_domain_budget(split / "domain_0", budget_per_domain=1001, budget_scale=1.5,
                                    log=quiet).n_gaussians == round(1001 * 1.5)


def test_budget_falls_back_to_config(split, tmp_path):
    msgs = []
    assert tr.resolve_domain_budget(split / "domain_2", log=msgs.append) is None  # entry missing
    assert "not found" in msgs[-1]
    other = tmp_path / "other-2" / "domain_0"
    other.mkdir(parents=True)
    assert tr.resolve_domain_budget(other, log=msgs.append) is None  # no file
    (split / tr.BUDGETS_FILE).write_text("{broken")
    assert tr.resolve_domain_budget(split / "domain_0", log=msgs.append) is None  # unreadable file
    assert "failed to load" in msgs[-1]


def test_budget_none_for_non_domain_dirs(split):
    assert tr.resolve_domain_budget(split, budget_per_domain=5, log=quiet) is None
    assert tr.resolve_domain_budget(split / "domain_x", budget_per_domain=5, log=quiet) is None


# ── overrides ────────────────────────────────────────────────────────────────


def test_domain_overrides_cold_start():
    o = tr.domain_overrides(Path("/d/ds-4/domain_3"), Path("/runs/exp/ds-4"), early_stopping="true",
                            init_ply="random")
    assert o == ["path=/d/ds-4/domain_3", "out_dir=/runs/exp/ds-4", "experiment_name=",
                 "early_stopping.enabled=true", "object_name_override=domain_3", "init_ply=random"]


def test_domain_overrides_warm_start_replaces_init_ply():
    o = tr.domain_overrides(Path("/d/domain_0"), Path("/r"), init_ply="random", warm_start_ply=Path("/w/x.ply"),
                            ws_iterations=250)
    assert "import_ply.enabled=true" in o and "import_ply.path=/w/x.ply" in o
    assert "import_ply.init_global_step=0" in o and "n_iterations=250" in o
    assert not any(x.startswith("init_ply=") for x in o)
    assert not any(x.startswith("early_stopping") for x in o)
    o2 = tr.domain_overrides(Path("/d/domain_0"), Path("/r"), warm_start_ply=Path("/w/x.ply"))
    assert not any(x.startswith("n_iterations=") for x in o2)


@pytest.mark.parametrize("config", MCMC + GS)
def test_overrides_compose_with_real_configs(config):
    o = tr.domain_overrides(Path("/d/ds-4/domain_2"), Path("/runs/e/ds-4"), early_stopping="false",
                            init_ply="random")
    cfg = tr.compose_domain_config(config, o, log=quiet)
    assert cfg.path == "/d/ds-4/domain_2" and cfg.out_dir == "/runs/e/ds-4" and cfg.experiment_name == ""
    assert cfg.object_name_override == "domain_2" and cfg.init_ply == "random"
    assert cfg.early_stopping.enabled is False
    assert cfg.run_name_timestamp is False  # run dir <out_dir>/<domain>


@pytest.mark.parametrize("config", MCMC + GS)
def test_warm_start_overrides_compose(config):
    o = tr.domain_overrides(Path("/d/domain_0"), Path("/r"), warm_start_ply=Path("/w/prev.ply"), ws_iterations=123)
    cfg = tr.compose_domain_config(config + ".yaml", o, log=quiet)  # the .yaml suffix is accepted
    assert cfg.import_ply.enabled is True and cfg.import_ply.path == "/w/prev.ply"
    assert cfg.import_ply.init_global_step == 0 and cfg.n_iterations == 123


# ── budget application ───────────────────────────────────────────────────────


@pytest.mark.parametrize("config, default", [(MCMC[0], 100000), (MCMC[1], 50000)])
def test_mcmc_budget_sets_both_keys(config, default):
    o = tr.domain_overrides(Path("/d/domain_0"), Path("/r"))
    base = tr.compose_domain_config(config, o, log=quiet)
    assert tr.config_accepts_budget(base)
    assert base.strategy.add.max_n_gaussians == default
    cfg = tr.compose_domain_config(config, o, budget=tr.DomainBudget(4321, "test"), log=quiet)
    assert cfg.strategy.add.max_n_gaussians == 4321
    assert cfg.initialization.num_gaussians == 4321


@pytest.mark.parametrize("config", GS)
def test_gs_configs_never_get_budget_keys(config):
    o = tr.domain_overrides(Path("/d/domain_0"), Path("/r"))
    base = tr.compose_domain_config(config, o, log=quiet)
    assert not tr.config_accepts_budget(base)
    msgs = []
    cfg = tr.compose_domain_config(config, o, budget=tr.DomainBudget(4321, "test"), log=msgs.append)
    assert sel(cfg, "strategy.add.max_n_gaussians") is MISSING
    assert OmegaConf.to_container(cfg) == OmegaConf.to_container(base)  # nothing changed
    assert "budget ignored" in msgs[-1]
    # a budget scale without a budget is not an error for GS (there is nothing to scale)
    tr.compose_domain_config(config, o, budget_scale=0.5, log=quiet)


@pytest.mark.parametrize("config", MCMC)
def test_scale_without_budget_source_raises_for_mcmc(config):
    o = tr.domain_overrides(Path("/d/domain_0"), Path("/r"))
    with pytest.raises(ValueError, match="--budget-scale 0.8"):
        tr.compose_domain_config(config, o, budget_scale=0.8, log=quiet)
    tr.compose_domain_config(config, o, budget_scale=1.0, log=quiet)  # scale 1 is fine


def test_end_to_end_precedence_with_real_config(split):
    """--budget-per-domain > domain_budgets.json > config default, then the scale, for one MCMC config."""
    config = MCMC[0]

    def n(domain, **kw):
        d = split / domain
        budget = tr.resolve_domain_budget(d, log=quiet, **kw)
        cfg = tr.compose_domain_config(config, tr.domain_overrides(d, Path("/r")), budget=budget, log=quiet,
                                       budget_scale=kw.get("budget_scale", 1.0))
        return cfg.strategy.add.max_n_gaussians, cfg.initialization.num_gaussians

    assert n("domain_0", budget_per_domain=900) == (900, 900)
    assert n("domain_0") == (1000, 1000)
    assert n("domain_0", budget_scale=2.0) == (2000, 2000)
    assert n("domain_2") == (100000, 100000)  # not in the file: config default
    with pytest.raises(ValueError):
        n("domain_2", budget_scale=2.0)       # the config default is never scaled


def test_budget_overrides_prefix_for_undeclared_init_key():
    declared = OmegaConf.create({"strategy": {"add": {"max_n_gaussians": 1}}, "initialization": {"num_gaussians": 0}})
    undeclared = OmegaConf.create({"strategy": {"add": {"max_n_gaussians": 1}}, "initialization": {}})
    b = tr.DomainBudget(77, "t")
    assert tr.budget_overrides(declared, b) == ["strategy.add.max_n_gaussians=77", "initialization.num_gaussians=77"]
    assert tr.budget_overrides(undeclared, b) == ["strategy.add.max_n_gaussians=77",
                                                  "++initialization.num_gaussians=77"]
