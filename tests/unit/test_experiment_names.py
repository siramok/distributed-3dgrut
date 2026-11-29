"""experiments/analysis/common.py name grammar against the bash builders of experiments/polaris/lib/common.sh.

Every experiment name ``exp_name`` produces for a representative grid of driver settings must parse back to the
same fields, the name forms of the paper's run trees must parse, and malformed names must be rejected. The dataset-name parser is
checked against the bash ``ds_*`` helpers the same way.
"""

import itertools
import shutil
import subprocess

import pytest

from conftest import REPO_ROOT
from experiments.analysis.common import (
    parse_dataset_name,
    parse_experiment_name,
    sort_by_warmstart_preference,
    split_nodes_suffix,
)

COMMON_SH = REPO_ROOT / "experiments" / "polaris" / "lib" / "common.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")

GRID = {
    "STRATEGY": ["gs", "mcmc"],
    "EARLY_STOPPING": ["true", "false"],
    "INIT_PLY": ["random", "importance", "uniform"],
    "GT_SCALE_CAP": ["", "true"],
    "BUDGET_MODE": ["entropy", "naive-budget"],
    "BUDGET_SCALE": ["", "0.8", "2"],
    "WARMSTART_ENABLED": ["true", "false"],
    "WARMSTART_ANCHOR": ["prev", "t0"],
    "WS_ITERATIONS": ["", "0", "500"],
    "NODES": ["1", "16"],
}


def run_bash(body: str, tmp_path) -> list[str]:
    script = tmp_path / "names.sh"
    # a missing site.env keeps the helpers free of site settings
    script.write_text(f'export INSITU_SITE_ENV="{tmp_path}/no-site.env"\nsource "{COMMON_SH}"\n{body}\n')
    p = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    return p.stdout.splitlines()


def test_every_exp_name_parses_back(tmp_path):
    keys = list(GRID)
    combos = list(itertools.product(*GRID.values()))
    lines = []
    for values in combos:
        env = dict(zip(keys, values))
        assigns = " ".join(f'{k}="{v}"' for k, v in env.items() if k != "NODES")
        lines.append(f'{assigns}; exp_name "{env["NODES"]}"')
    names = run_bash("\n".join(lines), tmp_path)
    assert len(names) == len(combos)
    assert len(set(names)) == len(names) - _ws_iteration_collisions(combos, keys)

    for values, name in zip(combos, names):
        env = dict(zip(keys, values))
        exp = parse_experiment_name(name)
        assert exp is not None, name
        warm = "nows" if env["WARMSTART_ENABLED"] == "false" else ("wst0" if env["WARMSTART_ANCHOR"] == "t0" else "ws")
        iters = None if warm == "nows" or env["WS_ITERATIONS"] == "" else int(env["WS_ITERATIONS"])
        assert (exp.name, exp.strategy, exp.early_stopping, exp.init_ply) == \
            (name, env["STRATEGY"], "target" if env["EARLY_STOPPING"] == "true" else "on", env["INIT_PLY"]), name
        assert exp.scale_cap is (env["GT_SCALE_CAP"] == "true"), name
        naive = env["STRATEGY"] == "mcmc" and env["BUDGET_MODE"] == "naive-budget"
        assert exp.budget == ("naive" if naive else "entropy"), name
        assert exp.budget_scale == (float(env["BUDGET_SCALE"]) if env["BUDGET_SCALE"] else None), name
        assert (exp.warmstart, exp.ws_iterations, exp.is_warmstart) == (warm, iters, warm != "nows"), name
        assert exp.nodes == int(env["NODES"]) and exp.legacy_old is False, name
        assert exp.base == name.removesuffix(f"-{env['NODES']}-nodes"), name
        assert split_nodes_suffix(name) == (exp.base, exp.nodes)


def _ws_iteration_collisions(combos, keys):
    """Combos that collapse onto one name: with -nows, WS_ITERATIONS and WARMSTART_ANCHOR are not part of the name
    (3 iteration values -> 1 name), and GS names carry no budget token (BUDGET_MODE only affects MCMC)."""
    seen = set()
    dup = 0
    for values in combos:
        env = dict(zip(keys, values))
        if env["WARMSTART_ENABLED"] == "false":
            env["WS_ITERATIONS"] = env["WARMSTART_ANCHOR"] = None
        if env["STRATEGY"] == "gs":
            env["BUDGET_MODE"] = None
        key = tuple(env.items())
        dup += key in seen
        seen.add(key)
    return dup


@pytest.mark.parametrize(
    "name, fields",
    [
        # --no-early-stopping runs, no warm-start token
        ("strategy-gs-es-off-random-4-nodes",
         dict(strategy="gs", early_stopping="off", init_ply="random", warmstart="", ws_iterations=None, nodes=4)),
        ("strategy-mcmc-es-on-random-scap-naive-budget-16-nodes",
         dict(strategy="mcmc", scale_cap=True, budget="naive", warmstart="", nodes=16)),
        ("strategy-mcmc-es-on-random-scap-1-nodes", dict(scale_cap=True, budget="entropy", budget_scale=None)),
        ("strategy-gs-es-on-random-ws-4-nodes-old", dict(warmstart="ws", legacy_old=True, nodes=4)),
        ("strategy-gs-es-on-random-8-nodes-old", dict(legacy_old=True, warmstart="")),
        ("strategy-gs-es-on-imp-2-nodes", dict(init_ply="importance")),       # alternative spelling
        ("strategy-mcmc-es-on-bbox-2-nodes", dict(init_ply="uniform")),       # alternative spelling
        ("strategy-gs-es-on-1-nodes", dict(init_ply="random")),               # no init token
        ("strategy-mcmc-es-target-random-scale0.75-wst0250-32-nodes",
         dict(early_stopping="target", budget_scale=0.75, warmstart="wst0", ws_iterations=250, nodes=32)),
    ],
)
def test_legacy_names(name, fields):
    exp = parse_experiment_name(name)
    assert exp is not None
    for k, v in fields.items():
        assert getattr(exp, k) == v, k


def test_old_suffix_base():
    assert parse_experiment_name("strategy-gs-es-on-random-ws-4-nodes-old").base == "strategy-gs-es-on-random-ws"


@pytest.mark.parametrize(
    "name",
    [
        "", "grendel-4-nodes", "strategy-gs-es-on-random", "strategy-foo-es-on-random-4-nodes",
        "strategy-gs-es-maybe-random-4-nodes", "strategy-gs-es-on-random-4-node", "strategy-gs-es-on-random-nodes",
        "strategy-gs-es-on-random-4-nodes-new", "strategy-gs-es-on-random-scale-4-nodes",
        "strategy-gs-es-on-random-naive-budget-scap-4-nodes",  # tokens out of order
        "strategy-gs-es-on-random-ws-nows-4-nodes", "strategy-gs-es-on-random-wsx-4-nodes",
        "strategy-gs-es-on-sobol-4-nodes", "strategy-gs-es-on-random-4-nodes-old-old",
        "xstrategy-gs-es-on-random-4-nodes", "strategy-gs-es-on-random-scale1.-4-nodes",
    ],
)
def test_rejected_names(name):
    assert parse_experiment_name(name) is None


def test_sort_by_warmstart_preference():
    names = ["strategy-gs-es-on-random-wst0-1-nodes", "zzz", "strategy-gs-es-on-random-nows-1-nodes",
             "strategy-gs-es-on-random-ws-1-nodes", "strategy-gs-es-on-random-1-nodes"]
    assert [p for p in sort_by_warmstart_preference(names)] == [
        "strategy-gs-es-on-random-1-nodes", "strategy-gs-es-on-random-ws-1-nodes",
        "strategy-gs-es-on-random-nows-1-nodes", "strategy-gs-es-on-random-wst0-1-nodes", "zzz"]


def test_split_nodes_suffix():
    assert split_nodes_suffix("grendel-skull-4-nodes") == ("grendel-skull", 4)
    assert split_nodes_suffix("grendel-skull-1-node") == ("grendel-skull", 1)
    assert split_nodes_suffix("plain") == ("plain", 1)


# ── dataset names ────────────────────────────────────────────────────────────

DATASETS = ["skull", "skull-4", "skull2K", "skull2K-4", "skull4K-128", "jht-T3", "jht-T3-8", "jht-T0", "jht-T03-2",
            "richtmyer-64", "kingsnake2K", "a-b-c", "a-b-16", "synthetic-T12", "jht2K-T3-8", "skull100", "skull100-4",
            "blobs512", "skull8K-2"]


def test_dataset_names_agree_with_bash(tmp_path):
    body = "\n".join(f'echo "$(ds_split_count {n})|$(ds_timestep {n})|$(ds_series {n})|$(ds_class {n})|'
                     f'$(ds_unsplit {n})"' for n in DATASETS)
    rows = [line.split("|") for line in run_bash(body, tmp_path)]
    for name, (count, timestep, series, cls, unsplit) in zip(DATASETS, rows):
        d = parse_dataset_name(name)
        assert d.num_domains == int(count), name
        assert d.timestep == (int(timestep) if timestep else None), name
        assert d.series_name == series, name
        assert d.name == unsplit, name
        expected_cls = ("timeseries" if d.timestep is not None else "") + ("-split" if d.is_split else "")
        assert cls == ({"": "full", "-split": "split"}.get(expected_cls, expected_cls)), name


@pytest.mark.parametrize(
    "folder, name, n, base, res, t",
    [("skull", "skull", 1, "skull", "", None), ("skull-4", "skull", 4, "skull", "", None),
     ("skull2K-4", "skull2K", 4, "skull", "2K", None), ("jht-T3", "jht-T3", 1, "jht", "", 3),
     ("jht-T3-8", "jht-T3", 8, "jht", "", 3), ("skull4K", "skull4K", 1, "skull", "4K", None),
     ("jht2K-T3-8", "jht2K-T3", 8, "jht", "2K", 3),
     # insitu.naming resolution suffixes are 2K / 4K only; view-count variants keep their own name
     ("blobs512", "blobs512", 1, "blobs512", "", None), ("skull8K-2", "skull8K", 2, "skull8K", "", None),
     ("skull100", "skull100", 1, "skull100", "", None)],
)
def test_parse_dataset_name(folder, name, n, base, res, t):
    d = parse_dataset_name(folder)
    assert (d.name, d.num_domains, d.is_split, d.base, d.resolution, d.timestep) == (name, n, n > 1, base, res, t)


def test_parse_dataset_name_matches_insitu_naming():
    from insitu.naming import split_name, strip_resolution_suffix, timestep_index

    for folder in DATASETS:
        d = parse_dataset_name(folder)
        assert (d.name, d.num_domains) == (split_name(folder)[0], int(split_name(folder)[1] or 1)), folder
        assert d.timestep == timestep_index(folder), folder
        if d.timestep is None:
            assert (d.base, d.resolution or None) == strip_resolution_suffix(d.name), folder


def test_timestep_name_bash(tmp_path):
    assert run_bash("ds_timestep_name jht-T3-8 2; ds_timestep_name jht-T3 0", tmp_path) == ["jht-T2-8", "jht-T0"]
