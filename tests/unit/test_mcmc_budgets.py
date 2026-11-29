"""scripts/mcmc_budgets.py allocate: output file, refusal to overwrite, --force, and that training reads the result."""

import json

import numpy as np
import pytest
from PIL import Image

from conftest import REPO_ROOT, load_module_from_path
from insitu.training import BUDGETS_FILE

mb = load_module_from_path("mcmc_budgets", REPO_ROOT / "scripts" / "mcmc_budgets.py")


@pytest.fixture
def split_dataset(tmp_path):
    """<tmp>/ds-3/domain_{0,1,2}/train/ with one image each (increasing entropy)."""
    root = tmp_path / "ds-3"
    rng = np.random.default_rng(0)
    for i in range(3):
        train = root / f"domain_{i}" / "train"
        train.mkdir(parents=True)
        img = (rng.integers(0, 2 ** (2 * i + 1), size=(16, 16))).astype(np.uint8)
        Image.fromarray(img).save(train / "r_0.png")
    return root


def allocate(*args):
    return mb.main(["allocate", *map(str, args)])


def test_naive_writes_the_file_training_reads(split_dataset):
    assert allocate("--dataset-path", split_dataset, "--global-budget", 1000, "--allocation", "naive") == 0
    payload = json.loads((split_dataset / BUDGETS_FILE).read_text())
    assert payload["metadata"]["allocation"] == "naive"
    assert payload["budgets"] == {f"domain_{i}": 334 for i in range(3)}  # ceil(1000 / 3)
    assert not (split_dataset / "domain_budgets_naive.json").exists()


def test_existing_output_is_refused_unless_force(split_dataset, capsys):
    assert allocate("--dataset-path", split_dataset, "--global-budget", 9000, "--allocation", "entropy") == 0
    first = json.loads((split_dataset / BUDGETS_FILE).read_text())
    assert first["metadata"]["allocation"] == "entropy" and sum(first["budgets"].values()) == 9000

    assert allocate("--dataset-path", split_dataset, "--global-budget", 300, "--allocation", "naive") == 1
    assert "--force" in capsys.readouterr().err
    assert json.loads((split_dataset / BUDGETS_FILE).read_text()) == first  # untouched

    assert allocate("--dataset-path", split_dataset, "--global-budget", 300, "--allocation", "naive", "--force") == 0
    assert json.loads((split_dataset / BUDGETS_FILE).read_text())["budgets"] == {f"domain_{i}": 100 for i in range(3)}


def test_output_option(split_dataset, tmp_path):
    out = tmp_path / "elsewhere.json"
    assert allocate("--dataset-path", split_dataset, "--global-budget", 30, "--allocation", "naive",
                    "--output", out) == 0
    assert json.loads(out.read_text())["budgets"]["domain_2"] == 10
    assert not (split_dataset / BUDGETS_FILE).exists()


def test_default_allocation_is_the_equal_split(split_dataset):
    assert allocate("--dataset-path", split_dataset, "--global-budget", 1000) == 0
    payload = json.loads((split_dataset / BUDGETS_FILE).read_text())
    assert payload["metadata"]["allocation"] == "naive"
    assert payload["budgets"] == {f"domain_{i}": 334 for i in range(3)}
