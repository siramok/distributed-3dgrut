"""Self-test of tests/regression/compare_golden.py on a tiny synthetic golden tree."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from conftest import REPO_ROOT

TOOL = REPO_ROOT / "tests" / "regression" / "compare_golden.py"


def run(level, golden, cand, *extra):
    p = subprocess.run([sys.executable, str(TOOL), level, str(golden), str(cand), *extra],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout


@pytest.fixture
def golden(tmp_path):
    g = tmp_path / "golden"
    ds = g / "data" / "ds-2"
    for i in range(2):
        d = ds / f"domain_{i}"
        (d / "train").mkdir(parents=True)
        meta = {"global_value_min": 0.0, "global_value_max": 255.0, "domain_id": i,
                "core_bounds": [i, i + 1, 0, 1, 0, 1], "complexity": {"scalar_variance": 1.0}}
        (d / "metadata.json").write_text(json.dumps(meta))
        (d / "data.vti").write_bytes(bytes(range(64)) * (i + 1))
        (d / "tf.json").write_text('{"opacity_points": [[0, 0], [1, 1]]}')
        (d / "transforms_train.json").write_text(json.dumps({"camera_angle_x": 0.5, "frames": []}))
        img = np.random.default_rng(i).integers(0, 256, (100, 200, 3), dtype=np.uint8)
        Image.fromarray(img).save(d / "train" / "r_0.png")
    top = {"global_value_min": 0.0, "domains": {"0": {"core_bounds": [0, 1, 0, 1, 0, 1]},
                                                "1": {"core_bounds": [1, 2, 0, 1, 0, 1]}},
           "prep_elapsed_sec": 1.0}
    (ds / "metadata.json").write_text(json.dumps(top))
    return g


@pytest.fixture
def cand(tmp_path, golden):
    c = tmp_path / "cand"
    shutil.copytree(golden, c)
    return c


def edit_json(path, fn):
    obj = json.loads(path.read_text())
    fn(obj)
    path.write_text(json.dumps(obj))


def test_identical_trees_pass(golden, cand):
    for level in ("prep", "gt"):
        rc, out = run(level, golden, cand)
        assert rc == 0, out
        assert "PASS" in out and "FAIL " not in out


def test_volatile_keys_ignored(golden, cand):
    d = cand / "data" / "ds-2"
    edit_json(d / "domain_0" / "metadata.json", lambda m: m["complexity"].update(scalar_variance=9.0))
    edit_json(d / "metadata.json", lambda m: m.update(prep_elapsed_sec=99.0))
    assert run("prep", golden, cand)[0] == 0


def test_perturbed_metadata_fails(golden, cand):
    edit_json(cand / "data" / "ds-2" / "domain_1" / "metadata.json", lambda m: m.update(global_value_max=254.0))
    rc, out = run("prep", golden, cand)
    assert rc == 1
    assert "FAIL data/ds-2/domain_1/metadata.json" in out


def test_perturbed_domain_bounds_fail(golden, cand):
    edit_json(cand / "data" / "ds-2" / "metadata.json", lambda m: m["domains"]["1"].update(core_bounds=[1, 3, 0, 1, 0, 1]))
    rc, out = run("prep", golden, cand)
    assert rc == 1 and "domain 1 bounds" in out


def test_perturbed_bytes_fail(golden, cand):
    (cand / "data" / "ds-2" / "domain_0" / "data.vti").write_bytes(b"x")
    rc, out = run("prep", golden, cand)
    assert rc == 1 and "domain_0/data.vti: sha256" in out


def _poke_png(path, n_pixels, delta):
    """Change the red channel of the first ``n_pixels`` pixels by exactly ``delta`` levels (up, or down near 255)."""
    img = np.asarray(Image.open(path)).astype(np.int16).copy()
    red = img.reshape(-1, 3)[:n_pixels, 0]
    img.reshape(-1, 3)[:n_pixels, 0] = np.where(red + delta <= 255, red + delta, red - delta)
    Image.fromarray(img.astype(np.uint8)).save(path)


def test_perturbed_png_fails(golden, cand):
    png = cand / "data" / "ds-2" / "domain_0" / "train" / "r_0.png"
    _poke_png(png, 1, 5)  # one pixel off by 5 levels (> --png-max-diff 1)
    rc, out = run("gt", golden, cand)
    assert rc == 1 and "FAIL data/ds-2/domain_0/train/r_0.png" in out


def test_png_within_tolerance(golden, cand):
    png = cand / "data" / "ds-2" / "domain_0" / "train" / "r_0.png"
    _poke_png(png, 1, 1)  # one pixel off by one level in 20000: within the default tolerances
    assert run("gt", golden, cand)[0] == 0
    shutil.copy(golden / png.relative_to(cand), png)
    _poke_png(png, 50, 1)  # 50 pixels off by one level: more than 1e-4 of the image changed
    rc, out = run("gt", golden, cand)
    assert rc == 1 and "max|diff|=1 changed=50px" in out


def test_missing_candidate_file_fails(golden, cand):
    (cand / "data" / "ds-2" / "domain_1" / "tf.json").unlink()
    rc, out = run("prep", golden, cand)
    assert rc == 1 and "tf.json: missing in candidate" in out


def test_extra_candidate_files_ignored(golden, cand):
    (cand / "data" / "ds-2" / "extra.json").write_text("{}")
    (cand / "data" / "ds-2" / "domain_9").mkdir()
    (cand / "data" / "ds-2" / "domain_9" / "metadata.json").write_text("{}")
    assert run("prep", golden, cand)[0] == 0


def test_no_matching_files_is_an_error(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    rc, out = run("prep", a, b)
    assert rc == 1 and "no files matched" in out
