"""insitu.init_points: random.ply sampling of the voxels visible under the TF."""

import subprocess
import sys

import numpy as np
import pytest
from plyfile import PlyData

from conftest import REPO_ROOT, write_tf
from insitu.init_points import generate_ply_direct, generate_random_ply
from insitu.tf import load_tf, render_range

THRESHOLD = 1e-4


def read_ply(path):
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([np.asarray(v[k], dtype=np.float64) for k in ("x", "y", "z")], axis=1)
    return xyz, np.asarray(v["value"]), v


def voxel_info(d, meta):
    """(opacity (nx, ny, nz), scalars (nx, ny, nz), origin, spacing) of a dataset directory."""
    from insitu._pyvista import import_pyvista

    grid = import_pyvista().read(str(d / "data.vti"))
    nx, ny, nz = (x - 1 for x in grid.dimensions)
    s = np.asarray(grid.cell_data["scalars"], dtype=np.float32)
    tf = load_tf(d / "tf.json", *render_range(meta, s))
    shape = (nx, ny, nz)
    return (tf.opacity(s).reshape(shape, order="F"), s.reshape(shape, order="F"),
            np.array(grid.origin), np.array(grid.spacing))


def voxel_index(xyz, origin, spacing):
    return np.floor((xyz - origin) / spacing).astype(int)


def run(d, meta, **kw):
    kw.setdefault("alpha_threshold", THRESHOLD)
    return generate_ply_direct(d / "data.vti", d, meta, **kw)


def test_exact_count_on_visible_voxel_centres(synthetic_dataset):
    d, grid, meta = synthetic_dataset
    alpha, scalars, origin, spacing = voxel_info(d, meta)
    n_visible = int((alpha >= THRESHOLD).sum())
    max_points = n_visible // 3
    assert max_points > 100
    ply = run(d, meta, max_points=max_points, seed=1)
    assert ply == d / "random.ply"
    xyz, value, v = read_ply(ply)
    assert len(xyz) == max_points
    # every point is a voxel centre ...
    rel = (xyz - origin) / spacing - 0.5
    np.testing.assert_allclose(rel, np.round(rel), atol=1e-4)
    idx = voxel_index(xyz, origin, spacing)
    ix, iy, iz = idx.T
    # ... of a visible voxel, sampled without replacement, and carries that voxel's value
    assert np.all(alpha[ix, iy, iz] >= THRESHOLD)
    assert len(np.unique(idx, axis=0)) == max_points
    np.testing.assert_array_equal(value, scalars[ix, iy, iz])
    # constant initial Gaussian attributes
    assert np.all(np.asarray(v["opacity"]) == np.float32(0.5))
    assert np.all(np.asarray(v["rotation_0"]) == 1.0) and not np.any(np.asarray(v["rotation_1"]))
    s0 = np.asarray(v["scale_0"])
    assert np.all(s0 == s0[0]) and s0[0] > 0


def test_threshold_is_respected(synthetic_dataset):
    d, _, meta = synthetic_dataset
    alpha, _, origin, spacing = voxel_info(d, meta)
    thr = 0.5
    n_visible = int((alpha >= thr).sum())
    assert 10 < n_visible < alpha.size // 4
    xyz, _, _ = read_ply(run(d, meta, max_points=n_visible, alpha_threshold=thr, seed=0))
    ix, iy, iz = voxel_index(xyz, origin, spacing).T
    assert len(xyz) == n_visible
    assert np.all(alpha[ix, iy, iz] >= thr)
    # all visible voxels are used exactly once when max_points == n_visible
    assert len(np.unique(np.stack([ix, iy, iz], 1), axis=0)) == n_visible


def test_padding_with_jitter(synthetic_dataset):
    d, _, meta = synthetic_dataset
    alpha, _, origin, spacing = voxel_info(d, meta)
    thr = 0.7
    n_visible = int((alpha >= thr).sum())
    assert 0 < n_visible < 200
    max_points = 3 * n_visible + 5
    xyz, _, _ = read_ply(run(d, meta, max_points=max_points, alpha_threshold=thr, seed=3))
    assert len(xyz) == max_points
    # no two Gaussians coincide (jittered copies, not exact duplicates)
    assert len(np.unique(xyz, axis=0)) == max_points
    # every (possibly jittered) point stays inside a visible voxel
    ix, iy, iz = voxel_index(xyz, origin, spacing).T
    assert np.all(alpha[ix, iy, iz] >= thr)
    rel = (xyz - origin) / spacing - 0.5
    assert np.abs(rel - np.round(rel)).max() < 0.25


@pytest.mark.parametrize("pad", [False, True], ids=["sample", "pad"])
def test_deterministic_and_serial_equals_parallel(tmp_path, synthetic_dataset, pad):
    d, _, meta = synthetic_dataset
    kw = dict(max_points=5000 if pad else 400, alpha_threshold=0.3 if pad else THRESHOLD)
    a = run(d, meta, seed=7, **kw).read_bytes()
    b = run(d, meta, seed=7, **kw).read_bytes()
    assert a == b
    par = run(d, meta, seed=7, n_workers=4, parallel_min_cells=0, **kw).read_bytes()
    assert par == a
    par3 = run(d, meta, seed=7, n_workers=3, parallel_min_cells=0, **kw).read_bytes()  # uneven chunks
    assert par3 == a
    assert run(d, meta, seed=8, **kw).read_bytes() != a


def test_no_tf_uses_linear_opacity(synthetic_dataset):
    d, _, meta = synthetic_dataset
    (d / "tf.json").unlink()
    xyz, value, _ = read_ply(run(d, meta, max_points=200, alpha_threshold=0.9, seed=0))
    vmin, vmax = meta["global_value_min"], meta["global_value_max"]
    assert np.all((value - vmin) / (vmax - vmin) >= 0.9)


def test_no_visible_voxels(synthetic_dataset, capsys):
    d, _, meta = synthetic_dataset
    write_tf(d / "tf.json", {"opacity_points": [[0.0, 0.0], [255.0, 0.0]]})
    assert run(d, meta, max_points=100) is None
    assert not (d / "random.ply").exists()
    assert generate_random_ply(d / "data.vti", d, meta, max_points=100) == {}
    assert not (d / "random.ply").exists()
    assert "No visible cells" in capsys.readouterr().out


def test_cli_fails_without_visible_voxels(synthetic_dataset):
    d, _, meta = synthetic_dataset
    write_tf(d / "tf.json", {"opacity_points": [[0.0, 0.0], [255.0, 0.0]]})
    p = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "generate_init_points.py"), str(d),
                        "--max-points", "50"], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1
    assert "No random.ply was generated" in p.stdout
    assert not (d / "random.ply").exists() and not (d / "ply_timing.json").exists()


def test_all_nan_volume(tmp_path, pv):
    d = tmp_path / "nan"
    d.mkdir()
    g = pv.ImageData(dimensions=(4, 4, 4))
    g.cell_data["scalars"] = np.full(g.n_cells, np.nan, dtype=np.float32)
    g.save(str(d / "data.vti"))
    assert generate_ply_direct(d / "data.vti", d, {"global_value_min": None, "global_value_max": None}) is None
    assert not (d / "random.ply").exists()


def test_generate_random_ply_skips_existing(synthetic_dataset):
    d, _, meta = synthetic_dataset
    res = generate_random_ply(d / "data.vti", d, meta, max_points=50)
    assert set(res) == {"random"} and res["random"]["path"] == str(d / "random.ply")
    before = (d / "random.ply").read_bytes()
    assert generate_random_ply(d / "data.vti", d, meta, max_points=99, seed=5) == {}
    assert (d / "random.ply").read_bytes() == before


def test_point_data_vti_is_rejected(tmp_path, pv):
    d = tmp_path / "pts"
    d.mkdir()
    g = pv.ImageData(dimensions=(4, 4, 4))
    g.point_data["scalars"] = np.ones(g.n_points, dtype=np.float32)
    g.save(str(d / "data.vti"))
    with pytest.raises(ValueError, match="prepare_volume.py"):
        generate_ply_direct(d / "data.vti", d, {"global_value_min": 0.0, "global_value_max": 1.0})


def test_scale_cap(synthetic_dataset):
    d, _, meta = synthetic_dataset
    _, _, v = read_ply(run(d, meta, max_points=10, scale_cap=False, seed=0))
    assert float(v["scale_0"][0]) == pytest.approx(0.5)  # half the (unit) spacing
    _, _, v = read_ply(run(d, meta, max_points=10, scale_cap=True, seed=0))
    b = np.reshape(meta["global_bounds"], (3, 2))
    assert float(v["scale_0"][0]) == pytest.approx(0.0005 * np.linalg.norm(b[:, 1] - b[:, 0]), rel=1e-6)
