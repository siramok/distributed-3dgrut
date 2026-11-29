"""insitu.decomposition: uniform / TF-weighted recursive bisection, ghost cells and write_domains."""

import json

import numpy as np
import pytest

from conftest import make_cell_grid, write_tf
from insitu import decomposition as dec
from insitu.io.metadata import dataset_metadata, json_safe, read_domain_core_bounds, write_bbox_json
from insitu.tf import load_tf

NS = [1, 2, 4, 8, 16]


def coverage(bounds, shape_xyz):
    """Per-cell count of the partitions covering it."""
    cov = np.zeros(shape_xyz, dtype=np.int32)
    for b in bounds.values():
        x0, x1, y0, y1, z0, z1 = b
        assert x0 <= x1 and y0 <= y1 and z0 <= z1, f"empty domain {b}"
        cov[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] += 1
    return cov


@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("dims", [(24, 20, 16), (13, 7, 5), (64, 3, 9)])
def test_uniform_partition_tiles_grid(dims, n):
    bounds = dec.uniform_partition_bounds(*dims, n)
    assert sorted(bounds) == list(range(n))
    cov = coverage(bounds, dims)
    assert np.all(cov == 1), "gaps or overlaps"
    assert sum(dec.cell_count(b) for b in bounds.values()) == np.prod(dims)


@pytest.mark.parametrize("n", [0, 3, 6, -2])
def test_partition_requires_power_of_two(n):
    with pytest.raises(ValueError, match="power of 2"):
        dec.uniform_partition_bounds(8, 8, 8, n)


@pytest.fixture
def synth_scalars(synth):
    vol = synth.make_volume(24, 20, 16)  # (z, y, x)
    return vol.astype(np.float32).ravel(order="C")  # x fastest = Fortran order of (nx, ny, nz)


@pytest.fixture
def synth_tf(tmp_path, synth):
    return load_tf(write_tf(tmp_path / "tf.json", synth.TRANSFER_FUNCTION), 0.0, 255.0)


def weights_xyz(tf, scalars, dims):
    return tf.opacity(scalars).reshape(dims, order="F")


@pytest.mark.parametrize("n", NS)
def test_weighted_partition_tiles_visible_bbox(synth_scalars, synth_tf, n):
    dims = (24, 20, 16)
    bounds, stats = dec.weighted_partition_bounds(*dims, n, synth_scalars, synth_tf)
    assert sorted(bounds) == list(range(n))
    vb = stats["visible_bounding_box"]
    assert "fallback" not in stats

    # the visible bbox is the tight box around the cells with opacity > 0.01
    w = weights_xyz(synth_tf, synth_scalars, dims)
    vis = np.argwhere(w > 0.01)
    assert (vb["x_min"], vb["y_min"], vb["z_min"]) == tuple(vis.min(axis=0))
    assert (vb["x_max"], vb["y_max"], vb["z_max"]) == tuple(vis.max(axis=0) + 1)

    cov = coverage(bounds, dims)
    inside = np.zeros(dims, dtype=bool)
    inside[vb["x_min"]:vb["x_max"], vb["y_min"]:vb["y_max"], vb["z_min"]:vb["z_max"]] = True
    assert np.all(cov[inside] == 1), "gaps or overlaps inside the visible bbox"
    assert np.all(cov[~inside] == 0), "a domain extends outside the visible bbox"
    # no visible cell is left out
    assert np.all(cov[w > 0.01] == 1)

    # balance statistics agree with the bounds and the weights
    per = stats["per_domain"]
    assert [d["domain_id"] for d in per] == list(range(n))
    assert stats["n_domains"] == n
    assert stats["total_cells"] == int(np.prod(dims))
    assert sum(d["total_cells"] for d in per) == int(inside.sum())
    assert stats["total_visible_cells"] == int((w > 0.01).sum())
    assert sum(d["visible_cells"] for d in per) == stats["total_visible_cells"]
    assert sum(d["visibility_weight"] for d in per) == pytest.approx(float(w[inside].sum()), rel=1e-5)
    assert stats["total_visibility_weight"] == pytest.approx(float(w.sum()), rel=1e-5)
    wb = stats["weight_balance"]
    assert wb["min"] <= wb["mean"] <= wb["max"]
    assert wb["imbalance_ratio"] >= 1.0 and wb["coefficient_of_variation"] >= 0.0
    cb = stats["cell_balance"]
    assert cb["min"] == min(d["total_cells"] for d in per) and cb["max"] == max(d["total_cells"] for d in per)
    assert stats["aspect_ratio"]["max"] >= stats["aspect_ratio"]["mean"] >= 1.0
    # all statistics are JSON-serializable (as written to metadata.json)
    json.dumps(json_safe(stats), allow_nan=False)


def test_weighted_two_way_split_balances_weight(synth_scalars, synth_tf):
    """One bisection puts the cut where the cumulative slice weight crosses half the total: the two halves differ
    by less than two slices' weight."""
    dims = (24, 20, 16)
    bounds, stats = dec.weighted_partition_bounds(*dims, 2, synth_scalars, synth_tf)
    b0, b1 = bounds[0], bounds[1]
    axis = next(a for a in range(3) if b0[2 * a + 1] != b1[2 * a + 1])
    vb = stats["visible_bounding_box"]
    w = weights_xyz(synth_tf, synth_scalars, dims)[vb["x_min"]:vb["x_max"], vb["y_min"]:vb["y_max"],
                                                     vb["z_min"]:vb["z_max"]]
    slices = w.sum(axis=tuple(a for a in range(3) if a != axis))
    w0, w1 = (d["visibility_weight"] for d in stats["per_domain"])
    assert abs(w0 - w1) <= 2 * slices.max() + 1e-6
    assert stats["weight_balance"]["imbalance_ratio"] < 1.5


def test_weighted_uses_longest_physical_axis(synth_scalars, synth_tf):
    dims = (24, 20, 16)
    # with z spacing 10x larger, z is by far the longest physical axis: the first cut is along z
    bounds, _ = dec.weighted_partition_bounds(*dims, 2, synth_scalars, synth_tf, spacing=(1.0, 1.0, 10.0))
    assert bounds[0][:4] == bounds[1][:4]
    assert bounds[0][5] + 1 == bounds[1][4]


def test_narrow_tf_fallback_recorded(tmp_path):
    dims = (8, 8, 8)
    vol = np.zeros(dims, dtype=np.float32)  # (x, y, z)
    vol[3, 4, 5] = 1.0                       # one visible voxel: its 1x1x1 bbox cannot be split 8 ways
    scalars = vol.ravel(order="F")
    tf = load_tf(write_tf(tmp_path / "tf.json", {"opacity_points": [[0.0, 0.0], [1.0, 1.0]]}), 0.0, 1.0)
    bounds, stats = dec.weighted_partition_bounds(*dims, 8, scalars, tf)
    assert "cannot be split into 8 parts" in stats["fallback"]
    assert stats["visible_bounding_box"]["dimensions"] == list(dims)
    assert np.all(coverage(bounds, dims) == 1)  # the full grid is bisected instead
    # one domain holds all the weight: the imbalance is infinite and written as null
    assert stats["weight_balance"]["imbalance_ratio"] == float("inf")
    assert json_safe(stats)["weight_balance"]["imbalance_ratio"] is None
    # a 1x1x1 visible region is fine for one domain
    _, stats1 = dec.weighted_partition_bounds(*dims, 1, scalars, tf)
    assert "fallback" not in stats1
    assert stats1["visible_bounding_box"]["dimensions"] == [1, 1, 1]


def test_no_visible_cells_fallback(tmp_path):
    dims = (6, 6, 6)
    scalars = np.zeros(np.prod(dims), dtype=np.float32)
    tf = load_tf(write_tf(tmp_path / "tf.json", {"opacity_points": [[0.0, 0.0], [1.0, 1.0]]}), 0.0, 1.0)
    bounds, stats = dec.weighted_partition_bounds(*dims, 4, scalars, tf)
    assert "no visible cells" in stats["fallback"]
    assert np.all(coverage(bounds, dims) == 1)


def test_nan_voxels_weigh_nothing(tmp_path):
    dims = (8, 4, 4)
    vol = np.full(dims, np.nan, dtype=np.float32)
    vol[:2] = 1.0  # only x in [0, 2) is visible
    tf = load_tf(write_tf(tmp_path / "tf.json", {"opacity_points": [[0.0, 0.0], [1.0, 1.0]]}), 0.0, 1.0)
    bounds, stats = dec.weighted_partition_bounds(*dims, 2, vol.ravel(order="F"), tf)
    assert stats["visible_bounding_box"]["x_max"] == 2


@pytest.mark.parametrize(
    "dims, n, ok",
    [((8, 8, 8), 1, True), ((8, 8, 8), 3, False), ((1, 1, 1), 8, False), ((2, 2, 2), 8, True),
     ((2, 2, 2), 16, False), ((4, 4, 4), 64, True)],
)
def test_check_split_feasibility(dims, n, ok):
    assert dec.check_split_feasibility(*dims, n)[0] is ok


# ── ghost cells ──────────────────────────────────────────────────────────────


def test_expand_by_ghost_clamped():
    assert dec.expand_by_ghost((2, 3, 2, 3, 2, 3), 10, 10, 10) == (1, 4, 1, 4, 1, 4)
    assert dec.expand_by_ghost((0, 4, 0, 9, 5, 9), 10, 10, 10) == (0, 5, 0, 9, 4, 9)
    assert dec.expand_by_ghost((0, 9, 0, 9, 0, 9), 10, 10, 10) == (0, 9, 0, 9, 0, 9)
    assert dec.expand_by_ghost((0, 0, 0, 0, 0, 0), 1, 1, 1) == (0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("n", NS)
def test_ghost_layer_exactly_toward_neighbours(n):
    dims = (13, 7, 5)
    for b in dec.uniform_partition_bounds(*dims, n).values():
        e = dec.expand_by_ghost(b, *dims)
        for a in range(3):
            lo, hi, elo, ehi, n_a = b[2 * a], b[2 * a + 1], e[2 * a], e[2 * a + 1], dims[a]
            assert elo == (lo - 1 if lo > 0 else 0)
            assert ehi == (hi + 1 if hi < n_a - 1 else n_a - 1)


def test_core_bounds_world():
    assert dec.core_bounds_world((0, 3, 2, 2, 1, 4), (10.0, 0.0, -1.0), (0.5, 2.0, 1.0)) == \
        [10.0, 12.0, 4.0, 6.0, 0.0, 4.0]


# ── write_domains ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("weighted", [False, True], ids=["uniform", "weighted"])
def test_write_domains(tmp_path, pv, synth, weighted):
    vol = synth.make_volume(24, 20, 16)
    spacing, origin = (0.5, 1.0, 2.0), (1.0, -2.0, 3.0)
    grid = make_cell_grid(pv, vol, spacing=spacing, origin=origin)
    grid.cell_data["vtkGhostType"] = np.zeros(grid.n_cells, dtype=np.uint8)
    dims = (24, 20, 16)
    tf_path = write_tf(tmp_path / "tf.json", synth.TRANSFER_FUNCTION)
    meta = dataset_metadata(grid)
    n = 4
    stats = None
    if weighted:
        tf = load_tf(tf_path, meta["global_value_min"], meta["global_value_max"])
        bounds, stats = dec.weighted_partition_bounds(*dims, n, np.asarray(grid.cell_data["scalars"]), tf,
                                                      spacing=spacing)
    else:
        bounds = dec.uniform_partition_bounds(*dims, n)
    out = tmp_path / "synthetic-4"
    dec.write_domains(grid, bounds, out, meta, *dims, tf_json_path=tf_path, base_points=1234,
                      balance_stats=stats, max_workers=2)

    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == [f"domain_{i}" for i in range(n)]
    top = json.loads((out / "metadata.json").read_text())
    assert sorted(top["domains"], key=int) == [str(i) for i in range(n)]
    assert ("load_balance" in top) is weighted
    for key in ("global_value_min", "global_value_max", "global_bounds", "global_uniform_grid"):
        assert top[key] == json.loads(json.dumps(meta[key]))
    full = vol.astype(np.float64)  # (z, y, x)
    for i in range(n):
        d = out / f"domain_{i}"
        for f in ("data.vti", "surface.vtp", "tf.json", "metadata.json", "size.json"):
            assert (d / f).is_file(), f
        assert (d / "tf.json").read_bytes() == tf_path.read_bytes()
        assert json.loads((d / "size.json").read_text()) == {"max_points": 1234, "num_domains": n, "base_points": 1234}
        dm = json.loads((d / "metadata.json").read_text())
        entry = top["domains"][str(i)]
        assert dm["domain_id"] == i
        assert dm["core_bounds"] == entry["core_bounds"] and dm["expanded_bounds"] == entry["expanded_bounds"]
        assert dm["global_value_max"] == meta["global_value_max"] and dm["ghost_layers"] == 1
        assert "complexity" not in dm and "complexity" not in entry
        assert read_domain_core_bounds(d) == tuple(entry["core_bounds"])  # from the domain's metadata.json

        core = bounds[i]
        ex = dec.expand_by_ghost(core, *dims)
        assert entry["core_bounds"] == pytest.approx(dec.core_bounds_world(core, origin, spacing))
        assert entry["expanded_bounds"] == pytest.approx(dec.core_bounds_world(ex, origin, spacing))
        assert dm["core_cell_count"] == dec.cell_count(core)
        assert dm["expanded_cell_count"] == dec.cell_count(ex)

        sub = pv.read(str(d / "data.vti"))
        # the stored grid is exactly the expanded box, in world coordinates, with the original voxel values
        np.testing.assert_allclose(sub.bounds, entry["expanded_bounds"])
        assert tuple(sub.spacing) == spacing
        assert tuple(x - 1 for x in sub.dimensions) == (ex[1] - ex[0] + 1, ex[3] - ex[2] + 1, ex[5] - ex[4] + 1)
        assert sub.n_cells == dm["expanded_cell_count"]
        assert list(sub.cell_data.keys()) == ["scalars"]  # vtk* arrays dropped
        snx, sny, snz = (x - 1 for x in sub.dimensions)
        got = np.asarray(sub.cell_data["scalars"]).reshape((snz, sny, snx))
        np.testing.assert_array_equal(got, full[ex[4]:ex[5] + 1, ex[2]:ex[3] + 1, ex[0]:ex[1] + 1])
        # the core box lies within the expanded box, which lies within the global bounds
        cb, eb, gb = entry["core_bounds"], entry["expanded_bounds"], meta["global_bounds"]
        for a in range(3):
            assert gb[2 * a] <= eb[2 * a] <= cb[2 * a] < cb[2 * a + 1] <= eb[2 * a + 1] <= gb[2 * a + 1]
    if not weighted:
        # uniform cores tile the global bounds: their volumes add up to the whole volume
        vols = [np.prod(np.diff(np.reshape(top["domains"][str(i)]["core_bounds"], (3, 2)), axis=1))
                for i in range(n)]
        gb = np.reshape(meta["global_bounds"], (3, 2))
        assert sum(vols) == pytest.approx(float(np.prod(np.diff(gb, axis=1))))


# ── domain core bounds lookup ────────────────────────────────────────────────


def test_read_domain_core_bounds_order(tmp_path):
    split = tmp_path / "ds-2"
    d = split / "domain_1"
    d.mkdir(parents=True)
    assert read_domain_core_bounds(d) is None
    (split / "metadata.json").write_text(json.dumps({"domains": {"1": {"core_bounds": [0, 1, 2, 3, 4, 5]}}}))
    assert read_domain_core_bounds(d) == (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)          # 3. split metadata.json
    (d / "metadata.json").write_text(json.dumps({"core_bounds": [1, 2, 3, 4, 5, 6]}))
    assert read_domain_core_bounds(d) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)          # 2. domain metadata.json
    write_bbox_json(d, [2, 3, 4, 5, 6, 7])
    assert read_domain_core_bounds(d) == (2.0, 3.0, 4.0, 5.0, 6.0, 7.0)          # 1. bbox.json
    # a full dataset: metadata.json without core_bounds, not a domain_<i> directory
    full = tmp_path / "ds"
    full.mkdir()
    (full / "metadata.json").write_text(json.dumps({"global_bounds": [0, 1, 0, 1, 0, 1]}))
    assert read_domain_core_bounds(full) is None


@pytest.mark.parametrize("content", ["{not json", json.dumps({"xmin": 0}), json.dumps([1, 2]),
                                     json.dumps(dict(xmin=0, xmax=1, ymin=0, ymax=1, zmin=0, zmax="a"))])
def test_read_domain_core_bounds_malformed_bbox_raises(tmp_path, content):
    (tmp_path / "bbox.json").write_text(content)
    with pytest.raises(ValueError):
        read_domain_core_bounds(tmp_path)


def test_read_domain_core_bounds_bad_core_bounds_raises(tmp_path):
    (tmp_path / "metadata.json").write_text(json.dumps({"core_bounds": [0, 1, 2]}))
    with pytest.raises(ValueError, match="6 core bounds"):
        read_domain_core_bounds(tmp_path)
