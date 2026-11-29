"""insitu.io.volume: RAW / NPZ / VTI loading, volume.json transforms and the cell-scalar normalization."""

import json

import numpy as np
import pytest

from insitu.io import volume as vio

RAW_DTYPES = {
    "uint8": np.uint8, "uchar": np.uint8,
    "uint16": np.uint16, "ushort": np.uint16,
    "uint32": np.uint32,
    "int16": np.int16, "short": np.int16,
    "int32": np.int32,
    "float32": np.float32, "float": np.float32,
    "float64": np.float64, "double": np.float64,
}

NX, NY, NZ = 5, 4, 3


def zyx_ramp(nz=NZ, ny=NY, nx=NX, dtype=np.float32):
    """(nz, ny, nx) array whose value encodes its index: 100*z + 10*y + x."""
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    return (100 * z + 10 * y + x).astype(dtype)


def cells_zyx(grid):
    """Cell scalars of an ImageData as a (nz, ny, nx) array (x fastest)."""
    nx, ny, nz = (d - 1 for d in grid.dimensions)
    return np.asarray(grid.cell_data["scalars"]).reshape((nz, ny, nx))


def cells_xyz(grid):
    nx, ny, nz = (d - 1 for d in grid.dimensions)
    return np.asarray(grid.cell_data["scalars"]).reshape((nx, ny, nz), order="F")


def write_raw(d, data_zyx, dtype_name, spacing="1 1 1", name="vol"):
    nz, ny, nx = data_zyx.shape
    d.mkdir(parents=True, exist_ok=True)
    data_zyx.tofile(d / f"{name}_{nx}x{ny}x{nz}_{dtype_name}.raw")
    if spacing is not None:
        (d / "spacing.txt").write_text(spacing)
    return d


# ── RAW ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("dtype_name", sorted(RAW_DTYPES))
def test_raw_dtype_aliases(tmp_path, dtype_name):
    dtype = RAW_DTYPES[dtype_name]
    data = zyx_ramp(dtype=dtype)
    write_raw(tmp_path, data, dtype_name)
    grid = vio.load_raw_volume_as_grid(tmp_path)
    assert tuple(grid.dimensions) == (NX + 1, NY + 1, NZ + 1)
    assert np.asarray(grid.cell_data["scalars"]).dtype == dtype
    np.testing.assert_array_equal(cells_zyx(grid), data)  # file is x fastest
    assert tuple(grid.origin) == (0.0, 0.0, 0.0)


def test_raw_dtype_is_case_insensitive(tmp_path):
    write_raw(tmp_path, zyx_ramp(dtype=np.float32), "FLOAT32")
    assert np.asarray(vio.load_raw_volume_as_grid(tmp_path).cell_data["scalars"]).dtype == np.float32


@pytest.mark.parametrize("text", ["0.5 0.25 2", "0.5,0.25,2", "0.5, 0.25, 2\n", "  0.5\t0.25 2  "])
def test_raw_spacing_txt(tmp_path, text):
    write_raw(tmp_path, zyx_ramp(dtype=np.uint8), "uint8", spacing=text)
    assert tuple(vio.load_raw_volume_as_grid(tmp_path).spacing) == (0.5, 0.25, 2.0)


@pytest.mark.parametrize(
    "filename, message",
    [
        ("vol.raw", "could not parse dimensions/dtype"),
        ("vol_5x4_uint8.raw", "could not parse dimensions/dtype"),
        ("vol_5x4x3.raw", "could not parse dimensions/dtype"),
        ("vol_5x4x3_int8.raw", "unsupported dtype 'int8'"),
        ("vol_5x4x3_uint64.raw", "unsupported dtype 'uint64'"),
    ],
)
def test_raw_bad_filename(tmp_path, capsys, filename, message):
    (tmp_path / filename).write_bytes(bytes(60))
    (tmp_path / "spacing.txt").write_text("1 1 1")
    with pytest.raises(SystemExit) as exc:
        vio.load_raw_volume_as_grid(tmp_path)
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "setup, message",
    [
        ("no_raw", "no .raw file"),
        ("two_raw", "multiple .raw files"),
        ("no_spacing", "spacing.txt not found"),
        ("bad_spacing", "exactly 3 values"),
        ("short_file", "size mismatch"),
    ],
)
def test_raw_input_errors(tmp_path, capsys, setup, message):
    data = zyx_ramp(dtype=np.uint8)
    if setup == "two_raw":
        write_raw(tmp_path, data, "uint8", name="a")
        write_raw(tmp_path, data, "uint8", name="b")
    elif setup == "no_spacing":
        write_raw(tmp_path, data, "uint8", spacing=None)
    elif setup == "bad_spacing":
        write_raw(tmp_path, data, "uint8", spacing="1 1")
    elif setup == "short_file":
        write_raw(tmp_path, data, "uint8")
        raw = next(tmp_path.glob("*.raw"))
        raw.write_bytes(raw.read_bytes()[:-1])
    with pytest.raises(SystemExit) as exc:
        vio.load_raw_volume_as_grid(tmp_path)
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


# ── volume.json ──────────────────────────────────────────────────────────────


def test_volume_metadata_defaults_and_merge(tmp_path):
    defaults = vio.load_volume_metadata(tmp_path)
    assert defaults["axes"] == {"flip_x": False, "flip_y": False, "flip_z": False}
    assert defaults["rotations"] == {"rotate_x": 0, "rotate_y": 0, "rotate_z": 0}
    (tmp_path / "volume.json").write_text(json.dumps({"axes": {"flip_y": True}, "rotations": {"rotate_z": 90}}))
    meta = vio.load_volume_metadata(tmp_path)
    assert meta["axes"] == {"flip_x": False, "flip_y": True, "flip_z": False}
    assert meta["rotations"] == {"rotate_x": 0, "rotate_y": 0, "rotate_z": 90}
    (tmp_path / "volume.json").write_text("{not json")
    assert vio.load_volume_metadata(tmp_path) == defaults


@pytest.mark.parametrize("axis, np_axis", [("flip_x", 2), ("flip_y", 1), ("flip_z", 0)])
def test_raw_flips(tmp_path, axis, np_axis):
    data = zyx_ramp(dtype=np.float32)
    write_raw(tmp_path, data, "float32", spacing="1 2 3")
    (tmp_path / "volume.json").write_text(json.dumps({"axes": {axis: True}}))
    grid = vio.load_raw_volume_as_grid(tmp_path)
    np.testing.assert_array_equal(cells_zyx(grid), np.flip(data, axis=np_axis))
    assert tuple(grid.spacing) == (1.0, 2.0, 3.0)


# axis -> (new (nx, ny, nz), new spacing) for one odd quarter turn of a NX x NY x NZ grid with spacing (1, 2, 3)
QUARTER_TURN = {
    "rotate_x": ((NX, NZ, NY), (1.0, 3.0, 2.0)),
    "rotate_y": ((NZ, NY, NX), (3.0, 2.0, 1.0)),
    "rotate_z": ((NY, NX, NZ), (2.0, 1.0, 3.0)),
}


@pytest.mark.parametrize("angle", [90, 270, -90, 180, -180, 0])
@pytest.mark.parametrize("axis", sorted(QUARTER_TURN))
def test_raw_rotation_shape_and_spacing(tmp_path, axis, angle):
    data = zyx_ramp(dtype=np.float32)
    write_raw(tmp_path, data, "float32", spacing="1 2 3")
    (tmp_path / "volume.json").write_text(json.dumps({"rotations": {axis: angle}}))
    grid = vio.load_raw_volume_as_grid(tmp_path)
    if angle % 180 == 0:
        dims, spacing = (NX, NY, NZ), (1.0, 2.0, 3.0)
    else:
        dims, spacing = QUARTER_TURN[axis]
    assert tuple(d - 1 for d in grid.dimensions) == dims
    assert tuple(grid.spacing) == spacing
    # the physical extent along each world axis is the extent of the original axis it came from
    vals = np.sort(np.asarray(grid.cell_data["scalars"]))
    np.testing.assert_array_equal(vals, np.sort(data.ravel()))  # a permutation of the voxels
    extents = sorted(round((d - 1) * s, 9) for d, s in zip(grid.dimensions, grid.spacing))
    assert extents == sorted([NX * 1.0, NY * 2.0, NZ * 3.0])


def test_rotation_inverse_and_full_turn():
    data = zyx_ramp()
    for axis in ("rotate_x", "rotate_y", "rotate_z"):
        once, sp = vio.apply_volume_transforms(data, {"rotations": {axis: 90}}, spacing=(1.0, 2.0, 3.0))
        back, sp2 = vio.apply_volume_transforms(once, {"rotations": {axis: -90}}, spacing=sp)
        np.testing.assert_array_equal(back, data)
        assert sp2 == (1.0, 2.0, 3.0)
        r = data
        for _ in range(4):
            r, _ = vio.apply_volume_transforms(r, {"rotations": {axis: 90}})
        np.testing.assert_array_equal(r, data)


def test_invalid_rotation_rejected():
    with pytest.raises(ValueError, match="rotate_y=45"):
        vio.apply_volume_transforms(zyx_ramp(), {"rotations": {"rotate_y": 45}})


def _moved_to(axis, src_zyx):
    """World-axis direction (+-x/y/z) the voxel at ``src_zyx`` ends up at after a +90 degree rotation."""
    data = np.zeros((7, 7, 7), dtype=np.float32)  # cube: shape is unchanged, the center is (3, 3, 3)
    data[src_zyx] = 1.0
    out, _ = vio.apply_volume_transforms(data, {"rotations": {axis: 90}})
    z, y, x = np.argwhere(out)[0]
    rel = {"x": x - 3, "y": y - 3, "z": z - 3}
    (name, v), = [(k, v) for k, v in rel.items() if v != 0]
    return ("+" if v > 0 else "-") + name


# Rotation directions as implemented and documented in load_volume_metadata (only rotate_y follows the right-hand
# rule; existing volume.json files are written against these directions).
@pytest.mark.parametrize(
    "axis, moves",
    [
        ("rotate_x", {"+y": "-z", "+z": "+y", "+x": "+x"}),
        ("rotate_y", {"+z": "+x", "+x": "-z", "+y": "+y"}),
        ("rotate_z", {"+x": "-y", "+y": "+x", "+z": "+z"}),
    ],
)
def test_rotation_directions_as_documented(axis, moves):
    src = {"+x": (3, 3, 6), "+y": (3, 6, 3), "+z": (6, 3, 3)}  # (z, y, x) index of a voxel on each positive axis
    for start, end in moves.items():
        assert _moved_to(axis, src[start]) == end, (axis, start)


# ── NPZ ──────────────────────────────────────────────────────────────────────


def xyz_ramp(nx=NX, ny=NY, nz=NZ):
    x, y, z = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    return (100 * z + 10 * y + x).astype(np.float32)


def test_npz_3d_is_xyz(tmp_path):
    vol = xyz_ramp()
    np.savez(tmp_path / "v.npz", data=vol)
    grid = vio.load_npz_volume_as_grid(tmp_path, spacing=(1.0, 2.0, 3.0))
    assert tuple(grid.dimensions) == (NX + 1, NY + 1, NZ + 1)
    assert tuple(grid.spacing) == (1.0, 2.0, 3.0)
    np.testing.assert_array_equal(cells_xyz(grid), vol)


def test_npz_shape_reshape_semantics(tmp_path):
    """A flattened array is reshaped in C order to (NX, NY, NZ): flat index (ix*NY + iy)*NZ + iz."""
    flat = np.arange(NX * NY * NZ, dtype=np.float32)
    np.savez(tmp_path / "v.npz", values=flat)
    grid = vio.load_volume_grid(tmp_path, npz_shape=f"{NX},{NY},{NZ}", npz_spacing="1,1,1")
    assert tuple(grid.dimensions) == (NX + 1, NY + 1, NZ + 1)
    cells = cells_xyz(grid)
    for ix, iy, iz in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (NX - 1, NY - 1, NZ - 1), (2, 3, 1)]:
        assert cells[ix, iy, iz] == flat[(ix * NY + iy) * NZ + iz]


def test_npz_flat_without_or_with_wrong_shape(tmp_path):
    flat = np.arange(24, dtype=np.float32)
    with pytest.raises(RuntimeError, match="--npz-shape"):
        vio.coerce_to_3d(flat, tmp_path / "v.npz")
    with pytest.raises(RuntimeError, match="needs 30"):
        vio.coerce_to_3d(flat, tmp_path / "v.npz", shape=(2, 3, 5))
    with pytest.raises(RuntimeError, match="unsupported shape"):
        vio.coerce_to_3d(flat.reshape(4, 6), tmp_path / "v.npz")


def test_npz_4d_squeeze():
    v = xyz_ramp()
    np.testing.assert_array_equal(vio.coerce_to_3d(v[None], None), v)
    np.testing.assert_array_equal(vio.coerce_to_3d(v[..., None], None), v)
    np.testing.assert_array_equal(vio.coerce_to_3d(np.stack([v, v + 1]), None), v)  # first entry along axis 0


@pytest.mark.parametrize("spec, expected", [("100,178,100", (100, 178, 100)), ("1 2 3", (1, 2, 3)),
                                            ("4, 5, 6", (4, 5, 6)), ("", None), (None, None)])
def test_parse_npz_shape(spec, expected):
    assert vio.parse_npz_shape(spec) == expected


@pytest.mark.parametrize("spec", ["1,2", "1,2,3,4"])
def test_parse_npz_shape_errors(spec):
    with pytest.raises(ValueError, match="--npz-shape"):
        vio.parse_npz_shape(spec)


def test_npz_pick_volume_array(tmp_path):
    a3, a1 = np.zeros((2, 2, 2)), np.zeros(100)
    np.savez(tmp_path / "a.npz", small=np.zeros(3), vol=a3, big=a1)
    with np.load(tmp_path / "a.npz") as z:
        assert vio.npz_pick_volume_array(z).shape == (2, 2, 2)          # first 3-D array
        assert vio.npz_pick_volume_array(z, "big").shape == (100,)
        with pytest.raises(KeyError, match="nope"):
            vio.npz_pick_volume_array(z, "nope")
    np.savez(tmp_path / "b.npz", x=a3, data=a1)
    with np.load(tmp_path / "b.npz") as z:
        assert vio.npz_pick_volume_array(z).shape == (100,)             # "data" wins
    np.savez(tmp_path / "c.npz", s=np.zeros(3), l=np.zeros(9))
    with np.load(tmp_path / "c.npz") as z:
        assert vio.npz_pick_volume_array(z).shape == (9,)               # else the largest


def test_load_volume_grid_prefers_raw_over_npz(tmp_path):
    write_raw(tmp_path, zyx_ramp(dtype=np.uint8), "uint8")
    np.savez(tmp_path / "v.npz", data=np.zeros((2, 2, 2), dtype=np.float32))
    grid = vio.load_volume_grid(tmp_path)
    assert tuple(grid.dimensions) == (NX + 1, NY + 1, NZ + 1)


def test_load_volume_grid_bad_npz_spacing(tmp_path):
    np.savez(tmp_path / "v.npz", data=xyz_ramp())
    with pytest.raises(ValueError, match="--npz-spacing"):
        vio.load_volume_grid(tmp_path, npz_spacing="1,1")


def test_load_volume_grid_nothing_found(tmp_path, capsys):
    with pytest.raises(SystemExit):
        vio.load_volume_grid(tmp_path)
    assert "Nothing to do" in capsys.readouterr().err


def write_npz_like_raw(d, data_zyx, spacing=(1.0, 2.0, 3.0)):
    """The same volume as an NPZ (indexed (x, y, z)) and as a RAW file in sibling directories npz/ and raw/."""
    npz_dir, raw_dir = d / "npz", d / "raw"
    npz_dir.mkdir()
    np.savez(npz_dir / "v.npz", data=np.transpose(data_zyx, (2, 1, 0)))
    write_raw(raw_dir, data_zyx, "float32", spacing=" ".join(map(str, spacing)))
    return npz_dir, raw_dir


VOLUME_JSONS = [
    {"axes": {"flip_x": True}},
    {"axes": {"flip_y": True}},
    {"axes": {"flip_z": True}},
    {"rotations": {"rotate_x": 90}},
    {"rotations": {"rotate_y": 90}},
    {"rotations": {"rotate_z": 90}},
    {"rotations": {"rotate_z": -90}},
    {"rotations": {"rotate_x": 180, "rotate_y": 270}},
    {"axes": {"flip_x": True, "flip_z": True}, "rotations": {"rotate_x": 90, "rotate_y": 90, "rotate_z": 270}},
]


@pytest.mark.parametrize("volume_json", [{}] + VOLUME_JSONS)
def test_npz_matches_raw(tmp_path, volume_json):
    """NPZ and RAW input of the same volume give the same grid for every volume.json."""
    spacing = (1.0, 2.0, 3.0)
    npz_dir, raw_dir = write_npz_like_raw(tmp_path, zyx_ramp(), spacing)
    for d in (npz_dir, raw_dir):
        (d / "volume.json").write_text(json.dumps(volume_json))
    g_npz = vio.load_npz_volume_as_grid(npz_dir, spacing=spacing)
    g_raw = vio.load_raw_volume_as_grid(raw_dir)
    assert tuple(g_npz.dimensions) == tuple(g_raw.dimensions)
    assert tuple(g_npz.spacing) == tuple(g_raw.spacing)
    assert tuple(g_npz.origin) == tuple(g_raw.origin)
    np.testing.assert_array_equal(np.asarray(g_npz.cell_data["scalars"]), np.asarray(g_raw.cell_data["scalars"]))


def test_npz_flip_x_flips_x(tmp_path):
    vol = xyz_ramp()
    np.savez(tmp_path / "v.npz", data=vol)
    (tmp_path / "volume.json").write_text(json.dumps({"axes": {"flip_x": True}}))
    grid = vio.load_npz_volume_as_grid(tmp_path)
    np.testing.assert_array_equal(cells_xyz(grid), vol[::-1, :, :])


def test_npz_rotate_z_swaps_x_and_y(tmp_path):
    np.savez(tmp_path / "v.npz", data=xyz_ramp())
    (tmp_path / "volume.json").write_text(json.dumps({"rotations": {"rotate_z": 90}}))
    grid = vio.load_npz_volume_as_grid(tmp_path, spacing=(1.0, 2.0, 3.0))
    assert tuple(d - 1 for d in grid.dimensions) == (NY, NX, NZ)
    assert tuple(grid.spacing) == (2.0, 1.0, 3.0)


# ── scalar-array lookup ──────────────────────────────────────────────────────


def test_find_volume_array_order(pv):
    img = pv.ImageData(dimensions=(3, 3, 3))
    assert vio.find_volume_array(img) is None
    img.point_data["vtkValidPointMask"] = np.ones(img.n_points, dtype=np.uint8)
    img.point_data["p"] = np.arange(img.n_points, dtype=np.float32)
    assert vio.find_volume_array(img) == ("point", "p")
    assert vio.find_volume_array(img, point_data=False) is None
    img.cell_data["vtkGhostType"] = np.zeros(img.n_cells, dtype=np.uint8)
    img.cell_data["names"] = np.array(["a"] * img.n_cells)  # not numeric
    img.cell_data["c"] = np.arange(img.n_cells, dtype=np.float32)
    assert vio.find_volume_array(img) == ("cell", "c")                           # cell before point
    img.point_data["scalars"] = np.zeros(img.n_points)
    assert vio.find_volume_array(img) == ("cell", "c")
    img.cell_data["d"] = np.zeros(img.n_cells)
    img.set_active_scalars("d", preference="cell")
    assert vio.find_volume_array(img) == ("cell", "d")                           # active before the first array
    img.cell_data["scalars"] = np.ones(img.n_cells)
    img.set_active_scalars("p", preference="point")
    assert vio.find_volume_array(img) == ("cell", "scalars")                     # "scalars" first
    assert vio.find_volume_array(img, active_first=True) == ("point", "p")       # GT renderer: active first
    np.testing.assert_array_equal(vio.volume_array_values(img, ("cell", "scalars")), np.ones(img.n_cells))


# ── cell-scalar normalization ────────────────────────────────────────────────


def test_as_cell_scalar_grid_point_data(pv):
    dims, spacing, origin = (4, 3, 2), (0.5, 1.0, 2.0), (10.0, -1.0, 3.0)
    img = pv.ImageData(dimensions=dims, spacing=spacing, origin=origin)
    vals = np.arange(img.n_points, dtype=np.float32) * 1.5
    img.point_data["density"] = vals
    img.point_data["vtkValidPointMask"] = np.ones(img.n_points, dtype=np.uint8)
    img.point_data["vtkGhostType"] = np.zeros(img.n_points, dtype=np.uint8)
    out = vio.as_cell_scalar_grid(img)
    assert out is not img
    assert tuple(out.dimensions) == (5, 4, 3)
    assert tuple(out.spacing) == spacing
    np.testing.assert_allclose(out.origin, [10.0 - 0.25, -1.5, 2.0])
    np.testing.assert_array_equal(np.asarray(out.cell_data["scalars"]), vals)  # copied, same (x fastest) order
    assert list(out.cell_data.keys()) == ["scalars"]
    assert len(out.point_data.keys()) == 0
    # every voxel is centred on its sample point
    np.testing.assert_allclose(out.cell_centers().points, img.points)
    # bounds grow by half a spacing on every side
    b_in, b_out = np.array(img.bounds), np.array(out.bounds)
    half = np.repeat(np.array(spacing) / 2, 2) * np.array([-1, 1] * 3)
    np.testing.assert_allclose(b_out, b_in + half)


def test_as_cell_scalar_grid_cell_data_renamed_and_vtk_dropped(pv):
    img = pv.ImageData(dimensions=(3, 3, 3))
    img.cell_data["vtkGhostType"] = np.zeros(img.n_cells, dtype=np.uint8)
    img.cell_data["rho"] = np.arange(img.n_cells, dtype=np.float64)
    img.point_data["vtkValidPointMask"] = np.ones(img.n_points, dtype=np.uint8)
    out = vio.as_cell_scalar_grid(img)
    assert out is img
    assert list(out.cell_data.keys()) == ["scalars"]
    np.testing.assert_array_equal(np.asarray(out.cell_data["scalars"]), np.arange(8))
    assert not any(k.lower().startswith("vtk") for k in out.point_data.keys())


def test_as_cell_scalar_grid_prefers_scalars(pv):
    img = pv.ImageData(dimensions=(3, 3, 3))
    img.cell_data["other"] = np.zeros(img.n_cells)
    img.cell_data["scalars"] = np.ones(img.n_cells)
    out = vio.as_cell_scalar_grid(img)
    np.testing.assert_array_equal(np.asarray(out.cell_data["scalars"]), np.ones(8))


def test_as_cell_scalar_grid_errors(pv):
    img = pv.ImageData(dimensions=(3, 3, 3))
    img.point_data["vtkValidPointMask"] = np.ones(img.n_points, dtype=np.uint8)
    with pytest.raises(ValueError, match="no numeric scalar array"):
        vio.as_cell_scalar_grid(img)
    vec = pv.ImageData(dimensions=(3, 3, 3))
    vec.point_data["v"] = np.zeros((vec.n_points, 3))
    with pytest.raises(ValueError, match="3 components"):
        vio.as_cell_scalar_grid(vec)
    with pytest.raises(ValueError, match="ImageData"):
        vio.as_cell_scalar_grid(pv.PolyData(np.zeros((3, 3))))


def test_load_volume_grid_point_vti_is_converted(tmp_path, pv):
    img = pv.ImageData(dimensions=(4, 3, 2))
    img.point_data["f"] = np.arange(img.n_points, dtype=np.float32)
    img.save(str(tmp_path / "data.vti"))
    (tmp_path / "metadata.json").write_text("{}")
    (tmp_path / "surface.vtp").write_text("")
    grid = vio.load_volume_grid(tmp_path)
    assert tuple(grid.dimensions) == (5, 4, 3)
    assert (tmp_path / "data.points.vti").is_file()
    assert not (tmp_path / "data.vti").exists()
    assert not (tmp_path / "metadata.json").exists() and not (tmp_path / "surface.vtp").exists()
    # a cell-data data.vti is used as is
    grid.save(str(tmp_path / "data.vti"))
    again = vio.load_volume_grid(tmp_path)
    np.testing.assert_array_equal(np.asarray(again.cell_data["scalars"]), np.arange(24))


def test_cleanup_internal_vtk_arrays(pv):
    img = pv.ImageData(dimensions=(2, 2, 2))
    img.point_data["VTKthing"] = np.zeros(img.n_points)
    img.point_data["keep"] = np.zeros(img.n_points)
    img.cell_data["vtkGhostType"] = np.zeros(img.n_cells, dtype=np.uint8)
    vio.cleanup_internal_vtk_arrays(img)
    assert list(img.point_data.keys()) == ["keep"] and len(img.cell_data.keys()) == 0
