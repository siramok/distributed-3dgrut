"""insitu.colmap writers, read back with the repository's COLMAP text readers (threedgrut/datasets/utils.py)."""

import os

import numpy as np
import pytest

from conftest import REPO_ROOT, fake_plotter, load_module_from_path
from insitu import cameras, colmap
from insitu.io.ply import SH_C0, write_ply_3dgs

GL_TO_CV = np.diag([1.0, -1.0, -1.0])


@pytest.fixture(scope="module")
def reader():
    # by file path: importing the threedgrut package would pull in its GUI and dataset modules
    return load_module_from_path("threedgrut_datasets_utils", REPO_ROOT / "threedgrut" / "datasets" / "utils.py")


def write_ply(path, xyz):
    n = len(xyz)
    write_ply_3dgs(path, xyz.astype(np.float32), np.full((n, 3), 1 / SH_C0, np.float32), np.full(n, 0.5, np.float32),
                   np.full((n, 3), 0.1, np.float32), np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
                   value_f32=np.arange(n, dtype=np.float32))


@pytest.fixture
def rig():
    """transforms dict of 10 look-at views around a box (as the GT renderer records them), and the FOV."""
    pl = fake_plotter(view_angle=30.0, window_size=(64, 64))
    bounds = (-1.0, 2.0, 0.0, 1.0, -3.0, 0.5)
    dist, center, _ = cameras.fit_distance_for_bounds(pl, bounds)
    dirs, _ = cameras.view_directions(4)  # 4 Fibonacci + 6 axis views
    split = cameras.split_views(len(dirs), "60,20,20", seed=1)
    transforms = {k: {"camera_angle_x": cameras.fov_x(pl), "frames": []} for k in ("train", "val", "test")}
    local = {k: 0 for k in transforms}
    for g, d in enumerate(dirs):
        cameras.look_at(pl, center + dist * d, center)
        subset = split[g]
        transforms[subset]["frames"].append(
            {"file_path": f"./{subset}/r_{local[subset]}", "rotation": 0.0,
             "transform_matrix": cameras.camera_to_world(pl).tolist()})
        local[subset] += 1
    return transforms, cameras.fov_x(pl)


def test_export_roundtrip(tmp_path, reader, rig):
    transforms, fov = rig
    xyz = np.random.default_rng(0).uniform(-1, 1, (37, 3)).astype(np.float32)
    ply = tmp_path / "random.ply"
    write_ply(ply, xyz)
    colmap.export_colmap(tmp_path, transforms, resolution=64, ply_path=ply)
    sparse = tmp_path / "sparse" / "0"

    cams = reader.read_colmap_intrinsics_text(sparse / "cameras.txt")
    assert list(cams) == [1]
    c = cams[1]
    assert (c.model, c.width, c.height) == ("PINHOLE", 64, 64)
    fx = 64 / (2 * np.tan(fov / 2))
    np.testing.assert_allclose(c.params, [fx, fx, 32.0, 32.0], rtol=1e-9)

    images = {im.name: im for im in reader.read_colmap_extrinsics_text(sparse / "images.txt")}
    ordered = [f for s in ("test", "val", "train") for f in transforms[s]["frames"]]
    assert sorted(images) == sorted(f"r_{i}.png" for i in range(len(ordered)))
    for k, frame in enumerate(ordered):  # test, val, train; ids from 1, flat names r_<k>
        im = images[f"r_{k}.png"]
        assert im.id == k + 1 and im.camera_id == 1 and len(im.xys) == 0
        # COLMAP world-to-camera (OpenCV) back to the recorded camera-to-world (OpenGL)
        R_wc, t_wc = reader.qvec_to_so3(im.qvec), np.asarray(im.tvec)
        c2w = np.asarray(frame["transform_matrix"])
        np.testing.assert_allclose(R_wc.T, c2w[:3, :3] @ GL_TO_CV, atol=1e-8)
        np.testing.assert_allclose(-R_wc.T @ t_wc, c2w[:3, 3], atol=1e-7)

    # flat images/ symlinks to the split images
    for k, frame in enumerate(ordered):
        link = tmp_path / "images" / f"r_{k}.png"
        assert link.is_symlink()
        assert os.readlink(link) == os.path.join("..", frame["file_path"][2:] + ".png")

    # split_info.txt describes the same order
    rows = [ln.split() for ln in (sparse / "split_info.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    start = 1
    for (name, count, first, last), split in zip(rows, ("test", "val", "train")):
        n = len(transforms[split]["frames"])
        assert (name, int(count), int(first), int(last)) == (split, n, start, start + n - 1)
        start += n

    pts, rgb, err = reader.read_colmap_points3D_text(sparse / "points3D.txt")
    np.testing.assert_allclose(pts, xyz, atol=1e-7)
    assert np.all(rgb == 128) and not np.any(err)


def test_export_without_ply_and_rerun(tmp_path, reader, rig):
    transforms, _ = rig
    colmap.export_colmap(tmp_path, transforms, resolution=32)
    pts, _, _ = reader.read_colmap_points3D_text(tmp_path / "sparse" / "0" / "points3D.txt")
    assert pts.shape[0] == 0
    colmap.export_colmap(tmp_path, transforms, resolution=32)  # existing symlinks are replaced
    assert len(list((tmp_path / "images").iterdir())) == sum(len(v["frames"]) for v in transforms.values())


def test_export_requires_fov(tmp_path):
    with pytest.raises(ValueError, match="camera_angle_x"):
        colmap.export_colmap(tmp_path, {"train": {"frames": []}}, resolution=8)


def _random_rotations():
    rng = np.random.default_rng(3)
    out = [np.eye(3), np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0])]
    for _ in range(50):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        out.append(q)
    return out


def test_rotation_matrix_to_quaternion_all_branches(reader):
    for R in _random_rotations():
        q = np.array(colmap.rotation_matrix_to_quaternion(R))
        assert np.linalg.norm(q) == pytest.approx(1.0)
        np.testing.assert_allclose(reader.qvec_to_so3(q), R, atol=1e-9)


def test_write_decomposition_points3d(tmp_path, reader):
    full = tmp_path / "ds"
    sparse = full / "sparse" / "0"
    sparse.mkdir(parents=True)
    rng = np.random.default_rng(1)
    parts = {}
    for n in (2, 4):
        parts[n] = []
        for i in range(n):
            d = tmp_path / f"ds-{n}" / f"domain_{i}"
            d.mkdir(parents=True)
            xyz = rng.uniform(size=(3 + i, 3)).astype(np.float32)
            parts[n].append(xyz)
            if not (n == 4 and i == 2):  # one missing random.ply is skipped
                write_ply(d / "random.ply", xyz)
    (tmp_path / "ds2K-8" / "domain_0").mkdir(parents=True)  # another dataset's split: ignored
    colmap.write_decomposition_points3d(full, sparse)
    assert sorted(p.name for p in sparse.glob("points3D-*.txt")) == ["points3D-2.txt", "points3D-4.txt"]
    pts2, _, _ = reader.read_colmap_points3D_text(sparse / "points3D-2.txt")
    np.testing.assert_allclose(pts2, np.concatenate(parts[2]), atol=1e-7)
    pts4, _, _ = reader.read_colmap_points3D_text(sparse / "points3D-4.txt")
    np.testing.assert_allclose(pts4, np.concatenate([p for i, p in enumerate(parts[4]) if i != 2]), atol=1e-7)
    # an existing file is kept
    (sparse / "points3D-2.txt").write_text("# kept\n")
    colmap.write_decomposition_points3d(full, sparse)
    assert (sparse / "points3D-2.txt").read_text() == "# kept\n"


def test_points3d_rows_chunked(tmp_path, reader):
    xyz = np.random.default_rng(2).normal(size=(11, 3)).astype(np.float32)
    rgb = np.arange(33, dtype=np.uint8).reshape(11, 3)
    with open(tmp_path / "p.txt", "w") as f:
        f.write(colmap.POINTS3D_HEADER)
        colmap.write_points3d_rows(f, xyz, rgb, chunk=4)
    pts, cols, _ = reader.read_colmap_points3D_text(tmp_path / "p.txt")
    np.testing.assert_allclose(pts, xyz, atol=1e-7)
    np.testing.assert_array_equal(cols, rgb)
    ids = [int(ln.split()[0]) for ln in (tmp_path / "p.txt").read_text().splitlines() if not ln.startswith("#")]
    assert ids == list(range(1, 12))
