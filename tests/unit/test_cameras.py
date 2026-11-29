"""insitu.cameras: GT camera rig (view directions, split, look-at, fitted distance) with a fake plotter.

The functions only touch ``pl.camera`` (view_angle, position, focal_point, up) and ``pl.window_size``, so a plain
namespace stands in for the PyVista plotter: no render window is created.
"""

import numpy as np
import pytest

from conftest import fake_plotter
from insitu import cameras


@pytest.mark.parametrize("views, total", [(100, 106), (200, 204), (300, 304), (400, 406), (500, 504)])
def test_view_counts(views, total):
    dirs, axis_idx = cameras.view_directions(views)
    assert dirs.shape == (total, 3)
    assert axis_idx == set(range(views, total))
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
    # the appended axis views are axis directions not within ~2.5 degrees of any Fibonacci direction
    fib = dirs[:views]
    for i in axis_idx:
        assert sorted(np.abs(dirs[i])) == [0.0, 0.0, 1.0]
        assert np.abs(fib @ dirs[i]).max() < cameras.DUPLICATE_THRESHOLD


def test_view_count_default_and_300_drops_y_axis():
    dirs, axis_idx = cameras.view_directions(0)
    assert len(dirs) == 304
    axis_dirs = {tuple(dirs[i]) for i in axis_idx}
    assert (0.0, 1.0, 0.0) not in axis_dirs and (0.0, -1.0, 0.0) not in axis_dirs
    assert len(cameras.view_directions(None)[0]) == 304


def test_fibonacci_directions_spread():
    d = cameras.fibonacci_sphere_directions(300)
    assert np.allclose(d.mean(axis=0), 0.0, atol=0.01)
    assert np.all(np.diff(d[:, 2]) < 0)  # z decreases monotonically: no repeated direction


@pytest.mark.parametrize("n_total", [106, 204, 304, 406, 504])
def test_split_sizes_and_partition(n_total):
    s = cameras.split_views(n_total, "80,10,10", seed=42)
    assert sorted(s) == list(range(n_total))
    counts = {k: sum(1 for v in s.values() if v == k) for k in ("train", "val", "test")}
    assert counts["train"] == int(round(n_total * 0.8))
    assert counts["val"] == int(round(n_total * 0.1))
    assert counts["test"] == n_total - counts["train"] - counts["val"]


def test_split_304_sizes():
    s = cameras.split_views(304, "80,10,10", seed=0)
    assert [sum(1 for v in s.values() if v == k) for k in ("train", "val", "test")] == [243, 30, 31]


def test_split_seeded_determinism():
    a = cameras.split_views(304, "80,10,10", seed=42)
    assert a == cameras.split_views(304, "80,10,10", seed=42)
    assert a != cameras.split_views(304, "80,10,10", seed=43)


@pytest.mark.parametrize("spec", ["80,10", "80,10,5", "a,b,c", "50,50,0,0"])
def test_parse_split_errors(spec):
    with pytest.raises(ValueError):
        cameras.parse_split(spec)


def test_parse_split():
    assert cameras.parse_split("70,20,10") == (70, 20, 10)


def _check_c2w(pl, eye, center):
    c2w = cameras.camera_to_world(pl)
    R = c2w[:3, :3]
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)
    np.testing.assert_allclose(c2w[:3, 3], eye)
    fwd = (center - eye) / np.linalg.norm(center - eye)
    np.testing.assert_allclose(-R[:, 2], fwd, atol=1e-9)  # OpenGL: the camera looks down -z
    np.testing.assert_array_equal(c2w[3], [0, 0, 0, 1])
    return R


@pytest.mark.parametrize("views", [100, 300])
def test_look_at_orthonormal_for_all_views(views):
    pl = fake_plotter()
    center = np.array([1.0, -2.0, 0.5])
    dirs, _ = cameras.view_directions(views)
    for d in dirs:
        eye = center + 7.0 * d
        cameras.look_at(pl, eye, center)
        up = np.array(pl.camera.up)
        assert np.linalg.norm(up) == pytest.approx(1.0)
        assert abs(np.dot(up, d)) < 1e-9  # up is perpendicular to the view direction
        R = _check_c2w(pl, eye, center)
        np.testing.assert_allclose(R[:, 1], up, atol=1e-9)


def test_look_at_degenerate_up_hint():
    """Looking straight along +-Y (parallel to the default up hint) falls back to an X up hint."""
    pl = fake_plotter()
    for sign in (1.0, -1.0):
        eye = np.array([0.0, 5.0 * sign, 0.0])
        cameras.look_at(pl, eye, np.zeros(3))
        assert np.all(np.isfinite(pl.camera.up))
        _check_c2w(pl, eye, np.zeros(3))


def test_fov_x():
    pl = fake_plotter(view_angle=30.0, window_size=(800, 400))
    assert cameras.fov_x(pl) == pytest.approx(2 * np.arctan(np.tan(np.deg2rad(15.0)) * 2.0))
    assert cameras.fov_x(fake_plotter(window_size=(512, 512))) == pytest.approx(np.deg2rad(30.0))


@pytest.mark.parametrize("window_size", [(512, 512), (800, 400), (300, 900)])
@pytest.mark.parametrize("bounds", [(0, 1, 0, 1, 0, 1), (-5.0, 3.0, 10.0, 11.0, -0.5, 7.5)])
def test_fit_distance_contains_bounds(window_size, bounds):
    """From the fitted distance in every view direction, all eight bbox corners are inside the view frustum."""
    pl = fake_plotter(view_angle=30.0, window_size=window_size)
    dist, center, radius = cameras.fit_distance_for_bounds(pl, bounds)
    b = np.reshape(bounds, (3, 2))
    np.testing.assert_allclose(center, b.mean(axis=1))
    assert radius == pytest.approx(0.5 * np.linalg.norm(b[:, 1] - b[:, 0]))
    assert dist > radius
    half_v = np.deg2rad(pl.camera.view_angle) / 2
    half_h = cameras.fov_x(pl) / 2
    corners = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]], dtype=float)
    dirs, _ = cameras.view_directions(100)
    for d in dirs:
        eye = center + dist * d
        cameras.look_at(pl, eye, center)
        c2w = cameras.camera_to_world(pl)
        cam = (corners - eye) @ c2w[:3, :3]  # camera-space coordinates (x right, y up, -z forward)
        depth = -cam[:, 2]
        assert np.all(depth > 0)
        assert np.all(np.abs(cam[:, 0]) / depth <= np.tan(half_h) + 1e-9)
        assert np.all(np.abs(cam[:, 1]) / depth <= np.tan(half_v) + 1e-9)
