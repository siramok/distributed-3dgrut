"""insitu.tf: the transfer function must reproduce the opacity function PyVista/VTK builds for the GT render.

The reference is built exactly as ``Plotter.add_volume(clim=..., opacity=lut255)`` does it -- a 256-entry
``LookupTable`` with ``apply_opacity(lut255)`` and ``scalar_range = clim``, turned into the volume property's
``vtkPiecewiseFunction`` by ``VolumeProperty(lookup_table=...)`` (``LookupTable.to_opacity_tf``) -- and evaluated
with ``vtkPiecewiseFunction.GetValue``. No plotter or render window is created.
"""

import math

import numpy as np
import pytest

from conftest import write_tf
from insitu import tf as tfmod
from insitu.tf import MAX_ALPHA, NUM_BINS, load_tf, render_range

SYNTH_TF = {
    "value_range": [0.0, 255.0],
    "opacity_points": [[0.0, 0.0], [60.0, 0.0], [120.0, 0.35], [200.0, 0.8], [255.0, 1.0]],
    "colormap": "viridis",
}


def pyvista_opacity_tf(pv, lut255, clim):
    """The vtkPiecewiseFunction add_volume installs for ``opacity=lut255, clim=clim``."""
    from pyvista.plotting.colors import get_cmap_safe
    from pyvista.plotting.volume_property import VolumeProperty

    lut = pv.LookupTable()
    lut.apply_cmap(get_cmap_safe("viridis"), NUM_BINS)
    lut.apply_opacity(lut255)
    lut.scalar_range = clim
    return VolumeProperty(lookup_table=lut).GetScalarOpacity()


def pv_eval(otf, values):
    return np.array([otf.GetValue(float(v)) for v in values])


CASES = [
    # (tf.json content, data/render range clim)
    pytest.param(SYNTH_TF, (0.0, 255.0), id="value_range==clim"),
    pytest.param(SYNTH_TF, (0.0, 253.0), id="value_range!=clim"),  # the documented skull-like case
    pytest.param({k: v for k, v in SYNTH_TF.items() if k != "value_range"}, (3.0, 241.0), id="default-value_range"),
    pytest.param({"value_range": [-2.0, 10.0], "opacity_points": [[8.0, 0.9], [-1.0, 0.0], [4.0, 0.2]]},
                 (-3.5, 12.25), id="unsorted-points-float-range"),
    pytest.param({"value_range": [0.0, 1.0], "opacity_points": [[-5.0, 0.3], [0.5, 0.6], [7.0, 1.0]]},
                 (0.0, 1.0), id="points-outside-value_range"),
    pytest.param({"opacity_points": [[0.0, 0.0], [1000.0, 0.5]]}, (0.0, 1000.0), id="half-max-opacity"),
]


@pytest.mark.parametrize("tf_json, clim", CASES)
def test_opacity_matches_pyvista(tmp_path, pv, tf_json, clim):
    tf = load_tf(write_tf(tmp_path / "tf.json", tf_json), *clim)
    otf = pyvista_opacity_tf(pv, tf.lut255, clim)
    assert otf.GetSize() == NUM_BINS
    lo, hi = clim
    span = hi - lo
    values = np.concatenate([
        np.linspace(lo - 0.2 * span, hi + 0.2 * span, 1501),  # includes values clamped outside clim
        np.linspace(lo, hi, NUM_BINS),                         # exactly the table nodes
    ])
    ours = tf.opacity(values)
    assert ours.dtype == np.float32
    np.testing.assert_allclose(ours, pv_eval(otf, values), atol=1e-6, rtol=0)


def test_opacity_matches_pyvista_on_synthetic_volume(tmp_path, pv, synth):
    vol = synth.make_volume(16, 12, 10).astype(np.float32)
    clim = (float(vol.min()), float(vol.max()))
    tf = load_tf(write_tf(tmp_path / "tf.json", synth.TRANSFER_FUNCTION), *clim)
    otf = pyvista_opacity_tf(pv, tf.lut255, clim)
    flat = vol.ravel()
    np.testing.assert_allclose(tf.opacity(vol).ravel(), pv_eval(otf, flat), atol=1e-6, rtol=0)
    assert tf.opacity(vol).shape == vol.shape


def test_nan_is_transparent(tmp_path):
    # opacity 1 everywhere: a NaN would otherwise interpolate to a non-zero value
    tf = load_tf(write_tf(tmp_path / "tf.json", {"opacity_points": [[0, 1.0], [1, 1.0]]}), 0.0, 1.0)
    vals = np.array([0.0, np.nan, 0.5, np.nan, 1.0], dtype=np.float32)
    out = tf.opacity(vals)
    assert out[1] == 0.0 and out[3] == 0.0
    assert np.all(out[[0, 2, 4]] == np.float32(MAX_ALPHA))


def test_default_value_range_is_clim(tmp_path):
    tf_json = {"opacity_points": [[10.0, 0.0], [20.0, 1.0]]}
    tf = load_tf(write_tf(tmp_path / "tf.json", tf_json), 10.0, 20.0)
    assert tf.value_range == (10.0, 20.0)
    assert tf.clim == (10.0, 20.0)
    expected = np.interp(np.linspace(10.0, 20.0, NUM_BINS), [10.0, 20.0], [0.0, 255.0]).astype(np.float32)
    np.testing.assert_array_equal(tf.lut255, expected)
    assert tf.colormap is None


def test_value_range_only_shapes_table(tmp_path):
    """The table is built over value_range but stretched over clim (module docstring)."""
    tf_json = {"value_range": [0.0, 100.0], "opacity_points": [[0.0, 0.0], [100.0, 1.0]]}
    tf = load_tf(write_tf(tmp_path / "tf.json", tf_json), 0.0, 50.0)
    xs, alpha = tf.opacity_points()
    assert xs[0] == 0.0 and xs[-1] == 50.0
    # the value 25 (middle of clim) reads the middle of the table, i.e. the control points at 50
    mid = float(tf.opacity(np.array([25.0]))[0])
    assert mid == pytest.approx(0.5, abs=1.0 / 255 + 1e-6)


def test_uint8_quantization_and_cap(tmp_path):
    tf_json = {"opacity_points": [[0.0, 0.5], [1.0, 1.0]]}
    tf = load_tf(write_tf(tmp_path / "tf.json", tf_json), 0.0, 1.0)
    assert tf.lut255[0] == pytest.approx(127.5)
    xs, alpha = tf.opacity_points()
    # PyVista stores the table as uint8: 127.5 -> 127 (truncation, not rounding)
    assert alpha[0] == pytest.approx(127 / 255)
    np.testing.assert_allclose(alpha, np.minimum(np.floor(tf.lut255) / 255.0, MAX_ALPHA))
    # full opacity is capped at 0.998 (to_opacity_tf max_clip)
    assert alpha[-1] == pytest.approx(MAX_ALPHA)
    assert float(tf.opacity(np.array([1.0, 5.0])).max()) == pytest.approx(MAX_ALPHA)
    # opacity is never above the cap and is clamped outside clim
    out = tf.opacity(np.array([-1.0, 0.0, 2.0]))
    assert out[0] == pytest.approx(127 / 255) and out[2] == pytest.approx(MAX_ALPHA)


def test_chunked_evaluation_equals_single_pass(tmp_path, monkeypatch):
    tf = load_tf(write_tf(tmp_path / "tf.json", SYNTH_TF), 0.0, 255.0)
    vals = np.random.default_rng(0).uniform(-10, 270, size=1000).astype(np.float32)
    vals[::17] = np.nan
    full = tf.opacity(vals)
    monkeypatch.setattr(tfmod, "_CHUNK", 7)
    np.testing.assert_array_equal(tf.opacity(vals), full)


def test_unknown_render_range_is_transparent(tmp_path):
    p = write_tf(tmp_path / "tf.json", SYNTH_TF)
    for lo, hi in ((None, None), (float("nan"), 1.0), (0.0, math.inf)):
        tf = load_tf(p, lo, hi)
        assert tf.clim is None
        assert not np.any(tf.opacity(np.linspace(0, 255, 10)))


def test_non_finite_value_range_gives_zero_table(tmp_path):
    tf = load_tf(write_tf(tmp_path / "tf.json", {"opacity_points": [[0, 1.0], [1, 1.0]]}), float("nan"), float("nan"))
    assert tf.value_range is None
    assert not np.any(tf.lut255)


def test_empty_control_points(tmp_path):
    tf = load_tf(write_tf(tmp_path / "tf.json", {"value_range": [0, 1]}), 0.0, 1.0)
    assert not np.any(tf.lut255)
    assert not np.any(tf.opacity(np.linspace(0, 1, 5)))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_tf(tmp_path / "nope.json", 0.0, 1.0)


def test_colormap_is_kept(tmp_path):
    assert load_tf(write_tf(tmp_path / "tf.json", SYNTH_TF), 0.0, 1.0).colormap == "viridis"


def test_render_range():
    vals = np.array([np.nan, 2.0, 5.0, np.nan], dtype=np.float32)
    assert render_range({"global_value_min": 0.0, "global_value_max": 9.0}, vals) == (0.0, 9.0)
    assert render_range({}, vals) == (2.0, 5.0)
    assert render_range({"global_value_min": None, "global_value_max": 7.0}, vals) == (2.0, 7.0)
    assert render_range({}, np.array([np.nan, np.nan])) == (None, None)
    assert render_range({}, None) == (None, None)
