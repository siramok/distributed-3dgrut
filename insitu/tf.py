"""Transfer functions: one definition shared by the GT renderer, the TF-weighted decomposition and
the init-point sampler.

``tf.json`` holds ``opacity_points`` ([[value, opacity], ...], opacity in 0..1), an optional
``value_range`` [vmin, vmax] and an optional ``colormap`` name.

What the GT renderer (as used for the paper) does, and therefore what everything else reproduces:

1. A 256-entry opacity table is built over ``value_range`` (default: the data range): entry ``i``
   is ``np.interp`` of the control points (values clipped to ``value_range``) at
   ``value_range[0] + i * (value_range[1] - value_range[0]) / 255``, times 255 (``lut255``).
2. The renderer calls ``add_volume(clim=(data_min, data_max), opacity=lut255)`` with the DATA range
   (``global_value_min/max`` of metadata.json) as ``clim``. PyVista stores the table in a uint8
   lookup table (truncating ``lut255``) and turns it into a ``vtkPiecewiseFunction`` with the 256
   entries spread evenly across ``clim`` (``LookupTable.to_opacity_tf``: alpha = uint8 / 255,
   capped at 0.998, clamped outside ``clim``), which VTK interpolates linearly.

So ``value_range`` only shapes the table; the table is stretched over the data range. When the two
differ (e.g. data 0..253, value_range 0..255) the rendered opacity of a value ``v`` is the table
read at ``v`` mapped from ``clim`` to ``value_range``, not the control points read at ``v``.

``TransferFunction.opacity(values)`` evaluates exactly that piecewise-linear function (NaN -> 0);
``lut255`` is what the GT renderer passes to PyVista (unchanged).
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

NUM_BINS = 256
MAX_ALPHA = 0.998  # pyvista LookupTable.to_opacity_tf(max_clip=0.998), used by add_volume
_CHUNK = 1 << 24   # elements per np.interp call in opacity() (bounds the float64 temporaries)


def interpolate_control_points(num_bins: int, ctrl_points: Sequence[Sequence[float]], vmin: float, vmax: float) -> np.ndarray:
    """``num_bins`` opacities * 255 (float32) at ``linspace(vmin, vmax, num_bins)``; zeros if no control points."""
    if len(ctrl_points) == 0:
        return np.zeros((num_bins,), dtype=np.float32)
    ctrl = np.array(ctrl_points, dtype=np.float64)
    vals = ctrl[:, 0]
    ys = ctrl[:, 1] * 255.0
    vals = np.clip(vals, vmin, vmax)
    order = np.argsort(vals)
    vals = vals[order]
    ys = ys[order]
    xs = np.linspace(vmin, vmax, num_bins, dtype=np.float64)
    out = np.interp(xs, vals, ys).astype(np.float32)
    return out


def _finite_range(lo, hi) -> Optional[Tuple[float, float]]:
    if lo is None or hi is None:
        return None
    lo, hi = float(lo), float(hi)
    return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) else None


@dataclass(frozen=True)
class TransferFunction:
    """A loaded ``tf.json`` (see the module docstring for the exact semantics)."""

    value_range: Optional[Tuple[float, float]]  # range the table is built over (tf.json value_range, default clim)
    lut255: np.ndarray                          # [NUM_BINS] float32, opacity * 255 (passed to add_volume by GT)
    clim: Optional[Tuple[float, float]]         # render range the table is spread over (GT add_volume clim)
    colormap: Optional[str] = None

    def opacity_points(self) -> Tuple[np.ndarray, np.ndarray]:
        """(x, alpha) of the piecewise-linear opacity function PyVista/VTK builds for the GT render."""
        xs = np.linspace(self.clim[0], self.clim[1], NUM_BINS)
        alpha = np.minimum(np.asarray(self.lut255).astype(np.uint8) / 255.0, MAX_ALPHA)
        return xs, alpha

    def opacity(self, values: np.ndarray) -> np.ndarray:
        """Rendered opacity in 0..1 (float32) of each value: the GT renderer's opacity function; NaN -> 0.

        Everything is transparent if the render range is unknown (no finite data range).
        """
        values = np.asarray(values)
        out = np.zeros(values.shape, dtype=np.float32)
        if self.clim is None or values.size == 0:
            return out
        xs, alpha = self.opacity_points()
        flat_in, flat_out = values.reshape(-1), out.reshape(-1)
        for s in range(0, flat_in.size, _CHUNK):
            chunk = flat_in[s:s + _CHUNK]
            o = np.interp(chunk, xs, alpha)
            o[np.isnan(chunk)] = 0.0
            flat_out[s:s + _CHUNK] = o
        return out


def render_range(meta: dict, values: Optional[np.ndarray] = None) -> Tuple[Optional[float], Optional[float]]:
    """The GT renderer's ``clim`` for a dataset/domain: metadata ``global_value_min/max``; where those
    are missing or null, the NaN-ignoring min/max of ``values`` (the renderer falls back to the VTI data
    range the same way); (None, None) if nothing finite is available."""
    lo, hi = meta.get("global_value_min"), meta.get("global_value_max")
    if (lo is None or hi is None) and values is not None and np.size(values):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slice
            vlo, vhi = float(np.nanmin(values)), float(np.nanmax(values))
        lo = vlo if lo is None else lo
        hi = vhi if hi is None else hi
    rng = _finite_range(lo, hi)
    return rng if rng is not None else (None, None)


def load_tf(tf_path: Path, data_min: Optional[float], data_max: Optional[float]) -> TransferFunction:
    """Load ``tf_path`` (tf.json) for data whose render range is [data_min, data_max].

    ``data_min``/``data_max`` must be what the GT renderer uses as ``clim`` (metadata.json
    ``global_value_min``/``global_value_max``); they are also the table range when tf.json has no
    ``value_range``. A missing/non-finite range (all-NaN data) gives a fully transparent TF.
    Raises FileNotFoundError if the file does not exist (callers decide what a missing TF means).
    """
    tf_path = Path(tf_path)
    if not tf_path.is_file():
        raise FileNotFoundError(f"tf.json not found at {tf_path}")
    with tf_path.open("r") as f:
        tf = json.load(f)
    clim = _finite_range(data_min, data_max)
    vmin, vmax = tf.get("value_range", [data_min, data_max])
    value_range = _finite_range(vmin, vmax)
    if value_range is None:
        lut255 = np.zeros((NUM_BINS,), dtype=np.float32)
    else:
        lut255 = interpolate_control_points(NUM_BINS, tf.get("opacity_points", []), vmin, vmax)
    return TransferFunction(value_range=value_range, lut255=lut255, clim=clim, colormap=tf.get("colormap", None))
