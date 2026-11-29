"""Shared fixtures of the CPU-only unit tests.

Run from the repository root: ``python -m pytest tests/unit -q``. Nothing here needs a GPU: CUDA is hidden
(``CUDA_VISIBLE_DEVICES=""``) and PyVista is only used for data structures and file I/O (no plotter, no render
window). Every test writes into its own ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_module_from_path(name: str, path: Path):
    """Import a single file as module ``name`` (scripts/, tests/regression/: not packages)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up while the file executes
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def synth():
    """scripts/make_synthetic_volume.py as a module (``make_volume``, ``TRANSFER_FUNCTION``)."""
    return load_module_from_path("make_synthetic_volume", REPO_ROOT / "scripts" / "make_synthetic_volume.py")


@pytest.fixture(scope="session")
def pv():
    from insitu._pyvista import import_pyvista

    return import_pyvista()


def write_tf(path: Path, tf: dict) -> Path:
    path.write_text(json.dumps(tf))
    return path


def fake_plotter(view_angle=30.0, window_size=(800, 600)):
    """Stand-in for a PyVista plotter: insitu.cameras only uses ``pl.camera`` and ``pl.window_size``."""
    cam = SimpleNamespace(view_angle=view_angle, position=[0.0, 0.0, 1.0], focal_point=[0.0, 0.0, 0.0],
                          up=[0.0, 1.0, 0.0])
    return SimpleNamespace(camera=cam, window_size=window_size)


def make_cell_grid(pv, values_zyx: np.ndarray, spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    """ImageData with cell scalars from a (nz, ny, nx) array (x fastest), as the RAW loader builds it."""
    nz, ny, nx = values_zyx.shape
    grid = pv.ImageData(dimensions=(nx + 1, ny + 1, nz + 1), spacing=spacing, origin=origin)
    grid.cell_data["scalars"] = np.ascontiguousarray(values_zyx).ravel(order="C")
    return grid


@pytest.fixture
def synthetic_dataset(tmp_path, synth, pv):
    """A prepared 24x20x16 synthetic dataset directory: data.vti (cell scalars), metadata.json, tf.json."""
    from insitu.io.metadata import dataset_metadata

    vol = synth.make_volume(24, 20, 16)
    grid = make_cell_grid(pv, vol)
    d = tmp_path / "synthetic"
    d.mkdir()
    grid.save(str(d / "data.vti"))
    meta = dataset_metadata(grid)
    (d / "metadata.json").write_text(json.dumps(meta))
    write_tf(d / "tf.json", synth.TRANSFER_FUNCTION)
    return d, grid, meta
