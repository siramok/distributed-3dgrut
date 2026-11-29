"""insitu.compositing: MPI-launcher detection, exact front-to-back order, RGBA staging and (if MPI and the CPU-only
IceT extension are available) a 2-rank IceT composite with cropped viewports against a NumPy "over" reference."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import REPO_ROOT
from insitu import compositing
from insitu.compositing import (
    CompositeOrder,
    RGBAStager,
    gather_domain_boxes,
    launched_under_mpi,
    premultiplied_rgba_device,
)
from insitu.launch import init_mpi_if_launched

LAUNCHER_KEYS = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MPI_LOCALNRANKS", "SLURM_NTASKS")


@pytest.fixture
def no_launcher(monkeypatch):
    for k in LAUNCHER_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_launcher_keys_are_the_documented_ones():
    assert set(compositing._MPI_LAUNCHER_ENV_KEYS) == set(LAUNCHER_KEYS)


def test_not_launched_under_mpi(no_launcher):
    assert launched_under_mpi() is False
    # single-process fallback without touching MPI
    assert init_mpi_if_launched() == (None, 0, 1, False)


def test_mpi_init_failure_under_launcher_raises(no_launcher):
    """Under a launcher a broken mpi4py must not turn into N independent single-process runs."""
    import insitu.launch as launch

    def broken():
        raise ImportError("no mpi4py")

    no_launcher.setenv("PMI_SIZE", "2")
    no_launcher.setattr(launch, "init_mpi", broken)
    with pytest.raises(RuntimeError, match="PMI_SIZE set.*no mpi4py"):
        launch.init_mpi_if_launched()


@pytest.mark.parametrize("key", LAUNCHER_KEYS)
def test_launched_under_mpi(no_launcher, key):
    no_launcher.setenv(key, "2")
    assert launched_under_mpi() is True
    no_launcher.setenv(key, "")  # set but empty does not count
    assert launched_under_mpi() is False


class FakeComm:
    """Stands in for MPI_COMM_WORLD: ``allgather`` returns what every rank would contribute."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def Get_size(self):
        return len(self.values)

    def allgather(self, value):
        self.calls += 1
        assert value in self.values
        return list(self.values)


def _bisect(rng, lo, hi, n):
    """Random recursive bisection of [lo, hi] into n (power of 2) boxes, unequal splits on the longest axis."""
    if n == 1:
        return [(tuple(lo), tuple(hi))]
    axis = int(np.argmax(np.subtract(hi, lo)))
    cut = lo[axis] + (hi[axis] - lo[axis]) * rng.uniform(0.15, 0.85)
    hi_a, lo_b = list(hi), list(lo)
    hi_a[axis] = lo_b[axis] = cut
    return _bisect(rng, lo, hi_a, n // 2) + _bisect(rng, lo_b, hi, n // 2)


def _occlusion_violations(boxes, order, cam, rng, n_rays=3000):
    """Rays from cam that hit box j before box i although i is composited after j (0 = valid front-to-back)."""
    lo = np.array([b[0] for b in boxes])
    hi = np.array([b[1] for b in boxes])
    pos = {r: k for k, r in enumerate(order)}
    targets = lo[rng.integers(len(boxes), size=n_rays)] + rng.uniform(size=(n_rays, 3)) * (hi - lo)[
        rng.integers(len(boxes), size=n_rays)]
    bad = 0
    for t in targets:
        d = t - cam
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (lo - cam) / d, (hi - cam) / d
        tn = np.nanmax(np.minimum(t0, t1), axis=1)
        tf = np.nanmin(np.maximum(t0, t1), axis=1)
        hit = np.nonzero((tf > tn) & (tf > 0))[0]
        seq = [pos[i] for i in hit[np.argsort(tn[hit])]]
        bad += any(a > b for a, b in zip(seq, seq[1:]))
    return bad


def test_gather_domain_boxes():
    mine = (torch.tensor([0.0, 1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0]))
    local = ((0.0, 1.0, 2.0), (3.0, 4.0, 5.0))
    comm = FakeComm([local, ((3.0, 1.0, 2.0), (6.0, 4.0, 5.0))])
    assert gather_domain_boxes(comm, mine) == comm.values
    assert comm.calls == 1


def test_composite_order_along_a_line():
    """Domains along x seen from -x are composited 0, 1, 2, ...; from +x in reverse."""
    boxes = [((2.0 * i, 0.0, 0.0), (2.0 * i + 2.0, 1.0, 1.0)) for i in range(4)]
    order = CompositeOrder(boxes)
    assert order.exact
    assert order(torch.tensor([-100.0, 0.5, 0.5])).tolist() == [0, 1, 2, 3]
    out = order([100.0, 0.5, 0.5])
    assert out.dtype == torch.int64 and out.device.type == "cpu" and out.tolist() == [3, 2, 1, 0]
    assert CompositeOrder([((0, 0, 0), (1, 1, 1))])([5, 5, 5]).tolist() == [0]


@pytest.mark.parametrize("n", [2, 4, 8, 16, 32])
def test_composite_order_is_front_to_back(n):
    """The exact order never composites an occluder behind what it occludes; the centroid order does at scale."""
    rng = np.random.default_rng(n)
    centroid_bad = 0
    for _ in range(4):
        boxes = _bisect(rng, [0.0, 0.0, 0.0], list(rng.uniform(1, 4, 3)), n)
        order = CompositeOrder(boxes)
        assert order.exact and sorted(order.ranks([0, 0, 0])) == list(range(n))
        for _ in range(5):
            cam = rng.normal(size=3)
            cam = cam / np.linalg.norm(cam) * rng.uniform(4, 12) + 1.5
            assert _occlusion_violations(boxes, order.ranks(cam), cam, rng) == 0
            centres = np.array([(np.add(lo, hi)) / 2 for lo, hi in boxes])
            centroid_bad += _occlusion_violations(boxes, list(np.argsort(np.linalg.norm(centres - cam, axis=1))), cam, rng)
    if n >= 16:
        assert centroid_bad > 0


def test_composite_order_falls_back_for_overlapping_boxes():
    boxes = [((0, 0, 0), (2, 2, 2)), ((1, 1, 1), (3, 3, 3)), ((10, 0, 0), (11, 1, 1))]
    order = CompositeOrder(boxes)
    assert not order.exact
    assert order([20.0, 0.5, 0.5]).tolist() == [2, 1, 0]  # centroid distance


def test_premultiplied_rgba_device():
    rgb = torch.rand(1, 5, 4, 3)
    alpha = torch.tensor(np.linspace(-0.5, 1.5, 20, dtype=np.float32).reshape(1, 5, 4, 1))
    out = premultiplied_rgba_device(rgb, alpha)
    assert out.shape == (5, 4, 4) and out.device.type == "cpu"
    assert torch.equal(out[..., :3], rgb[0])  # RGB as rendered
    assert torch.equal(out[..., 3], alpha[0, ..., 0].clamp(0, 1))
    assert torch.equal(out, premultiplied_rgba_device(rgb, alpha[..., 0]))  # [1, H, W] alpha
    assert torch.equal(out, premultiplied_rgba_device(rgb[0], alpha[0]))  # [H, W, C]
    assert not premultiplied_rgba_device(rgb.requires_grad_(), alpha).requires_grad  # detached


def test_rgba_stager_copies_only_the_visible_rectangle():
    H, W = 12, 10
    rgb = torch.zeros(1, H, W, 3)
    alpha = torch.zeros(1, H, W, 1)
    alpha[0, 3:7, 2:5] = 0.5
    rgb[0, 3:7, 2:5] = 0.25
    rgb[0, 8, 6] = 0.1  # colour without alpha still counts as visible
    stager = RGBAStager()
    buf, vp = stager.stage(rgb, alpha)
    assert buf.shape == (H, W, 4) and vp == (2, 3, 5, 6)  # x = column, y = row, w, h
    x, y, w, h = vp
    full = premultiplied_rgba_device(rgb, alpha)
    assert torch.equal(buf[y : y + h, x : x + w], full[y : y + h, x : x + w])
    # the buffer is reused; a frame with nothing visible gives one transparent pixel
    buf2, vp2 = stager.stage(torch.zeros(1, H, W, 3), torch.zeros(1, H, W, 1))
    assert buf2 is buf and vp2 == (0, 0, 1, 1) and not buf2[0, 0].any()


# ── 2-rank IceT composite ────────────────────────────────────────────────────


def _icet_unavailable_reason():
    mpirun = shutil.which("mpirun")
    if mpirun is None:
        return "mpirun not on PATH"
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return "mpi4py not installed"
    icet_root = os.environ.get("ICET_DIR") or str(REPO_ROOT / "thirdparty" / "layered-icet")
    if not os.path.isfile(os.path.join(icet_root, "build", "src", "include", "IceTConfig.h")):
        return f"layered-icet is not built under {icet_root}"
    # load (or JIT-build) the CPU-only extension in a separate process, so this process never links MPI
    p = subprocess.run([sys.executable, "-c", "from insitu.compositing import load_icet_extension as f; f()"],
                       cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if p.returncode != 0:
        return "IceT extension does not build/load: " + (p.stderr.strip().splitlines() or ["?"])[-1]
    return None


@pytest.mark.mpi
def test_icet_composite_matches_numpy_over(tmp_path):
    reason = _icet_unavailable_reason()
    if reason:
        pytest.skip(reason)
    report = tmp_path / "report.json"
    env = {k: v for k, v in os.environ.items() if k not in LAUNCHER_KEYS}
    env.update(CUDA_VISIBLE_DEVICES="", OMPI_MCA_rmaps_base_oversubscribe="1", PYTHONUNBUFFERED="1")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    cmd = ["mpirun", "-np", "2", sys.executable, str(REPO_ROOT / "tests" / "unit" / "_icet_worker.py"), str(report)]
    p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=180, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    r = json.loads(report.read_text())
    assert r["size"] == 2 and r["ranks_ok"] == [True, True]
    assert [v["order"] for v in r["views"]] == [[0, 1], [1, 0]]
    for v in r["views"]:
        assert v["ok"], v
