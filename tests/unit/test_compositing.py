"""insitu.compositing: MPI-launcher detection, front-to-back order, RGBA packing and (if MPI and the CPU-only IceT
extension are available) one 2-rank IceT composite against a NumPy "over" reference."""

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
from insitu.compositing import composite_order, domain_distance, launched_under_mpi, premultiplied_rgba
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
    """Stands in for MPI_COMM_WORLD: ``allgather`` returns the distances every rank would contribute."""

    def __init__(self, dists):
        self.dists = list(dists)
        self.calls = 0

    def Get_size(self):
        return len(self.dists)

    def allgather(self, value):
        self.calls += 1
        assert value in self.dists
        return list(self.dists)


@pytest.mark.parametrize(
    "dists, expected",
    [([3.0, 1.0, 2.0], [1, 2, 0]), ([0.5], [0]), ([1.0, 1.0, 0.0, 1.0], [2, 0, 1, 3]),  # ties: lower rank first
     ([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0], [7, 6, 5, 4, 3, 2, 1, 0])],
)
def test_composite_order(dists, expected):
    comm = FakeComm(dists)
    order = composite_order(comm, dists[0])
    assert comm.calls == 1
    assert order.dtype == torch.int64 and order.device.type == "cpu"
    assert order.tolist() == expected


def test_order_from_domain_distances():
    """Domains along x seen from -x are composited 0, 1, 2, ...; from +x in reverse."""
    boxes = [(torch.tensor([2.0 * i, 0.0, 0.0]), torch.tensor([2.0 * i + 1.0, 1.0, 1.0])) for i in range(4)]
    for cam_x, expected in ((-100.0, [0, 1, 2, 3]), (100.0, [3, 2, 1, 0])):
        cam = torch.tensor([cam_x, 0.5, 0.5])
        dists = [domain_distance(cam, b) for b in boxes]
        assert composite_order(FakeComm(dists), dists[0]).tolist() == expected


def test_domain_distance():
    bbox = (torch.tensor([0.0, 0.0, 0.0]), torch.tensor([2.0, 4.0, 6.0]))
    assert domain_distance(torch.tensor([1.0, 2.0, 3.0]), bbox) == pytest.approx(0.0)
    assert domain_distance(torch.tensor([4.0, 6.0, 3.0]), bbox) == pytest.approx(5.0)
    assert isinstance(domain_distance(torch.zeros(3), bbox), float)


def test_premultiplied_rgba():
    rgb = torch.rand(1, 5, 4, 3)
    alpha = torch.tensor(np.linspace(-0.5, 1.5, 20, dtype=np.float32).reshape(1, 5, 4, 1))
    out = premultiplied_rgba(rgb, alpha)
    assert out.shape == (5, 4, 4) and out.device.type == "cpu"
    assert torch.equal(out[..., :3], rgb[0])  # RGB as rendered
    assert out[..., 3].min() == 0.0 and out[..., 3].max() == 1.0
    assert torch.equal(out[..., 3], alpha[0, ..., 0].clamp(0, 1))
    out2 = premultiplied_rgba(rgb, alpha[..., 0])  # [1, H, W] alpha
    assert torch.equal(out, out2)
    g = premultiplied_rgba(rgb.requires_grad_(), alpha)  # detached
    assert not g.requires_grad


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
