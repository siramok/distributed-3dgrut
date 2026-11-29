"""Sort-last image compositing of per-domain renders across MPI ranks with IceT.

Every rank renders its own domain; ``icet_composite`` blends the premultiplied RGBA frames
front to back in ``composite_order`` and returns the result on ``display_rank``.

Importing this module needs neither MPI nor IceT: the CPU-only IceT extension is compiled
(``setup_icet.py``) and loaded on first use (``load_icet_extension`` or the first
``icet_composite`` call). The caller must have
initialized MPI (``insitu.launch.init_mpi``, which also finalizes it at exit) before that call.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

# torch is imported inside the functions so that importing this module (e.g. for
# launched_under_mpi() before CUDA_VISIBLE_DEVICES is set) stays lightweight.
if TYPE_CHECKING:
    import torch

_MPI_LAUNCHER_ENV_KEYS = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_RANK",
    "MPI_LOCALNRANKS",
    "SLURM_NTASKS",
)

_icet_extension = None


def launched_under_mpi() -> bool:
    """True if the process was started by an MPI launcher (Open MPI, PMI or PMIx based) or a SLURM job step."""
    return any(os.environ.get(k) for k in _MPI_LAUNCHER_ENV_KEYS)


def load_icet_extension():
    """Build (first time only) and load the IceT extension; ``icet_composite`` calls this lazily."""
    global _icet_extension
    if _icet_extension is None:
        try:
            from . import libicet_cc as ext  # type: ignore  # prebuilt next to this file
        except ImportError:
            from .setup_icet import setup_icet

            ext = setup_icet()
        _icet_extension = ext
    return _icet_extension


def icet_composite(rgba: torch.Tensor, order: torch.Tensor, display_rank: int = 0):
    """Composite one frame across all ranks of MPI_COMM_WORLD (collective: every rank must call).

    Args:
        rgba: [H, W, 4] float32 CPU tensor, premultiplied RGBA over a transparent background.
        order: [world_size] int64 CPU tensor, MPI ranks in front-to-back order
            (``composite_order``).
        display_rank: rank that receives the composited image.

    Returns:
        (color, depth): on ``display_rank`` a [H, W, 4] float32 composited RGBA and a [H, W, 1]
        zero depth placeholder; on other ranks empty [0, 0, 4] / [0, 0, 1] tensors.
    """
    return load_icet_extension().icet_composite_rgba_ordered(rgba, order, display_rank)


def aabb_from_bounds(bounds, device="cuda"):
    """``(xmin, xmax, ymin, ymax, zmin, zmax)`` -> ``(bbox_min, bbox_max)`` float32 tensors (``model.object_bbox``)."""
    import torch

    xmin, xmax, ymin, ymax, zmin, zmax = (float(b) for b in bounds)
    return (
        torch.tensor([xmin, ymin, zmin], device=device, dtype=torch.float32),
        torch.tensor([xmax, ymax, zmax], device=device, dtype=torch.float32),
    )


def domain_distance(cam_pos: torch.Tensor, bbox) -> float:
    """Distance from the camera position to the centroid of a (min, max) domain AABB."""
    import torch

    bbox_min, bbox_max = bbox
    centroid = (bbox_min + bbox_max) / 2.0
    return float(torch.norm(cam_pos - centroid).item())


def composite_order(comm, dist: float) -> torch.Tensor:
    """Front-to-back rank order for one view: ranks sorted by their ``domain_distance``.

    Collective (one ``allgather`` of ``dist``). Returns a [world_size] int64 CPU tensor for
    ``icet_composite``.
    """
    import torch

    all_dists = comm.allgather(dist)
    order = sorted(range(comm.Get_size()), key=lambda i: all_dists[i])
    return torch.tensor(order, dtype=torch.int64, device="cpu")


def premultiplied_rgba(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """[1, H, W, 3] premultiplied RGB + [1, H, W, 1] (or [1, H, W]) alpha -> [H, W, 4] CPU RGBA.

    Alpha is clamped to [0, 1]; RGB is left as rendered.
    """
    import torch

    rgb = rgb.squeeze(0).detach().cpu()
    alpha = alpha.squeeze(0).detach().cpu()
    if alpha.dim() == 2:
        alpha = alpha.unsqueeze(-1)
    return torch.cat([rgb, alpha.clamp(0.0, 1.0)], dim=-1)
