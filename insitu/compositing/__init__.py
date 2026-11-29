"""Sort-last image compositing of per-domain renders across MPI ranks with IceT.

Every rank renders its own domain; ``RGBAStager`` copies the visible part of its premultiplied RGBA
frame to the CPU, ``CompositeOrder`` gives the exact front-to-back order of the domains for the current
camera (from the boxes collected once with ``gather_domain_boxes``), and ``icet_composite`` blends the
frames in that order and returns the result on ``display_rank``.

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


def icet_composite(rgba: torch.Tensor, order: torch.Tensor, display_rank: int = 0, viewport=None) -> torch.Tensor:
    """Composite one frame across all ranks of MPI_COMM_WORLD (collective: every rank must call).

    Args:
        rgba: [H, W, 4] float32 CPU tensor, premultiplied RGBA over a transparent background.
        order: [world_size] int64 CPU tensor, MPI ranks in front-to-back order (``CompositeOrder``).
        display_rank: rank that receives the composited image.
        viewport: ``(x, y, w, h)`` (column, row, width, height in ``rgba`` pixels) holding this rank's
            non-transparent pixels; IceT reads only this region and treats the rest as transparent.
            ``None``: the whole image (``RGBAStager`` returns the tight one).

    Returns:
        On ``display_rank`` the [H, W, 4] float32 composited RGBA; on other ranks an empty [0, 0, 4] tensor.
    """
    vp = [] if viewport is None else [int(v) for v in viewport]
    return load_icet_extension().icet_composite_rgba_ordered(rgba, order, display_rank, vp)


def aabb_from_bounds(bounds, device="cuda"):
    """``(xmin, xmax, ymin, ymax, zmin, zmax)`` -> ``(bbox_min, bbox_max)`` float32 tensors (``model.object_bbox``)."""
    import torch

    xmin, xmax, ymin, ymax, zmin, zmax = (float(b) for b in bounds)
    return (
        torch.tensor([xmin, ymin, zmin], device=device, dtype=torch.float32),
        torch.tensor([xmax, ymax, zmax], device=device, dtype=torch.float32),
    )


def gather_domain_boxes(comm, bbox) -> list:
    """All ranks' domain AABBs, indexed by rank (collective: one ``allgather``; call once, not per frame).

    ``bbox`` is this rank's ``(bbox_min, bbox_max)`` (tensors or sequences of 3 floats). Returns a list of
    ``((xmin, ymin, zmin), (xmax, ymax, zmax))`` tuples for ``CompositeOrder``.
    """
    bmin, bmax = bbox
    local = (tuple(float(v) for v in _to_list(bmin)), tuple(float(v) for v in _to_list(bmax)))
    return comm.allgather(local)


def _to_list(v):
    return v.tolist() if hasattr(v, "tolist") else list(v)


class CompositeOrder:
    """Exact front-to-back order of disjoint axis-aligned domains for any camera position.

    The domains of a recursive bisection (``insitu.decomposition``) form a binary space partition: at every
    split the half that contains the camera is in front of the other half. The tree is rebuilt from the boxes
    alone (at each level, an axis-aligned plane that separates the boxes into two non-empty groups), so this
    works for any set of boxes that such planes can separate. Boxes that cannot be separated (overlapping
    domains) fall back to sorting by the distance from the camera to the box centres, which is only
    approximately front to back.
    """

    def __init__(self, boxes):
        self.boxes = [(tuple(map(float, lo)), tuple(map(float, hi))) for lo, hi in boxes]
        extent = max((hi[a] - lo[a] for lo, hi in self.boxes for a in range(3)), default=1.0)
        self._tol = 1e-6 * max(extent, 1e-12)
        self.tree = self._build(list(range(len(self.boxes))))
        self.exact = self.tree is not None

    def _build(self, idx):
        if len(idx) == 1:
            return idx[0]
        for axis in range(3):
            for cut in sorted({self.boxes[i][1][axis] for i in idx}):
                below = [i for i in idx if self.boxes[i][1][axis] <= cut + self._tol]
                above = [i for i in idx if self.boxes[i][0][axis] >= cut - self._tol]
                if below and above and len(below) + len(above) == len(idx) and not set(below) & set(above):
                    left, right = self._build(below), self._build(above)
                    if left is None or right is None:
                        return None
                    return (axis, cut, left, right)
        return None

    def ranks(self, cam_pos) -> list:
        """Rank indices front to back as seen from ``cam_pos`` (3 floats or a tensor)."""
        c = [float(v) for v in _to_list(cam_pos)]
        if not self.exact:
            centres = [[(lo[a] + hi[a]) / 2 for a in range(3)] for lo, hi in self.boxes]
            dist = [sum((c[a] - m[a]) ** 2 for a in range(3)) for m in centres]
            return sorted(range(len(self.boxes)), key=lambda i: dist[i])
        out, stack = [], [self.tree]
        while stack:
            node = stack.pop()
            if isinstance(node, int):
                out.append(node)
                continue
            axis, cut, below, above = node
            near, far = (below, above) if c[axis] < cut else (above, below)
            stack.append(far)
            stack.append(near)
        return out

    def __call__(self, cam_pos) -> torch.Tensor:
        """``ranks(cam_pos)`` as the [world_size] int64 CPU tensor ``icet_composite`` takes."""
        import torch

        return torch.tensor(self.ranks(cam_pos), dtype=torch.int64, device="cpu")


class RGBAStager:
    """Pack a rank's render into the CPU RGBA buffer ``icet_composite`` reads, copying only what is visible.

    ``stage(rgb, alpha)`` takes the premultiplied RGB ([1, H, W, 3] or [H, W, 3]) and alpha ([1, H, W, 1],
    [1, H, W] or [H, W, 1]) of one frame, finds the bounding rectangle of the non-transparent pixels and copies
    only that rectangle into a reused (pinned, for CUDA inputs) [H, W, 4] float32 buffer. It returns
    ``(buffer, viewport)``; pass both to ``icet_composite``. Pixels outside the viewport are stale and must not
    be read. Alpha is clamped to [0, 1]; RGB is left as rendered.
    """

    def __init__(self):
        self._buf = None

    def stage(self, rgb: torch.Tensor, alpha: torch.Tensor):
        import torch

        rgba = premultiplied_rgba_device(rgb, alpha)
        h, w = int(rgba.shape[0]), int(rgba.shape[1])
        if self._buf is None or tuple(self._buf.shape) != (h, w, 4):
            self._buf = torch.empty((h, w, 4), dtype=torch.float32, pin_memory=rgba.is_cuda)
        visible = rgba.abs().amax(dim=-1) > 0
        rows = torch.nonzero(visible.any(dim=1)).flatten()
        if rows.numel() == 0:  # nothing visible: one transparent pixel
            self._buf[0, 0].zero_()
            return self._buf, (0, 0, 1, 1)
        cols = torch.nonzero(visible.any(dim=0)).flatten()
        r0, r1, c0, c1 = (int(v) for v in torch.stack([rows[0], rows[-1], cols[0], cols[-1]]).tolist())
        self._buf[r0 : r1 + 1, c0 : c1 + 1].copy_(rgba[r0 : r1 + 1, c0 : c1 + 1], non_blocking=True)
        if rgba.is_cuda:
            torch.cuda.current_stream(rgba.device).synchronize()
        return self._buf, (c0, r0, c1 - c0 + 1, r1 - r0 + 1)


def premultiplied_rgba_device(rgb: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Premultiplied RGB + alpha -> [H, W, 4] float32 RGBA on the input device (alpha clamped to [0, 1])."""
    import torch

    rgb = rgb.detach()
    alpha = alpha.detach()
    if rgb.dim() == 4:
        rgb = rgb.squeeze(0)
    if alpha.dim() == 4:
        alpha = alpha.squeeze(0)
    elif alpha.dim() == 3 and alpha.shape[-1] != 1:  # [1, H, W]
        alpha = alpha.squeeze(0)
    if alpha.dim() == 2:
        alpha = alpha.unsqueeze(-1)
    return torch.cat([rgb.float(), alpha.float().clamp(0.0, 1.0)], dim=-1)
