"""MPI worker of test_compositing.py::test_icet_composite_matches_numpy_over (run with mpirun -np 2).

Every rank holds a random premultiplied RGBA frame of its own "domain" (rank r spans x in [3r, 3r + 1]); two views,
from -x and from +x, give opposite front-to-back orders. Each rank passes only the viewport of its visible pixels
(RGBAStager) and garbage outside it. Rank 0 checks the IceT result against a NumPy "over" of the gathered full
frames and writes a JSON report to argv[1].
"""

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from insitu.compositing import CompositeOrder, RGBAStager, gather_domain_boxes, icet_composite  # noqa: E402
from insitu.launch import exit_mpi, init_mpi  # noqa: E402


def main(report_path: str) -> int:
    MPI = init_mpi()
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    H, W = 9, 7
    rng = np.random.default_rng(100 + rank)
    alpha = rng.uniform(0.0, 1.0, (1, H, W, 1)).astype(np.float32)
    alpha[0, rank::3, :, 0] = 0.0      # some fully transparent rows
    alpha[0, :, rank, 0] = 1.0         # and an opaque column
    alpha[0, :2, :, 0] = 0.0           # transparent border: the staged viewport is smaller than the frame
    alpha[0, :, -1 - rank:, 0] = 0.0
    rgb = (rng.uniform(0.0, 1.0, (1, H, W, 3)) * alpha).astype(np.float32)  # premultiplied
    full = np.concatenate([rgb[0], alpha[0]], axis=-1)
    frames = comm.gather(full, root=0)
    rgba, viewport = RGBAStager().stage(torch.from_numpy(rgb), torch.from_numpy(alpha))
    rgba[:2] = 7.0  # stale pixels outside the viewport must be ignored
    bbox = (torch.tensor([3.0 * rank, 0.0, 0.0]), torch.tensor([3.0 * rank + 1.0, 1.0, 1.0]))
    orderer = CompositeOrder(gather_domain_boxes(comm, bbox))

    report = {"views": []}
    ok = True
    for cam_x in (-50.0, 50.0):
        order = orderer(torch.tensor([cam_x, 0.5, 0.5]))
        color = icet_composite(rgba, order, display_rank=0, viewport=viewport)
        if rank == 0:
            ref = np.zeros((H, W, 4), dtype=np.float64)
            for r in order.tolist():  # front to back: C = C + (1 - A) * c_r
                ref = ref + (1.0 - ref[..., 3:4]) * frames[r]
            err = float(np.abs(color.numpy() - ref).max())
            view_ok = tuple(color.shape) == (H, W, 4) and err < 1e-5
            report["views"].append({"cam_x": cam_x, "order": order.tolist(), "max_err": err, "ok": view_ok})
            ok = ok and view_ok
        else:
            ok = ok and tuple(color.shape) == (0, 0, 4)
    oks = comm.gather(bool(ok), root=0)
    if rank == 0:
        report["ranks_ok"] = oks
        report["size"] = size
        Path(report_path).write_text(json.dumps(report))
    comm.Barrier()
    return 0


if __name__ == "__main__":
    exit_mpi(main(sys.argv[1]))
