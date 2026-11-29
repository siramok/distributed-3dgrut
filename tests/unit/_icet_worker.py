"""MPI worker of test_compositing.py::test_icet_composite_matches_numpy_over (run with mpirun -np 2).

Every rank holds a random premultiplied RGBA frame of its own "domain" (rank r spans x in [3r, 3r + 1]); two views,
from -x and from +x, give opposite front-to-back orders. Rank 0 checks the IceT result against a NumPy "over" of the
gathered frames and writes a JSON report to argv[1].
"""

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from insitu.compositing import composite_order, domain_distance, icet_composite, premultiplied_rgba  # noqa: E402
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
    rgb = (rng.uniform(0.0, 1.0, (1, H, W, 3)) * alpha).astype(np.float32)  # premultiplied
    rgba = premultiplied_rgba(torch.from_numpy(rgb), torch.from_numpy(alpha))
    frames = comm.gather(rgba.numpy().copy(), root=0)
    bbox = (torch.tensor([3.0 * rank, 0.0, 0.0]), torch.tensor([3.0 * rank + 1.0, 1.0, 1.0]))

    report = {"views": []}
    ok = True
    for cam_x in (-50.0, 50.0):
        dist = domain_distance(torch.tensor([cam_x, 0.5, 0.5]), bbox)
        order = composite_order(comm, dist)
        color, depth = icet_composite(rgba, order, display_rank=0)
        if rank == 0:
            ref = np.zeros((H, W, 4), dtype=np.float64)
            for r in order.tolist():  # front to back: C = C + (1 - A) * c_r
                ref = ref + (1.0 - ref[..., 3:4]) * frames[r]
            err = float(np.abs(color.numpy() - ref).max())
            view_ok = (tuple(color.shape) == (H, W, 4) and tuple(depth.shape) == (H, W, 1)
                       and err < 1e-5 and not bool(depth.abs().sum()))
            report["views"].append({"cam_x": cam_x, "order": order.tolist(), "max_err": err, "ok": view_ok})
            ok = ok and view_ok
        else:
            ok = ok and tuple(color.shape) == (0, 0, 4) and tuple(depth.shape) == (0, 0, 1)
    oks = comm.gather(bool(ok), root=0)
    if rank == 0:
        report["ranks_ok"] = oks
        report["size"] = size
        Path(report_path).write_text(json.dumps(report))
    comm.Barrier()
    return 0


if __name__ == "__main__":
    exit_mpi(main(sys.argv[1]))
