"""insitu.launch helpers that need neither MPI nor a GPU: rank -> GPU mapping, timing records."""

import json
import os

import pytest

from insitu import launch


@pytest.mark.parametrize(
    "distributed, visible, expected",
    [("0,1,2,3", None, [3, 2, 1, 0]), (None, "4, 5", [5, 4]), ("2,x,3", "0", [3, 2]), ("", "", [1, 0]),
     (None, "", [1, 0]), ("GPU-abc", None, [1, 0])],
)
def test_gpu_ids_from_env(monkeypatch, distributed, visible, expected):
    for k, v in (("DISTRIBUTED_GPUS", distributed), ("CUDA_VISIBLE_DEVICES", visible)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    assert launch.gpu_ids_from_env(lambda: 2) == expected


def test_assign_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert launch.assign_gpu(3, []) == -1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""  # untouched without GPUs
    assert [launch.assign_gpu(r, [3, 2], export=False) for r in range(4)] == [3, 2, 3, 2]
    assert launch.assign_gpu(1, [7, 6]) == 6 and os.environ["CUDA_VISIBLE_DEVICES"] == "6"


def test_format_hms():
    assert launch.format_hms(0) == "00:00:00.00"
    assert launch.format_hms(3723.456) == "01:02:03.46"


def test_exit_status():
    assert launch._exit_status(None) == 0 and launch._exit_status(3) == 3
    assert launch._exit_status("boom") == 1


def test_timed_block_appends_jsonl(tmp_path):
    path = tmp_path / "logs" / "timing.jsonl"
    assert launch.timed_block("train", path, {"rank": 0}, lambda: 0) == 0
    assert launch.timed_block("render", path, {"rank": 1}, lambda: 2) == 2
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["event"], r["rank"], r["rc"]) for r in recs] == [("train", 0, 0), ("render", 1, 2)]
    assert all(r["elapsed_sec"] >= 0 and r["start_utc"] <= r["end_utc"] for r in recs)
