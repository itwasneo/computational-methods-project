import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "sa_multigpu_pilot", Path(__file__).resolve().parents[3] / "tools" / "sa_multigpu_pilot.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
batch = pilot.batch


class FakeWorker:
    def __init__(self):
        self.message = None

    def send(self, message):
        self.message = message

    def poll(self, timeout):
        return True

    def recv(self):
        seeds = self.message if isinstance(self.message, list) else self.message[0]
        records = [(seed, np.array([seed, seed + 1], dtype=np.int64), float(seed), seed + 2)
                   for seed in seeds]
        return "result", (records, {"validation_s": 1.0})


def test_seed_partition_and_hash_are_independent_of_gpu_count():
    runs = [batch([FakeWorker() for _ in range(count)], 13) for count in (1, 2, 4)]
    for run in runs[1:]:
        assert run["ordered_result_sha256"] == runs[0]["ordered_result_sha256"]
        assert run["ordered_full_evaluations_sha256"] == runs[0]["ordered_full_evaluations_sha256"]
        assert run["cost_summary"] == runs[0]["cost_summary"]
        assert run["independently_validated_chains"] == 13


def test_nccl_mode_message_preserves_order():
    workers = [FakeWorker() for _ in range(2)]
    result = batch(workers, 5, mode="nccl")
    assert [worker.message for worker in workers] == [([0, 1], "nccl"), ([2, 3, 4], "nccl")]
    assert result["independently_validated_chains"] == 5


def test_worker_failure_is_propagated():
    worker = FakeWorker()
    worker.recv = lambda: ("error", "injected failure")
    with pytest.raises(RuntimeError, match="injected failure"):
        batch([worker], 2)


def test_archived_nccl_checker_rejects_bad_rank_minimum(tmp_path):
    root = Path(__file__).resolve().parents[3]
    check_spec = importlib.util.spec_from_file_location(
        "sa_check_nccl_summary", root / "tools" / "sa_check_nccl_summary.py"
    )
    checker = importlib.util.module_from_spec(check_spec)
    check_spec.loader.exec_module(checker)
    data = root / "benchmarks" / "2026-12-13" / "cluster"
    control = data / "iris-multigpu-1024.json"
    report = json.loads((data / "iris-nccl-1024.json").read_text())
    report["runs"][1]["worker_timings"][0]["nccl_global_min"] += 1
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="minimum"):
        checker.check(broken, control)
