#!/usr/bin/env python3
"""Verify an independent multi-GPU pilot summary against its fixed work."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from tsp_hpc.reproducibility.identity import coordinate_checksum


def check(path):
    report = json.loads(path.read_text())
    args = report["arguments"]
    if report["kind"] != "independent-multigpu-sa-pilot":
        raise ValueError("unexpected report type")
    expected = coordinate_checksum(np.random.default_rng(2026).random((args["cities"], 2)))
    if report["coordinate_checksum"] != expected:
        raise ValueError("input checksum mismatch")
    if len(report["devices"]) != args["gpus"]:
        raise ValueError("device count mismatch")
    reference = None
    expected_counts = [n for n in (1, 2, 4) if n <= args["gpus"]]
    configs = report["configurations"]
    if [c["gpus"] for c in configs] != expected_counts:
        raise ValueError("GPU configuration mismatch")
    for config in configs:
        runs = config["runs"]
        if len(runs) != args["repeats"]:
            raise ValueError("repeat count mismatch")
        for run in runs:
            if (not math.isfinite(run["wall_s"]) or run["wall_s"] <= 0
                    or run["independently_validated_chains"] != args["chains"]
                    or len(run["worker_timings"]) != config["gpus"]):
                raise ValueError("invalid timing, workers, or validation count")
            signature = (run["ordered_result_sha256"], run["ordered_full_evaluations_sha256"],
                         run["cost_summary"])
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError("ordered results or work mismatch")
        median = statistics.median(r["wall_s"] for r in runs)
        if median != config["median_wall_s"]:
            raise ValueError("median mismatch")
        print(f'{config["gpus"]} GPUs: {median:.3f}s')
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    check(parser.parse_args().summary)
