#!/usr/bin/env python3
"""Verify an NCCL final-minimum pilot against an independent-GPU control."""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from tsp_hpc.reproducibility.identity import coordinate_checksum


def check(path, control_path):
    report, control = (json.loads(p.read_text()) for p in (path, control_path))
    args = report["arguments"]
    expected = coordinate_checksum(np.random.default_rng(2026).random((args["cities"], 2)))
    if report["kind"] != "nccl-final-min-sa-pilot" or report["coordinate_checksum"] != expected:
        raise ValueError("report type or input mismatch")
    if (control["coordinate_checksum"] != expected or len(report["devices"]) != args["gpus"]
            or any(control["arguments"][key] != args[key] for key in ("cities", "chains", "proposals"))):
        raise ValueError("control workload or device count mismatch")
    runs = report["runs"]
    if [r["mode"] for r in runs] != ["independent", "nccl"] * args["repeats"]:
        raise ValueError("missing or misordered measurements")
    reference = control["configurations"][-1]["runs"][0]
    signature = (reference["ordered_result_sha256"], reference["ordered_full_evaluations_sha256"],
                 reference["cost_summary"])
    for run in runs:
        if (not math.isfinite(run["wall_s"]) or run["wall_s"] <= 0
                or run["independently_validated_chains"] != args["chains"]
                or len(run["worker_timings"]) != args["gpus"]):
            raise ValueError("invalid wall time, validation count or worker count")
        observed = (run["ordered_result_sha256"], run["ordered_full_evaluations_sha256"],
                    run["cost_summary"])
        if observed != signature:
            raise ValueError("ordered outcomes differ from control")
        if run["mode"] == "nccl":
            for worker in run["worker_timings"]:
                phase = worker["nccl_phase_s_including_wait_and_transfers"]
                if (worker["nccl_global_min"] != run["cost_summary"]["min"]
                        or not math.isfinite(phase) or phase <= 0):
                    raise ValueError("invalid NCCL minimum or phase duration")
    for mode in ("independent", "nccl"):
        median = statistics.median(r["wall_s"] for r in runs if r["mode"] == mode)
        if median != report["median_wall_s"][mode]:
            raise ValueError("median mismatch")
        print(f"{mode}: {median:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("control", type=Path)
    args = parser.parse_args()
    check(args.summary, args.control)
