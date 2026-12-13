#!/usr/bin/env python3
"""Verify same-RNG pilot summaries against their known generated input and each other."""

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
    coords = np.random.default_rng(2026).random((args["cities"], 2))
    expected = coordinate_checksum(coords)
    if report["coordinate_checksum"] != expected or report["replay_identical"] is not True:
        raise ValueError(f"{path}: input checksum or replay failure")
    if report.get("validated_chains_per_repeat",
                  report.get("independently_validated_chains_per_repeat")) != args["chains"]:
        raise ValueError(f"{path}: incomplete chain count")
    if report["kind"] == "cpu-sa-multiprocess":
        times = [r["wall_including_ipc_s"] for r in report["runs"]]
        median = report["median_wall_including_ipc_s"]
        groups = report["affinity_groups"]
        if (len(groups) != args["workers"] or any(len(group) != args["threads"] for group in groups)
                or len(set().union(*groups)) != args["workers"] * args["threads"]):
            raise ValueError(f"{path}: overlapping or incomplete CPU placement")
    elif report["kind"] == "cpu-sa-comparison":
        times, median = report["batch_wall_s"], report["median_batch_wall_s"]
    elif report["kind"] == "experimental-cuda-sa-pilot":
        times = [r["end_to_end_s"] for r in report["runs"]]
        median = report["median_end_to_end_s"]
        kernel = statistics.median(r["kernel_wall_s"] for r in report["runs"])
        if kernel != report["median_kernel_wall_s"]:
            raise ValueError(f"{path}: kernel median mismatch")
    else:
        raise ValueError(f"{path}: unsupported report kind")
    if (len(times) != args["repeats"] or any(not math.isfinite(t) or t <= 0 for t in times)
            or statistics.median(times) != median):
        raise ValueError(f"{path}: invalid timing samples")
    costs = report["cost_summary"]
    if not 0 <= costs["min"] <= costs["median"] <= costs["max"] < math.inf:
        raise ValueError(f"{path}: invalid costs")
    signature = expected, args["chains"], args["proposals"], report["ordered_result_sha256"], costs
    print(f"{path.name}: {median:.3f}s, {args['chains'] * args['proposals'] / median:,.0f} proposals/s")
    return signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    args = parser.parse_args()
    signatures = [check(path) for path in args.summaries]
    if any(signature != signatures[0] for signature in signatures):
        raise SystemExit("logical work or ordered validated results do not match")
    print("Matching input, logical work and ordered result hashes.")


if __name__ == "__main__":
    main()
