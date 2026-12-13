"""Independently validate a saved fixed-work SA scaling pilot."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from tsp_hpc.problem.instances import uniform_instance
from tsp_hpc.problem.objective import validate_solution
from tsp_hpc.reproducibility.identity import coordinate_checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    instance = uniform_instance(report["instance"]["n_cities"], seed=report["instance"]["seed"]).instance
    assert coordinate_checksum(instance.coordinates) == report["instance"]["coordinate_checksum"]
    seeds = report["seeds"]
    records = report["measurements"]
    groups = {}
    for row in records:
        key = (row["distance_mode"], row["threads"])
        groups.setdefault(key, []).append(row["wall_time_s"])
        assert len(row["chains"]) == len(seeds)
        assert row["best_index"] == min(range(len(seeds)), key=lambda i: row["chains"][i]["cost"])
        for chain in row["chains"]:
            tour = np.asarray(chain["tour"], dtype=np.int64)
            validate_solution(instance, tour, chain["cost"])
            assert chain["work"]["sa_proposals_evaluated"] == report["budget_per_chain"]["max_proposals"]
            assert chain["termination_reason"] == "work_limit"
    for mode in ("dense", "on_demand"):
        subset = [r for r in records if r["distance_mode"] == mode]
        assert len(subset) == 12
        assert all(r["chains"] == subset[0]["chains"] for r in subset)
        for threads in (1, 2, 4, 8):
            samples = groups[mode, threads]
            assert len(samples) == 3
            assert statistics.median(samples) == report["median_wall_time_s"][mode][str(threads)]
    print(json.dumps({"validated_measurements": len(records),
                      "validated_tours": sum(len(r["chains"]) for r in records),
                      "checksum": report["instance"]["coordinate_checksum"],
                      "median_wall_time_s": report["median_wall_time_s"]}, indent=2))


if __name__ == "__main__":
    main()
