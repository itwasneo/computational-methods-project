#!/usr/bin/env python3
"""CPU fixed-work comparator for sa_cuda_pilot.py; RNG trajectories differ."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time

import numpy as np

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.reproducibility.identity import coordinate_checksum
from tsp_hpc.solvers.sa.parallel import solve_chains
from tsp_hpc.solvers.sa.solver import SimulatedAnnealingSolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=1024)
    parser.add_argument("--chains", type=int, default=4096)
    parser.add_argument("--proposals", type=int, default=2048)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distance", choices=("dense", "on_demand"), default="on_demand")
    args = parser.parse_args()
    if min(args.cities - 3, args.chains, args.proposals, args.threads, args.repeats) < 1:
        parser.error("cities must be >=4 and all other arguments positive")
    problem = TSPInstance("cuda-pilot", np.random.default_rng(2026).random((args.cities, 2)))
    start = time.perf_counter()
    solver = SimulatedAnnealingSolver(prepare_distances(problem, mode=args.distance))
    preparation_s = time.perf_counter() - start
    kwargs = dict(seeds=list(range(args.chains)), budget={"max_proposals": args.proposals},
                  parameters={}, threads=args.threads)
    solve_chains(solver, seeds=[0], budget=kwargs["budget"], parameters={}, threads=1)
    runs, previous = [], None
    for _ in range(args.repeats):
        batch = solve_chains(solver, **kwargs)
        digest = hashlib.sha256()
        for r in batch.results:
            digest.update(r.best_tour.astype("<i8", copy=False).tobytes())
            digest.update(np.asarray([r.best_cost], dtype="<f8").tobytes())
        signature = digest.hexdigest()
        if previous is not None and signature != previous:
            raise RuntimeError("CPU fixed-work replay mismatch")
        previous = signature
        runs.append(batch.wall_time_s)
    costs = [r.best_cost for r in batch.results]
    print(json.dumps({"kind": "cpu-sa-comparison", "platform": platform.platform(),
                      "hostname": platform.node(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                      "arguments": vars(args), "rng": "PCG64",
                      "coordinate_checksum": coordinate_checksum(problem.coordinates),
                      "ordered_result_sha256": signature, "replay_identical": True,
                      "validated_chains_per_repeat": len(batch.results),
                      "cost_summary": {"min": min(costs), "median": statistics.median(costs),
                                       "max": max(costs)},
                      "preparation_s": preparation_s, "batch_wall_s": runs,
                      "median_batch_wall_s": statistics.median(runs)}, indent=2))


if __name__ == "__main__":
    main()
