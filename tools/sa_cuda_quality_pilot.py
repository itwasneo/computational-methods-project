#!/usr/bin/env python3
"""Compare randomized and nearest-neighbour-start CUDA SA as separate policies."""

import argparse
import json
import statistics
from time import perf_counter

import numpy as np

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.reproducibility.identity import coordinate_checksum
from tsp_hpc.solvers.nn.solver import NearestNeighbourSolver
from tsp_hpc.solvers.sa.cuda import solve_cuda_chains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=4096)
    parser.add_argument("--chains", type=int, default=64)
    parser.add_argument("--proposals", type=int, default=131072)
    args = parser.parse_args()
    if min(args.cities - 3, args.chains, args.proposals) < 1:
        parser.error("cities must be >=4 and chain and proposal counts positive")
    problem = TSPInstance("cuda-pilot", np.random.default_rng(2026).random((args.cities, 2)))
    nn = NearestNeighbourSolver(prepare_distances(problem, mode="on_demand"),
                                implementation="remaining-array-v1")
    start = perf_counter()
    initial = nn.solve(problem, seed=0, budget={"start_cities": [0]}, parameters={})
    nn_wall_s = perf_counter() - start

    configurations = {
        "random_default": (None, {}),
        "nn_default": (initial.best_tour, {}),
        "nn_low_temperature": (initial.best_tour, {"initial_temperature": 0.005, "cooling_factor": 0.99995}),
    }
    results = {}
    for name, (tour, parameters) in configurations.items():
        kwargs = dict(seeds=list(range(args.chains)), starting_tour=tour, lanes_per_chain=32,
                      parameters=parameters, chunk_size=512)
        solve_cuda_chains(problem, max_proposals=1, **kwargs)
        start = perf_counter()
        batch = solve_cuda_chains(problem, max_proposals=args.proposals, **kwargs)
        wall_s = perf_counter() - start
        costs = [r["cost"] for r in batch["results"]]
        results[name] = {"min": min(costs), "median": statistics.median(costs), "max": max(costs),
                         "seeds_improving_nn": sum(cost < initial.best_cost for cost in costs),
                         "sa_wall_s": wall_s, "kernel_wall_s": batch["timings"]["kernel_wall_s"],
                         "parameters": parameters}
    print(json.dumps({"arguments": vars(args), "coordinate_checksum": coordinate_checksum(problem.coordinates),
                      "nn_cost": initial.best_cost, "nn_wall_s": nn_wall_s,
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
