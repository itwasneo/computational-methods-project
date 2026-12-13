#!/usr/bin/env python3
"""Reproducible, experimental single-GPU fixed-work pilot; not a cluster launcher."""

import argparse
import hashlib
import json
import platform
import statistics
import time

import numba
import numpy as np
from numba import cuda

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.reproducibility.identity import coordinate_checksum
from tsp_hpc.solvers.sa.cuda import solve_cuda_chains


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=512)
    parser.add_argument("--chains", type=int, default=512)
    parser.add_argument("--proposals", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--lanes", type=int, default=1, choices=(1, 4, 8, 16, 32))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.cities < 4 or args.chains < 1 or args.proposals < 1 or args.repeats < 1:
        parser.error("cities >= 4, chains >= 1, proposals >= 1 and repeats >= 1 required")
    problem = TSPInstance("cuda-pilot", np.random.default_rng(2026).random((args.cities, 2)))
    kwargs = dict(seeds=list(range(args.chains)), max_proposals=args.proposals,
                  chunk_size=args.chunk, threads_per_block=args.threads, lanes_per_chain=args.lanes)
    solve_cuda_chains(problem, **kwargs)  # includes lazy compilation, intentionally untimed
    records = []
    previous = None
    for _ in range(args.repeats):
        start = time.perf_counter()
        result = solve_cuda_chains(problem, **kwargs)
        total = time.perf_counter() - start
        digest = hashlib.sha256()
        work_digest = hashlib.sha256()
        for seed, chain in zip(kwargs["seeds"], result["results"], strict=True):
            if (chain["seed"] != seed or chain["proposals"] != args.proposals
                    or chain["termination_reason"] != "work_limit"):
                raise RuntimeError("chain did not complete the requested work in seed order")
            digest.update(chain["tour"].astype("<i8", copy=False).tobytes())
            digest.update(np.asarray([chain["cost"]], dtype="<f8").tobytes())
            work_digest.update(np.asarray([chain["full_tour_evaluations"]], dtype="<i8").tobytes())
        signature = digest.hexdigest(), work_digest.hexdigest()
        if previous is not None and signature != previous:
            raise RuntimeError("fixed-work replay mismatch")
        previous = signature
        records.append({"end_to_end_s": total, **result["timings"]})
    device = cuda.get_current_device()
    name = device.name.decode() if isinstance(device.name, bytes) else device.name
    costs = [r["cost"] for r in result["results"]]
    print(json.dumps({"kind": "experimental-cuda-sa-pilot", "platform": platform.platform(),
                      "device": name, "compute_capability": device.compute_capability,
                      "multiprocessors": device.MULTIPROCESSOR_COUNT,
                      "proposal_grid_blocks": (args.chains * args.lanes + args.threads - 1) // args.threads,
                      "numpy": np.__version__, "numba": numba.__version__,
                      "arguments": vars(args), "rng": result["rng"],
                      "coordinate_checksum": coordinate_checksum(problem.coordinates),
                      "ordered_result_sha256": signature[0],
                      "ordered_full_evaluations_sha256": signature[1],
                      "cost_summary": {"min": min(costs), "median": statistics.median(costs),
                                       "max": max(costs)},
                      "independently_validated_chains_per_repeat": len(result["results"]),
                      "device_bytes_estimate": result["device_bytes_estimate"],
                      "replay_identical": True, "runs": records,
                      "median_end_to_end_s": statistics.median(r["end_to_end_s"] for r in records),
                      "median_kernel_wall_s": statistics.median(r["kernel_wall_s"] for r in records)},
                     indent=2))


if __name__ == "__main__":
    main()
