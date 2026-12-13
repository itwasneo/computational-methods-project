#!/usr/bin/env python3
"""Experimental NUMA-aware, fixed-work composition of bounded SA batches."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import statistics
import time
import traceback
from pathlib import Path

import numpy as np

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.reproducibility.identity import coordinate_checksum
from tsp_hpc.solvers.sa.parallel import solve_chains
from tsp_hpc.solvers.sa.solver import SimulatedAnnealingSolver


def affinity_groups(workers, threads):
    """Prefer one allocated NUMA domain per worker, with no overlapping CPUs."""
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        nodes = sorted(Path(f"/sys/devices/system/cpu/cpu{cpu}").glob("node[0-9]*"))
        name = nodes[0].name if nodes else "unknown"
        groups.setdefault(name, []).append(cpu)
    remaining = [cpu for cpus in groups.values() for cpu in cpus]
    chosen = []
    for _ in range(workers):
        matching = next((cpus for cpus in groups.values() if len(cpus) >= threads), None)
        if matching is None:
            if len(remaining) < threads:
                raise ValueError("insufficient allocated CPUs")
            allocation = remaining[:threads]
        else:
            allocation = matching[:threads]
        chosen.append(allocation)
        for cpu in allocation:
            remaining.remove(cpu)
            for cpus in groups.values():
                if cpu in cpus:
                    cpus.remove(cpu)
    return chosen


def worker(conn, cpus, n, seeds, proposals, threads, distance):
    try:
        os.sched_setaffinity(0, cpus)
        problem = TSPInstance("cuda-pilot", np.random.default_rng(2026).random((n, 2)))
        solver = SimulatedAnnealingSolver(prepare_distances(problem, mode=distance))
        budget = {"max_proposals": proposals}
        solve_chains(solver, seeds=[0], budget=budget, parameters={}, threads=1)
        conn.send(("ready", sorted(os.sched_getaffinity(0))))
        while conn.recv() == "run":
            batch = solve_chains(solver, seeds=seeds, budget=budget, parameters={}, threads=threads)
            payload = []
            for result in batch.results:
                if result.work.sa_proposals_evaluated != proposals or result.termination_reason != "work_limit":
                    raise RuntimeError("chain did not complete the requested work")
                payload.append((result.best_tour.astype("<i8", copy=False).tobytes(), result.best_cost))
            conn.send(("result", payload, batch.wall_time_s))
    except BaseException:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=1024)
    parser.add_argument("--chains", type=int, default=4096)
    parser.add_argument("--proposals", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distance", choices=("dense", "on_demand"), default="on_demand")
    args = parser.parse_args()
    if min(args.cities - 3, args.chains, args.proposals, args.workers, args.threads, args.repeats) < 1:
        parser.error("cities must be >=4 and all other arguments positive")
    if args.threads > 8 or args.workers > args.chains:
        parser.error("at most eight threads per worker and one chain per worker required")
    groups = affinity_groups(args.workers, args.threads)
    instance = TSPInstance("cuda-pilot", np.random.default_rng(2026).random((args.cities, 2)))
    ctx = mp.get_context("spawn")
    processes, connections = [], []
    start = time.perf_counter()
    try:
        for index, cpus in enumerate(groups):
            lo = index * args.chains // args.workers
            hi = (index + 1) * args.chains // args.workers
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, cpus, args.cities, list(range(lo, hi)),
                                  args.proposals, args.threads, args.distance))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        for conn in connections:
            response = conn.recv()
            if response[0] != "ready":
                raise RuntimeError(str(response))
        preparation_s = time.perf_counter() - start
        runs, previous, costs = [], None, []
        for _ in range(args.repeats):
            start = time.perf_counter()
            for conn in connections:
                conn.send("run")
            responses = [conn.recv() for conn in connections]
            wall = time.perf_counter() - start
            if any(item[0] != "result" for item in responses):
                raise RuntimeError(str(responses))
            digest = hashlib.sha256()
            costs = []
            for _, payload, _ in responses:
                for tour, cost in payload:
                    digest.update(tour)
                    digest.update(np.asarray([cost], dtype="<f8").tobytes())
                    costs.append(cost)
            signature = digest.hexdigest()
            if previous is not None and signature != previous:
                raise RuntimeError("fixed-work replay mismatch")
            if len(costs) != args.chains:
                raise RuntimeError("incomplete chain result batch")
            previous = signature
            runs.append({"wall_including_ipc_s": wall, "worker_batch_wall_s": [r[2] for r in responses]})
        print(json.dumps({"kind": "cpu-sa-multiprocess", "hostname": platform.node(),
                          "arguments": vars(args), "affinity_groups": groups,
                          "coordinate_checksum": coordinate_checksum(instance.coordinates),
                          "ordered_result_sha256": signature, "replay_identical": True,
                          "validated_chains_per_repeat": len(costs),
                          "cost_summary": {"min": min(costs), "median": statistics.median(costs),
                                           "max": max(costs)},
                          "preparation_s": preparation_s, "runs": runs,
                          "median_wall_including_ipc_s": statistics.median(
                              r["wall_including_ipc_s"] for r in runs)}, indent=2))
    finally:
        for conn in connections:
            try:
                conn.send("stop")
            except (BrokenPipeError, OSError):
                pass
            conn.close()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    main()
