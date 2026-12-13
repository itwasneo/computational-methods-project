#!/usr/bin/env python3
"""Fixed-work, independent-GPU SA scaling pilot (not a registered backend)."""

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import statistics
import time
import traceback

import numpy as np

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.reproducibility.identity import coordinate_checksum


def worker(rank, connection, coordinates, proposals, lanes, chunk):
    try:
        from numba import cuda
        from tsp_hpc.solvers.sa.cuda import solve_cuda_chains

        cuda.select_device(rank)
        device = cuda.get_current_device()
        name = device.name.decode() if isinstance(device.name, bytes) else device.name
        instance = TSPInstance("multigpu-pilot", coordinates)
        settings = dict(max_proposals=proposals, chunk_size=chunk,
                        threads_per_block=128, lanes_per_chain=lanes)
        solve_cuda_chains(instance, seeds=[0], **{**settings, "max_proposals": 1})
        connection.send(("ready", {"name": name, "compute_capability": device.compute_capability}))
        while True:
            seeds = connection.recv()
            if seeds is None:
                break
            result = solve_cuda_chains(instance, seeds=seeds, **settings)
            records = []
            for expected, chain in zip(seeds, result["results"], strict=True):
                if (chain["seed"] != expected or chain["proposals"] != proposals
                        or chain["termination_reason"] != "work_limit"):
                    raise RuntimeError("incorrect chain order or work")
                records.append((chain["seed"], chain["tour"], chain["cost"],
                                chain["full_tour_evaluations"]))
            connection.send(("result", (records, result["timings"])))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()


def receive(connection):
    if not connection.poll(900):
        raise TimeoutError("GPU worker did not respond within 900 seconds")
    kind, payload = connection.recv()
    if kind == "error":
        raise RuntimeError(payload)
    return kind, payload


def batch(connections, chains, mode=None):
    count = len(connections)
    assignments = [list(range(chains * rank // count, chains * (rank + 1) // count))
                   for rank in range(count)]
    start = time.perf_counter()
    for connection, seeds in zip(connections, assignments, strict=True):
        connection.send(seeds if mode is None else (seeds, mode))
    received = [receive(connection) for connection in connections]
    elapsed = time.perf_counter() - start
    records, timings = [], []
    for kind, payload in received:
        if kind != "result":
            raise RuntimeError(f"unexpected worker message {kind}")
        chunk, phases = payload
        records.extend(chunk)
        timings.append(phases)
    if [r[0] for r in records] != list(range(chains)):
        raise RuntimeError("results not in global logical seed order")
    digest, work = hashlib.sha256(), hashlib.sha256()
    for _, tour, cost, evaluations in records:
        digest.update(tour.astype("<i8", copy=False).tobytes())
        digest.update(np.asarray([cost], dtype="<f8").tobytes())
        work.update(np.asarray([evaluations], dtype="<i8").tobytes())
    costs = [r[2] for r in records]
    return {"wall_s": elapsed, "ordered_result_sha256": digest.hexdigest(),
            "ordered_full_evaluations_sha256": work.hexdigest(),
            "cost_summary": {"min": min(costs), "median": statistics.median(costs),
                             "max": max(costs)},
            "independently_validated_chains": len(records), "worker_timings": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=1024)
    parser.add_argument("--chains", type=int, default=4096)
    parser.add_argument("--proposals", type=int, default=2048)
    parser.add_argument("--lanes", type=int, default=32, choices=(4, 8, 16, 32))
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--gpus", type=int, default=4)
    args = parser.parse_args()
    if args.cities < 4 or args.gpus not in (1, 2, 4) or args.chains < args.gpus or min(
            args.proposals, args.chunk, args.repeats) < 1:
        parser.error("invalid workload or GPU count")
    coords = np.random.default_rng(2026).random((args.cities, 2))
    ctx = mp.get_context("spawn")
    processes, connections = [], []
    try:
        for rank in range(args.gpus):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(rank, child, coords, args.proposals,
                                                       args.lanes, args.chunk))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        devices = []
        for connection in connections:
            kind, device = receive(connection)
            if kind != "ready":
                raise RuntimeError(f"unexpected worker message {kind}")
            devices.append(device)
        configs, reference = [], None
        for count in (1, 2, 4):
            if count > args.gpus:
                continue
            active = connections[:count]
            warm = batch(active, args.chains)
            runs = [batch(active, args.chains) for _ in range(args.repeats)]
            for run in [warm, *runs]:
                signature = (run["ordered_result_sha256"], run["ordered_full_evaluations_sha256"])
                if reference is None:
                    reference = signature
                if signature != reference:
                    raise RuntimeError("GPU count/repeat changed ordered results")
            configs.append({"gpus": count, "runs": runs,
                            "median_wall_s": statistics.median(r["wall_s"] for r in runs)})
        print(json.dumps({"kind": "independent-multigpu-sa-pilot", "arguments": vars(args),
                          "platform": platform.platform(), "devices": devices,
                          "coordinate_checksum": coordinate_checksum(coords),
                          "rng": "pcg64-seeded-xoroshiro128plus-v1",
                          "timing_scope": "dispatch through worker CPU validation and result IPC",
                          "warmup": "per-process JIT plus one full batch per GPU count",
                          "configurations": configs}, indent=2))
    finally:
        for connection in connections:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join()
        for connection in connections:
            connection.close()


if __name__ == "__main__":
    main()
