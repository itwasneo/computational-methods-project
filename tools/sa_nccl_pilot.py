#!/usr/bin/env python3
"""Compare independent SA chains with and without a final NCCL minimum."""

import argparse
import ctypes
import json
import multiprocessing as mp
import platform
import statistics
import time
import traceback

import numpy as np

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.reproducibility.identity import coordinate_checksum
from sa_multigpu_pilot import batch, receive


class UniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_char * 128)]


class NCCL:
    def __init__(self):
        self.lib = ctypes.CDLL("libnccl.so")
        self.lib.ncclGetErrorString.argtypes = [ctypes.c_int]
        self.lib.ncclGetErrorString.restype = ctypes.c_char_p
        self.lib.ncclGetUniqueId.argtypes = [ctypes.POINTER(UniqueId)]
        self.lib.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.ncclCommInitRank.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int,
                                              UniqueId, ctypes.c_int]
        self.lib.ncclAllReduce.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.ncclCommDestroy.argtypes = [ctypes.c_void_p]

    def check(self, code):
        if code:
            raise RuntimeError(f"NCCL error {code}: {self.lib.ncclGetErrorString(code).decode()}")

    def unique_id(self):
        uid = UniqueId()
        self.check(self.lib.ncclGetUniqueId(ctypes.byref(uid)))
        return bytes(uid)

    def version(self):
        version = ctypes.c_int()
        self.check(self.lib.ncclGetVersion(ctypes.byref(version)))
        return version.value


def worker(rank, size, uid_bytes, connection, coordinates, proposals, lanes, chunk):
    communicator = ctypes.c_void_p()
    nccl = None
    try:
        from numba import cuda
        from tsp_hpc.solvers.sa.cuda import solve_cuda_chains

        cuda.select_device(rank)
        device = cuda.get_current_device()
        nccl = NCCL()
        uid = UniqueId.from_buffer_copy(uid_bytes)
        nccl.check(nccl.lib.ncclCommInitRank(ctypes.byref(communicator), size, uid, rank))
        instance = TSPInstance("nccl-pilot", coordinates)
        settings = dict(max_proposals=proposals, chunk_size=chunk,
                        threads_per_block=128, lanes_per_chain=lanes)
        solve_cuda_chains(instance, seeds=[0], **{**settings, "max_proposals": 1})
        name = device.name.decode() if isinstance(device.name, bytes) else device.name
        connection.send(("ready", {"name": name, "compute_capability": device.compute_capability}))
        while True:
            message = connection.recv()
            if message is None:
                break
            seeds, mode = message
            result = solve_cuda_chains(instance, seeds=seeds, **settings)
            records = []
            for expected, chain in zip(seeds, result["results"], strict=True):
                if (chain["seed"] != expected or chain["proposals"] != proposals
                        or chain["termination_reason"] != "work_limit"):
                    raise RuntimeError("incorrect chain order or work")
                records.append((chain["seed"], chain["tour"], chain["cost"],
                                chain["full_tour_evaluations"]))
            phases = result["timings"]
            if mode == "nccl":
                start = time.perf_counter()
                value = cuda.to_device(np.array([min(r[2] for r in records)], dtype=np.float64))
                address = ctypes.c_void_p(value.device_ctypes_pointer.value)
                nccl.check(nccl.lib.ncclAllReduce(address, address, 1, 8, 3, communicator, None))
                cuda.synchronize()
                phases["nccl_global_min"] = float(value.copy_to_host()[0])
                phases["nccl_phase_s_including_wait_and_transfers"] = time.perf_counter() - start
            elif mode != "independent":
                raise ValueError(f"unknown mode {mode}")
            connection.send(("result", (records, phases)))
    except BaseException:
        try:
            connection.send(("error", traceback.format_exc()))
        except (BrokenPipeError, OSError):
            pass
    finally:
        if nccl is not None and communicator:
            nccl.lib.ncclCommDestroy(communicator)
        connection.close()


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
    if args.cities < 4 or args.gpus < 1 or args.chains < args.gpus or min(
            args.proposals, args.chunk, args.repeats) < 1:
        parser.error("invalid workload or GPU count")
    library = NCCL()
    uid = library.unique_id()
    coords = np.random.default_rng(2026).random((args.cities, 2))
    ctx = mp.get_context("spawn")
    processes, connections = [], []
    try:
        for rank in range(args.gpus):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(rank, args.gpus, uid, child, coords,
                                                       args.proposals, args.lanes, args.chunk))
            process.start()
            child.close()
            processes.append(process)
            connections.append(parent)
        devices = []
        for connection in connections:
            kind, info = receive(connection)
            if kind != "ready":
                raise RuntimeError(f"unexpected worker message {kind}")
            devices.append(info)
        for mode in ("independent", "nccl"):
            batch(connections, args.chains, mode=mode)
        results, signature = [], None
        for _ in range(args.repeats):
            for mode in ("independent", "nccl"):
                run = batch(connections, args.chains, mode=mode)
                current = (run["ordered_result_sha256"], run["ordered_full_evaluations_sha256"],
                           run["cost_summary"])
                if signature is None:
                    signature = current
                if current != signature:
                    raise RuntimeError("result changed between independent and NCCL runs")
                if mode == "nccl" and any(
                        p["nccl_global_min"] != run["cost_summary"]["min"]
                        for p in run["worker_timings"]):
                    raise RuntimeError("NCCL global minimum mismatch")
                results.append({"mode": mode, **run})
        medians = {mode: statistics.median(r["wall_s"] for r in results if r["mode"] == mode)
                   for mode in ("independent", "nccl")}
        print(json.dumps({"kind": "nccl-final-min-sa-pilot", "arguments": vars(args),
                          "platform": platform.platform(), "devices": devices,
                          "nccl_version_code": library.version(),
                          "coordinate_checksum": coordinate_checksum(coords),
                          "rng": "pcg64-seeded-xoroshiro128plus-v1",
                          "timing_scope": "dispatch through CPU validation, optional NCCL min and result IPC",
                          "communicator_setup_timed": False, "runs": results, "median_wall_s": medians},
                         indent=2))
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
