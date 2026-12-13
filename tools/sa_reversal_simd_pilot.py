#!/usr/bin/env python3
"""Compare scalar and explicit 256-bit in-place segment reversal."""

import argparse
import json
import re
import statistics
from time import perf_counter

import llvmlite.binding as llvm
from llvmlite import ir
import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from tsp_hpc.solvers.sa.operators import apply_reversal


@intrinsic
def swap_four_pairs(typing_context, tour, lo, hi):
    """Reverse/exchange two disjoint runs of four int64 elements."""
    signature = types.void(tour, lo, hi)

    def codegen(context, builder, sig, args):
        array = context.make_array(sig.args[0])(context, builder, args[0])
        vector = ir.VectorType(ir.IntType(64), 4)
        mask = ir.Constant(ir.VectorType(ir.IntType(32), 4), [3, 2, 1, 0])
        left = builder.bitcast(builder.gep(array.data, [args[1]]), vector.as_pointer())
        right = builder.bitcast(builder.gep(array.data, [args[2]]), vector.as_pointer())
        a = builder.load(left, align=1)
        b = builder.load(right, align=1)
        builder.store(builder.shuffle_vector(b, b, mask), left, align=1)
        builder.store(builder.shuffle_vector(a, a, mask), right, align=1)
        return context.get_dummy_value()

    return signature, codegen


@njit(inline="always")
def vector_reversal(tour, i, j):
    lo, hi = i + 1, j
    while hi - lo >= 7:
        swap_four_pairs(tour, lo, hi - 3)
        lo += 4
        hi -= 4
    while lo < hi:
        tour[lo], tour[hi] = tour[hi], tour[lo]
        lo += 1
        hi -= 1


scalar_reversal = njit(inline="always")(apply_reversal.py_func)


@njit
def exercise(tour, cuts, reverse):
    for k in range(len(cuts)):
        reverse(tour, cuts[k, 0], cuts[k, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cities", type=int, default=2048)
    parser.add_argument("--reversals", type=int, default=500_000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.cities < 8 or args.reversals < 1 or args.repeats < 1:
        parser.error("cities >= 8 and positive repetitions and reversals required")
    rng = np.random.default_rng(42)
    cuts = np.sort(rng.integers(0, args.cities, size=(args.reversals, 2), dtype=np.int64), axis=1)
    counts = {}
    timings = {"scalar": [], "vector": []}
    for repeat in range(args.repeats + 1):
        outcomes = {}
        variants = [("scalar", scalar_reversal), ("vector", vector_reversal)]
        if repeat % 2:
            variants.reverse()
        for label, fn in variants:
            tour = np.arange(args.cities, dtype=np.int64)
            start = perf_counter()
            exercise(tour, cuts, fn)
            elapsed = perf_counter() - start
            outcomes[label] = tour
            if repeat:
                timings[label].append(elapsed)
        np.testing.assert_array_equal(outcomes["scalar"], outcomes["vector"])
    for sig in exercise.signatures:
        label = "scalar" if sig[-1].dispatcher is scalar_reversal else "vector"
        assembly = exercise.inspect_asm(sig)
        counts[label] = {op: len(re.findall(rf"\b{op}\b", assembly))
                         for op in ("vpermq", "vpermpd", "vmovups", "vmovdqu", "vmovdqu64")}
    print(json.dumps({"arguments": vars(args), "cpu": str(llvm.get_host_cpu_name()),
                      "avx2": llvm.get_host_cpu_features().get("avx2", False),
                      "assembly_instruction_counts": counts, "seconds": timings,
                      "median_s": {name: statistics.median(values) for name, values in timings.items()},
                      "output_identical": True}, indent=2))


if __name__ == "__main__":
    main()
