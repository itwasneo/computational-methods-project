"""Compare a NumPy distance-batch candidate with the strict shared dense preparation."""

import argparse
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numba
import numpy as np

from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.problem.instances import uniform_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cities", type=int, default=512)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if not 2 <= args.cities <= 2000 or args.repetitions < 2:
        parser.error("cities must be 2..2000 and repetitions must be at least 2")
    if args.output.exists():
        raise FileExistsError(args.output)
    instance = uniform_instance(args.cities, seed=42).instance
    prepared = prepare_distances(instance, mode="dense")
    coords = instance.coordinates
    baseline, candidate_times, unequal = [], [], []
    for _ in range(args.repetitions):
        baseline.append(prepare_distances(instance, mode="dense").preprocessing_time_s)
        start = perf_counter()
        dx = coords[:, 0, None] - coords[None, :, 0]
        dy = coords[:, 1, None] - coords[None, :, 1]
        candidate = np.hypot(dx, dy)
        candidate_times.append(perf_counter() - start)
        unequal.append(int(np.count_nonzero(candidate.view(np.uint64) != prepared.matrix.view(np.uint64))))
    report = {
        "scope": "local full-matrix preparation; no SA search or SIMD instruction verification",
        "instance_id": instance.instance_id, "cities": args.cities, "seed": 42,
        "python": sys.version, "numpy": np.__version__, "numba": numba.__version__,
        "platform": platform.platform(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "baseline_preprocessing_s": baseline, "candidate_preprocessing_s": candidate_times,
        "baseline_median_s": statistics.median(baseline),
        "candidate_median_s": statistics.median(candidate_times),
        "bitwise_unequal_matrix_entries": unequal,
        "candidate_temporary_array_bytes": int(dx.nbytes + dy.nbytes + candidate.nbytes),
        "note": "Strict bitwise mismatch rejects this candidate as an equivalent search representation.",
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"baseline={report['baseline_median_s']:.6g}s candidate={report['candidate_median_s']:.6g}s "
          f"unequal_entries={unequal[0]}")


if __name__ == "__main__":
    main()
