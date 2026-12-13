#!/usr/bin/env python3
"""Generate matched inputs and compare all CPU solvers through the shared runner."""

import argparse
import json
from pathlib import Path

import numpy as np

from tsp_hpc.analysis import read_shards
from tsp_hpc.analysis.core import summary_table
from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.problem.instances import clustered_instance, save_instance, uniform_instance
from tsp_hpc.problem.objective import validate_solution
from tsp_hpc.solvers.resources import validate_threads


def execution(implementation, mode="dense", multicore_threads=None):
    return {
        "backend": "serial" if multicore_threads is None else "multicore",
        "implementation": implementation,
        "distance_mode": mode,
        "resources": {"profile": "local-cpu-comparison", "threads_per_worker": multicore_threads or 1},
    }


def experiment_rows(instance, repetitions, threads):
    common = {"instance_id": instance.instance_id, "solver_seed": 42,
              "repetitions": list(range(repetitions))}
    return [
        {**common, "algorithm": "nn",
         "budget": {"start_cities": np.linspace(0, instance.n_cities - 1, 12, dtype=int).tolist()},
         "executions": [execution("visited-scan-v1"), execution("remaining-array-v1"),
                        execution("visited-scan-threaded-v1", multicore_threads=threads)]},
        {**common, "algorithm": "ga", "parameters": {"population_size": 40},
         "budget": {"max_generations": 80}, "logical_search_ids": ["population-0", "population-1", "population-2"],
         "executions": [execution("serial-generational-v1"), execution("serial-generational-v1", "on_demand")]},
        {**common, "algorithm": "sa", "budget": {"max_proposals": 20_000},
         "logical_search_ids": ["chain-0", "chain-1", "chain-2", "chain-3"],
         "executions": [execution("serial-reversal-v1"),
                        execution("reversal-threaded-v1", multicore_threads=1),
                        execution("reversal-threaded-v1", multicore_threads=threads)]},
    ]


def verify_campaign(shard, manifest, instances):
    analysis = read_shards([shard], expected_manifest=manifest)
    if analysis.diagnostics or not analysis.trials["usable"].all():
        raise RuntimeError(f"comparison campaign failed: {analysis.diagnostics}")
    expected = {}
    checked = 0
    for row in analysis.trials.itertuples():
        trial = analysis.trial(row.attempt_id)
        logical = [(entry["seed"], entry["result"]) for entry in trial["logical_results"]]
        if expected.setdefault(row.search_id, logical) != logical:
            raise RuntimeError(f"same-search implementations diverged: {row.search_id}")
        for _, result in logical:
            validate_solution(instances[row.instance_id], np.asarray(result["best_tour"], dtype=np.int64),
                              result["best_cost"])
            checked += 1
    return analysis, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--sizes", type=int, nargs="+", default=[24, 96, 384])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 81])
    parser.add_argument("--families", nargs="+", choices=("uniform", "clustered"),
                        default=["uniform", "clustered"])
    parser.add_argument("--distance-kind", choices=("euclidean_2d", "tsplib_euc_2d"),
                        default="euclidean_2d")
    args = parser.parse_args()
    if args.repetitions < 2 or args.threads < 2:
        parser.error("at least two repetitions and two threads are required")
    if (len(set(args.sizes)) != len(args.sizes) or min(args.sizes) < 12
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.families)) != len(args.families)):
        parser.error("sizes must be distinct and >= 12; seeds and families must be distinct")
    validate_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = args.output / "instances"
    artifacts.mkdir()
    descriptors, experiments, bindings, instances, families = [], [], {}, {}, {}
    for family in args.families:
        generator = {"uniform": uniform_instance, "clustered": clustered_instance}[family]
        for cities in args.sizes:
            for seed in args.seeds:
                record = generator(cities, seed=seed, distance_kind=args.distance_kind)
                instance = record.instance
                path = artifacts / f"{family}-{cities}-{seed}.json"
                save_instance(record, path)
                descriptors.append(record.descriptor)
                experiments.extend(experiment_rows(instance, args.repetitions, args.threads))
                bindings[instance.instance_id] = path
                instances[instance.instance_id] = instance
                families[instance.instance_id] = family
    manifest = Manifest({"schema_version": 1, "instances": descriptors, "experiments": experiments})
    (args.output / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2) + "\n")
    shard = args.output / "runs.jsonl"
    run_manifest(manifest, instance_paths=bindings, output_path=shard)
    analysis, checked = verify_campaign(shard, manifest, instances)
    summary = summary_table(analysis)
    summary.insert(0, "family", summary["instance_id"].map(families))
    summary = summary.sort_values(["family", "n_cities", "instance_id", "algorithm", "implementation",
                                   "distance_mode", "threads_per_worker"])
    summary.to_csv(args.output / "summary.csv", index=False)
    print(f"Validated {len(analysis.trials)} trials, {checked} logical tours and "
          f"{analysis.trials['search_id'].nunique()} matched searches.")


if __name__ == "__main__":
    main()
