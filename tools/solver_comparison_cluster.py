#!/usr/bin/env python3
"""Run NN, GA and SA on one matched large input using the shared runner."""

import json
from pathlib import Path

import numpy as np

from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.problem.instances import save_instance, uniform_instance
from tsp_hpc.problem.objective import validate_solution


def execution(implementation, mode="dense", threads=None):
    return {"backend": "serial" if threads is None else "multicore",
            "implementation": implementation, "distance_mode": mode,
            "resources": {"profile": "aion-cpu-comparison", "threads_per_worker": threads or 1}}


def main():
    instance_record = uniform_instance(4096, seed=2026)
    instance = instance_record.instance
    save_instance(instance_record, Path("instance.json"))
    common = {"instance_id": instance.instance_id, "solver_seed": 42, "repetitions": [0, 1, 2]}
    rows = [
        {**common, "algorithm": "nn",
         "budget": {"start_cities": np.linspace(0, instance.n_cities - 1, 12, dtype=int).tolist()},
         "executions": [execution("visited-scan-v1"), execution("remaining-array-v1"),
                        execution("visited-scan-threaded-v1", threads=4)]},
        {**common, "algorithm": "ga", "parameters": {"population_size": 40},
         "budget": {"max_generations": 80}, "logical_search_ids": ["population-0", "population-1", "population-2"],
         "executions": [execution("serial-generational-v1"), execution("serial-generational-v1", "on_demand")]},
        {**common, "algorithm": "sa", "budget": {"max_proposals": 20_000},
         "logical_search_ids": ["chain-0", "chain-1", "chain-2", "chain-3"],
         "executions": [execution("serial-reversal-v1"),
                        execution("reversal-threaded-v1", threads=1),
                        execution("reversal-threaded-v1", threads=4)]},
    ]
    manifest = Manifest({"schema_version": 1, "instances": [instance_record.descriptor], "experiments": rows})
    Path("manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2) + "\n")
    run_manifest(manifest, instance_paths={instance.instance_id: Path("instance.json")}, output_path=Path("runs.jsonl"))
    checked, trials, searches = 0, 0, {}
    with Path("runs.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["record_type"] != "trial":
                continue
            if row["outcome"] != "completed":
                raise RuntimeError(f"trial failed: {row.get('error')}")
            trials += 1
            results = [(entry["seed"], entry["result"]) for entry in row["logical_results"]]
            search_id = row["requested_plan"]["search_id"]
            if searches.setdefault(search_id, results) != results:
                raise RuntimeError("same-search execution results differ")
            for _, result in results:
                validate_solution(instance, np.asarray(result["best_tour"], dtype=np.int64),
                                  result["best_cost"])
                checked += 1
    if (trials, checked, len(searches)) != (24, 63, 9):
        raise RuntimeError(f"unexpected counts: {trials}, {checked}, {len(searches)}")
    Path("validation.json").write_text(json.dumps(
        {"trials": trials, "validated_tours": checked, "matched_searches": len(searches),
         "coordinate_checksum": instance_record.descriptor["coordinate_checksum"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
