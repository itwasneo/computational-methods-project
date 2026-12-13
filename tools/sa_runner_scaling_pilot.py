"""Reproducible fixed-work SA scaling through the shared runner and analysis."""

import argparse
import json
from pathlib import Path

from tsp_hpc.analysis import read_shards
from tsp_hpc.analysis.reports import write_report
from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.problem.instances import save_instance, uniform_instance
from tsp_hpc.solvers.resources import validate_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--cities", type=int, default=200)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--proposals", type=int, default=100000)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--mode", choices=("dense", "on_demand"), default="dense")
    args = parser.parse_args()
    if args.cities < 2 or args.chains < 1 or args.proposals < 0 or args.repetitions < 1:
        parser.error("invalid city, chain, proposal or repetition count")
    if len(set(args.threads)) != len(args.threads):
        parser.error("thread counts must be distinct")
    for threads in args.threads:
        validate_threads(threads)
    record = uniform_instance(args.cities, seed=42)
    experiment = {
        "instance_id": record.instance.instance_id, "algorithm": "sa", "solver_seed": 42,
        "budget": {"max_proposals": args.proposals},
        "logical_search_ids": [f"chain-{i}" for i in range(args.chains)],
        "repetitions": list(range(args.repetitions)),
        "executions": [{"backend": "multicore", "implementation": "reversal-threaded-v1",
                        "distance_mode": args.mode, "resources": {"profile": "local-cpu",
                        "workers": 1, "threads_per_worker": threads}} for threads in args.threads],
    }
    manifest = Manifest({"schema_version": 1, "instances": [record.descriptor], "experiments": [experiment]})
    args.output.mkdir(parents=True, exist_ok=False)
    instance_path = args.output / "instance.json"
    save_instance(record, instance_path)
    (args.output / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2) + "\n")
    shard = args.output / "runs.jsonl"
    summary = run_manifest(manifest, instance_paths={record.instance.instance_id: instance_path}, output_path=shard)
    analysis = read_shards([shard], expected_manifest=manifest)
    if summary["counts"]["failed"] or analysis.diagnostics:
        raise RuntimeError("campaign failed validation; preserve the output directory for inspection")
    by_search = {}
    for row in analysis.trials.itertuples():
        trial = analysis.trial(row.attempt_id)
        logical = [(item["seed"], item["result"]) for item in trial["logical_results"]]
        previous = by_search.setdefault(row.search_id, logical)
        if previous != logical:
            raise RuntimeError("thread configurations returned different fixed-work chains")
    write_report([shard], output_dir=args.output / "report", expected_manifest=manifest)
    print(f"Validated {len(analysis.trials)} trials; outputs: {args.output}")


if __name__ == "__main__":
    main()
