"""Record genuine serial SA best-cost checkpoints for visualization, not timing."""

import argparse
import json
from pathlib import Path

from tsp_hpc.analysis import read_shards
from tsp_hpc.analysis.reports import write_report
from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.problem.instances import save_instance, uniform_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--cities", type=int, default=100)
    parser.add_argument("--proposals", type=int, default=50000)
    args = parser.parse_args()
    if args.cities < 4 or not 1 <= args.proposals <= 500000:
        parser.error("cities must be >= 4 and proposals must be 1..500000")
    record = uniform_instance(args.cities, seed=42)
    experiment = {
        "instance_id": record.instance.instance_id, "algorithm": "sa", "solver_seed": 42,
        "budget": {"max_proposals": args.proposals}, "logical_search_ids": ["diagnostic"],
        "repetitions": [0], "record_history": True,
        "history_policy": {"interval_s": 0, "max_points": 4096},
        "executions": [{"backend": "serial", "implementation": "serial-reversal-v1",
                        "distance_mode": "on_demand", "resources": {"profile": "local-cpu"}}],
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
        raise RuntimeError("diagnostic failed; preserve the output directory for inspection")
    write_report([shard], output_dir=args.output / "report", expected_manifest=manifest)
    print(f"Recorded {int(analysis.trials.iloc[0]['history_points'])} real checkpoints; outputs: {args.output}")


if __name__ == "__main__":
    main()
