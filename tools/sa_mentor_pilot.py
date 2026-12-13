"""Create a small, reproducible NN/GA/SA comparison input, not a benchmark claim."""

import argparse
import json
from pathlib import Path

from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.problem.exact import exact_reference
from tsp_hpc.problem.instances import load_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for manifest and exact reference")
    parser.add_argument("--seconds", type=float, default=0.05, help="per-invocation search limit")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    record = load_instance(root / "examples/instances/clustered-8.json")
    instance = record.instance
    execution = [{"backend": "serial", "distance_mode": "on_demand",
                  "resources": {"profile": "local-cpu"}}]
    common = {"instance_id": instance.instance_id, "solver_seed": 42, "executions": execution}
    starts = list(range(instance.n_cities))
    experiments = [
        {**common, "algorithm": "nn", "budget": {"start_cities": group, "time_limit_s": args.seconds},
         "repetitions": [0]}
        for group in [[start] for start in starts] + [starts]
    ]
    experiments.extend([
        {**common, "algorithm": algorithm, "budget": {"time_limit_s": args.seconds},
         "logical_search_ids": ["one"], "repetitions": list(range(5))}
        for algorithm in ("ga", "sa")
    ])
    for cooling in (0.99, 0.9999):
        experiments.append({**common, "algorithm": "sa", "budget": {"time_limit_s": args.seconds},
                            "parameters": {"cooling_factor": cooling},
                            "logical_search_ids": ["one"], "repetitions": list(range(5))})
    manifest = Manifest({"schema_version": 1, "instances": [record.descriptor], "experiments": experiments})
    reference = exact_reference(instance)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2) + "\n")
    (args.output / "reference.json").write_text(
        json.dumps({"schema_version": 1, "references": [reference.reference()]}, indent=2) + "\n"
    )
    print(f"Prepared {len(manifest.expand())} trials; exhaustive reference cost {reference.cost:.17g}")


if __name__ == "__main__":
    main()
