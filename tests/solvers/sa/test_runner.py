import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tsp_hpc.analysis import read_shards
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.problem.objective import validate_solution
from tsp_hpc.solvers.registry import SolverRegistry
from tsp_hpc.solvers.sa.solver import solver_spec


def test_registered_sa_cli_to_analysis(tmp_path):
    root = Path(__file__).resolve().parents[3]
    manifest = root / "examples/manifests/sa-fixed-work.json"
    instance = root / "examples/instances/square.json"
    identifier = json.loads(instance.read_text())["instance"]["instance_id"]
    shard = tmp_path / "sa.jsonl"
    report = tmp_path / "report"
    run = subprocess.run(
        [sys.executable, "-m", "tsp_hpc", "run", str(manifest),
         "--instance", f"{identifier}={instance}", "--output", str(shard)],
        capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    analyze = subprocess.run(
        [sys.executable, "-m", "tsp_hpc", "analyze", str(shard), "--output", str(report),
         "--manifest", str(manifest), "--references", str(root / "examples/references/square.json")],
        capture_output=True, text=True, timeout=60,
    )
    assert analyze.returncode == 0, analyze.stdout + analyze.stderr
    data = read_shards([shard])
    assert data.trials["usable"].all() and not data.diagnostics
    assert (report / "progress.csv").is_file()
    assert (report / "gaps.csv").is_file()


def test_history_pilot_contains_real_work_and_plot(tmp_path):
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / "history"
    process = subprocess.run(
        [sys.executable, str(root / "tools/sa_history_pilot.py"), "--output", str(output),
         "--cities", "4", "--proposals", "4"],
        capture_output=True, text=True, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    data = read_shards([output / "runs.jsonl"])
    row = data.trials.iloc[0]
    result = data.trial(row["attempt_id"])["logical_results"][0]["result"]
    assert row["usable"] and result["work"]["sa_proposals_evaluated"] == 4
    assert result["history"][-1]["work"]["sa_proposals_evaluated"] == 4
    assert (output / "report" / "history-1.png").is_file()


@pytest.mark.parametrize("history", [False, True])
def test_real_sa_manifest_shard_and_analysis_with_injected_registry(serial_campaign, history):
    record, manifest, bindings, output = serial_campaign(
        "sa", budget={"max_proposals": 100}, history=history,
    )
    spec = solver_spec()
    registry = SolverRegistry([spec], defaults={"sa": spec.implementation})
    summary = run_manifest(manifest, instance_paths=bindings, output_path=output, registry=registry)
    assert summary["counts"] == {"completed": 1, "failed": 0}
    trial = json.loads(output.read_text().splitlines()[0])
    assert trial["adapter"]["implementation"] == spec.implementation
    assert [item["logical_id"] for item in trial["logical_results"]] == ["second", "first", "last"]
    for entry in trial["logical_results"]:
        result = entry["result"]
        assert result["work"]["sa_proposals_evaluated"] == 100
        assert (result["history"] is not None) == history
        tour = np.array(result["best_tour"], dtype=np.int64)
        validate_solution(record.instance, tour, result["best_cost"])
    data = read_shards([output], expected_manifest=manifest)
    assert data.trials["usable"].all() and not data.diagnostics
