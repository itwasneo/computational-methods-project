import json
from pathlib import Path
import subprocess
import sys

import pytest

from tsp_hpc.analysis import read_shards
from tsp_hpc.analysis.core import ShardValidationError
from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.experiments.runner import run_manifest
from tsp_hpc.solvers.resources import available_threads
from tsp_hpc.solvers.registry import default_registry
from tsp_hpc.solvers.sa.parallel import ThreadedSimulatedAnnealingSolver


@pytest.mark.parametrize("requested", [{"timed": True}, {"record_history": True}])
def test_multicore_sa_rejects_unsupported_modes_at_capability_resolution(requested):
    with pytest.raises(ValueError):
        default_registry().resolve("sa", implementation="reversal-threaded-v1",
                                   backend="multicore", **requested)


def campaign(serial_campaign):
    _, original, bindings, output = serial_campaign("sa", budget={"max_proposals": 300}, history=False)
    document = original.to_dict()
    document["experiments"][0]["executions"] = [
        {"backend": "serial", "implementation": "serial-reversal-v1",
         "resources": {"profile": "test", "threads_per_worker": 1}},
        {"backend": "multicore", "implementation": "reversal-threaded-v1",
         "resources": {"profile": "test", "threads_per_worker": min(2, available_threads())}},
    ]
    return Manifest(document), bindings, output


def test_real_batch_preserves_order_work_and_separate_wall_time(serial_campaign):
    manifest, bindings, output = campaign(serial_campaign)
    summary = run_manifest(manifest, instance_paths=bindings, output_path=output)
    assert summary["schema_version"] == 4
    assert summary["counts"] == {"completed": 2, "failed": 0}
    serial, batch, _ = [json.loads(line) for line in output.read_text().splitlines()]
    assert [entry["seed"] for entry in batch["logical_results"]] == [
        entry["seed"] for entry in serial["logical_results"]]
    assert [entry["result"] for entry in batch["logical_results"]] == [
        entry["result"] for entry in serial["logical_results"]]
    assert batch["result"] == serial["result"]
    assert batch["timings"]["batch_wall_time_s"] <= batch["timings"]["solve_wall_time_s"]
    assert "search_time_s" not in batch["timings"]
    assert "solver_validation_time_s" not in batch["timings"]
    data = read_shards([output], expected_manifest=manifest)
    assert data.trials["usable"].all() and not data.diagnostics
    row = data.trials.loc[data.trials["backend"].eq("multicore")].iloc[0]
    assert row["batch_wall_time_s"] == batch["timings"]["batch_wall_time_s"]
    assert row["search_time_s"] != row["search_time_s"]  # missing, not a sum of overlapping clocks


def test_mixed_campaign_batches_sa_chains_but_not_ga_populations(serial_campaign):
    manifest, bindings, output = campaign(serial_campaign)
    document = manifest.to_dict()
    _, ga_manifest, _, _ = serial_campaign("ga", history=False)
    ga = ga_manifest.to_dict()["experiments"][0]
    ga["executions"].append({
        "backend": "multicore", "implementation": "generational-threaded-v1",
        "resources": {"profile": "test", "threads_per_worker": min(2, available_threads())},
    })
    document["experiments"].append(ga)
    mixed = Manifest(document)
    summary = run_manifest(mixed, instance_paths=bindings, output_path=output)
    assert summary["schema_version"] == 4
    assert summary["counts"] == {"completed": 4, "failed": 0}
    _, sa_batch, ga_serial, ga_threaded, _ = map(json.loads, output.read_text().splitlines())
    assert "batch_wall_time_s" in sa_batch["timings"]
    assert "batch_wall_time_s" not in ga_threaded["timings"]
    assert ga_threaded["result"] == ga_serial["result"]
    assert [entry["result"] for entry in ga_threaded["logical_results"]] == [
        entry["result"] for entry in ga_serial["logical_results"]]
    data = read_shards([output], expected_manifest=mixed)
    assert data.trials["usable"].all() and not data.diagnostics


def test_batch_failure_never_publishes_partial_chains(serial_campaign, monkeypatch):
    manifest, bindings, output = campaign(serial_campaign)
    def fail(*args, **kwargs):
        raise ArithmeticError("injected chain failure")
    monkeypatch.setattr(ThreadedSimulatedAnnealingSolver, "solve_batch", fail)
    summary = run_manifest(manifest, instance_paths=bindings, output_path=output)
    assert summary["counts"] == {"completed": 1, "failed": 1}
    _, batch, _ = [json.loads(line) for line in output.read_text().splitlines()]
    assert batch["logical_results"] == [] and batch["result"] is None
    assert batch["error"]["phase"] == "solve" and batch["error"]["logical_index"] is None
    data = read_shards([output], expected_manifest=manifest)
    assert [item["code"] for item in data.diagnostics] == ["failed_trials"]


@pytest.mark.parametrize("fault", ["seed", "batch-clock", "summed-clock"])
def test_batch_record_rejects_corruption(serial_campaign, fault):
    manifest, bindings, output = campaign(serial_campaign)
    run_manifest(manifest, instance_paths=bindings, output_path=output)
    records = [json.loads(line) for line in output.read_text().splitlines()]
    batch = records[1]
    if fault == "seed":
        batch["logical_results"][0]["seed"] += 1
    elif fault == "batch-clock":
        batch["timings"]["batch_wall_time_s"] = batch["timings"]["solve_wall_time_s"] + 1
    else:
        batch["timings"]["search_time_s"] = sum(
            item["timings"]["search_time_s"] for item in batch["logical_results"])
    output.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(ShardValidationError):
        read_shards([output])


def test_scaling_pilot_produces_shared_batch_report(tmp_path):
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / "pilot"
    process = subprocess.run(
        [sys.executable, str(root / "tools/sa_runner_scaling_pilot.py"), "--output", str(output),
         "--cities", "4", "--chains", "2", "--proposals", "4", "--repetitions", "2", "--threads", "1"],
        capture_output=True, text=True, timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    data = read_shards([output / "runs.jsonl"])
    assert len(data.trials) == 2 and data.trials["usable"].all()
    assert (output / "report" / "batch-runtime.png").is_file()
