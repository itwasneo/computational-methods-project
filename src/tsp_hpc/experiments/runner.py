"""Registered single-process campaigns with exclusive, single-writer JSONL shards.

Manifest/input binding errors precede execution. Trial failures are records;
serialization/write failures and process interrupts abort rather than masquerade
as completed campaigns. No resume, implicit generation, or resource allocation.
"""

from collections.abc import Mapping
from datetime import datetime, timezone
from dataclasses import replace
import math
import os
from pathlib import Path
import platform
import re
import subprocess
from time import perf_counter
from uuid import uuid4

import llvmlite
import numba
import numpy as np

from tsp_hpc import __version__
from tsp_hpc.reproducibility.build import runtime_build
from tsp_hpc.reproducibility.native import compiler_observation, adapter_native_observation
from tsp_hpc.problem.distances import DEFAULT_MAX_MATRIX_BYTES, prepare_distances
from tsp_hpc.reproducibility.identity import canonical_json, stable_id
from tsp_hpc.problem.instances import load_instance
from tsp_hpc.experiments.manifests import Manifest
from tsp_hpc.solvers.registry import SolverRegistry, default_registry, validate_adapter_metadata
from tsp_hpc.solvers.validation import aggregate_results, encode_result, validate_result, validate_nested_duration
from tsp_hpc.problem.objective import validate_solution
from tsp_hpc.solvers.results import SolverResult


def _source_state() -> dict:
    """Identify this source checkout, never an unrelated caller's working tree."""
    root = Path(__file__).resolve().parents[3]
    unknown = {"revision": None, "dirty": None}
    if (Path(__file__).resolve() != root / "src/tsp_hpc/experiments/runner.py"
            or not (root / ".git").exists()):
        return unknown
    try:
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True,
                stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        git("ls-files", "--error-unmatch", "src/tsp_hpc/experiments/runner.py")
        return {"revision": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return unknown


def _memory_resources() -> dict:
    """Best-effort host/RLIMIT observations, not a cgroup or Slurm allocation claim."""
    physical, address_space = None, None
    try:
        size = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        physical = size if size > 0 else None
    except (AttributeError, OSError, ValueError):
        pass
    try:
        import resource
        soft, _ = resource.getrlimit(resource.RLIMIT_AS)
        address_space = None if soft == resource.RLIM_INFINITY else soft
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    return {"host_physical_bytes": physical, "address_space_soft_limit_bytes": address_space}


def runtime_provenance() -> dict:
    """Base runtime observation; each prepared trial supplies its solver thread ceiling.

    Environment collection is explicitly allowlisted. This is not a measurement
    of busy cores or continuous attestation against external runtime changes.
    """
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    source, build = runtime_build(Path(__file__).resolve().parents[1], __version__, _source_state())
    return {
        "versions": {"python": platform.python_version(), "tsp_hpc": __version__,
                     "numpy": np.__version__, "numba": numba.__version__,
                     "llvmlite": llvmlite.__version__},
        "source": source, "build": build, "compiler": compiler_observation(),
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "memory": _memory_resources(), "runner_workers": 1, "solver_threads": 1,
        "cpu_affinity": affinity,
        "environment": {key: os.environ[key] for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMBA_DISABLE_JIT", "NUMBA_OPT", "NUMBA_BOUNDSCHECK", "NUMBA_LOOP_VECTORIZE",
            "NUMBA_SLP_VECTORIZE", "NUMBA_ENABLE_AVX", "NUMBA_DEBUGINFO",
            "NUMBA_NUM_THREADS", "NUMBA_THREADING_LAYER", "NUMBA_CPU_NAME",
            "NUMBA_CPU_FEATURES", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK",
            "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
        ) if key in os.environ},
    }


def _execution(plan, registry):
    search, execution = plan.search, plan.execution
    spec = registry.resolve(search["algorithm"], implementation=execution.get("implementation"),
                            backend=execution["backend"], distance_kind=search["instance"]["distance_kind"],
                            distance_mode=execution["distance_mode"],
                            timed="time_limit_s" in search["budget"], record_history=search["record_history"])
    if execution["backend"] == "multicore":
        from tsp_hpc.solvers.resources import validate_threads
        if execution["resources"]["workers"] != 1:
            raise ValueError("multicore execution uses one process, not campaign workers")
        validate_threads(execution["resources"]["threads_per_worker"])
    execution["implementation"] = spec.implementation
    return execution, spec


def _write_record(stream, record) -> None:
    # Serialize fully before writing: NaN/type failures cannot write half a JSON
    # object. I/O failure or interruption can still leave a partial last line.
    line = canonical_json(record) + "\n"
    stream.write(line)
    stream.flush()
    os.fsync(stream.fileno())


def _trial(plan, execution, spec, capability_error, bindings, provenance, campaign_id, matrix_limit, schema_version=3):
    start = perf_counter()
    search = plan.search
    identifier = search["instance"]["instance_id"]
    record = {
        "schema_version": schema_version, "record_type": "trial", "campaign_id": campaign_id,
        "attempt_id": uuid4().hex, "started_at": datetime.now(timezone.utc).isoformat(),
        "requested_plan": plan.to_dict(), "effective_execution": execution,
        "execution_id": None if execution is None else stable_id(
            "execution", {"search_id": plan.search_id, "execution": execution}),
        "runtime": dict(provenance), "input": {"path": str(bindings[identifier]) if identifier in bindings else None},
        "setup_policy": "fresh-per-trial", "max_matrix_bytes": matrix_limit,
        "adapter": None, "outcome": "failed", "result": None, "error": None,
        "budget_scope": "per-logical-invocation", "logical_results": [],
        "native_execution": None if spec is None else {"required": spec.native, "verified": False, "dispatchers": []},
        "timings": {},
    }
    result = None
    logical_index = None
    phase = "capability"
    phase_start = perf_counter()
    try:
        if capability_error is not None:
            raise capability_error
        phase = "input"
        phase_start = perf_counter()
        if identifier not in bindings:
            raise ValueError(f"no input binding for {identifier!r}")
        loaded = load_instance(bindings[identifier])
        descriptor = loaded.descriptor
        record["input"].update(descriptor=descriptor, provenance=loaded.provenance)
        if descriptor != search["instance"]:
            raise ValueError("artifact descriptor does not match the manifest (including generation seed)")
        record["timings"]["input_time_s"] = perf_counter() - phase_start

        phase = "distance_preparation"
        phase_start = perf_counter()
        prepared = prepare_distances(loaded.instance, mode=execution["distance_mode"],
                                     max_matrix_bytes=matrix_limit)
        record["timings"]["distance_preparation_wall_time_s"] = perf_counter() - phase_start
        record["timings"].update(distance_warmup_time_s=prepared.jit_warmup_time_s,
                                  preprocessing_time_s=prepared.preprocessing_time_s)
        record["adapter"] = prepared.metadata

        phase = "solver_warmup"
        phase_start = perf_counter()
        if execution["backend"] == "multicore":
            threads = execution["resources"]["threads_per_worker"]
            solver = spec.factory(prepared, threads=threads)
            if getattr(solver, "threads", None) != threads:
                raise ValueError("adapter thread limit disagrees with requested resources")
            record["runtime"]["solver_threads"] = threads
        else:
            solver = spec.factory(prepared)
        record["adapter"] = validate_adapter_metadata(solver, prepared, spec)
        record["native_execution"] = adapter_native_observation(solver, spec)
        record["timings"]["solver_warmup_time_s"] = record["adapter"]["solver_warmup_time_s"]
        validate_nested_duration(record["timings"]["solver_warmup_time_s"], perf_counter() - phase_start)

        accepted = []
        concurrent = spec.backend == "multicore" and spec.logical_mode == "independent"
        invocations = plan.invocations()
        if concurrent:
            phase = "solve"
            phase_start = perf_counter()
            request = plan.search
            batch = solver.solve_batch(
                loaded.instance, seeds=[item["seed"] for item in invocations],
                budget=request["budget"], parameters=request["parameters"],
                record_history=request["record_history"], history_policy=request.get("history_policy"),
            )
            solve_time = perf_counter() - phase_start
            if (len(batch.results) != len(invocations) or len(batch.solve_wall_times_s) != len(invocations)
                    or batch.seeds != tuple(item["seed"] for item in invocations)
                    or batch.threads != execution["resources"]["threads_per_worker"]):
                raise ValueError("batch results do not match the ordered logical invocations")
            if (not math.isfinite(batch.wall_time_s) or batch.wall_time_s < 0
                    or any(not math.isfinite(wall) or wall < 0 for wall in batch.solve_wall_times_s)):
                raise ValueError("invalid batch or per-chain wall timing")
            validate_nested_duration(batch.wall_time_s, solve_time)
            record["timings"]["solve_wall_time_s"] = solve_time
            record["timings"]["batch_wall_time_s"] = batch.wall_time_s
            pending = []
            phase = "validation"
            phase_start = perf_counter()
            for invocation, item, wall in zip(invocations, batch.results, batch.solve_wall_times_s):
                if not isinstance(item, SolverResult):
                    raise TypeError("solver must return SolverResult for every chain")
                validate_nested_duration(item.search_time_s + item.validation_time_s, wall)
                validate_nested_duration(wall, batch.wall_time_s)
                validate_result(item, search)
                checked = None if item.status != "ok" else validate_solution(
                    loaded.instance, item.best_tour, item.best_cost)
                if checked is not None:
                    item = replace(item, best_cost=checked)
                accepted.append(item)
                pending.append({**invocation, "result": encode_result(item), "timings": {
                    "solve_wall_time_s": wall, "search_time_s": item.search_time_s,
                    "solver_validation_time_s": item.validation_time_s,
                }})
            record["timings"]["runner_validation_time_s"] = perf_counter() - phase_start
            record["logical_results"] = pending
        for logical_index, invocation in enumerate(() if concurrent else invocations):
            result = None
            phase = "solve"
            phase_start = perf_counter()
            # Detached settings and the logical seed on EVERY call. Warm-up must
            # never supply measured RNG/search state to these invocations.
            request = plan.search
            result = solver.solve(loaded.instance, seed=invocation["seed"], budget=request["budget"],
                                  parameters=request["parameters"], record_history=request["record_history"],
                                  history_policy=request.get("history_policy"))
            solve_time = perf_counter() - phase_start
            if not isinstance(result, SolverResult):
                raise TypeError("solver must return SolverResult")
            times = {"solve_wall_time_s": solve_time, "search_time_s": result.search_time_s,
                     "solver_validation_time_s": result.validation_time_s}
            phase = "validation"
            phase_start = perf_counter()
            validate_nested_duration(result.search_time_s + result.validation_time_s, solve_time)
            validate_result(result, search)
            if result.status == "ok":
                reference = validate_solution(loaded.instance, result.best_tour, result.best_cost)
                result = replace(result, best_cost=reference)
            times["runner_validation_time_s"] = perf_counter() - phase_start
            accepted.append(result)
            record["logical_results"].append({**invocation, "result": encode_result(result), "timings": times})
            for key, duration in times.items():
                record["timings"][key] = record["timings"].get(key, 0.) + duration
        logical_index = None
        record["result"] = aggregate_results(accepted)
        record["outcome"] = "completed"
    except Exception as error:
        # Do not catch KeyboardInterrupt/SystemExit or errors from shard writes.
        record["error"] = {
            "phase": phase, "type": type(error).__name__, "message": str(error),
            "logical_index": logical_index,
            "reported_work": result.work.to_dict() if isinstance(result, SolverResult) else None,
        }
        record["timings"]["failed_phase_time_s"] = perf_counter() - phase_start
    record["timings"]["pre_persistence_time_s"] = perf_counter() - start
    return record


def run_manifest(manifest: Manifest, *, instance_paths: Mapping[str, str | Path],
                 output_path: str | Path, max_matrix_bytes: int = DEFAULT_MAX_MATRIX_BYTES,
                 registry: SolverRegistry | None = None, campaign_id: str | None = None,
                 checkpoint=None, on_trial=None) -> dict:
    """Execute plans in order and return the persisted campaign summary.

    Bind artifact paths explicitly by manifest instance ID. Each trial reloads,
    prepares, and warms independently; repeated trials may hit native caches but
    never share mutable search state. Unsupported plans become failure records.
    Effective-ID collisions and malformed bindings fail before opening output.

    Output must not exist; its parent must exist. Each line is flushed/fsynced.
    The final summary measures API entry through all trial writes, excluding its
    own serialization/write, CLI parsing and process startup/imports. An absent
    summary signals an interrupted/failed campaign, not resumable completion.
    Trusted orchestration may provide a campaign UUID and callbacks: checkpoint
    runs before each trial; on_trial receives an attempt ID and detached counts
    after its record is durable. Callback errors abort without a completed footer.
    No solver checkpoint/resume or alternate scientific execution path is added.
    """
    campaign_start = perf_counter()
    if campaign_id is not None and (type(campaign_id) is not str or not re.fullmatch(r"[0-9a-f]{32}", campaign_id)):
        raise ValueError("campaign_id must be a lowercase 32-character UUID hex identity")
    if any(callback is not None and not callable(callback) for callback in (checkpoint, on_trial)):
        raise TypeError("campaign callbacks must be callable")
    registry = default_registry() if registry is None else registry
    if not isinstance(registry, SolverRegistry):
        raise TypeError("registry must be a SolverRegistry")
    if not isinstance(manifest, Manifest):
        raise TypeError("manifest must be a Manifest")
    if not isinstance(instance_paths, Mapping):
        raise TypeError("instance_paths must map instance IDs to artifact paths")
    if type(max_matrix_bytes) is not int:
        raise TypeError("max_matrix_bytes must be a Python integer")
    if max_matrix_bytes < 0:
        raise ValueError("max_matrix_bytes must be non-negative")
    known = {item["instance_id"] for item in manifest.to_dict()["instances"]}
    if any(type(key) is not str or key not in known for key in instance_paths):
        raise ValueError("input bindings contain unknown instance IDs")
    bindings = {key: Path(value) for key, value in instance_paths.items()}
    output = Path(output_path)
    if any(output.resolve() == path.resolve() for path in bindings.values()):
        raise ValueError("output must not be an input artifact")
    resolved = []
    seen = set()
    for plan in manifest.expand():
        execution, error, spec = None, None, None
        try:
            execution, spec = _execution(plan, registry)
        except ValueError as failure:
            error = failure
        if execution is not None:
            identity = stable_id("execution", {"search_id": plan.search_id, "execution": execution})
            if identity in seen:
                raise ValueError("duplicate effective execution after implementation resolution")
            seen.add(identity)
        resolved.append((plan, execution, error, spec))
    provenance = runtime_provenance()
    schema_version = 4 if any(plan.search["algorithm"] == "sa" and plan.execution["backend"] == "multicore"
                              for plan, _, _, _ in resolved) else 3
    campaign_id = uuid4().hex if campaign_id is None else campaign_id
    counts = {"completed": 0, "failed": 0}
    persistence_time = 0.0
    trial_timings = []
    # Exclusive creation forbids accidental overwrite, append, and concurrent
    # writers. Do not unlink incomplete output on failure: preserve evidence.
    with output.open("x", encoding="utf-8") as stream:
        setup_time = perf_counter() - campaign_start
        for plan, execution, error, spec in resolved:
            if checkpoint is not None:
                checkpoint()
            trial_start = perf_counter()
            record = _trial(plan, execution, spec, error, bindings, provenance, campaign_id, max_matrix_bytes,
                            schema_version)
            write_start = perf_counter()
            _write_record(stream, record)
            write_end = perf_counter()
            persistence_time += write_end - write_start
            trial_timings.append({"attempt_id": record["attempt_id"],
                                  "persistence_time_s": write_end - write_start,
                                  "end_to_end_time_s": write_end - trial_start})
            counts[record["outcome"]] += 1
            if on_trial is not None:
                on_trial(record["attempt_id"], dict(counts))
        summary = {
            "schema_version": schema_version, "record_type": "campaign_summary", "campaign_id": campaign_id,
            "counts": counts, "planned_trials": len(resolved), "trial_timings": trial_timings,
            "timings": {"setup_time_s": setup_time, "trial_persistence_time_s": persistence_time,
                        "end_to_end_time_s": perf_counter() - campaign_start},
        }
        _write_record(stream, summary)
    return summary
