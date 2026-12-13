"""Fixed logical chains run concurrently with isolated state and RNG streams."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

from tsp_hpc.problem.distances import PreparedDistances
from tsp_hpc.reproducibility.random_streams import validate_seed
from tsp_hpc.solvers.configuration import normalize_budget, normalize_history, normalize_parameters
from tsp_hpc.solvers.resources import validate_threads
from tsp_hpc.solvers.sa.solver import SimulatedAnnealingSolver

IMPLEMENTATION = "reversal-threaded-v1"


@dataclass(frozen=True)
class ChainBatch:
    seeds: tuple
    results: tuple
    best_index: int
    wall_time_s: float
    threads: int
    solve_wall_times_s: tuple = ()

    @property
    def best(self):
        return self.results[self.best_index]


def solve_chains(solver, *, seeds, budget, parameters, threads=1):
    """Run ordered fixed-work chains; wall time includes scheduling and validation.

    Seeds are already-derived logical chain seeds. Each chain owns its generator
    and state; completion order does not affect the returned order or tie-breaking.
    Time limits and progress histories are intentionally not supported here.
    """
    if not isinstance(solver, SimulatedAnnealingSolver):
        raise TypeError("solver must be a prepared SimulatedAnnealingSolver")
    validate_threads(threads)
    if type(seeds) not in (list, tuple) or not seeds:
        raise ValueError("seeds must be a nonempty ordered list or tuple")
    seeds = tuple(seeds)
    for seed in seeds:
        validate_seed(seed)
    budget = normalize_budget("sa", budget, solver.prepared.instance.n_cities)
    parameters = normalize_parameters("sa", parameters)
    if "time_limit_s" in budget:
        raise ValueError("parallel chains require fixed work without time limits")

    start = perf_counter()
    instance = solver.prepared.instance

    def run(seed):
        started = perf_counter()
        result = solver.solve(instance, seed=seed, budget=budget, parameters=parameters)
        return result, perf_counter() - started

    if threads == 1:
        completed = tuple(map(run, seeds))
    else:
        with ThreadPoolExecutor(max_workers=min(threads, len(seeds)), thread_name_prefix="tsp-sa") as pool:
            completed = tuple(pool.map(run, seeds))
    elapsed = perf_counter() - start
    results = tuple(item[0] for item in completed)
    durations = tuple(item[1] for item in completed)
    winner = min(range(len(results)), key=lambda index: results[index].best_cost)
    return ChainBatch(seeds, results, winner, elapsed, threads, durations)


@dataclass(frozen=True, eq=False)
class ThreadedSimulatedAnnealingSolver:
    """Fixed-work ordered independent chains; no timed or history execution."""

    prepared: PreparedDistances
    threads: int = 1
    _serial: SimulatedAnnealingSolver = field(init=False, repr=False)

    def __post_init__(self):
        validate_threads(self.threads)
        object.__setattr__(self, "_serial", SimulatedAnnealingSolver(self.prepared))

    @property
    def native_dispatchers(self):
        return self._serial.native_dispatchers

    @property
    def metadata(self):
        return {**self._serial.metadata, "backend": "multicore", "implementation": IMPLEMENTATION}

    def solve_batch(self, instance, *, seeds, budget, parameters, record_history=False, history_policy=None):
        if instance is not self.prepared.instance:
            raise ValueError("solver is bound to a different instance; prepare a new adapter")
        if normalize_history(record_history, history_policy) is not None:
            raise ValueError("parallel chains support fixed work without progress histories")
        return solve_chains(self._serial, seeds=seeds, budget=budget, parameters=parameters, threads=self.threads)

    def solve(self, instance, *, seed, budget, parameters, record_history=False, history_policy=None):
        return self.solve_batch(instance, seeds=[seed], budget=budget, parameters=parameters,
                                record_history=record_history, history_policy=history_policy).results[0]
