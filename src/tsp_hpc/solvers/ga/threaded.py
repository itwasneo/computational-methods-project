"""Fixed-work GA with serial random planning and bounded native worker threads."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from numba import njit

from tsp_hpc.problem.distances import PreparedDistances, distance_tour_kernel
from tsp_hpc.problem.objective import validate_solution
from tsp_hpc.reproducibility.native import require_native_runtime, verify_dispatchers
from tsp_hpc.reproducibility.random_streams import validate_seed
from tsp_hpc.solvers.configuration import VARIANTS, normalize_budget, normalize_history, normalize_parameters
from tsp_hpc.solvers.ga.operators import apply_offspring, copy_elites, initialize_tour, plan_offspring
from tsp_hpc.solvers.resources import validate_threads
from tsp_hpc.solvers.results import SolverResult, WorkCounters

IMPLEMENTATION = "generational-threaded-v1"


@njit(cache=True, fastmath=False)
def initialize_population(population, rng):
    for tour in population:
        initialize_tour(tour, rng)


@njit(cache=True, fastmath=False)
def plan_generation(population, costs, next_population, next_costs, plans,
                    elites, tournament, crossover, mutation, rng):
    copy_elites(population, costs, elites, next_population, next_costs)
    for slot in range(len(plans)):
        plan = plan_offspring(costs, tournament, crossover, mutation, population.shape[1], rng)
        for field in range(len(plan)):
            plans[slot, field] = plan[field]


@njit(cache=True, fastmath=False, nogil=True)
def score_initial_chunk(coordinates, matrix, dense, rounded, tours, costs):
    for slot in range(len(tours)):
        costs[slot] = distance_tour_kernel(coordinates, matrix, dense, tours[slot], rounded)


@njit(cache=True, fastmath=False, nogil=True)
def build_and_score_chunk(coordinates, matrix, dense, rounded, population, plans, tours, costs):
    copied = np.empty(population.shape[1], dtype=np.bool_)
    for slot in range(len(tours)):
        apply_offspring(population, plans[slot], tours[slot], copied)
        costs[slot] = distance_tour_kernel(coordinates, matrix, dense, tours[slot], rounded)


def _run_chunks(pool, threads, kernel, args, *outputs):
    size = len(outputs[0])
    count = min(threads, size)
    if count == 1:
        kernel(*args, *outputs)
        return
    futures = []
    for index in range(count):
        begin, end = index * size // count, (index + 1) * size // count
        futures.append(pool.submit(kernel, *args, *(array[begin:end] for array in outputs)))
    for future in futures:
        future.result()


@dataclass(frozen=True, eq=False)
class ThreadedGeneticAlgorithmSolver:
    prepared: PreparedDistances
    threads: int = 1
    solver_warmup_time_s: float = field(init=False)

    def __post_init__(self):
        if not isinstance(self.prepared, PreparedDistances):
            raise TypeError("prepared must come from prepare_distances()")
        validate_threads(self.threads)
        require_native_runtime()
        start = perf_counter()
        coordinates = np.array([[0., 0.], [1., 0.]])
        matrix = np.array([[0., 1.], [1., 0.]])
        coordinates.flags.writeable = matrix.flags.writeable = False
        distances = coordinates, matrix, self.prepared.use_dense, self.prepared.rounded
        tours = np.empty((2, 2), dtype=np.int64)
        costs = np.empty(2)
        children, child_costs = np.empty_like(tours), np.empty_like(costs)
        plans = np.empty((1, 6), dtype=np.int64)
        rng = np.random.Generator(np.random.PCG64(0))
        initialize_population(tours, rng)
        score_initial_chunk(*distances, tours, costs)
        plan_generation(tours, costs, children, child_costs, plans, 1, 2, 1., 1., rng)
        build_and_score_chunk(*distances, tours, plans, children[1:], child_costs[1:])
        verify_dispatchers(self.native_dispatchers)
        object.__setattr__(self, "solver_warmup_time_s", perf_counter() - start)

    @property
    def native_dispatchers(self):
        return initialize_population, score_initial_chunk, plan_generation, build_and_score_chunk

    @property
    def metadata(self):
        return {**self.prepared.metadata, "algorithm": "ga", "variant": VARIANTS["ga"],
                "backend": "multicore", "implementation": IMPLEMENTATION,
                "solver_warmup_time_s": self.solver_warmup_time_s}

    def solve(self, instance, *, seed, budget, parameters, record_history=False, history_policy=None):
        if instance is not self.prepared.instance:
            raise ValueError("solver is bound to a different instance")
        validate_seed(seed)
        parameters = normalize_parameters("ga", parameters)
        budget = normalize_budget("ga", budget, instance.n_cities)
        normalize_history(record_history, history_policy)
        if "time_limit_s" in budget or record_history:
            raise ValueError("multicore GA supports fixed work without progress history only")
        validate_threads(self.threads)
        require_native_runtime()
        start = perf_counter()
        size = parameters["population_size"]
        elites = parameters["elite_count"]
        generations = budget["max_generations"]
        rng = np.random.Generator(np.random.PCG64(seed))
        prepared = self.prepared
        distances = prepared.coordinates, prepared.matrix, prepared.use_dense, prepared.rounded
        population = np.empty((size, instance.n_cities), dtype=np.int64)
        costs = np.empty(size)
        initialize_population(population, rng)
        with ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="tsp-ga") as pool:
            _run_chunks(pool, self.threads, score_initial_chunk, distances, population, costs)
            winner = int(np.argmin(costs))
            best, best_cost = population[winner].copy(), costs[winner]
            if generations:
                children, child_costs = np.empty_like(population), np.empty_like(costs)
                plans = np.empty((size - elites, 6), dtype=np.int64)
                for _ in range(generations):
                    plan_generation(population, costs, children, child_costs, plans, elites,
                                    parameters["tournament_size"], parameters["crossover_probability"],
                                    parameters["mutation_probability"], rng)
                    _run_chunks(pool, self.threads, build_and_score_chunk, (*distances, population),
                                plans, children[elites:], child_costs[elites:])
                    # Preserve the earliest equal-cost incumbent.
                    winner = elites + int(np.argmin(child_costs[elites:]))
                    if child_costs[winner] < best_cost:
                        best, best_cost = children[winner].copy(), child_costs[winner]
                    population, children = children, population
                    costs, child_costs = child_costs, costs
        search_time = perf_counter() - start
        start = perf_counter()
        cost = validate_solution(instance, best, best_cost)
        work = WorkCounters(ga_generations_completed=generations,
                            full_tour_evaluations=size + generations * (size - elites))
        return SolverResult("ok", best, cost, work, "work_limit", search_time_s=search_time,
                            validation_time_s=perf_counter() - start)
