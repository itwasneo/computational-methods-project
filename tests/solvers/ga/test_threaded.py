import numpy as np
import pytest

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.problem.instances import uniform_instance
from tsp_hpc.solvers.ga.solver import GeneticAlgorithmSolver
from tsp_hpc.solvers.ga.threaded import ThreadedGeneticAlgorithmSolver
from tsp_hpc.solvers.resources import available_threads


@pytest.mark.parametrize("kind", ["euclidean_2d", "tsplib_euc_2d"])
@pytest.mark.parametrize("mode", ["dense", "on_demand"])
def test_threaded_ga_matches_serial(kind, mode):
    source = uniform_instance(23, seed=18).instance
    instance = TSPInstance("threaded-ga", source.coordinates, distance_kind=kind)
    prepared = prepare_distances(instance, mode=mode)
    serial = GeneticAlgorithmSolver(prepared)
    threaded = [ThreadedGeneticAlgorithmSolver(prepared, threads=count)
                for count in range(1, min(3, available_threads()) + 1)]
    for elite_count in (0, 1, 10):
        parameters = {"population_size": 11, "elite_count": elite_count}
        for generations in (0, 1, 2, 8):
            settings = {"seed": 85, "budget": {"max_generations": generations}, "parameters": parameters}
            baseline = serial.solve(instance, **settings)
            for solver in threaded:
                actual = solver.solve(instance, **settings)
                np.testing.assert_array_equal(actual.best_tour, baseline.best_tour)
                assert actual.best_cost == baseline.best_cost
                assert actual.work == baseline.work
                assert actual.termination_reason == baseline.termination_reason
