import numpy as np
import pytest

from tsp_hpc.problem.distances import prepare_distances
from tsp_hpc.problem.instances import uniform_instance
from tsp_hpc.problem.objective import tour_cost
from tsp_hpc.solvers.sa.operators import apply_reversal, reversal_delta, rounded_reversal_delta, sample_edges


@pytest.mark.parametrize("mode", ["dense", "on_demand"])
@pytest.mark.parametrize("n", [4, 5, 12])
@pytest.mark.parametrize("distance_kind", ["euclidean_2d", "tsplib_euc_2d"])
def test_every_eligible_move_matches_independent_cost(mode, n, distance_kind):
    instance = uniform_instance(n, seed=42, side_length=100, distance_kind=distance_kind).instance
    prepared = prepare_distances(instance, mode=mode)
    rng = np.random.default_rng(19)
    for _ in range(5):
        tour = rng.permutation(n)
        before = tour_cost(instance, tour)
        for i in range(n):
            for j in range(i + 1, n):
                if j == i + 1 or (i == 0 and j == n - 1):
                    continue
                original = tour.copy()
                delta_fn = rounded_reversal_delta if prepared.rounded else reversal_delta
                delta = delta_fn(prepared.coordinates, prepared.matrix, prepared.use_dense, tour, i, j)
                np.testing.assert_array_equal(tour, original)
                candidate = tour.copy()
                apply_reversal(candidate, i, j)
                assert sorted(candidate.tolist()) == list(range(n))
                assert candidate[0] == tour[0]
                if prepared.rounded:
                    assert tour_cost(instance, candidate) == before + delta
                else:
                    assert tour_cost(instance, candidate) == pytest.approx(before + delta, abs=1e-10)
                apply_reversal(candidate, i, j)
                np.testing.assert_array_equal(candidate, tour)


def test_rounded_delta_keeps_integer_precision_above_float_sum_limit():
    coordinates = np.zeros((4, 2), dtype=np.float64)
    matrix = np.zeros((4, 4), dtype=np.float64)
    base = float(2**52)
    matrix[0, 2], matrix[1, 3] = base, base + 1
    matrix[0, 1], matrix[2, 3] = base, base
    assert rounded_reversal_delta(coordinates, matrix, True, np.arange(4), 0, 2) == 1


@pytest.mark.parametrize("n", [4, 5, 12])
def test_sampling_never_returns_excluded_edges_and_is_reproducible(n):
    a, b = np.random.default_rng(123), np.random.default_rng(123)
    for _ in range(2000):
        i, j = sample_edges(n, a)
        assert (i, j) == sample_edges(n, b)
        assert 0 <= i < j < n
        assert j != i + 1
        assert (i, j) != (0, n - 1)
