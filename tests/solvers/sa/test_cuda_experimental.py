"""Hardware tests for the unregistered experimental CUDA chain API."""

import math

import numpy as np
import pytest
from numba import config, cuda

from tsp_hpc.problem.data import TSPInstance
from tsp_hpc.problem.objective import tour_cost
from tsp_hpc.solvers.sa.cuda import solve_cuda_chains


pytestmark = [
    pytest.mark.skipif(not cuda.is_available() or config.ENABLE_CUDASIM,
                       reason="requires a real CUDA device and working compiler"),
    pytest.mark.filterwarnings("ignore:Grid size .* will likely result in GPU under-utilization due to low occupancy"),
]


def instance(n):
    return TSPInstance("cuda-test", np.random.default_rng(42).random((n, 2)))


def reference_chain(problem, seed, proposals, interval):
    """Scalar oracle with the specified xoroshiro128+ transition and SA rules."""
    generator = np.random.Generator(np.random.PCG64(seed))
    s0 = int(generator.integers(0, 2**64, dtype=np.uint64))
    s1 = int(generator.integers(0, 2**64, dtype=np.uint64))
    mask = (1 << 64) - 1

    def random_bits():
        nonlocal s0, s1
        out = (s0 + s1) & mask
        x = s1 ^ s0
        s0 = (((s0 << 55) | (s0 >> 9)) ^ x ^ (x << 14)) & mask
        s1 = ((x << 36) | (x >> 28)) & mask
        return out >> 11

    def integer(bound):
        size = 1 << 53
        limit = size // bound * bound
        x = random_bits()
        while x >= limit:
            x = random_bits()
        return x % bound

    n = problem.n_cities
    tour = list(range(n))
    for pos in range(n - 1, 0, -1):
        other = integer(pos + 1)
        tour[pos], tour[other] = tour[other], tour[pos]
    best = tour[:]

    def edge(a, b):
        coords = problem.coordinates
        return math.hypot(float(coords[a, 0] - coords[b, 0]),
                          float(coords[a, 1] - coords[b, 1]))

    def cost():
        return sum(edge(tour[i], tour[(i + 1) % n]) for i in range(n))

    current = incumbent = cost()
    full, temp = 1, 1.0
    for step in range(proposals):
        while True:
            i = integer(n)
            j = integer(n - 1)
            if j >= i:
                j += 1
            i, j = min(i, j), max(i, j)
            if j != i + 1 and (i != 0 or j != n - 1):
                break
        a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
        delta = edge(a, c) + edge(b, d) - edge(a, b) - edge(c, d)
        accept = delta <= 0
        if not accept:
            bits = random_bits()
            while not bits:
                bits = random_bits()
            accept = math.log(bits / (1 << 53)) < -delta / temp
        if accept:
            tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
            current += delta
        if current < incumbent or (step + 1) % interval == 0:
            current = cost()
            full += 1
            if current < incumbent:
                best, incumbent = tour[:], current
        temp = max(1e-12, temp * .999)
    return best, incumbent, full


def test_gpu_matches_independent_scalar_rng_and_search_oracle():
    problem = instance(15)
    got = solve_cuda_chains(problem, seeds=[3, 42, 999], max_proposals=250,
                            parameters={"cost_check_interval": 11}, chunk_size=31)
    for result in got["results"]:
        tour, cost, evaluations = reference_chain(problem, result["seed"], 250, 11)
        np.testing.assert_array_equal(result["tour"], tour)
        assert result["cost"] == pytest.approx(cost, rel=1e-12, abs=1e-12)
        assert result["full_tour_evaluations"] == evaluations


def test_seed_results_are_independent_of_batch_order():
    problem = instance(18)
    a = solve_cuda_chains(problem, seeds=[9, 18], max_proposals=100)["results"]
    b = solve_cuda_chains(problem, seeds=[18, 9], max_proposals=100)["results"]
    for left, right in zip(a, reversed(b)):
        np.testing.assert_array_equal(left["tour"], right["tour"])
        assert left["cost"] == right["cost"]


@pytest.mark.parametrize("lanes", [4, 8, 16, 32])
@pytest.mark.parametrize("cities,seed_offset", [(97, 0), (257, 73), (1024, 120)])
def test_cooperative_preserves_exact_fixed_work(lanes, cities, seed_offset):
    if cuda.get_current_device().compute_capability < (7, 0):
        pytest.skip("cooperative launches require Volta or later")
    problem = instance(cities)
    kwargs = dict(seeds=list(range(seed_offset, seed_offset + 35)), max_proposals=99,
                  parameters={"cost_check_interval": 11},
                  threads_per_block=64)
    reference = solve_cuda_chains(problem, **kwargs)["results"]
    cooperative = solve_cuda_chains(problem, chunk_size=17, lanes_per_chain=lanes, **kwargs)["results"]
    for left, right in zip(reference, cooperative, strict=True):
        np.testing.assert_array_equal(left["tour"], right["tour"])
        assert left["cost"] == right["cost"]
        assert left["full_tour_evaluations"] == right["full_tour_evaluations"]


def test_fixed_work_chunking_seed_order_and_independent_cost():
    problem = instance(20)
    kwargs = dict(seeds=[7, 42, 19], max_proposals=200, parameters={"cost_check_interval": 13})
    a = solve_cuda_chains(problem, chunk_size=200, **kwargs)
    b = solve_cuda_chains(problem, chunk_size=17, **kwargs)
    assert not a["simulated"]
    for left, right, seed in zip(a["results"], b["results"], kwargs["seeds"]):
        assert left["seed"] == right["seed"] == seed
        assert left["proposals"] == right["proposals"] == 200
        assert left["full_tour_evaluations"] == right["full_tour_evaluations"]
        np.testing.assert_array_equal(left["tour"], right["tour"])
        assert left["cost"] == right["cost"] == tour_cost(problem, left["tour"])


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("proposals", [0, 12])
def test_small_and_zero_work(n, proposals):
    result = solve_cuda_chains(instance(n), seeds=[0], max_proposals=proposals)["results"][0]
    assert result["proposals"] == (proposals if n >= 4 else 0)
    assert result["termination_reason"] == (
        "algorithm_stop" if n < 4 and proposals else "work_limit"
    )


def test_rejects_rounded_objective():
    rounded = TSPInstance("rounded", instance(5).coordinates, "tsplib_euc_2d")
    with pytest.raises(ValueError, match="unrounded"):
        solve_cuda_chains(rounded, seeds=[1], max_proposals=1)


def test_provided_start_is_validated_and_kept_at_zero_work():
    problem = instance(7)
    start = np.arange(6, -1, -1, dtype=np.int64)
    result = solve_cuda_chains(problem, seeds=[2, 1], max_proposals=0, starting_tour=start)
    for chain in result["results"]:
        np.testing.assert_array_equal(chain["tour"], start)
        assert chain["cost"] == tour_cost(problem, start)
    assert result["initialization"] == "provided-tour"
    with pytest.raises(ValueError, match="exactly once"):
        solve_cuda_chains(problem, seeds=[2], max_proposals=1, starting_tour=np.zeros_like(start))
