"""Compiled independent-chain initialization and bounded proposal chunks."""

import math

from numba import njit
import numpy as np

from tsp_hpc.problem.distances import distance_tour_kernel
from tsp_hpc.problem.objective import COST_ATOL, COST_RTOL, MAX_EXACT_INTEGER, NumericalError
from tsp_hpc.solvers.ga.operators import initialize_tour
from tsp_hpc.solvers.sa.operators import apply_reversal, reversal_delta, rounded_reversal_delta, sample_edges


@njit(cache=True, fastmath=False, nogil=True)
def initialize_chain(coordinates, matrix, use_dense, current, best, rng, rounded=False):
    initialize_tour(current, rng)
    best[:] = current
    return distance_tour_kernel(coordinates, matrix, use_dense, current, rounded)


@njit(cache=True, fastmath=False, nogil=True)
def advance_chain(coordinates, matrix, use_dense, current, best, current_cost, best_cost,
                  temperature, cooling, floor, check_interval, proposals, evaluations,
                  count, rng, rounded=False):
    for _ in range(count):
        i, j = sample_edges(len(current), rng)
        integer_delta = np.int64(0)
        if rounded:
            integer_delta = rounded_reversal_delta(coordinates, matrix, use_dense, current, i, j)
            delta = float(integer_delta)
        else:
            delta = reversal_delta(coordinates, matrix, use_dense, current, i, j)
        if not math.isfinite(delta):
            raise NumericalError("reversal delta is not finite")
        accept = delta <= 0
        if not accept:
            u = rng.random()
            while u == 0.0:
                u = rng.random()
            accept = math.log(u) < -delta / temperature
        if accept:
            if rounded:
                next_cost = np.int64(current_cost) + integer_delta
                if next_cost < 0 or next_cost > MAX_EXACT_INTEGER:
                    raise NumericalError("rounded tour total exceeds the exact float64 integer range")
                current_cost = float(next_cost)
            else:
                current_cost += delta
            apply_reversal(current, i, j)
            if not math.isfinite(current_cost):
                raise NumericalError("incremental tour cost is not finite")
        proposals += 1
        if current_cost < best_cost or proposals % check_interval == 0:
            checked = distance_tour_kernel(coordinates, matrix, use_dense, current, rounded)
            evaluations += 1
            if ((rounded and current_cost != checked) or
                    (not rounded and abs(current_cost - checked) > COST_ATOL + COST_RTOL * abs(checked))):
                raise NumericalError("incremental tour cost drift exceeds tolerance")
            current_cost = checked
            if current_cost < best_cost:
                best[:] = current
                best_cost = current_cost
        temperature = max(floor, temperature * cooling)
    return current_cost, best_cost, temperature, proposals, evaluations
