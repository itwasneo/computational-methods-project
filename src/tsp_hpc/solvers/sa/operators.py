"""Strict-math reversal moves for complete symmetric tours."""

from numba import njit
import numpy as np

from tsp_hpc.problem.distances import distance_edge_kernel


@njit(cache=True, fastmath=False)
def reversal_delta(coordinates, matrix, use_dense, tour, i, j):
    n = len(tour)
    a, b = tour[i], tour[i + 1]
    c, d = tour[j], tour[(j + 1) % n]
    return (distance_edge_kernel(coordinates, matrix, use_dense, a, c, False)
            + distance_edge_kernel(coordinates, matrix, use_dense, b, d, False)
            - distance_edge_kernel(coordinates, matrix, use_dense, a, b, False)
            - distance_edge_kernel(coordinates, matrix, use_dense, c, d, False))


@njit(cache=True, fastmath=False)
def rounded_reversal_delta(coordinates, matrix, use_dense, tour, i, j):
    """Keep exact integer arithmetic even when intermediate sums exceed 2**53."""
    n = len(tour)
    a, b = tour[i], tour[i + 1]
    c, d = tour[j], tour[(j + 1) % n]
    return (np.int64(distance_edge_kernel(coordinates, matrix, use_dense, a, c, True))
            + np.int64(distance_edge_kernel(coordinates, matrix, use_dense, b, d, True))
            - np.int64(distance_edge_kernel(coordinates, matrix, use_dense, a, b, True))
            - np.int64(distance_edge_kernel(coordinates, matrix, use_dense, c, d, True)))


@njit(cache=True, fastmath=False)
def apply_reversal(tour, i, j):
    left, right = i + 1, j
    while left < right:
        tour[left], tour[right] = tour[right], tour[left]
        left += 1
        right -= 1


@njit(cache=True, fastmath=False)
def sample_edges(n, rng):
    while True:
        i = rng.integers(0, n)
        j = rng.integers(0, n - 1)
        if j >= i:
            j += 1
        if i > j:
            i, j = j, i
        if j != i + 1 and (i != 0 or j != n - 1):
            return i, j
