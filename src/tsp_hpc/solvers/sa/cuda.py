"""Experimental one-GPU fixed-work SA; explicitly imported, not runner-registered.

One CUDA thread or a subgroup of a warp owns one chain. State remains resident across proposal
chunks. This uses xoroshiro128+ streams, not the CPU solver's PCG64 draws; its
trajectories must not be presented as bit-identical CPU/GPU work.
"""

import math
from time import perf_counter

import numpy as np
from numba import config, cuda, int32, uint32
from numba.cuda.random import xoroshiro128p_dtype, xoroshiro128p_next

from tsp_hpc.problem.data import TSPInstance, validate_tour
from tsp_hpc.problem.objective import COST_ATOL, COST_RTOL, validate_solution
from tsp_hpc.reproducibility.random_streams import validate_seed
from tsp_hpc.solvers.configuration import normalize_parameters


@cuda.jit(device=True)
def _integer(states, chain, bound):
    # Rejection sampling from 53 random bits gives an exactly uniform integer.
    size = 9007199254740992
    limit = (size // bound) * bound
    while True:
        value = xoroshiro128p_next(states, chain) >> 11
        if value < limit:
            return int(value % bound)


@cuda.jit(device=True)
def _edge(coords, a, b):
    return math.hypot(coords[a, 0] - coords[b, 0], coords[a, 1] - coords[b, 1])


@cuda.jit(device=True)
def _cost(coords, tours, chain):
    total = 0.0
    n = tours.shape[0]
    for pos in range(n):
        total += _edge(coords, tours[pos, chain], tours[(pos + 1) % n, chain])
    return total


@cuda.jit(device=True)
def _proposal(coords, states, current, chain, temp):
    n = current.shape[0]
    while True:
        i = _integer(states, chain, n)
        j = _integer(states, chain, n - 1)
        if j >= i:
            j += 1
        if i > j:
            i, j = j, i
        if j != i + 1 and (i != 0 or j != n - 1):
            break
    a, b = current[i, chain], current[i + 1, chain]
    c, d = current[j, chain], current[(j + 1) % n, chain]
    delta = _edge(coords, a, c) + _edge(coords, b, d) - _edge(coords, a, b) - _edge(coords, c, d)
    if not math.isfinite(delta) or delta <= 0.0:
        return int32(i + 1), int32(j), delta
    value = xoroshiro128p_next(states, chain) >> 11
    while value == 0:
        value = xoroshiro128p_next(states, chain) >> 11
    u = value * (1.0 / 9007199254740992.0)
    if math.log(u) < -delta / temp:
        return int32(i + 1), int32(j), delta
    return int32(-1), int32(-1), delta


@cuda.jit
def _initialize(coords, states, initial, current, best, current_cost, best_cost, temperature,
                evaluations, errors, initial_temperature):
    chain = cuda.grid(1)
    if chain >= current.shape[1]:
        return
    n = current.shape[0]
    if len(initial):
        for pos in range(n):
            current[pos, chain] = initial[pos]
    else:
        for pos in range(n):
            current[pos, chain] = pos
        for pos in range(n - 1, 0, -1):
            other = _integer(states, chain, pos + 1)
            current[pos, chain], current[other, chain] = current[other, chain], current[pos, chain]
    for pos in range(n):
        best[pos, chain] = current[pos, chain]
    cost = _cost(coords, current, chain)
    if not math.isfinite(cost):
        errors[chain] = 1
        return
    current_cost[chain] = best_cost[chain] = cost
    temperature[chain] = initial_temperature
    evaluations[chain] = 1


@cuda.jit
def _advance(coords, states, current, best, current_cost, best_cost, temperature,
             evaluations, errors, cooling, floor, check_interval, first, count):
    chain = cuda.grid(1)
    if chain >= current.shape[1] or errors[chain] != 0:
        return
    cost, incumbent, temp = current_cost[chain], best_cost[chain], temperature[chain]
    full = evaluations[chain]
    for step in range(count):
        left, right, delta = _proposal(coords, states, current, chain, temp)
        if not math.isfinite(delta):
            errors[chain] = 2
            return
        if left >= 0:
            while left < right:
                current[left, chain], current[right, chain] = current[right, chain], current[left, chain]
                left += 1
                right -= 1
            cost += delta
            if not math.isfinite(cost):
                errors[chain] = 3
                return
        completed = first + step + 1
        if cost < incumbent or completed % check_interval == 0:
            checked = _cost(coords, current, chain)
            full += 1
            if not math.isfinite(checked) or abs(cost - checked) > COST_ATOL + COST_RTOL * abs(checked):
                errors[chain] = 4
                return
            cost = checked
            if cost < incumbent:
                for pos in range(current.shape[0]):
                    best[pos, chain] = current[pos, chain]
                incumbent = cost
        temp = max(floor, temp * cooling)
    current_cost[chain], best_cost[chain], temperature[chain] = cost, incumbent, temp
    evaluations[chain] = full


@cuda.jit
def _advance_cooperative(coords, states, current, best, current_cost, best_cost, temperature,
                         evaluations, errors, cooling, floor, check_interval, first, count,
                         scratch, width):
    thread = cuda.grid(1)
    chain, lane = thread // width, thread % width
    if chain >= current.shape[1] or errors[chain] != 0:
        return
    leader = cuda.laneid - lane
    mask = uint32((uint32(0xffffffff) >> (32 - width)) << leader)
    n = current.shape[0]
    cost, incumbent, temp = 0.0, 0.0, 0.0
    full = 0
    if lane == 0:
        cost, incumbent, temp = current_cost[chain], best_cost[chain], temperature[chain]
        full = evaluations[chain]
    for step in range(count):
        left, right = int32(-1), int32(-1)
        if lane == 0:
            left, right, delta = _proposal(coords, states, current, chain, temp)
            if not math.isfinite(delta):
                left = int32(-2)
            elif left >= 0:
                cost += delta
                if not math.isfinite(cost):
                    left = int32(-3)
        left = cuda.shfl_sync(mask, left, leader)
        if left < -1:
            if lane == 0:
                errors[chain] = -left
            return
        if left >= 0:
            right = cuda.shfl_sync(mask, right, leader)
            for offset in range(lane, (right - left + 1) // 2, width):
                lo, hi = left + offset, right - offset
                current[lo, chain], current[hi, chain] = current[hi, chain], current[lo, chain]
            cuda.syncwarp(mask)
        check = int32(0)
        if lane == 0 and (cost < incumbent or (first + step + 1) % check_interval == 0):
            check = int32(1)
        if cuda.shfl_sync(mask, check, leader):
            # Compute edge lengths in parallel, then use the baseline's exact
            # serial addition order to keep cost comparisons and replay intact.
            for pos in range(lane, n, width):
                successor = 0 if pos + 1 == n else pos + 1
                scratch[pos, chain] = _edge(coords, current[pos, chain], current[successor, chain])
            cuda.syncwarp(mask)
            update = int32(0)
            if lane == 0:
                checked = 0.0
                for pos in range(n):
                    checked += scratch[pos, chain]
                full += 1
                if not math.isfinite(checked) or abs(cost - checked) > COST_ATOL + COST_RTOL * abs(checked):
                    errors[chain] = 4
                    update = int32(-1)
                else:
                    cost = checked
                    if cost < incumbent:
                        incumbent = cost
                        update = int32(1)
            update = cuda.shfl_sync(mask, update, leader)
            if update < 0:
                return
            if update:
                for pos in range(lane, n, width):
                    best[pos, chain] = current[pos, chain]
                cuda.syncwarp(mask)
        if lane == 0:
            temp = max(floor, temp * cooling)
    if lane == 0:
        current_cost[chain], best_cost[chain], temperature[chain] = cost, incumbent, temp
        evaluations[chain] = full


def solve_cuda_chains(instance, *, seeds, max_proposals, parameters=None, chunk_size=4096,
                      threads_per_block=128, lanes_per_chain=1, allow_simulator=False,
                      starting_tour=None):
    """Run ordered fixed-work chains on the current GPU and independently verify each.

    Preparation, initial host/device transfers, kernel execution, return transfers
    and CPU validation are separately timed. This is an experimental direct API:
    it has no runner registration, timed stop, progress history or rounded mode.
    An explicit starting tour is copied into every chain instead of shuffling;
    this is a separate initialization policy that consumes no shuffle draws.
    """
    if not isinstance(instance, TSPInstance):
        raise TypeError("instance must be a TSPInstance")
    if instance.distance_kind != "euclidean_2d":
        raise ValueError("CUDA SA supports only unrounded euclidean_2d")
    if starting_tour is not None:
        validate_tour(starting_tour, instance.n_cities)
    if type(seeds) not in (list, tuple) or not seeds:
        raise ValueError("seeds must be a nonempty ordered list or tuple")
    seeds = tuple(seeds)
    for seed in seeds:
        validate_seed(seed)
    for value, name, minimum in ((max_proposals, "max_proposals", 0), (chunk_size, "chunk_size", 1),
                                 (threads_per_block, "threads_per_block", 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if (threads_per_block > 1024 or instance.n_cities > 2**31 - 1
            or max_proposals > 2**63 - 2 or chunk_size > 2**63 - 1):
        raise ValueError("requested launch, work or city count exceeds supported bounds")
    if (type(lanes_per_chain) is not int or lanes_per_chain not in (1, 4, 8, 16, 32)
            or lanes_per_chain != 1 and threads_per_block % 32):
        raise ValueError("cooperative launches require 4, 8, 16 or 32 lanes and whole warps per block")
    cooperative = lanes_per_chain != 1
    if type(allow_simulator) is not bool:
        raise TypeError("allow_simulator must be boolean")
    if config.ENABLE_CUDASIM and not allow_simulator:
        raise RuntimeError("CUDA simulation is not an allowed hardware execution")
    if not cuda.is_available():
        raise RuntimeError("CUDA device or compilation runtime unavailable")
    if cooperative and (config.ENABLE_CUDASIM or cuda.get_current_device().compute_capability < (7, 0)):
        raise RuntimeError("cooperative SA requires real Volta or later hardware")
    parameters = normalize_parameters("sa", {} if parameters is None else parameters)
    n, chains = instance.n_cities, len(seeds)
    # int32 tours plus RNG, costs, temperatures, counters, errors and coordinates.
    initial = np.asarray(starting_tour, dtype=np.int32) if starting_tour is not None else np.empty(0, dtype=np.int32)
    device_bytes = (16 if cooperative else 8) * n * chains + 52 * chains + 16 * n + initial.nbytes
    if not config.ENABLE_CUDASIM:
        free_bytes, _ = cuda.current_context().get_memory_info()
        if device_bytes > int(free_bytes * 0.8):
            raise MemoryError("estimated chain state exceeds 80% of currently free GPU memory")
    start = perf_counter()
    rng_states = np.zeros(chains, dtype=xoroshiro128p_dtype)
    for index, seed in enumerate(seeds):
        generator = np.random.Generator(np.random.PCG64(seed))
        rng_states[index]["s0"] = generator.integers(0, 2**64, dtype=np.uint64)
        rng_states[index]["s1"] = generator.integers(0, 2**64, dtype=np.uint64)
        if rng_states[index]["s0"] == rng_states[index]["s1"] == 0:
            raise ValueError("zero xoroshiro state derived from logical seed")
    preparation_s = perf_counter() - start
    start = perf_counter()
    coords = cuda.to_device(instance.coordinates)
    states = cuda.to_device(rng_states)
    initial_device = cuda.to_device(initial)
    current = cuda.device_array((n, chains), dtype=np.int32, order="F" if cooperative else "C")
    best = cuda.device_array_like(current)
    if cooperative:
        scratch = cuda.device_array((n, chains), dtype=np.float64, order="F")
    current_cost = cuda.device_array(chains, dtype=np.float64)
    best_cost = cuda.device_array(chains, dtype=np.float64)
    temperature = cuda.device_array(chains, dtype=np.float64)
    evaluations = cuda.to_device(np.zeros(chains, dtype=np.int64))
    errors = cuda.to_device(np.zeros(chains, dtype=np.int32))
    cuda.synchronize()
    transfer_in_s = perf_counter() - start
    blocks = (chains + threads_per_block - 1) // threads_per_block
    start = perf_counter()
    _initialize[blocks, threads_per_block](coords, states, initial_device, current, best, current_cost, best_cost,
                                          temperature, evaluations, errors, parameters["initial_temperature"])
    proposals = max_proposals if n >= 4 else 0
    step_blocks = (chains * lanes_per_chain + threads_per_block - 1) // threads_per_block
    for first in range(0, proposals, chunk_size):
        count = min(chunk_size, proposals - first)
        args = (coords, states, current, best, current_cost, best_cost, temperature, evaluations,
                errors, parameters["cooling_factor"], parameters["minimum_temperature"],
                parameters["cost_check_interval"], first, count)
        if cooperative:
            _advance_cooperative[step_blocks, threads_per_block](*args, scratch, lanes_per_chain)
        else:
            _advance[step_blocks, threads_per_block](*args)
    cuda.synchronize()
    kernel_wall_s = perf_counter() - start
    start = perf_counter()
    tours = best.copy_to_host()
    costs = best_cost.copy_to_host()
    counts = evaluations.copy_to_host()
    failures = errors.copy_to_host()
    cuda.synchronize()
    transfer_out_s = perf_counter() - start
    if np.any(failures):
        raise ArithmeticError(f"CUDA chain numerical failure codes: {failures.tolist()}")
    start = perf_counter()
    results = []
    reason = "work_limit" if max_proposals == 0 or n >= 4 else "algorithm_stop"
    for index, seed in enumerate(seeds):
        tour = np.ascontiguousarray(tours[:, index], dtype=np.int64)
        cost = validate_solution(instance, tour, float(costs[index]))
        results.append({"seed": seed, "tour": tour, "cost": cost, "proposals": proposals,
                        "full_tour_evaluations": int(counts[index]), "termination_reason": reason})
    return {"results": tuple(results), "rng": "pcg64-seeded-xoroshiro128plus-v1",
            "initialization": "provided-tour" if starting_tour is not None else "fisher-yates",
            "simulated": bool(config.ENABLE_CUDASIM), "device_bytes_estimate": device_bytes,
            "timings": {"preparation_s": preparation_s, "transfer_in_s": transfer_in_s,
                        "kernel_wall_s": kernel_wall_s, "transfer_out_s": transfer_out_s,
                        "validation_s": perf_counter() - start}}
