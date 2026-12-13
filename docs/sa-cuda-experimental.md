# Experimental one-GPU SA

`tsp_hpc.solvers.sa.cuda.solve_cuda_chains` is an experimental direct API, **not**
a registered runner solver. It is not yet a production or Iris-optimized backend.
Each chain uses one CUDA thread or 4/8/16/32 cooperating lanes. Coordinates,
tours, costs and random state stay on the GPU through bounded proposal chunks.
The output preserves seed order and every
returned tour is independently validated on the CPU. Only fixed proposal budgets
and unrounded Euclidean distances are supported. No history or timed stopping is
implemented.

The logical neighborhood, acceptance rule, cooling and cost-check policy match
the serial algorithm, but RNG trajectories differ: each logical seed initializes
PCG64 on the CPU, whose first two uint64 draws initialize xoroshiro128+ for the
GPU chain. These seed-derived states are reproducible but do not establish
mathematically disjoint substreams. CUDA and CPU tours must not be expected to
match for the same seed. No cross-chain exchanges occur.

## Local test environment and pilot

An isolated WSL development environment used Python 3.12, NumPy 2.4.4,
Numba 0.68.1, numba-cuda 0.30.4 and CUDA toolkit 12.9.1. The workstation's
RTX 5070 Ti (compute capability 12.0) executed the kernels. The same
numba-cuda release failed at compilation with NumPy 2.5.4 because `np.row_stack`
was missing. The normal project lock continues to use NumPy 2.5.4. The project
supports NumPy 2.4.4 in a separate CUDA environment. From the project root:

```bash
uv venv --python 3.12 results/sa-cuda-env
uv pip install --python results/sa-cuda-env/bin/python -r tools/requirements-sa-cuda.txt -e .
uv pip check --python results/sa-cuda-env/bin/python
source results/sa-cuda-env/bin/activate
```

Iris jobs `6522130`
and `6522682` verified CUDA runtime 12.9 on V100 cards using driver 580.178.04.
The latter passed all 14 hardware tests, including exact replay across lane
groupings and chunk sizes. This verifies compatibility in the staged environment;
the production GPU timing jobs entered the normal `gpu` partition separately.
See the [Iris production results](sa-parallel-research.md#iris-production-results)
for the measured speedups, the earlier 4,096-city timeout and its successful rerun.

Run the hardware tests and a warmed pilot in an appropriately prepared environment:

```bash
python -m pytest -q tests/solvers/sa/test_cuda_experimental.py
python tools/sa_cuda_pilot.py --cities 2048 --chains 1024 --proposals 256 --chunk 128 --repeats 2
```

The tests skip without a usable real GPU; a skip is not validation. On the local
workstation, 10 hardware tests passed, including a separate scalar RNG/search
oracle, chunk invariance and independently recomputed objectives. The above pilot
reported identical results across two repeats, 1,024 validated chains per repeat,
median kernel wall time 0.542 s and median warmed end-to-end time 1.454 s; CPU
validation alone took about 0.897 s per repeat. Kernel wall includes launches and
synchronization; end-to-end includes allocation, transfers and validation, but
excludes the untimed warmup and initial CUDA context/compilation. The four-block
512-city pilot and eight-block 2,048-city pilot were flagged for low occupancy.
These are exploratory, unisolated workstation measurements, **not** Iris results
or a CPU/GPU speed comparison.

## Cooperative kernel

The leader draws proposals and makes Metropolis decisions in the same order as
the one-thread baseline. Other lanes reverse disjoint pairs, compute distances
for the *same* tour, and copy accepted incumbents from contiguous per-chain
storage. The leader sums those distances in the original order; there is no
parallel floating-point reduction or best-of-many proposal selection. This adds
one float64 edge-length scratch buffer per chain, for `16*n*chains` bytes for
tours and scratch together versus `8*n*chains` with one lane.

On the workstation RTX 5070 Ti, warmed medians over three repeats at 1,024
cities, 4,096 chains, 2,048 proposals/chain, and 128 threads/block:

| Lanes per chain | Proposal grid blocks | Kernel wall (s) | End-to-end (s) |
|---:|---:|---:|---:|
| 1 | 32 | 2.546 | 4.514 |
| 4 | 128 | 0.702 | 2.677 |
| 8 | 256 | 0.597 | 2.568 |
| 16 | 512 | 0.566 | 2.509 |
| 32 | 1,024 | 0.501 | 2.471 |

All settings produced the same ordered result hash and independently validated
4,096 tours per repeat. This is a 5.08× kernel-wall and 1.83× end-to-end
improvement at 32 lanes versus one. These block counts are launch geometry, not
achieved occupancy or an Iris throughput measurement. The initializer still
uses one thread per chain.

For 4,096 cities, 512 chains and 32,768 proposals per chain, 32 cooperating
lanes took 3.403 s kernel wall and 4.334 s end-to-end on the workstation,
versus 15.128 s and 16.056 s with eight lanes. The two settings produced
identical ordered results. The one-lane run exceeded the local 120 s process
limit before writing a complete report, so it has no measured median.

## Large-instance quality pilot

The 4,096-city fixed-work case uses random starts as a throughput baseline.
On the same coordinates, the existing nearest-neighbour solver (start city 0)
produced a 57.498 tour in a 0.208 s warmed CPU call. In a separate workstation
pilot at 64 chains and 131,072 proposals per chain, default random-start CUDA SA
gave a best cost of 450.370. Starting every chain from the NN tour with the
default cooling parameters left that tour unchanged. The separate low-temperature
policy (`initial_temperature=0.005`, `cooling_factor=0.99995`) improved the NN
tour in all 64 chains, with best cost 57.020 (0.83% better) and median 57.190.
That SA call took 1.024 s end-to-end, in addition to NN preparation. This is
one local instance, one temperature setting and one repeat. It does not show
time-to-quality crossover on Iris. The default random initialization is unchanged.

Reproduce with `python tools/sa_cuda_quality_pilot.py` in the CUDA environment.

## Remaining gates

- Test and profile representative larger instances and workloads on an allocated
  Iris GPU; record hardware, driver, runtime, memory, occupancy, launch settings,
  warmed and end-to-end times, and objective quality against fixed-work CPU runs.
- Compare the cooperative and one-thread time breakdown on the V100 and compare
  their throughput and tour quality against the Aion CPU variants. Collect
  achieved occupancy separately if the profiling tool is available.
- Integrate only after the backend satisfies the shared runner and record contracts.
- Extend GPU coverage beyond these pilots if the backend is proposed for
  production; it remains a separate API, with different RNG trajectories,
  no timed stopping, history or rounded objective.

Cluster work for this request was explicitly delegated by the project owner.
The [four-GPU fixed-work experiments](../benchmarks/2026-12-13/README.md#cluster-sa-measurements)
include a final NCCL minimum comparison; independent chains do not require
mid-search communication. This pilot does not exchange or alter tours.
