# SA parallelism: research and experiment design

## What the sources imply

- [Lam et al., Parallel neighbourhood search on many-core platforms](http://www.doc.ic.ac.uk/~wl/papers/13/ijcse13ml.pdf)
  use parallel searches **and** parallel candidate moves, a lightweight update,
  shared-memory solutions and occasional global-best exchanges. Their method
  chooses the best of several generated moves and periodically restarts searches
  from the global best. Those choices change the Markov process and diversity:
  they are a separately named algorithm, not a transparent acceleration of this
  repository's single-proposal reversal SA. Their speedup and quality claims are
  specific to their CPU/GPU, instances and alternative algorithm.
- [Rethinking the parallelization of random-restart hill climbing](https://doi.org/10.1145/2716282.2716287)
  maps independent searches across blocks and parallel 2-opt evaluations within
  each block. This is hill climbing, not a result proving equivalent SA behavior.
  Cooperative work on the *same accepted move* is a possible SA experiment,
  whereas choosing the best among parallel proposals changes the algorithm.
- [Accelerating TSP local search through effective GPU use](https://doi.org/10.1016/j.trpro.2017.03.012)
  studies launch and resource constraints for 2-opt/3-opt, not our SA. Larger
  problems and more candidate work helped in that study, but occupancy was limited
  by shared memory. Its results cannot be transferred directly to V100.
- [NVIDIA CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
  explain that coalesced warp accesses, enough independent blocks, register and
  shared-memory limits, and control-flow divergence matter. More occupancy does
  not automatically mean more speed. Their suggested starting range of 128–256
  threads/block is a tuning starting point, not an optimum. The
  [Volta tuning guide](https://docs.nvidia.com/cuda/volta-tuning-guide/)
  emphasizes minimizing transfers, making memory accesses coalesced, and hiding
  HBM latency with sufficient concurrency.

## Consequences for this prototype

The current one-thread-per-chain kernel keeps the search on-device and stores tours
as `[position, chain]`; synchronized accesses to the same position coalesce,
but random move positions and different reversal lengths cause scattered accesses
and warp divergence. A grid with only 4 or 8 blocks cannot keep all of a large
GPU's SMs busy. Increase **independent logical chains** to create useful blocks,
and compare 64/128/256-thread launches at identical seeds and fixed total work.
Do not silently pad with additional search work when claiming strong scaling.

The first queued V100 launch-size experiment uses 4,096 chains, i.e. 64, 32
and 16 blocks at 64, 128 and 256 threads per block respectively. That is a
deliberate fixed-work comparison, but even its largest grid is smaller than the
80 SMs of a full V100, so it cannot establish a saturated launch. A subsequent
weak-scaling/workload-size study must use more chains (e.g. 16,384 yields
256/128/64 blocks for those configurations), report its larger work explicitly,
and compare throughput and quality rather than presenting it as strong scaling.

On the local RTX 5070 Ti, 1,024 cities, 4,096 chains and 2,048 proposals/chain
gave warmed median kernel walls of 2.115 s for both 32 and 64 threads/block
(two repeats each), and identical ordered result hashes. Median complete calls
were 3.996 and 3.992 s respectively, dominated roughly equally by kernel and
independent CPU validation. This unisolated workstation test did not show a
benefit from the smaller block; it does not predict V100 behavior or measure
achieved occupancy. It also suggests the limited 2,048-proposal budget leaves
high-cost tours; solution quality must be studied before claiming usefulness.

For small numbers of long chains, test a separately implemented warp/block per
chain that parallelizes reversal, copying and/or recomputation of that chain's
single accepted proposal. Require trajectory tests where arithmetic ordering
permits; parallel reductions can alter floating-point decisions and must be
reported separately. Measure register count, achieved occupancy, divergence,
memory transactions, throughput and end-to-end time; occupancy alone is not
the target.

On Aion, independent chains already run outside the Python GIL. The
[Aion description](https://hpc-docs.uni.lu/systems/aion/compute/) and
[affinity guide](https://hpc-docs.uni.lu/jobs/affinity_and_pinning/) describe
128 cores and eight 16-core NUMA domains per node. A real allocated node exposed
AVX2 and FMA. Measure fixed-work scaling within one 16-core domain, then across
domains with explicit placement and first-touch; compare CPU time and wall time.
SIMD candidates include distance preparation and operations across independent
chains, but random per-chain indices, acceptance branches and different reversal
lengths can defeat vectorization. Require compiler/assembly evidence and a
matched scalar timing; do not infer SIMD from use of NumPy alone.

## Cluster measurements so far

The original 16-thread Aion job `16710692` hit the solver's eight-thread
per-process limit after producing a complete serial result. Job `16711085`
kept the limit and divided the ordered seeds between two bounded processes
pinned to disjoint cores within one NUMA domain. The following medians include
independent validation and result IPC, exclude process setup, and use the same
1,024-city instance and 8,388,608 logical proposals in all rows.

| Aion on-demand setup | Warmed median (s) | Proposals/s |
|---|---:|---:|
| 1 worker × 1 thread | 90.900 | 92,284 |
| 1 worker × 8 threads | 13.889 | 603,961 |
| 2 workers × 8 threads | 7.107 | 1,180,289 |

Two eight-thread workers took 5.953 s with dense distances (job `16715547`
on a different Aion node). The ordered tour and cost hashes matched all other
Aion runs above. The same job also verified a 2.80× isolated segment reversal
gain on `znver2`: 0.167665 s scalar vs. 0.059789 s vector for 500,000
seeded reversals. `vpermpd` in the candidate assembly confirms the vector
shuffle; this ratio is for the reversal loop alone.
In same-node job `16715664`, substituting the SIMD reversal in the full solver
gave about 1% at 1,024 cities (dense) and less than 0.1% at 4,096 cities
(on-demand), with identical ordered results. That did not justify adding an
LLVM intrinsic to the shared solver. `tools/sa_reversal_simd_pilot.py` preserves
the candidate for standalone measurements.

On the larger 4,096-city case (512 × 32,768 proposals), Aion job `16715596`
gave 72.356, 36.144, 18.160 and 9.360 s at 8, 16, 32 and 64 active cores
respectively, with identical checked results. At 64 cores the batch is
7.73× faster and uses about 3.5% more warmed active core-seconds than at eight.
That is useful for turnaround even though full-node scaling is not established.
The best tour was 849.46 and median 871.00 on uniform unit-square coordinates;
this is primarily a throughput case. One-GPU job `6523246` has a matched work
case, using a distinct RNG. Given the 64-CPU allocation weight of 50 and
the requested V100 weight of 57, the illustrative billing-weighted
break-even for warmed wall is 8.21 s versus this 9.36 s CPU result.

The [Iris cooperative kernel](sa-cuda-experimental.md#cooperative-kernel)
passed the lane-width trajectory tests on V100. Its throughput jobs run in
`gpu`/`normal`. For pricing the result, report allocated wall time and Slurm
`AllocTRES` separately from warmed per-batch times. The
[ULHPC billing documentation](https://hpc-docs.uni.lu/jobs/billing/) explains
the allocation weights; the observed 16-CPU Aion and requested single-V100 Iris
jobs had `billing=15` and `billing=57`, respectively. At those job weights,
V100 would need approximately a 3.8× latency improvement to match the
16-CPU job's billing-weighted time for the same work, before considering queue
time, differences in quality, or differences in setup. This is a crossover
criterion, not a measured charge or speedup.

### Iris production results

Jobs `6522137` and `6522688` ran on the same Iris node with one V100 and
seven CPU cores. All eight complete 1,024-city configurations had the same
ordered results and passed the batch summary checks (4,096 chains × 2,048
proposals). At 128 threads/block:

| Iris lanes per chain | Warmed kernel wall (s) | Warmed end-to-end (s) |
|---:|---:|---:|
| 1 | 2.645 | 9.551 |
| 4 | 0.584 | 7.492 |
| 8 | 0.404 | 7.377 |
| 16 | 0.352 | 7.168 |
| 32 | 0.287 | 7.111 |

The 32-lane launch was 9.22× faster inside the timed kernel phase and 1.34×
faster end-to-end than the one-lane launch. CPU-side independent validation took
6.696 s median in the 32-lane case. Aion's matched 16-core scalar runs took
7.107 s with on-demand distances and 5.953 s with dense distances, excluding
one-time preparation. Iris was effectively tied with the former and 19.5%
slower than the latter. At allocation weights 57 vs. 15, the V100's
billing-weighted warmed time was about 4.54× the dense CPU run. This ratio
is a per-batch comparison, not a Slurm charge for the experiment. Best/median
tour costs were 386.860/408.496 on Iris and 385.364/408.297 on Aion; the
different RNGs and single instance do not establish a quality advantage.

`6522688` timed out at the start of the large-case sweep: the one-lane run
produced no JSON, and the later 8- and 32-lane configurations were never
reached. A separate job, `6523246`, completed the 4,096-city 8- and 32-lane
cases on a V100-SXM2-32GB. It measured 18.803 and 7.940 s median end-to-end
respectively, including independent CPU validation; all ordered GPU result
hashes matched across widths. The 32-lane kernel median was 4.718 s. Against
the different-node Aion 64-core result of 9.360 s, GPU elapsed time was about
1.18× faster for the same input and work, but CPU and GPU RNGs differ. At the
reported allocation weights, 57 × 7.940 and 50 × 9.360 are similar
billing-weighted warmed durations, not measured job charges. See the
[raw results](../benchmarks/2026-12-13/cluster/iris-4096/).

## Comparison protocol

Report fixed logical proposal counts, ordered seeds, quality distribution, actual
resource allocation, memory, compilation/warmup, transfers, independent final
validation and complete wall time. CPU PCG64 and GPU xoroshiro128+ are distinct
streams, so compare distributions and replicated instances, not trajectory identity.
Also compare quality versus elapsed wall time and consumed resources. Four GPUs
should be compared against independent GPU execution with identical total work;
NCCL reduction/exchange must be explicitly identified and its overhead measured.
Only adopt a changed search policy after labeling and quality testing it.
