# NN, GA and SA comparison — 2026-12-13

## CPU campaign

The shared runner completed **480 trials** across 12 unrounded Euclidean
instances: uniform and clustered layouts, 24/96/384 cities, and two instance
seeds (17 and 81). Five repetitions exercised eight execution configurations.
All **1,260 logical tours** were independently rescored; configurations sharing
one of the 180 scientific search IDs returned identical ordered outcomes.

The work per trial was 12 starts for NN, 3 populations of 40 for 80 generations
each for GA, and 4 chains of 20,000 proposals each for SA. These budgets match
within each algorithm, not between algorithms. Cross-algorithm columns show
observed quality and latency at those budgets, not equal work, exact gaps, or
general rankings. This was an exploratory WSL workstation run at clean source
revision `41b2c288ecbda9e9099e601dccf895e6e39cc409`, pinned to CPUs 0–7.

Example: uniform, 384 cities, instance seed 17 (five repetitions):

| Solver | Distances | Threads | Median best cost | Median end-to-end (ms) |
|---|---|---:|---:|---:|
| NN visited scan | Dense | 1 | 17.794 | 24.102 |
| NN remaining array | Dense | 1 | 17.794 | 28.131 |
| NN threaded | Dense | 4 | 17.794 | 10.786 |
| GA serial | Dense | 1 | 137.116 | 111.588 |
| GA serial | On demand | 1 | 137.116 | 123.173 |
| SA serial | Dense | 1 | 36.233 | 60.698 |
| SA threaded | Dense | 1 | 36.233 | 59.905 |
| SA threaded | Dense | 4 | 36.233 | 21.024 |

Use the [96-row summary CSV](cpu/summary.csv) to filter by instance and
configuration. For full records and reproduction, use the [manifest](cpu/manifest.json),
[canonical instances](cpu/instances/) and [compressed runner shard](cpu/runs.jsonl.gz).
Generate the standard report from the repository root:

```bash
mkdir -p results
gzip -dc benchmarks/2026-12-13/cpu/runs.jsonl.gz > results/solver-comparison-recorded.jsonl
uv run --locked --group analysis tsp-hpc analyze results/solver-comparison-recorded.jsonl \
  --manifest benchmarks/2026-12-13/cpu/manifest.json \
  --output results/solver-comparison-report --max-plot-groups 100
```

For a fresh campaign, run `uv run --locked --group analysis python
tools/solver_comparison_campaign.py --output results/new-solver-comparison
--repetitions 5 --threads 4` on at least four allowed CPUs.

### Larger CPU comparison

The [large campaign](cpu-large/) adds 96 trials and 252 independently validated
tours: uniform instances with 1,024 and 4,096 cities, instance seeds 81 and
2026, three repetitions, and the same eight configurations and per-algorithm
budgets described above. The 2026 inputs use the same generator and coordinates
as the GPU pilots. One example, 4,096 cities and seed 2026:

| Solver | Distances | Threads | Median best cost | Median end-to-end (s) |
|---|---|---:|---:|---:|
| NN visited scan | Dense | 1 | 57.142 | 2.471 |
| NN threaded | Dense | 4 | 57.142 | 0.823 |
| GA serial | Dense | 1 | 1,957.298 | 1.481 |
| GA serial | On demand | 1 | 1,957.298 | 1.214 |
| SA serial | Dense | 1 | 1,065.232 | 2.064 |
| SA threaded | Dense | 1 | 1,065.232 | 2.032 |
| SA threaded | Dense | 4 | 1,065.232 | 0.760 |

These are different search budgets and units, not equal-work rankings. In
particular, the GPU experiment uses many more SA chains and proposals, so do
not divide its wall time by these cross-algorithm timings to claim speedup.
The [full summary](cpu-large/summary.csv), [manifest](cpu-large/manifest.json),
[instances](cpu-large/instances/) and [raw runner records](cpu-large/runs.jsonl.gz)
are provided. The run used a dirty checkout at the recorded base revision;
[source SHA-256 fingerprints](cpu-large/source-sha256.json) identify the
actual solver and campaign files, rather than claiming a clean revision.

```bash
uv run --locked --group analysis python tools/solver_comparison_campaign.py \
  --output results/new-large-comparison --repetitions 3 --threads 4 \
  --sizes 1024 4096 --seeds 2026 81 --families uniform
```

## Cluster SA measurements

The [cluster summary CSV](cluster/summary.csv) links to the raw benchmark
summaries for **16 configurations**. It preserves workload, actual resource
configuration, timed phase, proposal throughput, quality and result digests.
These are separate from the workstation runner campaign. See
[SA cluster methods and results](../../docs/sa-parallel-research.md#cluster-measurements-so-far)
for timing boundaries, validation and the V100 large-case timeout.

The separately rerun [4,096-city V100 results](cluster/iris-4096/) completed
after that timeout. On a V100-SXM2-32GB, 512 chains × 32,768 proposals took
18.803 s with eight lanes per chain and 7.940 s with 32 lanes (median of three
warmed repeats, including independently validating each tour). Ordered GPU
results match between lane widths. Aion's separate 64-core run of the same
input and logical work took 9.360 s; CPU and GPU use different RNGs, and the
machines and timing boundaries differ. These figures are not a same-trajectory
CPU/GPU comparison or a multi-GPU measurement.

The [independent four-GPU pilot](cluster/iris-multigpu-1024.json) used one
four-V100 allocation and the same 4,096 chains × 2,048 proposals on 1,024
cities at each GPU count. Median warmed wall times, including worker-side CPU
validation and result IPC, were 6.848, 3.599 and 1.828 s for 1, 2 and 4 GPUs
respectively (3.75× for four versus one). Ordered tour and work hashes matched
all repeats and GPU counts. The allocation held four GPUs and 28 CPUs throughout,
so these are not separate resource-cost measurements. Validation was a substantial
part of the timing and ran in parallel with the workers; this is not a GPU-kernel-only
speedup. The pilot performs no NCCL communication or chain exchange.

The [4,096-city multi-GPU pilot](cluster/iris-multigpu-4096.json) used 512
chains × 32,768 proposals and the same timing scope, allocation and three
warmed repeats. Median wall was 7.447, 4.959 and 3.506 s at 1, 2 and 4 GPUs
(2.12× at four). GPU result and work hashes matched across all counts and
repeats; the results also matched the separate 32-lane single-V100 pilot.
These are strong-scaling results for the same total work, not four times more
chains. Smaller per-device batches reduce the observed scaling; worker validation
and IPC remain included.

The [NCCL pilot](cluster/iris-nccl-1024.json) alternated the same independent
four-GPU search with and without a final NCCL all-reduce of the best scalar cost.
Median wall was 1.887 s independent and 1.917 s with NCCL (three repeats,
communicator setup excluded). Every rank received the independently validated
global minimum, and ordered results and evaluation hashes matched the independent
control. The NCCL phase reports synchronization waiting and host/device transfers,
not isolated network latency. This final reduction does not exchange tours or
change the search; on this workload it did not demonstrate a speedup.
On the [4,096-city workload](cluster/iris-nccl-4096.json), the corresponding
medians were 3.546 s independent and 3.541 s with NCCL, again across three
repeats and with matching work and validated minima. The 0.005 s difference
is too small relative to observed run-to-run variation to support a speedup
claim.

## Release checks

[Earlier test results](test-results.json) list the locked CPU suite, the separate
installed-wheel CUDA run with NumPy 2.4.4, and the frontend checks. The CUDA
run includes real GPU tests; the same cases are deliberately skipped by
the CPU-only environment. [Rounded-SA CPU test results](test-results-rounded.json)
describe subsequent tests and their scope separately. The available individual
[JUnit reports](test-results/junit/manifest.json) are compressed; absolute
workspace prefixes were normalized to `REPO/` without changing test outcomes.
