# Longer SA and algorithm comparisons — 2026-12-13

These tables contain completed, independently checked measurements.

## Fixed-work SA scaling

Input: 4,096 unrounded Euclidean cities, uniform seed 2026; 512 independent
chains with 524,288 proposals each. Three warmed repeats. GPU timing includes
worker dispatch, independently validating all tours on the CPU, and IPC;
the CPU timing includes solver-side validation and IPC. CPU workers use
on-demand distances. CPU PCG64 and GPU xoroshiro128+ use different streams,
so equal logical work does **not** mean identical tours across CPU and GPU.

| Platform | Active resources | Median batch wall (s) | Within-platform speedup |
|---|---:|---:|---:|
| Iris | 1 V100 | 17.445 | 1.00× |
| Iris | 2 V100 | 12.828 | 1.36× |
| Iris | 4 V100 | 10.050 | 1.74× |
| Aion | 1 CPU core | 1,577.879 | 1.00× |
| Aion | 8 CPU cores | 195.730 | 8.06× |
| Aion | 16 CPU cores | 97.836 | 16.13× |
| Aion | 32 CPU cores | 49.346 | 31.98× |
| Aion | 64 CPU cores | 26.038 | 60.60× |

All three GPU configurations ran inside **one four-GPU allocation**. The CPU
configurations were separate allocations, possibly on different nodes. The
four-GPU and 64-core times are 2.59× apart for matched input and proposal
counts, but hardware, RNG, validation/IPC placement and allocation differ.
Do not treat this as equal trajectories or a cost-per-job comparison.

The best/median/worst independently validated costs were
231.643/236.727/244.032 on GPU and 230.805/236.386/242.560 on CPU. Ordered
result and work hashes matched across GPU configurations and repeats; CPU
ordered results matched across the five CPU configurations and repeats.
See the [raw scaling summaries](scaling/) and [wheel provenance](provenance.json).

### Larger calibration

For the same cities and 512 chains, but **4,194,304 proposals per chain**,
the independent-GPU pilot measured 36.212 / 27.519 / 24.261 s on 1 / 2 / 4
V100s (three warmed repeats, matching ordered GPU results and work). A
separate one-core Aion run measured 3,170.865 s for the same proposal count
and input. Its RNG is different. The other CPU counts and final longer GPU
test appear in the completed-workloads table below. This four-GPU batch was
shorter than the requested roughly one-minute target.

## NN, GA and SA on the same input

The shared runner on Aion completed 24 trials, three repetitions per
configuration, and 63 independently rescored tours. The [full table](algorithm-comparison/summary.csv),
[manifest](algorithm-comparison/manifest.json), [input](algorithm-comparison/instance.json),
and [raw runner records](algorithm-comparison/runs.jsonl.gz) are included.

| Solver | Distances | Threads | Median best cost | Median end-to-end (s) |
|---|---|---:|---:|---:|
| NN visited scan | Dense | 1 | 57.142 | 3.323 |
| NN threaded | Dense | 4 | 57.142 | 1.081 |
| GA serial | Dense | 1 | 1,957.298 | 1.901 |
| GA serial | On demand | 1 | 1,957.298 | 2.054 |
| SA serial | Dense | 1 | 1,065.232 | 2.848 |
| SA threaded | Dense | 4 | 1,065.232 | 0.988 |

NN used 12 starts; GA used three populations of 40 for 80 generations each;
SA used four chains of 20,000 proposals each. **These are different budgets and
units**, not equal-work rankings, and they differ from the 512-chain scaling
test above. The comparison is useful for understanding observed quality and
latency on this input, not a universal algorithm ranking.

## Completed longer workloads

Each row is a warmed three-repeat median for 4,096 cities and 512 chains.
All GPU configurations use the same four-GPU allocation; CPU configurations
use separate allocations. GPU and CPU RNG streams differ. Wall times include
independent CPU tour validation and result IPC. Raw summaries are in `scaling/`.

| Proposals/chain | 1 GPU | 2 GPUs | 4 GPUs | 1 CPU | 8 CPUs | 16 CPUs | 32 CPUs | 64 CPUs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 524,288 | 17.445 | 12.828 | 10.050 | 1577.879 | 195.730 | 97.836 | 49.346 | 26.038 |
| 4,194,304 | 36.212 | 27.519 | 24.261 | 3170.865 | 393.444 | 196.815 | 98.775 | 57.220 |
| 12,582,912 | 70.225 | 56.152 | 52.681 | — | — | 349.983 | 181.660 | 97.772 |

Times are seconds; a dash means that CPU count was not requested for that workload.
The last four-GPU batch met the 40–100 second calibration window. NCCL is not used
in these independent-chain runs. Algorithm-comparison budgets above remain different.
CPU/GPU seed-derived RNGs differ, so matching work does not mean matching trajectories.
For that last workload, four versus one GPU reduced batch wall by 1.33×;
four GPUs versus the separate 64-core Aion job gave 1.86× lower wall for
the same input and proposal counts, with the timing and RNG caveats above.
The best/median/worst costs were 62.434/63.893/65.067 on GPU and
62.416/63.880/64.843 on CPU.

The requested cluster runs completed. CUDA and multi-GPU support remain
experimental direct/pilot APIs, not registered shared-runner backends; GPU
timed stopping, history and rounded TSPLIB objectives are not implemented.
