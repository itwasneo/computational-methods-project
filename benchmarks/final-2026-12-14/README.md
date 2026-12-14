# Final presentation results — 14 December 2026

These are the frozen campaign exports used for the final presentation. Each
compressed CSV preserves the rows and columns of its platform export. Times
below are UTC; [coverage.csv](coverage.csv) counts unique cases rather than
attempts. It retains unfinished cases, failures and missing results alongside
the completed cases.

| Platform export | Snapshot (UTC) | Export rows | Main campaign coverage |
|---|---|---:|---|
| [Local WSL](local.csv.gz) | 11:57:35 | 93,637 | 87,855/89,280 synthetic CPU; 4,320/4,320 synthetic GPU |
| [Aion](aion.csv.gz) | 11:57:54 | 53,832 | 35,520 synthetic CPU; 1,776 rounded TSPLIB; 14,208 held-out sparse; 192 disconnected controls; 12 exact references |
| [Iris](iris.csv.gz) | 11:57:12 | 6,819 | 2,078/6,480 held-out GPU; completed pilot and longer scaling runs are recorded separately |

Export rows include retries and planned cases with no completed result. The
final snapshot does not imply the remaining local or Iris cases finished.
`result_path` and `wrapper_path` point to the original artifacts on the execution
platforms; those per-job files are not bundled here.

## Reading the figures

- The final NN/GA/SA comparison uses only completed Aion rows: one requested
  CPU, `dense` distances, `attempt=0`, and the `rounded_tsplib` or
  `synthetic_cpu` track. `wrapper_seconds` measures completed batch wall time,
  including setup and output, without scheduler queue wait. The algorithms use
  different fixed search budgets.
- TSPLIB gaps use `100 * relative_gap`. Best means the minimum across the
  selected batches. For larger synthetic layouts, compute
  `100 * (best_cost / reference - 1)` within each instance, where `reference`
  is the shortest tour across the selected batches for that same instance.
  Then take the median by algorithm and layout. This is a gap to an observed
  tour, not to a proven optimum.
- The feasibility plots use completed `sparse_heldout` rows for 64 cities and
  one requested CPU. Sum `feasible_count` and `logical_count` by algorithm,
  topology and density before taking the ratio. Repeats are included.
- SA speedup and efficiency use the 524,288-proposal row in the
  [fixed-work scaling records](../2026-12-13-long/README.md). Each platform uses
  its own one-resource baseline.

The [NN](https://github.com/itwasneo/computational-methods-project/pull/166)
and [GA](https://github.com/itwasneo/computational-methods-project/pull/165)
sections use summaries from their respective presentations. Their separate
studies are outside the final Aion comparison.

## Uncompressed CSV SHA-256

```text
b9932fc5ac20da4e2236da00b97aa6e7d9287ec160154ff77294076b35df87a7  local.csv
d782bdd3ffb72dcbac7d3b25f63427283ebba39cdecb22510b049a46e8f57568  aion.csv
b6f0d3fb07053855a7951b67bc1838f161c8e25d14be1dc74c67886e569036ce  iris.csv
```
