# Experiment manifests, identities, and random streams

This reference owns the CPU search schema, identity encoding and logical RNG protocol. `Manifest` validates and plans; it does not generate inputs, execute solvers, allocate resources or persist benchmark results. See the [usage guide](usage.md) for data and solver APIs.

## API and example

| API | Purpose |
| --- | --- |
| `tsp_hpc.reproducibility.identity.coordinate_checksum(coordinates)` | Fingerprint canonical coordinate content |
| `make_instance_id(coordinates, distance_kind="euclidean_2d")` | Generate a stable content-based instance ID |
| `describe_instance(instance, *, instance_seed=None)` | Describe an existing `TSPInstance` for a manifest; preserve its supplied ID |
| `tsp_hpc.experiments.manifests.Manifest(document)` | Validate a JSON-compatible dictionary and snapshot resolved defaults |
| `Manifest.from_json(text)` / `Manifest.from_file(path)` | Load strict JSON; reject duplicate keys and non-finite values |
| `manifest.to_dict()` | Return a detached, normalized document |
| `manifest.expand()` | Return immutable `TrialPlan` records in declared order; reject duplicate executions |
| `tsp_hpc.reproducibility.random_streams.derive_stream(root_seed, role, *logical_ids)` | Plan a role-specific stream without consuming RNG state |
| `stream.generator()` | Create fresh, privately owned NumPy `Generator(PCG64(seed))` state |

[fixed-work.json](../examples/manifests/fixed-work.json) is a planning example: one NN plan, two GA plans and four SA plans (two repetitions × two backends). Its `unit-square` alias is not the saved square’s content ID. For executable examples, see [NN](usage.md#run-a-manifest) and [serial SA](usage.md#run-serial-sa). Name `reversal-threaded-v1` explicitly for multicore SA.

Run this from the repository root in the installed environment:

```python
from tsp_hpc.experiments.manifests import Manifest

manifest = Manifest.from_file("examples/manifests/fixed-work.json")
plans = manifest.expand()
assert len(plans) == 7

# Same SA repetition and four logical chains, requested on one versus four workers.
serial, multicore = plans[3:5]
assert serial.search_id == multicore.search_id
assert serial.execution_id != multicore.execution_id
assert serial.logical_searches == multicore.logical_searches
assert len(serial.logical_searches) == 4
assert serial.search["budget"]["max_proposals"] == 10_000  # per chain

# Planning random draws, not executing an SA solver.
chain = serial.logical_searches[0]
rng = chain.stream.generator()
first_draw = rng.random()
```

`TrialPlan.search`, `.execution`, and `.to_dict()` return detached dictionaries. Editing them or the original input does not modify the plan or its IDs. `Manifest.expand()` materializes a tuple suitable for initial pilots; it is not a scheduler or a streaming campaign executor.

## Manifest v1 schema

The top-level JSON object requires exactly `schema_version: 1`, `instances`, and `experiments`. Both lists must be non-empty. Unknown fields, missing required fields, duplicate instance IDs, non-finite numbers, and inappropriate types are errors. Use JSON-native Python types; booleans and NumPy scalars are not accepted as integer seeds/counts. JSON tools must preserve integer precision for 64-bit seeds.

### Resolved instance descriptors

Each instance requires:

- `instance_id`: non-blank logical ID, unique in this document.
- `coordinate_checksum`: lowercase 64-character SHA-256 digest from `coordinate_checksum()`.
- `n_cities`: integer, at least two.
- `distance_kind`: `euclidean_2d` or `tsplib_euc_2d`.
- Optional `instance_seed`: the generation seed as a Python integer in `[0, 2**64)`, or `null` for deterministic/imported data. Omission resolves to `null`.

Descriptors refer to **already resolved data**, not generation requests or file locations. Parsing validates metadata, not file existence/content. Before execution, a loader/runner must resolve the ID and compare the actual instance's ID, checksum, size and convention. Generation provenance belongs in the [saved artifact](usage.md#artifact-guarantees).

For new generated data, use `make_instance_id()` when constructing the instance, then `describe_instance()` to create its descriptor. Existing meaningful logical IDs are also allowed: the checksum prevents a changed dataset from retaining the same search identity merely because its label was reused.

### Experiments

| Field | Rule |
| --- | --- |
| `instance_id` | Required reference to an instance in the document |
| `algorithm` | Required: `nn`, `ga`, or `sa` |
| `variant` | Optional; resolves to that algorithm's agreed v1 variant; alternatives are rejected |
| `parameters` | Optional object; resolves every parameter default from the [baseline specification](algorithm-baselines.md) |
| `budget` | Required: explicit work, finite positive `time_limit_s`, or both; NN always requires `start_cities` |
| `solver_seed` | Required root seed, a Python integer in `[0, 2**64)` |
| `repetitions` | Required non-empty list of distinct, non-negative integer repetition IDs, not a count |
| `logical_search_ids` | GA/SA only: ordered distinct non-blank strings; defaults to `["0"]` |
| `record_history` | Optional boolean, default `false` |
| `history_policy` | Optional only with recording enabled; resolves `interval_s: 0.1`, `max_points: 4096` |
| `executions` | Required non-empty list of requested execution configurations |

Parameter defaults/ranges and work semantics are defined in the [algorithm specifications](algorithm-baselines.md), not redefined by the schema. Work budgets must be explicit; development presets are not implicit budget defaults.

| Algorithm | Work budget (NN always required) | Logical search unit |
| --- | --- | --- |
| NN | `start_cities`: ordered distinct in-range Python integer IDs; empty allowed | A start; parameters must be empty and `logical_search_ids` is rejected |
| GA | `max_generations >= 0` | An independent population, not a migrating island |
| SA | `max_proposals >= 0` per chain | An independent chain |

Zero-work plans are not dropped. For GA/SA the work field may be omitted when a finite positive `time_limit_s` is supplied. Timed SA additionally resolves integer `time_check_interval_proposals >= 1` (default `256`); it is rejected without a time limit. NN always retains an explicit finite start list. Time limits apply once per NN batch or once per independent population/chain, not to the whole campaign.

Time/history normalization preserves fixed-work IDs; disabled history omits `history_policy`. Readers without time/history support must reject those requests rather than interpreting them as fixed work. Enabled policy defaults and all supplied limits enter search identity, but not RNG derivation. See [sampling and stopping](contracts.md#solver-results-and-progress). The runner uses envelope v4 for campaigns requesting multicore SA, and v3 otherwise. Planning validates scientific configurations independently of runtime availability; execution must resolve a registered implementation. Other variants and extra parameters remain errors.

### Execution configurations

Each execution requires `backend` (`serial` or `multicore`) and `resources`. Optional `distance_mode` is `dense` or `on_demand`, defaulting to `on_demand`. For example:

```json
{
  "backend": "serial",
  "implementation": "visited-scan-v1",
  "distance_mode": "dense",
  "resources": {"profile": "local-cpu"}
}
```

Optional `implementation` is a non-blank literal string identifying concrete code, distinct from the scientific `variant`. It affects execution identity, not search identity or RNG derivation. Omission preserves legacy plans/IDs and means **unspecified**, not implicitly pinned. Comparisons should name implementations explicitly. A runner must resolve omissions before recording effective execution IDs and implementation/Git-revision provenance; do not use an unspecified legacy ID to label a resolved comparison.

Schema acceptance is not a runtime capability guarantee: labels need not be installed, profiles need not exist, and retained distance conventions need not be executable. The adapter must reject unsupported choices rather than substitute another implementation or objective. See [implementation selection](usage.md#implementation-selection) and the [objective scope](contracts.md#distance-conventions-and-representations).

Resources require a non-blank `profile` label, with positive integer `workers` and `threads_per_worker`, each defaulting to one. Serial execution requires both counts to be one. A multicore request may use one worker/thread as a scaling baseline. No request may increase the number of logical searches implicitly.

A profile is an opaque deployment label, ideally versioned when its meaning changes. It does not prove hardware availability or authorize an allocation. Execution provenance must record observed resources and disclose unknown limits; the [runner envelope](usage.md#jsonl-records-and-timing-boundaries) specifies observations and their limits. MPI/GPU backends and arbitrary resource fields are not supported in v1.

## Identity rules

Three identities have distinct meanings:

1. **Instance content:** `make_instance_id()` hashes coordinate checksum, city count and distance convention. Dense/on-demand representation and resources are excluded.
2. **Scientific search:** `search_id` hashes the complete resolved instance descriptor (including generation-seed provenance), algorithm/variant, effective parameters, per-search budget, solver root seed, repetition, ordered logical searches, history flag, and RNG scheme identifiers. Backend, implementation label, worker counts, resource profile and distance representation are excluded.
3. **Requested execution:** `execution_id` hashes `search_id` together with the resolved execution configuration.

These are **configuration IDs, not unique run-attempt IDs or result checksums**. Repeating an identical configuration produces the same IDs. Run envelopes must add actual execution provenance and separate attempt identifiers for retries/campaigns rather than overwriting results under an unchanged configuration ID.

Changing parameters or work budgets changes the search ID. Changing workers, threads, backend, implementation label, profile or distance representation changes only the execution ID. Reordering experiment/repetition/execution lists changes expansion order, not the corresponding IDs. Inserting unrelated entries does not renumber existing trials.

The order of NN starts and GA/SA logical searches **is** scientific: it defines logical tie-breaking. Reordering that list changes the search ID while preserving the stream attached to each named search. Duplicate expanded execution IDs are rejected by `expand()`; use distinct repetition IDs for intended repeat trials. Nothing is silently deduplicated.

### Encoding contract

The v1 identity serializer uses Python JSON with sorted keys, compact separators, ASCII escaping and non-finite values forbidden. Values are schema-normalized before hashing; real-valued parameters normalize `1`/`1.0` and negative zero, while integer fields remain integers. Labels are literal strings, without Unicode or geometry normalization.

`stable_id(namespace, payload)` hashes the ASCII serialization of:

```text
{"schema": "tsp-identity-v1", "namespace": namespace, "payload": payload}
```

It returns `<namespace>-v1-<sha256 hex>`. `canonical_json()` and `stable_id()` are low-level helpers for already normalized JSON payloads, not substitutes for schema validation.

Coordinate checksums hash `b"tsp-coordinates-f64le-n2-v1\0"`, followed by the city count as an unsigned eight-byte big-endian integer, followed by C-order little-endian float64 coordinate bytes. City order and signed-zero bits are preserved. The convention is excluded from this raw coordinate checksum but included in the instance ID. There is no quadratic allocation.

Golden-vector tests pin these rules. An incompatible change to identity encoding, normalization, seed derivation or generator policy requires an explicit protocol-version decision, not silent ID reuse.

## Random-stream planning

`derive_stream(root_seed, role, *logical_ids)` hashes a framed payload containing `seed_scheme="sha256-uint64-v1"`, the root seed, role, and ordered logical-ID tokens. Tokens are non-blank strings or non-negative Python integers. The stream retains its full SHA-256 ID and uses the first 16 digest hex digits (64 bits, big-endian interpretation) as a PCG64 seed. High seed bits are never truncated to a 32-bit legacy seed.

The manifest first derives a per-repetition `TrialPlan.trial_seed` using:

```text
root: experiment.solver_seed
role: "solver"
IDs: instance-reference ID, variant, repetition ID
```

The instance-reference ID includes logical instance ID, coordinate checksum, size and distance convention, but excludes `instance_seed`. Instance-generation provenance is never consumed as solver randomness. Logical streams then derive from `trial_seed`:

| Search | Role and logical ID |
| --- | --- |
| NN start | `("start", city_id)`; provenance only, since NN is deterministic |
| SA chain | `("chain", chain_id)` |
| Independent GA population | `("population", population_id)` |

The experiment's `solver_seed` is the user-supplied root, `trial_seed` is an intermediate namespace seed, and each logical search's `stream.seed` is its effective seed. GA/SA calls receive the logical population/chain seed, not the root or intermediate seed. NN can receive the trial seed with its complete ordered start list; it does not use randomness.

`serial-generational-v1` advances one `Generator(PCG64(population_seed))` through initialization and all generations in slot order. `generational-threaded-v1` uses that same stream and plans each child's tournament, crossover and mutation draws in slot order before dispatch. Workers consume those decisions without accessing the generator. Fixed work preserves serial replay across thread counts. Warm-up uses a separate `PCG64(0)`. A design that instead derives `("initialization", slot)` and `("offspring", generation, slot)` streams would have a different random trajectory.

Parameters, budgets and collection size are deliberately absent from seed derivation. This provides paired initial streams across parameter/budget comparisons; adding a chain does not reseed existing chains. Different algorithms or draw-consumption patterns need not follow the same trajectories. Changing actual instance identity/content, solver root seed, repetition, role or logical ID changes the corresponding streams.

For [stochastic instance generation](usage.md#generation-protocols), derive a separate `"instance"` stream from an independently supplied generation root and generator/sample IDs. Store the actual generator seed in `instance_seed` and retain full generation provenance with the dataset. Never derive instance generation from a solver's mutable RNG state.

Each `stream.generator()` call creates fresh state at the stream's beginning. Retain and advance that object within one search; do not recreate it for every draw. Never share a mutable generator between workers/threads or seed process-global NumPy/Python RNG state. The tests include passing one owned generator to a serial Numba kernel; this is not a claim of parallel thread safety.

Hash-derived 64-bit seeds are practical stream assignments, not proofs of independent or non-overlapping sequences. Expansion detects a seed collision within a logical search collection and fails instead of silently reseeding. Golden vectors and tested distinct assignments do not eliminate the theoretical collision possibility. Bitwise agreement across different runtimes or distribution implementations is not promised; record package and backend versions with actual results.
