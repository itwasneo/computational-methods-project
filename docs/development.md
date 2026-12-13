# Development

Use [usage](usage.md) for scientific workflows and [the interface guide](interface.md)
for local-server/browser operation. Keep scientific rules in their shared Python APIs;
transport and presentation must not introduce a second solver or analysis engine.

## Environment and dependencies

Use Python 3.12 and uv; frontend development uses Node 24 and the pnpm version pinned
in [frontend/package.json](../frontend/package.json). [pyproject.toml](../pyproject.toml)
defines Python dependencies and the build backend. Lockfiles pin packages/artifacts,
not the Python patch release, OS, CPU or drivers; record the actual experiment runtime.

| Environment | Contents |
| --- | --- |
| Base runtime | NumPy and Numba |
| `dev` (default group) | pytest, HTTP test client, Playwright and `analysis` |
| `analysis` group | pandas and Matplotlib |
| `interface` extra | FastAPI, Pydantic, Uvicorn and pandas |
| Frontend | Svelte/TypeScript/Vite; `frontend/pnpm-lock.yaml` pins resolutions |

Use `--locked` and `--frozen-lockfile`. Commit dependency declarations and their lock
updates together on a dedicated branch; avoid unrelated upgrades, ad-hoc experiment
installs and npm/Yarn lockfiles. Frontend dependency build scripts are allowlisted only
for `esbuild`. Recheck dependency advisories, licenses and notices before distribution.

## Install, test and build

The full Python suite runs native workers: use Linux with pidfds, readable procfs, enabled
Numba JIT and the `interface` extra. For the scientific tests alone, see the [quick start](../README.md#quick-start).
Run these commands from the repository root:

```bash
uv sync --locked --extra interface
uv run --locked --extra interface pytest -W error
uv build --no-sources
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend run lint
pnpm --dir frontend run format:check
pnpm --dir frontend run test
pnpm --dir frontend run build
```

uv creates an editable `.venv`; the `src/` layout needs no `PYTHONPATH`. Builds go to
ignored `dist/`. Use `uv sync --locked --no-dev` for numerical-only work, or add
`--group analysis` for reports. `uv sync --locked` restores the default development environment.

Tests mirror packages under `tests/`; for example, select NN checks with
`uv run --locked pytest tests/solvers/nn -W error`. Integration tests exercise native
kernels/caches, installed wheels, CLI reports, actual local workers and crash recovery.
Frontend tests cover contracts, client/state, a real loopback Vite proxy and rendering
primitives. No cluster account, GPU or browser measurement campaign is required.

On GPU hosts, the experimental SA tests run automatically if Numba detects a device,
even if the system toolkit and driver are incompatible. To reproduce CPU-only CI, run
`CUDA_VISIBLE_DEVICES="" uv run --locked --extra interface pytest -W error`. Run the
[hardware tests](sa-cuda-experimental.md#local-test-environment-and-pilot) separately
in the documented CUDA environment; skipped tests do not validate GPU execution.

For the full browser acceptance suite, use the same Linux worker prerequisites and free ports 5173/8000:

```bash
uv run --locked python -m playwright install chromium
uv run --locked --extra interface pytest frontend/acceptance -q -W error
```

These tests use Chromium, the guarded Vite proxy, a real backend and native workers;
CI installs browser OS dependencies with `playwright install --with-deps chromium`.
They cover generation, exact export, reviewed comparisons, lost acknowledgements,
verified geometry/history, cancellation, restart-held dispatch and fresh reruns.
They are functional browser tests, not browser-performance gates.

For fast mounted-Svelte interactions, run `uv run --locked --extra interface pytest
frontend/ui_tests -q -W error`. These tests start Vite on an available ephemeral port and
intercept the API using shared DTO captures; they do not run workers or establish scientific
results. They cover failure recovery, shared authority/catalogs, drafts, navigation,
renderer lifetime, keyboard behavior, responsive layout and axe checks. Set
`TSP_UI_BROWSER=firefox` or `TSP_UI_BROWSER=webkit` to exercise another installed engine.
Relevant PRs use Chromium; manual full CI also installs Firefox and WebKit.
Chromium additionally checks software-WebGL lifecycle. This does not replace manual screen-reader/zoom review or certify WCAG conformance.

`tools/interface_schema.py` generates both `frontend/src/wire-schema.json` and
`frontend/src/wire-types.ts` from Python DTOs. Regenerate after contract changes with
`uv run --locked python tools/interface_schema.py`; a Python test rejects drift in either.
`contracts.ts` re-exports generated types, and the typed endpoint registry binds routes,
request bodies and response validators. Generated artifacts are excluded from formatting.
Use `pnpm --dir frontend run format` for handwritten frontend source.
See [frontend architecture](frontend-architecture.md) for state ownership and lifecycle rules.

Functional test timings are not performance evidence. Keep distinct unit, scientific
conformance, fault-injection and installed-process coverage even when workflows overlap.

## Architecture

| Package | Responsibility |
| --- | --- |
| `problem` | Canonical instances, artifacts, independent objective, distance preparation |
| `reproducibility` | Identities, logical RNG streams, build/native observations |
| `solvers` | Configuration, registry, results, stopping/history, validation and conformance |
| `solvers/nn` | Adapter and explicitly named native implementations |
| `solvers/ga` | Serial and threaded GA adapters, native generation steps and permutation operators |
| `solvers/sa` | Serial and fixed-work multicore reversal SA |
| `experiments` | Manifest planning and sequential trial orchestration over registered execution backends |
| `analysis` | Record validation, lazy sources, tables/comparisons and reports |
| `interface` | Authority, snapshots, preflight, durable jobs/worker, publication/query adapters |
| `frontend/src/session.ts`, `application.ts`, `navigation.ts` | App-owned authority/catalog context and durable-resource navigation |
| `frontend/src/results` | Bounded transport and read-only saved-results controller/table |
| `frontend/src/experiments` | Instance/plan/job orchestration, verified geometry and shared analysis presentation |
| `frontend/src/rendering` | Float64 model and WebGL2 display primitives |

Keep initializers lightweight: root imports and CLI help/version must not load
numerical, plotting or web dependencies. `tsp_hpc.analysis` exposes pandas APIs
without importing Matplotlib reports. Native caches are rebuildable runtime artifacts,
not portable project inputs. Changes to ingestion/publication dependencies must also
update `interface.ingestion.RULE_FILES`, which fingerprints validation rules.

## Solver registration and conformance

Algorithm authors own the solver/operator package, thin adapter, explicit registration
and algorithm-specific tests. Do not add algorithm branches to the runner, codec,
analysis or HTTP service. `solvers.configuration` normalizes science independently of
the installed registry so historical records remain readable.

`SolverRegistry` contains immutable `SolverSpec` entries and explicit defaults.
`default_registry()` registers serial NN (`visited-scan-v1` and `remaining-array-v1`),
serial GA (`serial-generational-v1`) and serial SA (`serial-reversal-v1`). Fixed-work
multicore implementations are `visited-scan-threaded-v1`, `generational-threaded-v1`
and `reversal-threaded-v1`, respectively. All registered solvers support both distance conventions.
It performs no filesystem/plugin discovery. Add concrete registrations there, never placeholders
or imports that silently fall back. Test-only scripted GA/SA adapters are non-native
orchestration fixtures, not algorithms or advertised capabilities.

An adapter must:

1. Accept `PreparedDistances`, validate the objective/instance binding and warm only
   its selected kernels on synthetic state, outside search timing.
2. Expose detached `{**prepared.metadata, algorithm, variant, backend,
   implementation, solver_warmup_time_s}` metadata. Native adapters also expose a
   nonempty `native_dispatchers` tuple of the selected warmed CPU dispatchers.
3. Implement the [shared solve signature](contracts.md#logical-solver-interface),
   validating direct calls with shared parameter/budget/history/seed normalization.
4. Start timing before search initialization. Use `SearchControl` for deadlines or history;
   fixed-work NN without history times search directly. Keep RNG state local to each invocation
   and preserve it across checkpoints.
5. Return owned results, actual work and independently verified final costs. Follow
   the [sampling rules](contracts.md#solver-results-and-progress) without consuming RNG.

NN's logical mode is `batch`; independent populations/chains use `independent`.
`TrialPlan.invocations()` owns ordering and seeds. A native declaration requires warmed
nopython signatures with serial strict-math options, not a baseline alias around another
callable. Unsupported objectives/backends/time/history requests must fail explicitly.

Multicore factories additionally accept `threads=` and expose that configured limit
as `.threads`; the runner validates it against requested resources. Multicore
NN and GA use bounded GIL-free native calls. See the [resource and reference
contracts](exact-and-multicore.md). Unsupported timed/history combinations are tested
for explicit rejection, not advertised as implemented.

Multicore GA uses `solve` once per population, with threads working within that population.
Only multicore SA uses `solve_batch` across logical invocations with preassigned seeds.
The runner and analysis share `uses_concurrent_batch` to distinguish these cases. Campaigns
with a concurrent batch use v4 records; overlapping chain times are not summed as elapsed time.

For a bounded local fixed-work pilot, use
`uv run --locked --group analysis python tools/sa_runner_scaling_pilot.py --output results/sa-pilot`.
It creates a new directory, validates identical chains across thread counts, and uses the
shared report renderer. Thread counts must fit the actual allocation/affinity. Results
from an unisolated workstation are exploratory, not cluster or SIMD evidence.
`tools/sa_history_pilot.py --output results/sa-history` creates a separate serial
diagnostic with genuine recorded best-cost checkpoints; recording overhead is charged
to the search, so do not use that run as a throughput measurement.
`tools/sa_distance_batch_pilot.py` compares a strict shared distance matrix against a
NumPy batching candidate and records bitwise differences; it does not establish SIMD
instructions or modify the solver.

The owner may run `tools/sa_cuda_probe.py` inside an approved GPU allocation. It records
the CUDA runtime/driver, visible logical devices and a checked test kernel; its
`nvidia-smi` inventory is host-wide, not proof of allocated devices. A missing device,
failed kernel or simulator exits nonzero. This is a compatibility probe, not a CUDA SA
implementation or performance result. Cluster access, staging and jobs follow
[the owner-operated policy](hpc-resources.md).

The pytest-independent conformance helper provides a direct check:

```python
from tsp_hpc.problem.instances import fixture
from tsp_hpc.solvers.registry import default_registry
from tsp_hpc.solvers.conformance import check_adapter

spec = default_registry().resolve("nn", implementation="remaining-array-v1")
check_adapter(spec, fixture("square").instance, seed=2**63 + 7,
              budget={"start_cities": [2, 0]}, distance_mode="dense")
```

It bounds inputs to 64 cities and checks ownership, global RNG isolation, work/stopping/
history, independent costs, timings and fixed-work replay after an intervening solve
and with history toggled. Timed work need not replay identically.
`tests/solvers/test_conformance.py` parametrizes production registrations, both distance
modes, tiny fixtures, zero work, deadlines and invalid calls, including runner-to-analysis
round trips. Add separate operator/trajectory tests from the
[algorithm specification](algorithm-baselines.md#implementation-checks); common checks
cannot prove native RNG ownership, heuristic optimality or operator correctness.

## Verified installed builds

Ordinary `uv build` output has no verified source claim. For installed campaigns,
produce a wheel from a **clean committed checkout** using Git, Python 3.12 and uv:

```bash
uv run --locked python tools/build_verified_wheel.py --output dist/verified
uv export --locked --no-dev --group analysis --no-emit-project \
  --format requirements-txt --output-file dist/verified/dependencies.txt
uv venv --python 3.12 dist/wheel-env
uv pip sync --python dist/wheel-env/bin/python --require-hashes dist/verified/dependencies.txt
uv pip install --python dist/wheel-env/bin/python --no-deps \
  dist/verified/tsp_hpc-0.1.0-py3-none-any.whl
```

The producer archives HEAD privately, verifies package bytes, embeds build provenance
and rewrites wheel `RECORD`. It rejects dirty/untracked inputs, unsupported layouts
and existing outputs; it never modifies `src/` or accepts a caller-supplied revision.
`--offline` requires the matching uv fast path or cached build backend. The controlled
producer supports pure-Python wheels; ordinary wheels/sdists remain unverified.

Retain the wheel, adjacent `.whl.build.json` receipt, lock/export and source revision.
Use `dist/wheel-env/bin/python -I -m tsp_hpc run ...` with fresh output paths outside
the checkout—not `uv run`, which selects the checkout environment. Use trusted caches
and no source overlays; do not replace the wheel with a later editable/plain sync.
The installed environment needs neither Git nor the checkout.

[Runtime build provenance](usage.md#build-provenance) defines payload identity and its
trust limits; [HPC operations](hpc-resources.md#reproducible-container-environment) covers
image handoff. Installed tests build a disposable committed snapshot, install it with
locked dependencies and launch outside the checkout; this is functional acceptance,
not certification of an arbitrary release or container.

## CI and repository hygiene

[CI](../.github/workflows/ci.yml) runs on pull requests into `master`, not separately on
branch pushes or after merge. `Python checks` always runs the locked warnings-as-errors
suite and distribution builds. It also [classifies the merge diff](../.github/ci_scope.py)
so no separate runner is needed to decide what to test.

- Solver-only and docs-only PRs use just the Python job.
- Frontend and shared contract edits add type, lint/format, unit and build checks. Changes
  only to frontend unit tests or lint/formatter settings need no browser installation.
- UI, API, launcher, worker, runner, registry or integration toolchain changes run Chromium
  mounted interactions and a real browser/API/native-worker test suite. For UI edits these
  share one runner with the frontend checks; Playwright is installed once.
- Before a release or for a browser-specific change, use **Actions → CI → Run workflow**
  (or `gh workflow run ci.yml --ref BRANCH`). This runs all checks, including mounted
  interactions in Firefox and WebKit. Native end-to-end tests still run once, in Chromium.

Actions are commit-pinned with read-only permissions and no persisted checkout
credentials or cluster secrets. CI caches dependencies, not `.venv` or native JIT
artifacts; numerical threads are limited to one. Jobs have timeouts and superseded
runs are cancelled. CI does not deploy, operate the cluster or merge PRs.

Keep small intentional inputs in `examples/instances/`. Generated results, environments,
caches, builds, images, credentials and private account settings stay out of Git.
Document durable rules and commands here; keep task status and completion evidence in
issues/PRs. Update an existing reference instead of adding a guide for every task.
