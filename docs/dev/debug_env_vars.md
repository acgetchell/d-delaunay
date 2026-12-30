# Tracing and Diagnostic Controls

The library emits structured `tracing` events. Applications, tests and benchmarks
install their own subscribers. A subscriber can use `RUST_LOG`, or the caller
can choose targets directly as in [Flip Repair](#flip-repair). For example,
`RUST_LOG=warn,delaunay::repair::summary=debug` keeps ordinary warnings and
adds one summary per repair attempt in a harness that reads `RUST_LOG`.

Tracing does not change algorithm selection or error propagation. For a
separate point-location walk, call `locate_with_stats` without a hint. To
compare local and global neighbor repair in a regression, invoke each helper
on a separate copy of the fixture. See the
[Rust guidelines](rust/reference.md#logging-and-diagnostics).

## Contents

- [Construction & Insertion](#construction--insertion)
- [Point Location](#point-location)
- [Conflict Region](#conflict-region)
- [Cavity & Hull](#cavity--hull)
- [Orientation](#orientation)
- [Neighbor Wiring](#neighbor-wiring)
- [Flip Repair](#flip-repair)
- [Predicates & Validation](#predicates--validation)
- [Point Generation](#point-generation)
- [Sampling and Metrics](#sampling-and-metrics)
- [Large-Scale Debug Test Harness](#large-scale-debug-test-harness)
- [Proptest Configuration](#proptest-configuration)
- [Benchmarks](#benchmarks)

## Construction & Insertion

| Target | Level | Evidence |
|---|---|---|
| `delaunay::insertion` | TRACE | Bulk insertion spans, vertex index, UUID, coordinates, timing and outcome |
| `delaunay::bulk_progress` | DEBUG | Periodic progress after the initial simplex and a final sample |
| `delaunay::bulk_retry` | DEBUG / TRACE | DEBUG reports seeds, outcomes and failure categories. TRACE adds errors that may contain coordinates. |
| `delaunay::retryable_skip` | DEBUG | Retryable conflict skips with attempt and rollback counts |

## Point Location

The `delaunay::locate` target at TRACE reports the mode, hint and query
point for each walk. Debug builds add walk length and fallback details
for the walk insertion already performed.

## Conflict Region

Debug builds expose `delaunay::conflict` at TRACE for the DFS frontier and
per-simplex classifications. Use `delaunay::progress::conflict` at DEBUG for
periodic counts and elapsed time. With the `diagnostics` feature, explicitly
call `ConflictRegion::number_of_missed_simplices` to compare the traversal
with the full query. The `delaunay::verify::conflict` target at TRACE records
the comparison. Enabling it during insertion performs no additional scan.

## Cavity & Hull

- `delaunay::cavity_reduction` at TRACE follows a failed extraction through
  subsequent reduction attempts. `delaunay::ridge_fan_dump` at TRACE shows the
  ridge, participating boundary facets and extra simplices. Both work in release.
- In debug builds, `delaunay::cavity` at TRACE details extraction, filling and
  wiring. `delaunay::hull` at DEBUG summarizes visibility. TRACE adds query
  coordinates, facet orientations and exterior insertion details.

## Orientation

In debug builds, `delaunay::orientation` at TRACE reports the swap and
degeneracy counts observed during canonicalization and samples the first
three negative orientations. No predicates are replayed.

## Neighbor Wiring

In debug builds, use `delaunay::neighbors` at TRACE for reciprocal pointers
and `delaunay::ridge_link` at TRACE for witnesses from ridge-link validation.
Request validation explicitly when an additional audit is needed.

## Flip Repair

The `delaunay::repair::facets` target at `DEBUG` reports skipped flips, degeneracy and unresolved k=2 facets.
At `TRACE` it also records the vertex keys and coordinates of both faces for
each unresolved k=2 facet. The returned error always identifies the facet.

An application using `tracing-subscriber` can select these events directly.
Use `tracing::Level::TRACE` in the filter when you need coordinates.

```rust
use tracing_subscriber::{filter::Targets, prelude::*};

let filter = Targets::new().with_target("delaunay::repair::facets", tracing::Level::DEBUG);
let subscriber = tracing_subscriber::registry()
    .with(filter)
    .with(tracing_subscriber::fmt::layer());
let _guard = tracing::subscriber::set_default(subscriber);
// Run the repair on this thread while the guard is alive.
```

| Target | Level | Evidence |
|---|---|---|
| `delaunay::repair::batch` | DEBUG | Cadenced repair seeds, flips, queues and elapsed time |
| `delaunay::repair::summary` | DEBUG | Per-attempt statistics and skip samples |
| `delaunay::repair` | TRACE | Queue seeding, flips, cycles and verification |
| `delaunay::repair::predicates` | TRACE | Violating or ambiguous k=2 classifications |
| `delaunay::repair::ridge` | TRACE | Bounded k=3 ridge snapshots |
| `delaunay::repair::postcondition` | TRACE | First unresolved facet per attempt, including predecessor context |

Prefix filters on `delaunay::repair` can also enable its subtargets.
Choose a narrower filter to control output on long runs.

## Predicates & Validation

Call `delaunay::geometry::robust_predicates::robust_insphere_checked` to
compare a query with the distance method through D = 6. A direct contradiction
returns a typed error with coordinates. Boundary or unavailable distance
results leave the robust result intact. Higher dimensions already use the
distance fallback. Ordinary predicates and validation scans run independently.

With `diagnostics`, `debug_print_first_delaunay_violation` uses
`delaunay::validation::violation`. DEBUG reports counts, keys and neighbor
slots. TRACE adds the first violating simplex's coordinates and its witness.
For a periodic simplex, inspect the base points, offsets and periods together.
The offending point is the exact image used by the empty-sphere check.
Duplicate insertion errors retain coordinates even when DEBUG logs only the reason.

In debug builds, `delaunay::circumsphere` at DEBUG reports LU fallback.
TRACE adds call details. `delaunay::measures` at TRACE reports measure calls.

## Point Generation

In debug builds, `delaunay::generation` at DEBUG reports random builder
settings and retries. TRACE adds point and triangulation generator calls.

## Sampling and Metrics

Use `delaunay::diagnostics::TraceOptions` to bound a synchronous investigation.
The subscriber still selects which events to emit.

```rust
use delaunay::diagnostics::{DuplicateDetectionCollector, TraceOptions};

let mut options = TraceOptions::default();
options.bulk_progress_every = 100;
options.ridge_min_multiplicity = 3;
let collector = DuplicateDetectionCollector::default();
let result = options.scope(|| collector.scope(|| build_mesh()));
let counts = collector.snapshot();
```

- Progress intervals default to 1,000 bulk vertices and 5,000 visited
  simplices. Set an interval to zero to disable its progress events.
- Each repair attempt permits 64 ridge snapshots by default across queue
  processing and postcondition verification. A positive minimum multiplicity
  excludes adjacency-only reports and smaller fans. When the minimum exceeds
  four, a diagnostic walk can visit more simplices than the capped repair walk
  to check the threshold. The repair decision and its reported count stay unchanged.
- Ridge snapshots and fan dumps sample at most 16 entries per incident list.
  Counts and truncation fields distinguish a sample from the complete fan.
- Each scope admits one failed cavity reduction chain and one ridge fan dump
  by default. Set `cavity_reduction_limit` and `ridge_fan_limit` to adjust
  those budgets. Unscoped TRACE can report every chain and fan.
- Nested scopes restore the previous settings and remaining budgets on return
  or unwind. Scopes apply to synchronous work on the current thread. Install
  a scope in each worker. Clones of the same collector share counters.
  `Triangulation::duplicate_detection_metrics()` returns `None` outside a
  collector scope. Metrics work without a subscriber.

## Large-Scale Debug Test Harness

These variables configure `tests/large_scale_debug.rs` in debug and release
builds. Seeds are decimal by default. A `0x` or `0X` prefix selects hexadecimal.
For flags marked **boolean**, an unset variable, an empty trimmed value, `0`,
or lowercase `false` disables the flag. Other trimmed values enable it.
Both debug modes require `TopologyGuarantee::PLManifold`.

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_LARGE_DEBUG_N` | **value** | Number of vertices (global default) |
| `DELAUNAY_LARGE_DEBUG_N_{D}D` | **value** | Per-dimension vertex count override (e.g. `_N_3D=35`) |
| `DELAUNAY_LARGE_DEBUG_SEED` | **value** | Master RNG seed |
| `DELAUNAY_LARGE_DEBUG_CASE_SEED` | **value** | Per-case RNG seed (global default) |
| `DELAUNAY_LARGE_DEBUG_CASE_SEED_{D}D` | **value** | Per-dimension case seed override |
| `DELAUNAY_LARGE_DEBUG_DISTRIBUTION` | **value** | `ball` or `box` |
| `DELAUNAY_LARGE_DEBUG_BALL_RADIUS` | **value** | Radius for ball distribution |
| `DELAUNAY_LARGE_DEBUG_BOX_HALF_WIDTH` | **value** | Half-width for box distribution |
| `DELAUNAY_LARGE_DEBUG_CONSTRUCTION_MODE` | **value** | `new` (batch) or `incremental` |
| `DELAUNAY_LARGE_DEBUG_INITIAL_SIMPLEX` | **value** | Batch initial simplex strategy: `max-volume` (default), `balanced`, or `first` |
| `DELAUNAY_LARGE_DEBUG_DEBUG_MODE` | **value** | Validation cadence. `cadenced` (default) uses `OnSuspicion`. `always` or `strict` uses `Always`. |
| `DELAUNAY_LARGE_DEBUG_SHUFFLE_SEED` | **value** | Shuffle insertion order in incremental mode only |
| `DELAUNAY_LARGE_DEBUG_PROGRESS_EVERY` | **value** | Progress interval for either mode (default 1000, zero disables) |
| `DELAUNAY_LARGE_DEBUG_VALIDATE_EVERY` | **value** | Validation interval |
| `DELAUNAY_LARGE_DEBUG_VALIDATION` | **value** | Scope: `full` (Levels 1-5), `realization` (Level 4), or `construction` (Levels 1-3 + 5) |
| `DELAUNAY_LARGE_DEBUG_REPAIR_EVERY` | **value** | Batch/incremental repair interval (default: 1) |
| `DELAUNAY_LARGE_DEBUG_REPAIR_MAX_FLIPS` | **value** | Flip budget override |
| `DELAUNAY_LARGE_DEBUG_MAX_RUNTIME_SECS` | **value** | Timeout, plus up to 100 ms waiting for diagnostics (0 = no cap) |
| `DELAUNAY_LARGE_DEBUG_MAX_SKIP_PCT` | **value** | Allowed skipped percentage (default 0.0). Positive budgets are for diagnostics only. |
| `DELAUNAY_LARGE_DEBUG_ALLOW_SKIPS` | **boolean** | Allow any number of vertex insertion skips |
| `DELAUNAY_LARGE_DEBUG_SKIP_FINAL_REPAIR` | **boolean** | Skip final global repair pass |
| `DELAUNAY_LARGE_DEBUG_FALLBACK_REBUILD` | **boolean** | Allow final conversion to rebuild after bounded flip repair fails (disabled by default) |

The harness selects `warn,delaunay::bulk_progress=debug` by default. Set
`RUST_LOG` to override the filter. Each run has fresh trace budgets.

The runtime-cap guard cancels and joins its watchdog on normal return or panic.
Once the timeout wins, a separate reporter gets a 100 ms grace period to write
and flush the final diagnostic. The watchdog then aborts without joining that
reporter, even if stderr or logging is blocked. The final message may therefore
be missing or incomplete; a reporting failure must not suppress the abort.

## Proptest Configuration

Use `RUST_LOG=delaunay::proptest::rejects=debug` for acceptance and rejection
counts. Failures include the counts even with logging disabled. The coverage
workflow selects `delaunay::proptest::coverage` at INFO for higher-dimensional
duplicate-cloud timings.

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_ALLOW_SLOW_COSPHERICAL_FILTER` | presence | Allow slow cospherical point filtering |
| `DELAUNAY_EMPTY_CIRCUMSPHERE_MAX_VERTICES_{D}D` | **value** | Cap 4D or 5D vertices in empty-circumsphere properties |

## Benchmarks

### CI Performance Suite

Run seed discovery and metric export explicitly. Both commands accept a
construction ID substring. Seed discovery also accepts a positive search
limit per case after the filter (default 2000). An unmatched filter fails.
Ordinary Criterion runs and `--test` always use the committed inputs.
Preflight checks the `--test` output for every case found by `--list`.
The measurement controller requests metrics in a separate process after sampling.

```bash
cargo bench --profile perf --bench ci_performance_suite -- --discover-seeds tds_new_3d 2000
cargo bench --profile perf --bench ci_performance_suite -- --export-metrics tds_new
```

### Profiling Suite

For Criterion runs with `bench-logging`, enable `delaunay::bench::seed`
at DEBUG for the base seed or `delaunay::bench::memory` at DEBUG for the
memory preflight. Use `delaunay::bench::allocation` at INFO for reservation
comparisons. The harness restores the caller's subscriber before measurement. The
[`--count-calls` workflow](../../benches/README.md#call-frequencies) bypasses
Criterion logging. Its CSV `seed` column gives the derived case seed.

These variables configure the focused diagnostic targets through
`benches/common/profiling_fixtures.rs`. See the [profiling parity inventory](../../benches/README.md#profiling-suite).

| Variable | Activation | Description |
|---|---|---|
| `DELAUNAY_BENCH_SEED` | **value** (decimal or hexadecimal integer) | Deterministic base seed for random point generation |
| `DELAUNAY_BENCH_RETRY_ATTEMPTS` | **value** (positive integer) | Shuffled construction retry count (default: 6; zero is clamped to 1) |

### Pachner Stress Diagnostics and Benchmarks

`benches/pachner_stress.rs` now benchmarks stable 4D move fixtures and
forward/inverse round trips. Use `just bench-pachner-stress*` for Criterion
timing, or run `pachner-stress` / `just pachner-stress*` for
direct 3D/4D diagnostic workloads with explicit command-line arguments.

| Variable | Activation | Description |
|---|---|---|
| `MOVES_PER_SAMPLE` | **value** (integer) | `[release]` Number of independent fixture clones per Pachner stress Criterion sample |
