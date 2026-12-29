# Performance Tuning

Use this workflow when making performance-sensitive Rust changes. Performance
work in this crate is scientific evidence: measure representative behavior,
preserve invariants, and report exactly what changed.

---

## Contents

- [Core Rule](#core-rule)
- [Benchmark Before Editing](#benchmark-before-editing)
- [Add a Benchmark When None Exists](#add-a-benchmark-when-none-exists)
- [Dimension Coverage](#dimension-coverage)
- [Performance Scope](#performance-scope)
- [Invariant-Preserving Changes](#invariant-preserving-changes)
- [Benchmark After Editing](#benchmark-after-editing)
- [Comparing Performance Tradeoffs](#comparing-performance-tradeoffs)
- [Validation](#validation)
- [Reporting](#reporting)

---

## Core Rule

Do not claim a performance improvement without before/after evidence from the
same representative benchmark command.

The preferred loop is:

1. Identify the hot path and the existing benchmark that covers it.
2. Run the benchmark before editing and record representative results.
3. Make the smallest invariant-preserving change.
4. Rerun the same benchmark and compare the same named cases.
5. Run the appropriate invariant validator before handoff.

## Benchmark Before Editing

Before changing performance-sensitive code, run the smallest benchmark that
covers the claimed hot path. Use the `perf` profile for measured data:

```bash
cargo bench --profile perf --bench <bench-name>
```

Use `just bench-smoke` only for harness validation. Do not treat smoke output
as performance evidence.

Record:

- exact command
- benchmark case names
- primary workloads, comparison groups and their weights, with the reason
  for any unequal weighting
- before timings or throughput
- whether the benchmark covers the dimensions and input families affected by
  the change

For compiler hints such as `#[optimize(...)]`, `#[inline]`, and `cold_path()`,
vary one hint at a time. Compare the common path and the fallback it can
affect. To evaluate an existing hint, include a build with that hint removed.
Check emitted code size for size claims and compare the instructions when
timings are close. Repeat in reverse order to check for drift. Identical
machine code can still produce different timings across runs.

## Add a Benchmark When None Exists

If no benchmark covers the affected hot path, add one before optimizing.

Benchmarks should:

- use deterministic fixtures
- cover realistic sizes for the operation
- include adversarial or near-degenerate inputs when the algorithm is sensitive
  to geometry or topology
- keep setup outside Criterion-measured closures
- avoid logging, parsing, allocation-heavy configuration, or validation work
  inside measured closures unless that is the behavior being measured
- use `#[cfg(feature = "bench")]` fixture helpers only when the benchmark needs
  deliberately invalid-but-structurally-coherent topology

Do not weaken public constructors, validation, typed errors, or topology
guarantees to make benchmark fixtures easier to build.

## Dimension Coverage

For dimension-generic hot paths, benchmarks and correctness tests should cover
2D through 5D whenever feasible.

Prefer per-dimension benchmark groups or cases with explicit names such as:

```text
delete_vertex/success/2d/...
delete_vertex/success/3d/...
delete_vertex/success/4d/...
delete_vertex/success/5d/...
```

If a dimension is intentionally omitted, document why in the benchmark or the
change summary.

## Performance Scope

Performance is a design goal but is strictly subordinate to scientific
invariants: numerical correctness, topological correctness, API stability,
composability, and clarity. Never trade invariants or diagnostics for speed; if
performance and invariants appear to conflict, re-scope the problem.

In scope:

- d-dimensional Delaunay triangulations for small-to-medium dimensions,
  routinely `2 <= D <= 5`; higher dimensions remain experimental
- single-threaded in-memory construction
- `DenseSlotMap`-backed topology
- Hilbert-ordered insertion
- allocation-conscious local repair and validation paths

Out of scope:

- massively parallel or GPU meshing
- out-of-core triangulations
- sparse sampling
- dynamic remeshing at scale

Those domains belong to specialized tools such as CGAL, TetGen, or Gmsh.

Within scope, prefer:

- allocation-free hot paths through stack arrays, `SmallBuffer`, borrowed views,
  and iterators
- Shewchuk-style f64 fast filters with cold exact-arithmetic fallbacks
- `const fn` for pure helpers where the inputs allow
- typed flip, insertion, and repair budgets instead of heuristic timeouts

## Invariant-Preserving Changes

Performance fixes must preserve the crate's scientific invariant model.

Prefer optimizations that make existing evidence explicit:

- carry local repair seed scopes instead of rediscovering global state
- reuse validated handles, keys, or proof-bearing types
- move repeated validation out of inner loops only when validation evidence is
  still represented by the API
- reduce allocation through existing stack buffers, borrowed views, or iterator
  streaming
- keep rollback and typed error paths intact

Do not optimize by:

- skipping numerical, topological, or Delaunay validation that protects public
  invariants
- replacing typed errors with `bool`, `Option`, sentinels, strings, or panics
- introducing stale caches without an explicit invalidation story
- changing public semantics without an intentional API decision
- adding `unsafe`

## Benchmark After Editing

After the change, rerun the same benchmark command used for the baseline.

Compare the same named cases. Investigate regressions and repeat mixed or
close results with the run order reversed. Narrow or redesign the change
if the [tradeoff](#comparing-performance-tradeoffs) is unacceptable.

When Criterion reports a statistically significant improvement, include the
before and after medians or the reported percentage change. For example:

```text
4D near-boundary 100 vertices: 291.26 ms -> 52.61 ms, -81.83%
```

## Comparing Performance Tradeoffs

First exclude builds that fail correctness or validation. Among the remaining
builds, prefer the highest repeatable **weighted geometric mean speedup**
that passes the per-case review below. Include the unchanged build at 1×.

1. Choose representative cases and weights **before** comparing results.
   Give each distinct case equal weight by default. If measured workload
   shares justify group weights, distribute each group's weight equally
   among its cases unless more precise weights are available. Compare
   alternatives on the same cases, weights, baseline and build settings.
   Report missing coverage separately.
2. Pair each candidate run with a control run. For case `i`, divide the
   candidate's median time by the control's median time in each pair.
   Take the median of those ratios to get `r_i`. For throughput, reverse
   the division. Use positive measurements and round only for display.
   Extra repeats refine a case's median without increasing its weight.
3. Compute the case speedup `s_i = 1 / r_i` and the suite score
   `exp(sum(w_i × ln(s_i)) / sum(w_i))` for positive weights `w_i`.
   Above 1× favors the candidate. Check whether both run orders support
   the gain. Repeat promising results with adjacent controls, especially
   after screening many edits. Treat timing differences with identical
   instructions as noise unless independent evidence explains them.
4. Inspect individual time changes `100 × (r_i − 1)%`. **Review every
   slowdown above 5%** even when the score improves. Confirm it in repeated
   pairs and record the affected caller, cost, compensating gains and why
   the tradeoff is acceptable for that workload. Hold the change if the
   evidence is inconclusive or the cost is unjustified. Smaller regressions
   on important paths also deserve scrutiny.
5. Accept a larger binary for a justified speedup. Use smaller size to break
   a tie only when measurements support equivalent performance. A size
   saving cannot justify a runtime loss. Remeasure the actual combined
   build before adoption because individual changes can interact.

### Using production profiles

Use the [call-frequency workflow](../../benches/README.md#call-frequencies)
for ongoing per-thread counts. For an occasional survey of more sites,
use a separate LLVM coverage build and check function entries against
explicit counters. Record cold branch hits separately from entries to
the enclosing function.

When representative workloads are available, collect call counts by
operation, dimension, input family and path (including fallbacks) in a
separate profiling pass. Record the revision, workload size and input mix
alongside the counts. Keep instrumentation out of timed builds. Refresh
the profile when that mix or the algorithm changes.

Use baseline time shares to weight relative speedups when optimizing for
time spent. Estimate each share from call count times baseline time per
call, or measure exclusive time directly. Avoid double-counting a caller
and its callees. Freeze the same weights for every candidate.

The score summarizes relative performance. To estimate absolute time saved
when call counts stay fixed, also sum `calls_i × median(before_i − after_i)`
using paired times per call. Account for batch sizes and report any
unmapped work. If counts change, compare total time for the same workload.
Confirm the estimate with an end-to-end benchmark.

The [Rust 1.101.0 study](../archive/performance/rust_1_101_hints/README.md#isolated-trials-and-call-frequencies)
shows why weighting by observed calls changed the decision on forcing
`simplex_volume` inline. The [decision table](../archive/performance/rust_1_101_hints/profile_decisions.csv)
lists the original and weighted scores where available.

## Validation

Benchmarks are not the only invariant oracle, but they must not publish
performance evidence for invariant-violating results.

During iterative review and fixes, use `just check` alongside focused tests
that cover the invariant the optimization relies on. Add a regression test when
the optimization depends on internal evidence that could be lost later, such
as a local repair seed scope. Benchmark
harnesses should assert known-answer checks or validation results around the
measured workflow; keep those checks outside the Criterion-measured closure
unless validation itself is the behavior being measured.

Use the [validation matrix](commands.md#validation-command-selection) for
local handoff checks. Run `just perf-large-scale-smoke` before pushing
performance-sensitive Rust changes. Every initial or corrective PR push requires the
[full push gate](commands.md#local-coderabbit-review), including `just ci`.

## Reporting

Performance-change summaries should include:

- hot path changed
- invariant-preserving mechanism
- benchmark command
- before/after results for representative 2D-5D cases when applicable
- score, weights, worst case and rationale for any accepted regressions
  when comparing tradeoffs
- invariant validation command and result
- any benchmark gaps or dimensions intentionally not covered
