# Rust 1.101.0 compiler hints

**Keep the five inlining changes.** The combined build scored **1.0201×**
across 144 equally weighted cases. Seventeen cases took at least 5% less
time. Only fixed-bound 3D Hilbert quantization took at least 5% more.
The three construction cases slowed by 0.53–0.78%, so this study does
not establish faster end-to-end triangulation.

- [Production comparisons](production_five.csv) give before and after
  medians and paired changes for every case.
- [Hint decisions](profile_decisions.csv) cover all 391 edits, including
  observed calls by dimension and the original and weighted scores.
- [Original evidence](evidence.zip) includes all five detailed reports,
  42 CSVs and two patches for reproducing the benchmark harnesses.

## Five production changes

Add `#[inline]` to `parse_hilbert_bounds` and `try_hilbert_quantize`.
Add `#[inline(always)]` to `circumradius` and remove it from
`scale_aware_epsilon` and `factor_gram`.

| Selected case | Before (ns) | After (ns) | Paired time change |
|---|---:|---:|---:|
| Fixed-bound Hilbert quantization, 2D | 4.760 | 3.066 | −35.68% |
| Fixed-bound Hilbert quantization, 3D | 4.421 | 4.646 | +5.20% |
| Circumradius, 2D | 8.998 | 7.291 | −19.94% |
| Volume, 4D | 30.221 | 31.507 | +4.25% |
| Batch construction, 2D | 267,702 | 269,506 | +0.61% |

Forcing the Hilbert parser inline reduced the 3D cost to 3.68% but cut
the 2D saving to 11.11%. We chose ordinary inlining for the larger gains
across successful quantization calls. The selected Hilbert executable
grew by 32,896 stripped bytes.

## Isolated trials and call frequencies

Of 267 removals and 124 proposed edits, 327 produced unchanged instructions
in the first benchmark. No new `optimize` or `cold_path()` placement
earned adoption.

LLVM coverage of the [seeded 2D–5D mesh workflows](../../../../benches/README.md#call-frequencies)
found calls to 159 functions associated with 185 edits. Only 19 edits
changed instructions and had both observed calls and matching timings.
Following the [performance tradeoff policy](../../../dev/TUNING-PERFORMANCE.md#comparing-performance-tradeoffs),
we weighted each matching case by its observed call count multiplied by
its uninstrumented baseline time per call. Forcing
`simplex_volume` inline went from 1.0676× with equal weights to 0.9718×
under this mix. Leave it unchanged. Blank scores indicate insufficient
evidence or unchanged code.

For the five changes together, 12 matched geometry cases yielded 1.0075×.
The two run orders gave 1.0109× and 0.9971×. These workloads did not
exercise the public tuple-bound Hilbert API. Downstream call mixes may
differ.

The opt-in `count-calls` feature added 0.71% to the geometric mean time
over four workflows and 5.26% across all 20 overhead cases. With counters
disabled, all four measured executables retained identical instructions.

## Predicate pilot

**Keep `cold_path()` before exact arithmetic.** Removing it saved 256 bytes
of executable code. Across eight hot in-sphere cases in 2D–5D, the median
slowdown was 1.4% in the forward pass and 2.1% in reverse. Both 4D hot cases
slowed in both passes. The exact fallback results changed direction between
passes, so they give no clear reason to change the hint.

On the interval filter, `#[optimize(speed)]`, `#[inline]` and
`#[inline(always)]` produced identical instructions to the baseline.
On exact matrix assembly, `#[optimize(size)]` added 384 bytes of code.
The pilot used different sampling settings, so we kept its measurements
separate from the main study.

## Reproducing the study

Measurements ran on an Apple M4 Max with macOS 27.3.1, Rust 1.101.0,
Criterion 0.8.2 and the Cargo `perf` profile on 2026-12-28 UTC. The local
baseline included the pending la-stack 0.6.1 migration for #727 on top of
`54cba10d1a46`. Both production builds used the same dependencies.

For the combined build, calculate each case’s median paired after/before
time ratio `r`. The time change is `100 × (r − 1)` percent. This
can differ from the change between the two displayed medians. The speedup
score is the geometric mean of `1 / r` across cases. The 608 pairs exclude
144 shorter initial comparisons.

Extract `evidence.zip` into a new directory alongside `docs/archive/performance/`
to preserve the reports’ relative links to the repository. The archive
contains the full pilot report at `rust_1_101_predicate_hints.md` and its
measurements at `rust_1_101_hints/predicate_pilot_medians.csv`.

Inside `rust_1_101_hints/`, the original `README.md` describes the isolated
trials, `production_five.md` gives the combined build commands,
`hint_scores.md` explains scoring and `call_profiles.md` documents coverage
and counter overhead. The two CSVs above are identical to their archived copies.
