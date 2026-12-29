# Exact geometry with la-stack 0.6.1

Local measurements for [#727](https://github.com/acgetchell/delaunay/issues/727)
on 2026-12-28 UTC. Both phases used la-stack 0.6.1. The comparison isolates
four changes in how Delaunay uses the same dependency.

- The incremental builder replaced rational row elimination with an exact
  Gram determinant of the prefix edges.
- The active-set intersection fallback computed barycentric weights with
  rational dot products and reused them for the overlap witness.
- The exact in-sphere and circumcenter paths used rational dot products on
  the coordinate rows already assembled for the determinant or solve.
- Periodic validation reused the exact center offset and used rational
  vector dot products for the radius and nearest-image distances.

## Local results

Median times fell by **23.2% to 56.3%** across the 19 cases exercising the
changes. The two 2D prefixes stop before the first rank check. Criterion
classified the axis control as within its noise threshold and detected no
change for the dense control. These timings cover specific public operations.
They cannot predict the speedup for a complete triangulation or a future
la-stack version.

Times are per operation. Negative changes mean shorter elapsed time.
Median changes use unrounded values. The final column gives Criterion's
separate mean change and its 95% bootstrap interval for each case.

| Criterion ID | Before median | After median | Median change | Mean change [95% interval] |
|---|---:|---:|---:|---:|
| `exact727/prefix_axis/2d` | 0.511 µs | 0.519 µs | +1.6% | +1.1% [+0.5%, +1.7%] |
| `exact727/prefix_dense/2d` | 0.472 µs | 0.474 µs | +0.4% | +0.2% [−0.3%, +0.7%] |
| `exact727/active_set/2d` | 6.885 µs | 4.438 µs | −35.5% | −35.4% [−35.7%, −34.9%] |
| `exact727/insphere/2d` | 1.033 µs | 0.491 µs | −52.5% | −52.3% [−52.6%, −52.0%] |
| `exact727/center/2d` | 1.634 µs | 1.256 µs | −23.2% | −22.9% [−23.2%, −22.6%] |
| `exact727/prefix_axis/3d` | 2.618 µs | 1.484 µs | −43.3% | −43.2% [−43.4%, −42.9%] |
| `exact727/prefix_dense/3d` | 17.156 µs | 9.784 µs | −43.0% | −43.0% [−43.3%, −42.6%] |
| `exact727/active_set/3d` | 12.714 µs | 8.876 µs | −30.2% | −30.1% [−30.2%, −29.9%] |
| `exact727/insphere/3d` | 1.949 µs | 0.933 µs | −52.1% | −52.1% [−52.3%, −51.9%] |
| `exact727/center/3d` | 2.497 µs | 1.844 µs | −26.1% | −26.2% [−26.3%, −26.0%] |
| `exact727/prefix_axis/4d` | 7.452 µs | 3.454 µs | −53.7% | −53.5% [−53.7%, −53.2%] |
| `exact727/prefix_dense/4d` | 71.580 µs | 35.112 µs | −50.9% | −51.4% [−51.7%, −51.0%] |
| `exact727/active_set/4d` | 19.672 µs | 14.454 µs | −26.5% | −26.4% [−26.5%, −26.2%] |
| `exact727/insphere/4d` | 3.257 µs | 1.651 µs | −49.3% | −49.4% [−49.6%, −49.2%] |
| `exact727/center/4d` | 3.623 µs | 2.540 µs | −29.9% | −29.8% [−30.0%, −29.6%] |
| `exact727/prefix_axis/5d` | 15.443 µs | 7.140 µs | −53.8% | −53.5% [−53.8%, −53.3%] |
| `exact727/prefix_dense/5d` | 196.851 µs | 85.957 µs | −56.3% | −56.4% [−56.7%, −56.2%] |
| `exact727/active_set/5d` | 31.305 µs | 23.833 µs | −23.9% | −23.7% [−24.0%, −23.5%] |
| `exact727/insphere/5d` | 5.587 µs | 3.308 µs | −40.8% | −40.8% [−41.1%, −40.6%] |
| `exact727/center/5d` | 4.879 µs | 3.265 µs | −33.1% | −32.9% [−33.1%, −32.7%] |
| `periodic_property_validation/t2_7v` | 3.6558 ms | 1.7404 ms | −52.4% | −52.7% [−53.0%, −52.4%] |

## Workloads and checks

The [benchmark harness](../../../benches/realization_validation.rs) retains the
original IDs. Each dimension ran the following workloads in order.

1. Insert the origin and D − 1 unit vectors into an empty builder, stopping
   before publication. Repeat with 0.1 added to every coordinate of each
   nonzero vertex. Both prefixes must have D vertices and zero simplices.
2. Intersect the unit simplex with a disjointly labeled simplex collapsed
   to the point with every coordinate equal to 1/8. The interior point
   must produce an overlap witness through the active-set fallback.
3. Classify the opposite unit-cube corner against the unit simplex.
   It is cospherical and distinct from every input vertex.
4. Replace the last unit vertex with the first unit vertex displaced by
   2⁻²⁸ along the last axis. Its squared distance from the origin rounds to
   one in binary64. The center has last coordinate 2⁻²⁹ and all others 1/2.

The final case timed the Level 5 property report on a validated seven-vertex
T² quotient. It was the only periodic workload. Fixture generation and
known-answer checks ran outside the measured loops.

## Measurement record

Apple M4 Max, macOS 27.3.1, Rust 1.101.0 for `aarch64-apple-darwin`,
Criterion 0.8.2, Cargo `perf` profile, default features. The baseline ran first,
followed by the migration on the same machine. All 21 cases completed 30 samples
in each phase, with 0.5 seconds of warm-up and a 1.5-second measurement target.
Criterion extended collection for the periodic case.

```bash
cases='exact727/|periodic_property_validation/t2_7v'
cargo bench --locked --profile perf --bench realization_validation -- "$cases" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --save-baseline 727_original
# After the four changes
cargo bench --locked --profile perf --bench realization_validation -- "$cases" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --baseline 727_original
```

Both local builds started from `54cba10d1a469ff202b99614cd4d7f9eab8d8fa8`
plus uncommitted changes. The original temporary harness was identical across
phases. The following SHA-256 values identify the measured inputs. Source
diffs used `git --no-pager diff --no-ext-diff --binary HEAD` with the temporary
registration included. The additional case file was outside the tracked diff.

| Input | SHA-256 |
|---|---|
| Before diff | `9eb411befcb2c395297faa26e3c7c473952f3abf9ed7b8bd464294da375fbac1` |
| After diff | `dfe983ce53851389bb83e885ac1dc9ff63ace6f9a71c39d97c4687065da2be15` |
| Cargo.lock | `8f404c4412b2888aa57e5476ae275a53a9bfefb050d60809cf91ffb17a6a18dc` |
| Benchmark entry point | `b3deec29342f893e06e554b3cd418adf483d12ec979141351531951eabcd618e` |
| Additional cases | `36c16146c9298bcc84401aa2b6b694706185be1f3edf8246f597cec0f87fb749` |

This record preserves the original summary statistics. The temporary build
directory containing the raw samples was cleared after the comparison.
For future measurements, [save a fresh baseline](../../../benches/README.md#comparing-la-stack-versions)
with the permanent harness. Release comparisons use the separate release plan.

## Circumcenter and measure recovery

On 2026-12-28 UTC we compared a second set of four changes for
[#727](https://github.com/acgetchell/delaunay/issues/727). The baseline already
included the exact geometry changes above. All builds used la-stack 0.6.1.

- Circumcenters switch to rational equations sooner when squared lengths lose
  precision. They also retry from the original coordinates on LU overflow.
- Triangle areas use one planar determinant or three projected determinants.
  The rational fallback applies the collinearity threshold before rounding.
- Full-dimensional 4D volumes use the 5×5 homogeneous determinant when an
  accepted LDLT factorization has a zero, subnormal or overflowing pivot product.

### Matched measurements

Median 2D area time fell by about 50% on both axis fixtures. The 3D
triangle facet took 0.73–0.75 ns longer (+17.8% to +18.0%). The 4D volume
took 3.15–3.37 ns longer (+11.9% to +12.9%). We kept the checks so these
paths can recover representable measures at extreme scales. Existing exact
center medians changed by at most 0.5%. These are local kernel measurements.
The axis fixtures do not measure how often a mesh enters rational fallback.

The initial implementation returned the full LDLT factorization to the caller
and handled the 3D projection planes in a separate function. Its 3D facet
medians rose by 185% and 4D volume medians by 23–24%. The next build
inlined the fixed projection planes and kept the pivot product with the
factorization. That reduced the facet cost, but 4D volumes still took
33 ns. The final build kept the projection change, inlined the rank check
and moved the 5×5 fallback into a separate cold function.

Each implementation ran all 20 cases against the same baseline. The two
intermediate columns preserve the trials that led to the final choice.
Changes and intervals compare the final build with the baseline.

The first four IDs belong to `realization_validation`. Prefix the remaining
IDs with `math/geometry/` in [math_kernels](../../../benches/math_kernels.rs).
Axis simplices have unit edges from the origin, with the last shortened to
1/1024 in the thin cases. The 3D volume is a control for sharing the
homogeneous determinant helper with 4D. The four `exact727/center` fixtures
already took the rational path in both builds.

| Criterion ID | Before median | Initial median | Inlined median | Final median | Median change | Mean change [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| `exact727/center/2d` | 1.262 µs | 1.268 µs | 1.256 µs | 1.264 µs | +0.1% | +0.5% [+0.2%, +0.8%] |
| `exact727/center/3d` | 1.839 µs | 1.863 µs | 1.842 µs | 1.840 µs | +0.1% | −0.1% [−0.4%, +0.1%] |
| `exact727/center/4d` | 2.563 µs | 2.577 µs | 2.566 µs | 2.559 µs | −0.2% | −0.2% [−0.7%, +0.3%] |
| `exact727/center/5d` | 3.290 µs | 3.318 µs | 3.290 µs | 3.306 µs | +0.5% | +1.0% [+0.4%, +1.7%] |
| `axis_simplex/circumradius/2d` | 8.87 ns | 9.04 ns | 8.95 ns | 8.94 ns | +0.8% | +0.8% [+0.5%, +1.1%] |
| `axis_simplex/circumradius/3d` | 29.14 ns | 29.50 ns | 28.97 ns | 28.96 ns | −0.6% | −1.2% [−2.0%, −0.6%] |
| `axis_simplex/circumradius/4d` | 56.93 ns | 56.44 ns | 55.63 ns | 55.96 ns | −1.7% | −1.9% [−2.4%, −1.5%] |
| `axis_simplex/circumradius/5d` | 87.16 ns | 87.23 ns | 86.55 ns | 86.65 ns | −0.6% | −0.5% [−1.0%, −0.1%] |
| `axis_simplex/facet_measure/3d` | 4.07 ns | 11.62 ns | 4.79 ns | 4.80 ns | +17.8% | +17.1% [+16.4%, +17.7%] |
| `axis_simplex/volume/2d` | 4.46 ns | 2.79 ns | 2.23 ns | 2.23 ns | −50.0% | −49.9% [−50.0%, −49.8%] |
| `axis_simplex/volume/3d` | 7.78 ns | 7.51 ns | 7.63 ns | 7.58 ns | −2.6% | −2.6% [−3.3%, −1.9%] |
| `axis_simplex/volume/4d` | 26.14 ns | 32.40 ns | 33.27 ns | 29.51 ns | +12.9% | +13.0% [+12.7%, +13.3%] |
| `thin_axis_simplex/circumradius/2d` | 8.97 ns | 9.01 ns | 8.95 ns | 8.97 ns | −0.1% | −0.3% [−0.9%, +0.1%] |
| `thin_axis_simplex/circumradius/3d` | 28.95 ns | 29.31 ns | 28.99 ns | 28.98 ns | +0.1% | +0.0% [−0.8%, +0.9%] |
| `thin_axis_simplex/circumradius/4d` | 59.79 ns | 56.33 ns | 55.42 ns | 56.06 ns | −6.2% | −7.9% [−10.4%, −6.0%] |
| `thin_axis_simplex/circumradius/5d` | 90.29 ns | 86.82 ns | 86.83 ns | 87.58 ns | −3.0% | −3.2% [−4.2%, −2.3%] |
| `thin_axis_simplex/facet_measure/3d` | 4.19 ns | 11.96 ns | 4.94 ns | 4.94 ns | +18.0% | +18.4% [+18.1%, +18.7%] |
| `thin_axis_simplex/volume/2d` | 4.46 ns | 2.72 ns | 2.23 ns | 2.23 ns | −50.1% | −50.1% [−50.2%, −50.0%] |
| `thin_axis_simplex/volume/3d` | 7.81 ns | 7.37 ns | 7.58 ns | 7.44 ns | −4.7% | −4.8% [−5.1%, −4.5%] |
| `thin_axis_simplex/volume/4d` | 26.32 ns | 32.39 ns | 33.16 ns | 29.47 ns | +11.9% | +11.7% [+11.1%, +12.3%] |

### Recovery costs

The baseline returned an incorrect center for `partial_square` and errors for
the other seven cases. Those outcomes fail the analytic checks, so
only the corrected operations have timings. IDs below use the
`math/geometry/recovery/` prefix. Intervals here describe the median.

| Criterion ID | Median | 95% interval |
|---|---:|---:|
| `center_2d/lu_overflow` | 2.971 µs | 2.964 µs to 2.977 µs |
| `center_2d/partial_square` | 1.360 µs | 1.355 µs to 1.362 µs |
| `facet_3d/oversized` | 4.165 µs | 4.154 µs to 4.190 µs |
| `facet_3d/subnormal` | 5.426 µs | 5.409 µs to 5.432 µs |
| `volume_2d/oversized` | 2.667 µs | 2.663 µs to 2.671 µs |
| `volume_2d/subnormal` | 3.449 µs | 3.442 µs to 3.466 µs |
| `volume_4d/gram_overflow` | 718.66 ns | 717.25 ns to 719.19 ns |
| `volume_4d/gram_underflow` | 709.38 ns | 707.92 ns to 710.29 ns |

- The right triangle with vertices `(0, −3)`, `(2^28, −3)` and `(2^28, 2)`
  has center `(2^27, −0.5)`. The old y-coordinate was approximately +0.2.
- With `b = 1.5 × 2^511`, the origin, `(b, 0)` and `(−b, b/2)` have center
  `(b/2, 9b/4)`. The sum of the squared edge lengths overflows in LU.
- Right triangles with legs `(2^512, 2^512)` and `(1.25, 2^-1074)` have
  rounded areas `2^1023` and `2^-1074`. Each also runs as a facet at z = 0.
- A 4D axis simplex with edge length `2^k` has volume `2^(4k) / 24`.
  Its Gram determinant `2^(8k)` overflows for k = 130 and rounds to zero
  for k = −140.

The original code failed 16 new regression tests, including the two
circumcenter cases extended through 6D. The corrected code passed all
19 new tests, including three more cases for combined projection range
and near-collinearity. The center tests check all six orders of the
three triangle vertices. Validation included the release library suite,
geometry property tests and focused doctests.

### Follow-up measurement record

Apple M4 Max, macOS 27.3.1, `aarch64-apple-darwin`, Rust 1.101.0, default
features, Criterion 0.8.2. Each phase used the same machine, the managed
Cargo toolchain and a separate build directory. Discovery (`--list`) and
untimed fixture checks (`--test`) preceded sampling. Each case completed 30
samples with a 0.5-second warm-up and a 1.5-second target. Percent changes
use unrounded estimates. The paired intervals describe Criterion's mean
change. Raw samples and executable digests remain in the ignored
Criterion directory on the measurement host. The first and second trials used the same commands
with build directory suffixes `-after` and `-final`, respectively. Their
Criterion directories were copied to `benches/results/la-stack-727-measures-initial`
and `benches/results/la-stack-727-measures-inlined` before each subsequent run.

```bash
export CRITERION_HOME="$PWD/benches/results/la-stack-727-measures"
math='^math/geometry/(thin_)?axis_simplex/(volume/[234]d|facet_measure/3d|circumradius/[2345]d)$'
centers='^exact727/center/[2345]d$'
# Before the four fixes
cargo bench --locked --profile perf --target-dir target/727-measures-before --bench math_kernels -- "$math" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --save-baseline 727_measures
cargo bench --locked --profile perf --target-dir target/727-measures-before --bench realization_validation -- "$centers" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --save-baseline 727_measures
# Final build
cargo bench --locked --profile perf --target-dir target/727-measures-tuned --bench math_kernels -- "$math" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --baseline 727_measures
cargo bench --locked --profile perf --target-dir target/727-measures-tuned --bench realization_validation -- "$centers" \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --baseline 727_measures
# After adding the recovery fixtures
cargo bench --locked --profile perf --target-dir target/727-measures-tuned --bench math_kernels -- '^math/geometry/recovery/' \
  --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --save-baseline recovered
```

All four builds used `54cba10d1a469ff202b99614cd4d7f9eab8d8fa8` plus local
changes. The paired runs used identical benchmark sources. We then added
the eight recovery cases to the permanent harness. The source diff hashes
cover `git --no-pager diff --no-ext-diff --binary HEAD -- src Cargo.toml Cargo.lock`.

| Input | SHA-256 |
|---|---|
| Before diff | `77c114c4e96017766f4ec1caf426470db9352dff533178542265addf48232e13` |
| Initial diff | `74f1d258edddfb2bc36072111b2b6b836c8ad4d51e28561d18989b8f45a184e0` |
| Inlined diff | `64f40404d05b5057da327cd15edcfae6eaaf091095642bb4a72479e8d9d28d34` |
| Final diff | `e9164a90911bd6a007b27e72aa9e0eaec0845fb161b045f6b6fd7a2dd0ee4238` |
| Cargo.lock | `6de9312cb66c148747170954d14fa2bd8ce943fe3d4e0d393fb739546cdac6bb` |
| realization_validation.rs | `b80cbcd1c76105758c559fd8d3b205fe13b9acbeaa6fd82db6c6cf4ab52e5818` |
| math_kernels.rs for paired runs | `1d8b64f558644485842b78ca5c1f36ead758de952e37e5c2af9c87bd643a9ba7` |
| math_kernels.rs with recovery cases | `981d7d167da43a0154bcd7fa6c8ac520d68ac159e5e7a1783515434b9c7dafd1` |

## Numerical review of #727

On 2026-12-29 UTC the revised build scored **1.020×** across 26 cases
using the [equal-weight geometric mean](../../dev/TUNING-PERFORMANCE.md#comparing-performance-tradeoffs).
This describes the cost of the correctness fixes on those fixtures.
It does not estimate end-to-end performance.

The 4D circumradius took about 3 ns longer on both shapes (+6.1% and
+6.3%). These were the only repeat median slowdowns above 5%. We kept
the rank check because individually acceptable pivots can hide a singular
simplex after rounded subtraction. The [rank bound](../../numerical_robustness_guide.md#exact-circumcenter-computation-v073)
covers this risk starting in 4D. Inradius took about 14 ns less in 4D
and 27–29 ns less in 5D. Whether those savings offset the rank check in
an application depends on the call mix.

### Repeated comparisons

We repeated all inradius cases and both 4D circumradius cases twice,
rebuilding the original control and alternating the order. Each entry
is the change in median elapsed time for one pair. Each case contributes
one ratio to the score, using the median of its paired ratios. The other
16 cases have one pair each. The initial thin 2D inradius slowdown of
5.2% varied across runs and fell to 3.2% by this measure.

The IDs below omit `math/geometry/`. The second pair ran the revised build
first. The first and third pairs ran the control first.

| Case | Pair 1 | Pair 2 | Pair 3 | Median |
|---|---:|---:|---:|---:|
| `axis_simplex/circumradius/4d` | +5.90% | +6.28% | +6.11% | +6.11% |
| `axis_simplex/inradius/2d` | −0.64% | +1.11% | +2.28% | +1.11% |
| `axis_simplex/inradius/3d` | −8.22% | −2.29% | −2.65% | −2.65% |
| `axis_simplex/inradius/4d` | −11.39% | −11.34% | −11.55% | −11.39% |
| `axis_simplex/inradius/5d` | −8.19% | −10.15% | −7.96% | −8.19% |
| `thin_axis_simplex/circumradius/4d` | +6.27% | +6.12% | +6.82% | +6.27% |
| `thin_axis_simplex/inradius/2d` | +5.20% | −2.39% | +3.22% | +3.22% |
| `thin_axis_simplex/inradius/3d` | −6.43% | −0.53% | −1.85% | −1.85% |
| `thin_axis_simplex/inradius/4d` | −11.76% | −11.17% | −11.46% | −11.46% |
| `thin_axis_simplex/inradius/5d` | −8.14% | −7.50% | −7.83% | −7.83% |

Two earlier implementations passed the numerical probes but slowed 3D
inradius. Summing a mapped iterator of fallible measures cost 14–16%
and looping over that iterator cost 28–31% relative to the original
control. The final code indexes the facets directly and shares their
construction with the exact fallback. Both 3D fixtures improved in all
three pairs, with smaller gains on the repeats.

### Cases and validation

The full run used the original staged #727 changes as its control. Both
builds used la-stack 0.6.1. The revised code checks the pivot product in
dimensions 4 through 8, recovers tiny areas and radii before final
rounding, and moves exact periodic points into the solver without cloning.
The timing fixtures passed their known-answer checks on both builds.
They do not measure how often a triangulation needs the exact path.

The review inputs are separate correctness tests. The control accepted
a singular 6D simplex, overestimated one inradius by 60%, returned a
positive radius that should round to zero and lost a tilt in a tiny
3D facet. We excluded those inputs from timing. All seven focused
probes passed with the revised optimized library. The library tests
also checked all seven reference vertices of the singular simplex and
independent axes on either side of the dimension cutoff.

`cargo test --locked --profile test --features count-calls --lib --test checkpoint_downstream --test proptest_geometry --quiet`
passed 3,106 library tests, two downstream tests and 26 geometry properties.
Timed builds used default features without call counters.

### Full comparison

Times are medians in nanoseconds. The percentage uses unrounded medians
from the first pair. The last column is Criterion's separate 95% bootstrap
interval for the change in the mean.

| Criterion ID | Before (ns) | After (ns) | Median change | Mean change interval |
|---|---:|---:|---:|---:|
| `exact727/center/2d` | 1263.09 | 1263.18 | +0.0% | [−1.1%, −0.1%] |
| `exact727/center/3d` | 1940.34 | 1821.16 | −6.1% | [−7.8%, −6.1%] |
| `exact727/center/4d` | 2744.80 | 2535.23 | −7.6% | [−9.0%, −6.8%] |
| `exact727/center/5d` | 3517.89 | 3258.55 | −7.4% | [−8.9%, −5.6%] |
| `math/geometry/axis_simplex/circumradius/2d` | 7.29 | 7.29 | +0.1% | [−0.7%, +0.4%] |
| `math/geometry/axis_simplex/circumradius/3d` | 30.31 | 30.04 | −0.9% | [−1.2%, −0.2%] |
| `math/geometry/axis_simplex/circumradius/4d` | 51.06 | 54.08 | +5.9% | [+5.7%, +6.3%] |
| `math/geometry/axis_simplex/circumradius/5d` | 89.46 | 89.99 | +0.6% | [+0.2%, +1.0%] |
| `math/geometry/axis_simplex/facet_measure/3d` | 4.85 | 4.83 | −0.4% | [−0.7%, +0.1%] |
| `math/geometry/axis_simplex/inradius/2d` | 7.52 | 7.47 | −0.6% | [−4.6%, +0.4%] |
| `math/geometry/axis_simplex/inradius/3d` | 52.45 | 48.14 | −8.2% | [−8.4%, −5.6%] |
| `math/geometry/axis_simplex/inradius/4d` | 127.09 | 112.61 | −11.4% | [−11.4%, −10.7%] |
| `math/geometry/axis_simplex/inradius/5d` | 349.21 | 320.62 | −8.2% | [−8.3%, −8.0%] |
| `math/geometry/recovery/facet_3d/oversized` | 4206.87 | 4149.70 | −1.4% | [−2.4%, −0.9%] |
| `math/geometry/recovery/facet_3d/subnormal` | 5431.25 | 5472.50 | +0.8% | [+0.6%, +0.9%] |
| `math/geometry/recovery/volume_2d/oversized` | 2747.85 | 2685.64 | −2.3% | [−2.4%, −1.8%] |
| `math/geometry/recovery/volume_2d/subnormal` | 3530.90 | 3516.44 | −0.4% | [−1.0%, −0.4%] |
| `math/geometry/thin_axis_simplex/circumradius/2d` | 7.15 | 7.20 | +0.6% | [+0.1%, +0.9%] |
| `math/geometry/thin_axis_simplex/circumradius/3d` | 29.79 | 30.04 | +0.8% | [+0.4%, +1.1%] |
| `math/geometry/thin_axis_simplex/circumradius/4d` | 51.00 | 54.20 | +6.3% | [+5.7%, +6.6%] |
| `math/geometry/thin_axis_simplex/circumradius/5d` | 88.91 | 89.62 | +0.8% | [+0.5%, +1.3%] |
| `math/geometry/thin_axis_simplex/inradius/2d` | 7.44 | 7.83 | +5.2% | [−0.9%, +3.5%] |
| `math/geometry/thin_axis_simplex/inradius/3d` | 51.73 | 48.40 | −6.4% | [−9.5%, −5.6%] |
| `math/geometry/thin_axis_simplex/inradius/4d` | 127.30 | 112.33 | −11.8% | [−11.7%, −11.1%] |
| `math/geometry/thin_axis_simplex/inradius/5d` | 349.31 | 320.87 | −8.1% | [−9.1%, −8.2%] |
| `periodic_property_validation/t2_7v` | 1760572.53 | 1770106.11 | +0.5% | [+0.4%, +0.8%] |

### Reproducing the review measurements

The runs used the same host, Rust 1.101.0, default features and Criterion
settings as the [follow-up measurements](#follow-up-measurement-record).
Both phases built the two harnesses with the managed toolchain and ran
the resulting executables from the repository root. The 26 benchmark IDs
and all untimed fixture checks matched. The equivalent Cargo commands
below use Bash. Run each filter with `--list` and `--test` before measuring.

```bash
export CRITERION_HOME="$PWD/target/727-review/criterion"
math='^math/geometry/((thin_)?axis_simplex/(inradius|circumradius)/[2345]d|axis_simplex/facet_measure/3d|recovery/(facet_3d|volume_2d)/.*)$'
validation='^(exact727/center/[2345]d|periodic_property_validation/t2_7v)$'
# Set baseline=--baseline on the second build.
baseline=--save-baseline
options=(--noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 "$baseline" review_before)
cargo bench --locked --profile perf --bench math_kernels -- "$math" "${options[@]}"
cargo bench --locked --profile perf --bench realization_validation -- "$validation" "${options[@]}"
```

The repeat filter was
`^math/geometry/(thin_)?axis_simplex/(inradius/[2345]d|circumradius/4d)$`. Each
repeat used the same sample settings and its own saved baseline under
`target/727-review/repeats`.

Both builds used the same base commit, lockfile and `realization_validation.rs`
as above. The source hashes use the same diff command. The original staged
snapshot supplies the before version.

| Input | SHA-256 |
|---|---|
| Before diff | `7f7c5c80cf3ae6cd72f248d2289d2d64a021d2fa8ed1f4a49b7a3485c8c04e80` |
| After diff | `ca0e7d90d97fdb4b03d10920e46c22191b54497a996274e802904f973aa077d3` |
| math_kernels.rs | `4180e81cc456109da8d4c5731e5fda4a6c53346543adee8cafbc3541acfbe27a` |

## Provisional direction solves

The `exact727/active_set` fixture collapses one simplex to a point. It
measures the active-set fallback. To exercise the provisional direction
solve, use two coincident full-dimensional simplices with disjoint labels.
The harness checks for an intersection outside the shared face before timing.

On 2026-12-29 UTC, the correctly rounded direction solve took **78.1% more
time in 2D and 262.8% more in 3D** on these two fixtures. Keep the rounded
direction and the final exact certificate. Track the cost of these sparse
order-four and order-five systems in [la-stack #385](https://github.com/acgetchell/la-stack/issues/385).

| Criterion case | LU median | Direct median | Pair 1 | Pair 2 | Pair 3 | Median time change |
|---|---:|---:|---:|---:|---:|---:|
| `realization_lp/coincident/2d` | 13.497 µs | 23.970 µs | +78.15% | +77.38% | +79.86% | +78.15% |
| `realization_lp/coincident/3d` | 20.800 µs | 75.230 µs | +258.39% | +263.01% | +262.77% | +262.77% |

Both builds used the same staged #727 sources on `54cba10d1a46`, Rust
1.101.0, la-stack 0.6.1, Criterion 0.8.2, default features and the Cargo
`perf` profile on an Apple M4 Max. Only the direction arm in
[`solve_provisional_system`](../../../src/geometry/util/simplex_lp.rs)
changed. The control routed `BasisSolve::Direction` through the same
tolerance-checked LU solve as `BasisSolve::CheckPivots`. The production
build used `solve_direct` with `solve` for unsupported orders. Both kept
the initial pivot checks and final certification.

Build each variant with `cargo bench --locked --profile perf --no-run --bench realization_validation`.
Run its executable first with `--test` and then with these arguments,
using a fresh `CRITERION_HOME` per pair and distinct baseline names.

```bash
"$executable" '^realization_lp/coincident/[23]d$' --bench --noplot \
    --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 --save-baseline "$variant"
```

Pairs 1 and 3 ran production first. Pair 2 ran LU first. Each time column
shows the median of three Criterion sample medians. Each paired change
uses `100 × (direct / LU − 1)` for that pair, before rounding.

## Radius rounding

The follow-up on 2026-12-29 UTC compared the staged #727 implementation
with the [subnormal radius fixes](../../numerical_robustness_guide.md).
The staged build fails four underflow cases. The comparison below measures
the cost on ordinary inputs where **both** builds pass the analytic checks.
It does not time underflow recovery or estimate whole-triangulation speed.

With equal weight for the 16 cases, the [geometric mean speedup](../../dev/TUNING-PERFORMANCE.md#comparing-performance-tradeoffs)
was **0.9974×**. Both 2D circumradius cases took less time. The largest
paired median increase was **4.43%** for the unit triangle's inradius
(about 0.35 ns). The 4D unit circumradius cost rose 3.96%. An earlier
implementation carried an optional radius alongside every offset and cost
7.28% on that case. Storing the extra radius only in the subnormal variant
reduced that overhead. The correctness fixes are required even where the
ordinary path takes slightly longer.

Times are nanoseconds per call, using the median of the two sample medians.
Pair 1 ran the corrected binary first. Pair 2 ran the staged binary first.
The final column uses the median of the two unrounded time ratios. Unit and
thin simplices have last-axis lengths of 1 and 1/1024 respectively.

| Shape | Operation | Dim | Staged | Corrected | Pair 1 | Pair 2 | Median time change |
|---|---|---|---:|---:|---:|---:|---:|
| unit | circumradius | 2D | 7.62 | 7.01 | -5.52% | -10.40% | -7.96% |
| unit | circumradius | 3D | 31.27 | 32.05 | +3.48% | +1.51% | +2.50% |
| unit | circumradius | 4D | 56.53 | 58.77 | +3.07% | +4.85% | +3.96% |
| unit | circumradius | 5D | 94.70 | 95.15 | +2.07% | -1.09% | +0.49% |
| unit | inradius | 2D | 8.03 | 8.38 | +2.39% | +6.48% | +4.43% |
| unit | inradius | 3D | 50.59 | 50.57 | +1.20% | -1.25% | -0.02% |
| unit | inradius | 4D | 118.71 | 117.79 | -0.38% | -1.17% | -0.77% |
| unit | inradius | 5D | 338.19 | 338.29 | +0.64% | -0.57% | +0.03% |
| thin | circumradius | 2D | 7.46 | 7.02 | -5.77% | -6.20% | -5.99% |
| thin | circumradius | 3D | 31.06 | 31.76 | +1.54% | +2.97% | +2.25% |
| thin | circumradius | 4D | 56.72 | 58.19 | +2.57% | +2.62% | +2.59% |
| thin | circumradius | 5D | 94.58 | 95.87 | +2.06% | +0.68% | +1.37% |
| thin | inradius | 2D | 8.16 | 8.33 | +0.70% | +3.56% | +2.13% |
| thin | inradius | 3D | 50.91 | 50.68 | +0.42% | -1.31% | -0.44% |
| thin | inradius | 4D | 118.13 | 117.56 | +0.09% | -1.07% | -0.49% |
| thin | inradius | 5D | 333.82 | 336.91 | +0.37% | +1.49% | +0.93% |

Use the same host, versions, profile, sampling options and preflight as
the [direction comparison](#provisional-direction-solves). Build with
`cargo bench --locked --profile perf --no-run --bench math_kernels` and
select the following cases for both the preflight and timing runs.

```bash
"$executable" '^math/geometry/(thin_)?axis_simplex/(circumradius|inradius)/[2345]d$' \
    --bench --noplot --warm-up-time 0.5 --measurement-time 1.5 --sample-size 30 \
    --save-baseline "$variant"
```

Use `cargo test --locked --lib subnormal_midpoint` to check the rounding
cases separately. They cover sloping edges, a normal area with a subnormal
inradius, an inradius that must round to zero, and a circumradius whose
components all round to zero.
