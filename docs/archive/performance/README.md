# Archived Performance Reports

For the most recently promoted comparison, see the
[current report](../../performance_current.md) and [retained runs](../../performance-runs/).
The [benchmark guide](../../../benches/README.md) describes today's workloads.

- [Insertion rollback](insertion_rollback_performance.md) compares construction
  and rejected insertion across the journal migration for
  [#510](https://github.com/acgetchell/delaunay/issues/510).
- [Kernel comparisons](kernel_comparisons.md) preserves the spherical distance
  comparison procedure and May 2026 circumsphere measurements.
- [Exact geometry with la-stack 0.6.1](la_stack_exact_geometry.md) records
  the original 21 comparisons for #727 and [the follow-up](la_stack_exact_geometry.md#circumcenter-and-measure-recovery)
  with 20 paired measurements and eight recovery cases.
- The [Rust 1.101.0 compiler hint study](rust_1_101_hints/README.md) explains
  why we kept five inlining changes and retained `cold_path()` in the
  [in-sphere predicate pilot](rust_1_101_hints/README.md#predicate-pilot).
  See [all 391 decisions](rust_1_101_hints/profile_decisions.csv),
  [144 production comparisons](rust_1_101_hints/production_five.csv) and
  the [original reports and measurements](rust_1_101_hints/evidence.zip).
- [Large-scale debug characterization](large-scale-debug-characterization-2026-05.md)
  records the May 2026 workloads and correctness investigations.
- The [legacy v0.8.0 report](../../performance.md) predates retained evidence.
  Its [original data policy](data/) describes the planned storage layout.
