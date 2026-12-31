# Migrating Delaunay

Each section covers one release step that changes the public API or minimum supported Rust version.
If you skip releases, apply the relevant steps in version order. See the [changelog](../CHANGELOG.md)
for the full release history.

## v0.8.5 to v0.8.6

**Check compatibility before updating.** Cargo can select v0.8.6 for a dependency on `"0.8.5"`.
This patch raises the minimum Rust version from 1.100.0 to 1.101.0 and includes source-breaking
changes to imports, error variants and repair APIs. The default feature set remains empty.
If you need Rust 1.100.0 or the previous API while migrating, set the `delaunay` version
requirement in `Cargo.toml` to `"=0.8.5"`.
After updating your toolchain and code, test with your downstream feature set before removing the pin.

| v0.8.5 | v0.8.6 |
| --- | --- |
| Jaccard helpers from `delaunay::tds` | Import them from `delaunay::query`. |
| Jaccard helpers from `delaunay::prelude::tds` | Import them from `delaunay::prelude::query`. |
| `smallvec` 1 `SmallVec<[T; N]>` | Use `delaunay::prelude::collections::SmallBuffer<T, N>` or migrate to `smallvec` 2 `SmallVec<T, N>`. |
| `try_fill_simplex_data_from` with `SimplexSecondaryMap<V>` | Store `(simplex.uuid(), value)` for each key. |
| `Triangulation::duplicate_detection_metrics()` | Returns `None` outside a [collector scope](dev/debug_env_vars.md#sampling-and-metrics). |
| Strict comparison during ordinary insphere calls | Call `delaunay::geometry::robust_predicates::robust_insphere_checked` for the specific query. |
| `region.number_of_missed_simplices()` with `diagnostics` | Use `region.number_of_missed_simplices()?` to propagate `ConflictError`. |
| `try_vertices_from_points(&points)?` | Use `vertices_from_points(&points)` without `?`. |
| `SphericalPointError::NonFiniteNorm` | Match `NormComputationFailed` and inspect its `LaError` source. |
| `repair_input_storage()` on `bench` fixtures | Clone the opaque fixture and pass the mutable clone to its benchmark repair function. |
| `Triangulation::build_initial_simplex` | Import `build_initial_simplex` from `delaunay::prelude::triangulation`. |
| Strict `insert_with_statistics` | Success returns `(InsertedVertex, InsertionStatistics)`. Read `vertex_key` and `hint` directly. |
| `LabeledSimplexRealization::try_translated` with `L: Clone` | Require `L: Clone + Eq`. Translation rechecks the cloned labels for duplicates. |
| Periodic `ridges()` | Inspect `lifted_vertices()` for image identity. Bare keys still select all matching images. |
| Custom kernels with symbolic ties | Set `Kernel::PERIODIC_TIE_POLICY` to `delaunay::geometry::kernel::PeriodicTiePolicy::Symbolic`. |
| `surface_measure` across periodic seams | Use `periodic_surface_measure(&facets, &domain)` with the mesh's toroidal domain. |

Call `build_initial_simplex::<U, V, D>(&vertices)` without a kernel type.
The strict insertion change applies to both the Delaunay owner and its incremental builder.
Use `insert_best_effort_with_statistics` for skipped outcomes. The new kernel policy
applies when exact periodic lifts cannot be represented as binary64 points.

Edge and incident-facet iterators own their results. You can update vertex
payloads during iteration. Level 4 deletion now requires only `Copy` for
both payload types. Check exhaustive error matches for these new cases.

- `CircumcenterFailureReason::BelowCollinearityThreshold` distinguishes
  a nonzero measure below tolerance from exact degeneracy.
- `DelaunayConstructionFailure::InsufficientRetainedVertices` reports too
  few retained sites after random construction.
- `CavityFillingError::PeriodicOffsetOutOfRange` and the corresponding
  `FlipNeighborCavityFailureKind` identify an unrepresentable periodic image.

When matching failures, handle `DelaunayConstructionFailure::CompletionRepairFallback`
for a failed seeded pass followed by a failed global pass. Local connectivity
errors now carry `DisconnectedReplacement`. Periodic surface measurements
distinguish `PeriodicDisplacement` and `PeriodicPoint` from invalid offsets.

Use `Triangulation::has_local_facet_issues` for inspection. Published meshes already satisfy the
facet degree bound, so the public `local_facet_repair` method and `LocalFacetRepairGuard` are gone.
Correct over-shared input before building a TDS.

Match or construct `DelaunayRepairPostconditionFailure::LocalK2Violation { facet }`
without the old `debug_details` field. Collect vertex coordinates through
[facet tracing](dev/debug_env_vars.md#flip-repair) at `TRACE` level.

Match `InsertionDelaunayValidation`, `InsertionDelaunayRepair` and `FinalDelaunayValidation` on
the `DelaunayConstructionFailure` source of `DelaunayTriangulationConstructionError::Triangulation`.
Remove those arms from `TriangulationConstructionError` matches. Initial simplex construction performs
no Level 5 checks, so `InitialSimplexUnexpectedInsertionStage` also drops `DelaunayValidation`,
`DelaunayRepair` and `FinalDelaunayValidation`.

Schema-v2 checkpoint capture rejects explicit CBOR tags 2 and 3 on byte strings of up to
16 bytes with `AmbiguousBignumTag`. Use an integer for numeric values within the supported
range, or store the tag number and byte string as separate fields to retain the encoding.

### Converting validated points

Rename the import at the crate root, in `prelude` or in `prelude::construction`.
A `Point` already has finite coordinates. Converting a slice now returns a vector directly.
Keep validation when reading raw coordinates with `Point::try_new` or `Vertex::try_new`.

```rust
use delaunay::prelude::geometry::{CoordinateValidationError, Point};
use delaunay::vertices_from_points;

fn main() -> Result<(), CoordinateValidationError> {
    let points = [Point::try_new([1.0, 2.0])?];
    let vertices = vertices_from_points(&points);
    assert_eq!(vertices[0].point(), &points[0]);
    Ok(())
}
```

### Jaccard comparisons

You can move the imports while still on v0.8.5. If you used `tds::*`, keep it for types such as `Tds`
and import the comparison helpers separately. The general `delaunay::prelude::*` still includes them.
The function signatures and results are unchanged.

```rust
use delaunay::prelude::query::{
    JaccardComputationError, format_jaccard_report, jaccard_distance, jaccard_index,
};
use std::collections::HashSet;

fn main() -> Result<(), JaccardComputationError> {
    let a = HashSet::from([1, 2, 3]);
    let b = HashSet::from([3, 4]);
    let overlap = jaccard_index(&a, &b)?;
    let distance = jaccard_distance(&a, &b)?;
    println!("{overlap} {distance}");
    println!("{}", format_jaccard_report(&a, &b, "left", "right")?);
    Ok(())
}
```

### Simplex payload maps

When calling `try_fill_simplex_data_from`, change `SimplexSecondaryMap<V>` to
`SimplexSecondaryMap<(Uuid, V)>`. Record each UUID when you collect the payload.
A key can name a different simplex in a different triangulation.

```rust
use delaunay::prelude::collections::SimplexSecondaryMap;
use delaunay::prelude::construction::{
    DelaunayResult, DelaunayTriangulation, DelaunayTriangulationBuilder, vertex,
};

fn main() -> DelaunayResult<()> {
    let vertices = [vertex![0.0, 0.0]?, vertex![1.0, 0.0]?, vertex![0.0, 1.0]?];
    let mut dt: DelaunayTriangulation<_, _, usize, 2> =
        DelaunayTriangulationBuilder::new(&vertices).simplex_data_type::<usize>().build()?;
    let mut data = SimplexSecondaryMap::new();
    for (key, simplex) in dt.simplices() {
        data.insert(key, (simplex.uuid(), simplex.number_of_vertices()));
    }
    dt.try_fill_simplex_data_from(&data)?;
    Ok(())
}
```

An unknown key or mismatched UUID yields `StaleSimplexData`. Omitting a live simplex yields
`MissingSimplexData`. Both checks run before any payload is written.

### Conflict diagnostics

`find_conflict_region` on a triangulation now includes disconnected conflict components.
With `diagnostics` enabled, `number_of_missed_simplices()` reports how many of those conflicts a
neighbor traversal from the original start simplex would miss. A positive count can be valid.
Handle or propagate `delaunay::algorithms::ConflictError` if the traversal fails. Substituting zero
would incorrectly report a successful traversal.

### Numeric inputs and linear algebra

- When a decoder supplies integer coordinates, `Point` rejects values that cannot round-trip through
  `f64`, such as `9007199254740993`. Check the original values before converting them to floating point.
  A decoder that already rounded a value cannot recover the lost precision.
- If you pass matrices or match errors across crate boundaries, align your direct `la-stack` dependency
  with v0.6.1. Delaunay enables `exact` and disables la-stack's default features. Use `Operand` in place
  of `VectorOperand` or `IntervalOperand`. For exact solves, import `ExactF64Conversion` and choose
  `try_to_f64()` for exact conversion or `to_rounded_f64()` when rounding is acceptable.
  Direct determinants now support order five. Check for a typed overflow error at that order.
  See the [la-stack migration notes](https://github.com/acgetchell/la-stack/blob/v0.6.1/docs/MIGRATING.md#v05x-to-v06x).
- If matching spherical errors, replace `SphericalPointError::NonFiniteNorm` with
  `SphericalPointError::NormComputationFailed`. Validation can also report
  `SphericalDelaunayValidationError::PointNorm`. Both carry the underlying `LaError`.

### Check your upgrade

After updating the dependency, check the resolved version and run your tests with the features you ship.
If you use the traversal diagnostic, also run `cargo test --locked --features delaunay/diagnostics`.

```bash
cargo tree -i delaunay
cargo test --locked
```
