//! Cross-check bound parsing with runtime inputs and all five public tuple-bound
//! entry points. Setup and permutation checks are outside the measured calls.

#![forbid(unsafe_code)]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use delaunay::prelude::ordering::{
    HilbertBitDepth, HilbertError, try_hilbert_index, try_hilbert_quantize,
    try_hilbert_sort_by_stable, try_hilbert_sort_by_unstable, try_hilbert_sorted_indices,
};
use std::hint::black_box;

#[path = "common/bench_utils.rs"]
pub mod bench_utils;
use bench_utils::OrAbort;

/// Compare quantization and sorting on the same points with a checked Hilbert order.
fn ordering<const D: usize>(c: &mut Criterion) {
    let bits = HilbertBitDepth::try_new(8).or_abort();
    let bounds = (0.0, 1.0);
    let points: Vec<[f64; D]> = (0..64_u32)
        .map(|i| {
            std::array::from_fn(|axis| {
                let axis = u32::try_from(axis).or_abort();
                f64::from((i * (19 + 2 * axis) + 7 * axis) % 64) / 64.0
            })
        })
        .collect();
    let mut expected: Vec<usize> = (0..points.len()).collect();
    let key = |i: &usize| try_hilbert_index(&points[*i], bounds, bits).or_abort();
    expected.sort_by_key(key);
    assert!(expected.windows(2).all(|w| key(&w[0]) < key(&w[1])));
    assert_eq!(
        try_hilbert_sorted_indices(&points, bounds, bits).or_abort(),
        expected
    );
    let sample = points[17];
    let quantized = try_hilbert_quantize(&sample, bounds, bits).or_abort();
    assert_eq!(quantized[0], 12);
    let mut group = c.benchmark_group(format!("hilbert/{D}d"));
    group.bench_function("fixed", |b| {
        b.iter(|| try_hilbert_quantize(black_box(&sample), bounds, bits).or_abort());
    });
    group.bench_function("runtime", |b| {
        b.iter(|| try_hilbert_quantize(black_box(&sample), black_box(bounds), bits).or_abort());
    });
    group.bench_function("index", |b| {
        b.iter(|| try_hilbert_index(black_box(&sample), black_box(bounds), bits).or_abort());
    });
    group.bench_function("indices", |b| {
        b.iter(|| {
            try_hilbert_sorted_indices(black_box(&points), black_box(bounds), bits).or_abort()
        });
    });
    for stable in [true, false] {
        let sort = |indices: &mut [usize]| {
            if stable {
                try_hilbert_sort_by_stable(indices, black_box(bounds), bits, |&i| points[i])
                    .or_abort();
            } else {
                try_hilbert_sort_by_unstable(indices, black_box(bounds), bits, |&i| points[i])
                    .or_abort();
            }
        };
        let input = || (0..points.len()).collect::<Vec<_>>();
        let mut probe = input();
        sort(&mut probe);
        assert_eq!(probe, expected);
        group.bench_function(if stable { "stable" } else { "unstable" }, |b| {
            b.iter_batched_ref(input, |indices| sort(indices), BatchSize::SmallInput);
        });
    }
    let reject = || {
        std::assert_matches!(
            try_hilbert_quantize(black_box(&sample), black_box((0., f64::INFINITY)), bits),
            Err(HilbertError::NonFiniteBounds {
                lower_bound_finite: true,
                upper_bound_finite: false
            })
        );
    };
    reject();
    group.bench_function("nonfinite", |b| b.iter(reject));
    group.finish();
}

criterion_group!(
    benches,
    ordering::<2>,
    ordering::<3>,
    ordering::<4>,
    ordering::<5>
);
criterion_main!(benches);
