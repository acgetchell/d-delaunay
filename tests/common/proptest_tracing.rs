//! Subscriber and rejection summaries shared by the property test binaries.

#![forbid(unsafe_code)]

use std::{fmt::Debug, sync::Once};
use tracing_subscriber::{EnvFilter, fmt};

/// Install a filtered test writer at most once per property test binary.
pub fn init_tracing() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
        let _ = fmt().with_env_filter(filter).with_test_writer().try_init();
    });
}

/// Keep failure context available even when the subscriber filters every event.
///
/// # Panics
///
/// Panics with the rejection summary and original error when the property fails.
pub fn report_cases(
    property: &str,
    target_cases: u32,
    generated: usize,
    accepted: usize,
    stats: &impl Debug,
    result: Result<(), impl Debug>,
) {
    let rate = (accepted as u128 * 10_000) / generated.max(1) as u128;
    let rejected_total = generated.saturating_sub(accepted);
    tracing::debug!(
        target: "delaunay::proptest::rejects",
        property, target_cases, generated, accepted, rejected_total,
        acceptance_rate = %format_args!("{}.{:02}%", rate / 100, rate % 100),
        ?stats,
        "property case summary"
    );
    if let Err(error) = result {
        panic!(
            "{property} failed with target_cases={target_cases}, rejected_total={rejected_total}, \
             acceptance_rate={}.{:02}%, {stats:?}\n{error:?}",
            rate / 100,
            rate % 100
        );
    }
}
