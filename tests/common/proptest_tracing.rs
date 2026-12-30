//! Subscriber and rejection summaries shared by the property test binaries.

#![forbid(unsafe_code)]

pub fn init_tracing() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_test_writer()
            .try_init();
    });
}

/// Keep failure context available even when the subscriber filters every event.
pub fn report_cases(
    property: &str,
    target_cases: u32,
    generated: usize,
    accepted: usize,
    stats: &impl std::fmt::Debug,
    result: Result<(), impl std::fmt::Debug>,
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
