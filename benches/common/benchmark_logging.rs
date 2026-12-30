//! Scope each benchmark subscriber to setup, before Criterion enters the measured loop.

use tracing_subscriber::EnvFilter;

/// Restore the previous dispatcher on return or unwind so even broad filters
/// cannot charge library trace formatting to later measurements.
pub fn with_setup_logging(filter: EnvFilter, setup: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt().with_env_filter(filter).finish();
    tracing::subscriber::with_default(subscriber, setup);
}

/// Interpret process logging preferences only in the benchmark harness.
pub fn setup_filter() -> EnvFilter {
    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"))
}
