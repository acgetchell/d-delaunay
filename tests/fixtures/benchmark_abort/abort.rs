//! Exercise the shared benchmark abort adapter in a standalone process.

mod bench_utils;

use bench_utils::OrAbort;

fn main() {
    let result: Result<(), std::io::Error> = Err(std::io::Error::other("fixture contract failed"));
    result.or_abort();
}
