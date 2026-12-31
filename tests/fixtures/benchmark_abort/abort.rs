//! Exercise the shared benchmark abort adapter in a standalone process.

mod bench_utils;

use bench_utils::OrAbort;
use std::io::Error;

fn main() {
    let result: Result<(), Error> = Err(Error::other("fixture contract failed"));
    result.or_abort();
}
