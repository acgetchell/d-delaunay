//! Collection choices for storage.

// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = "See the [guide](guide.md) and the escaped quote \" before ] here."]
// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = r#"A quote " and a bracket ] inside documentation."#]
// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = r##"A shorter delimiter "# and another bracket ] inside documentation."##]
// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = concat!("]")]
// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = concat!(']')]
// ok: delaunay.rust.require-forbid-unsafe-code
#![doc = concat!('\'', '"', '\\', '[')]
#![cfg_attr(test, doc = "[test-only]")]
// ok: delaunay.rust.require-forbid-unsafe-code
#![forbid(unsafe_code)]

// ruleid: delaunay.rust.no-std-hash-collections-in-hot-src
use std::collections::HashMap;

// ok: delaunay.rust.no-std-hash-collections-in-hot-src
use crate::core::collections::FastHashMap;

fn unapproved_map() {
    // ruleid: delaunay.rust.no-std-hash-collections-in-hot-src
    let _values = std::collections::HashMap::<u64, u64>::new();
}

fn approved_map() {
    // ok: delaunay.rust.no-std-hash-collections-in-hot-src
    let _values = FastHashMap::<u64, u64>::default();
}
