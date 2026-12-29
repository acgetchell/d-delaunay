#![cfg_attr(test, forbid(unsafe_code))]

/*
/* An inner terminator does not end the outer Rust comment. */
#![forbid(unsafe_code)]
*/

// ruleid: delaunay.rust.require-forbid-unsafe-code
mod child {
    #![forbid(unsafe_code)]
}
