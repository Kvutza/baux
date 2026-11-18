#![allow(incomplete_features, internal_features)]
#![feature(
    adt_const_params,
    contracts,
    diagnostic_on_move,
    diagnostic_on_type_error,
    negative_impls,
    portable_simd
)]

extern crate alloc;
extern crate self as baux;

#[path = "src/lib.rs"]
pub mod semantics;

pub use semantics::*;
