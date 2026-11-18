#![allow(incomplete_features, internal_features)]
#![feature(adt_const_params, contracts, portable_simd)]
extern crate self as baux;
pub mod semantics {
    pub use crate::*;
    pub mod optimizer {
        pub use crate::*;
        pub mod surrogate {
            pub use crate::radius::*;
        }
    }
}
#[path = "../../../../../../baux/semantics/src/neighbor.rs"]
pub mod neighbor;
#[path = "../../../../../../baux/semantics/src/numerical.rs"]
pub mod numerical;
#[path = "../../../../../../baux/semantics/src/optimizer/param_tree.rs"]
pub mod param_tree;
#[path = "../../../../../../baux/semantics/src/optimizer/provenance.rs"]
pub mod provenance;
#[path = "../../../../../../baux/semantics/src/optimizer/trust_region/controller.rs"]
pub mod radius;
#[path = "../../../../../../baux/semantics/src/shape.rs"]
pub mod shape;

use param_tree::{ParamTree, routed_count, total_count};
use provenance::{exact_anchored, same_world};
use radius::accept_bits;

unsafe extern "C" {
    fn baux_accept(improvement: u64, margin: u64) -> u8;
    fn baux_world(left: u64, right: u64) -> u8;
    fn baux_anchored(is_fixed: u8, from_step: u64, to_step: u64) -> u8;
    fn baux_routed(patch: u64) -> u64;
    fn baux_total(patch: u64) -> u64;
    fn baux_window(planned: u64, prefilled: u64, scored: u64) -> u8;
}

fn main() {
    let samples: [u64; 12] = [
        0x0000_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x8000_0000_0000_0001,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc000_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0xfff8_0000_0000_0001,
    ];
    for &imp in &samples {
        for &mar in &samples {
            let rust_acc = accept_bits(imp, mar);
            let lean_acc = unsafe { baux_accept(imp, mar) != 0 };
            assert_eq!(
                rust_acc, lean_acc,
                "accept_bits mismatch for ({imp:#x}, {mar:#x})"
            );
        }
    }
    for &(l, r) in &[(0u64, 0u64), (42, 42), (42, 43), (u64::MAX, u64::MAX - 1)] {
        assert_eq!(same_world(l, r), unsafe { baux_world(l, r) != 0 });
        for fixed in [false, true] {
            assert_eq!(exact_anchored(fixed, l, r), unsafe {
                baux_anchored(u8::from(fixed), l, r) != 0
            });
        }
    }
    assert_eq!(routed_count(), unsafe { baux_routed(1) });
    assert_eq!(total_count(), unsafe { baux_total(1) });
    assert_eq!(ParamTree::<usize>::total_parameters(1) as u64, unsafe {
        baux_total(1)
    });
    for &(planned, prefilled, scored) in &[
        (0u64, 0u64, 0u64),
        (4096, 0, 4096),
        (1_048_576, 0, 1_048_576),
        (1_048_576, 2048, 1024),
        (4096, 0, 2048),
    ] {
        assert_eq!(planned > 0 && prefilled == 0 && scored == planned, unsafe {
            baux_window(planned, prefilled, scored) != 0
        });
    }
}
