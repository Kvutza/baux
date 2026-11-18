extern crate self as baux;

pub use baux_semantics as semantics;

#[path = "src/lib.rs"]
pub mod artifact;

#[cfg(all(feature = "host-db", not(target_arch = "wasm32")))]
pub use artifact::inc;
pub use artifact::{
    attestation, autotune, blake3, boep, cbor, forward, gpu, json, merkle, numerical, pretrain,
    runs, study, terminal, toml,
};
