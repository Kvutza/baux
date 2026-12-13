//! baux's native Deser formats and dynamic values; no Serde compatibility
//! layer.

extern crate self as baux;

pub use baux_semantics as semantics;

#[path = "."]
pub mod artifact {
    pub mod attestation;
    pub mod autotune;
    pub mod blake3;
    pub mod boep;
    pub mod cbor;
    pub mod digest;
    pub mod forward;
    pub mod gpu;
    #[cfg(all(feature = "host-db", not(target_arch = "wasm32")))]
    pub mod inc;
    pub mod json;
    pub mod merkle;
    pub mod numerical;
    pub mod pretrain;
    pub mod runs;
    pub mod study;
    pub mod terminal;
    pub mod toml;
    pub use crate::wire_json;
}

#[cfg(all(feature = "host-db", not(target_arch = "wasm32")))]
pub use artifact::inc;
pub use artifact::{
    attestation, autotune, blake3, boep, cbor, forward, gpu, json, merkle, numerical, pretrain,
    runs, study, terminal, toml,
};
