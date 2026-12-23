//! baux's native Deser formats and dynamic values; no Serde compatibility
//! layer.

pub use wire::wire_json;

#[path = "."]
pub mod artifact {
    pub use artcore::{
        attestation, autotune, boep, forward, gpu, numerical, pretrain, study, terminal,
    };
    #[cfg(all(feature = "host-db", not(target_arch = "wasm32")))]
    pub mod inc;
    pub mod runs;
    pub use wire::{blake3, cbor, digest, json, merkle, toml, wire_json};
}

#[cfg(all(feature = "host-db", not(target_arch = "wasm32")))]
pub use artifact::inc;
pub use artifact::{
    attestation, autotune, blake3, boep, cbor, forward, gpu, json, merkle, numerical, pretrain,
    runs, study, terminal, toml,
};
