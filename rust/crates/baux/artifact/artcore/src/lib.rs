//! Lightweight DB-free artifact schemas, attestation, GPU compile audit,
//! numerical handles, and pretraining formats (`artcore`).

pub use wire::wire_json;

#[path = "."]
pub mod artifact {
    pub mod attestation;
    pub mod autotune;
    pub use wire::blake3;
    pub mod boep;
    pub use wire::cbor;
    pub use wire::digest;
    pub mod forward;
    pub mod gpu;
    pub use wire::json;
    pub use wire::merkle;
    pub mod numerical;
    pub mod pretrain;
    pub mod study;
    pub mod terminal;
    pub use wire::toml;
    pub use wire::wire_json;
}

pub use artifact::{
    attestation, autotune, blake3, boep, cbor, digest, forward, gpu, json, merkle, numerical,
    pretrain, study, terminal, toml,
};
