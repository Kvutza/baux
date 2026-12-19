//! Pure-CPU tokenizer, policy qualification, edit/overlap scoring, and
//! reconstruction primitives for `fbt`.

pub mod base_policy;
pub mod code_overlap;
pub mod recon_ref;
pub use recon_ref as reconstruction;
pub mod text;
