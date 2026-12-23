//! Primitive BO-EP SSA lowering operators (`emit`, `low_model`, `opt_ops`,
//! `pisa`).

extern crate alloc;

pub use ::boexec::exec;

pub mod lower {
    pub mod emit;
    pub mod low_model;
    pub mod opt_ops;
    pub mod pisa;
}
