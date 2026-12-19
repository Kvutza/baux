//! Hardcaml OCaml RTL renderer emitting synthesizable Verilog-ready circuits
//! for `ocaml/hardware/`.
//!
//! `emit_hardcaml` lowers a `KernelSpec` to an OxCaml / Hardcaml module that
//! follows `ocaml/hardware/distance.ml`: `open Hardcaml`, `Reg_spec`,
//! `reg_fb` accumulators, `Circuit.create_exn`, and
//! `Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string`.
//!
//! All data is signed Q`bits-frac_bits`.`frac_bits` fixed point. Each valid
//! beat carries `lanes` elements; `first`/`last` delimit a row (or dot
//! product) of `ceil(len / lanes)` beats. There is no backpressure, bubbles
//! preserve the accumulator, and `valid_out` qualifies the registered result.
//! The host pads the unused tail lanes of the final beat with the neutral
//! element of the reduction (`0` for sums, a repeated element for max/min).
//! Transcendentals (`Sqrt`, `Rsqrt`, `Exp`, `Log`, `Tanh`) and `Div` have no
//! fixed-point lowering and return `Err`.
mod emit;
mod expr;
mod lower;
#[cfg(test)]
mod tests;
pub use expr::RtlConfig;
pub use lower::emit_hardcaml;
