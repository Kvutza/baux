//! Pure-functional (`#![no_std]`) YaRN RoPE, PISA block-sparse routing, and
//! `O(chunk_rows)` streaming KV / dKV windowing primitives (`pisa`).
//!
//! Grounded in Peng et al. (2024, YaRN, arXiv:2309.00071) and Tang et al.
//! (2024, Quest admissible min-max superblock upper bound, arXiv:2406.10774).
//! Extracted from `lower_mhc` and `lower_stream` so the lowering graph forms a
//! strict acyclic DAG.
mod dosa;
mod dosaplan;
mod ops;
mod pack;
mod past;
mod plan;
mod refine;
mod route;
mod stream;
mod tail;
pub use dosa::{DosaCfg, DosaOut, DosaStats, dosa_topk};
pub use dosaplan::{DosaDims, DosaSlots, dosa_ir, emit_dosa, seed_table};
pub use ops::pisa_rev;
pub use ops::{
    PisaBatch, blk_kmean, blk_qmean, blk_tables, dkv_cur, kv_split, local_window, stream_guard,
};
pub use pack::phase_diff;
pub use past::chunk_bs;
pub use past::{grad_accum, win_pack};
pub use plan::{emit_pisa, pisa_ir, pisa_ok};
pub use refine::{PisaCfg, pisa_blocks, pisa_native, pisa_table, pisa_window};
pub use route::{PISA_EXACT, PisaRegime, content_regime, pisa_regime, quest_route};
pub use stream::{PisaSlots, col_gather, dkv_past, q_split, scale_mat};
pub use stream::{alloc_pisa, write_pisa, write_yarn};
pub use tail::{WinPisa, stream_pisa};
