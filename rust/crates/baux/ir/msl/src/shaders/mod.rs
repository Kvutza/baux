//! Embedded Metal 4 shader templates (single source of truth).

pub(crate) const CAST_TRANS: &str = include_str!("cast_trans.metal");
pub(crate) const CAST_VEC: &str = include_str!("cast_vec.metal");
pub(crate) const FLASH: &str = include_str!("flash.metal");
pub(crate) const FLASH_SPARSE: &str = include_str!("flash_sparse.metal");
pub(crate) const FLASH_SPULL: &str = include_str!("flash_spull.metal");
pub(crate) const GEMM_MIRROR: &str = include_str!("gemm_mirror.metal");
pub(crate) const GEMM_SPLITK: &str = include_str!("gemm_splitk.metal");
pub(crate) const GEMM_STATICK: &str = include_str!("gemm_statick.metal");
pub(crate) const GQA_SUM: &str = include_str!("gqa_sum.metal");
pub(crate) const MAP_SCALAR: &str = include_str!("map_scalar.metal");
pub(crate) const MAP_VECTOR: &str = include_str!("map_vector.metal");
pub(crate) const PRELUDE: &str = include_str!("prelude.metal");
pub(crate) const PRELUDE_SIMD: &str = include_str!("prelude_simd.metal");
pub(crate) const PRELUDE_TOPS: &str = include_str!("prelude_tops.metal");
pub(crate) const REDUCE: &str = include_str!("reduce.metal");
pub(crate) const SCAN: &str = include_str!("scan.metal");
pub(crate) const SCRUB: &str = include_str!("scrub.metal");
pub(crate) const SEGMENT: &str = include_str!("segment.metal");
pub(crate) const SNAKE: &str = include_str!("snake.metal");
pub(crate) const SPD: &str = include_str!("spd.metal");
pub(crate) const SPLITK_SUM: &str = include_str!("splitk_sum.metal");
pub(crate) const TOPK: &str = include_str!("topk.metal");
