//! Apple Metal 4 MSL renderer (`simdgroup_float8x8`, `simd_shuffle_down`,
//! 0 FP atomics, register-only accumulators).
//!
//! Binding convention shared with the host: `spec.bufs[i]` is `[[buffer(i)]]`,
//! the uniform `struct <name>Arg` is `[[buffer(bufs.len())]]` holding every
//! `spec.dims` entry (`uint`) followed by every `spec.scalars` entry in order
//! (see [`arg_words`]); [`launch`] gives the threadgroup grid.
//!
//! Layouts (row-major, element `[b, r, c]` at `(b * R + r) * C + c`):
//! - `Map`: flat grid over `rows * cols`; `idx = row * cols + col`; `BufRowCol`
//!   and stores use shape-directed broadcast indexing (`Scalar` -> `0`,
//!   `Vec(cols)` -> `col`, `Vec(rows)` -> `row`, `Mat`/`BatchedMat` -> `idx`).
//! - `RowReduce`: one threadgroup per row. `out_buf` and per-row `post` stores
//!   (`Scalar` / `Vec(rows)`) are written by `tid == 0`; per-column `post`
//!   stores (`Mat` / `Vec(cols)`) broadcast `red` via `sm[0]` and run for every
//!   `col` with `idx = row * cols + col` and `Expr::RedVal` bound to `red`.
//! - `SegmentReduce`: one threadgroup per segment (`seg` is the grid x).
//!   Threads stride `[off[seg], off[seg + 1])` folding `map_in` at `idx =
//!   off[seg] + col`, `row = seg`, `col = col`; simdgroup shuffles and a
//!   threadgroup combine reduce the partials, then `tid == 0` stores
//!   `out[seg]`. An empty segment yields the op identity.
//! - `Scan`: one threadgroup per row (`row` is the grid x). Threads stride
//!   lanes (`l = tid; l < lane; l += threads`); per owned lane the carry `h` is
//!   a scalar register seeded from `h_buf[row, l]` and stepped `h = a_t * h +
//!   b_t` over `t`, storing every step to `out[row, t, l]`. Lanes are
//!   independent, so no scratch or barriers.
//! - `Gemm`: `A` is `[b][m][k]` (`[b][k][m]` if `trans_a`), `B` is `[b][k][n]`
//!   (`[b][n][k]` if `trans_b`), `C` is `[b][m][n]`. A buffer whose shape is
//!   not `BatchedMat` is shared by every batch (stride 0). `split_k` is
//!   ignored.
//! - `CsrAccum`: `src[row, r]` at `row * width + r`, `dst[r, tok]` at `r *
//!   vocab + tok`.
//! - `FlashAttn`: `q`/`out` are `[heads][seq_q][head_dim]`, `k`/`v` are
//!   `[heads][seq_kv][head_dim]`; scores are scaled by `rsqrt(head_dim)`;
//!   causal keeps `j <= i`. One threadgroup per `(query, head)`.

mod attn;
mod dense;
pub(crate) mod emit;
pub(crate) mod expr;
mod gemm;
mod gemm_tops;
mod launch;
mod ragged;
mod special;
mod tile;
pub mod tile_emit;
pub(crate) mod tile_gemm;
pub(crate) mod tile_ops;
mod tile_stage;

use alloc::format;
use alloc::string::String;

use super::uop::{KernelSpec, Pattern, Program};
pub use emit::Launch;
pub use launch::{arg_words, launch};

/// Cache-scrub kernel source (`baux_scrub`) for autotuner timing hygiene.
pub const SCRUB_SRC: &str = crate::shaders::SCRUB;

fn body_special(spec: &KernelSpec) -> Option<String> {
    if emit::use_trans(spec) {
        return Some(special::cast_trans(spec));
    }
    if emit::use_vec(spec) {
        return Some(special::cast_vec(spec));
    }
    if emit::use_sksum(spec) {
        return Some(special::splitk_sum(spec));
    }
    if emit::use_gqasum(spec) {
        return Some(special::gqa_sum(spec));
    }
    if emit::use_moesum(spec) {
        return Some(special::moe_sum(spec));
    }
    None
}

fn tops_body(spec: &KernelSpec, dims: [super::uop::Dim; 3], bufs: [usize; 3]) -> String {
    if emit::use_splitk(spec) {
        return gemm_tops::splitk_gemm(spec, &spec.pattern);
    }
    if let Ok(Some(tg)) =
        ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
        && let Some(gd) = tile_gemm::match_gemm(&tg)
    {
        return tile_gemm::emit_spec(&gd, spec, dims, bufs);
    }
    gemm::gemm_simd(spec, &spec.pattern)
}

fn body_dense(spec: &KernelSpec) -> Option<String> {
    Some(match &spec.pattern {
        Pattern::Map { .. } => {
            if let Ok(Some(tg)) =
                ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                && let Some(msl) = tile_ops::map_spec(&tg, spec)
            {
                return Some(msl);
            }
            return None;
        }
        Pattern::RowReduce { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::red_spec(&tg, spec))?
        }
        Pattern::Gemm {
            m,
            n,
            k,
            a_buf,
            b_buf,
            c_buf,
            ..
        } if emit::uses_tops(spec) => tops_body(spec, [*m, *n, *k], [*a_buf, *b_buf, *c_buf]),
        Pattern::Gemm { .. } => gemm::gemm_simd(spec, &spec.pattern),
        Pattern::CsrAccum { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::csr_spec(&tg, spec))
                .unwrap_or_else(|| dense::csr(spec, &spec.pattern))
        }
        Pattern::RaggedGemm { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::ragged_spec(&tg, spec))
                .unwrap_or_else(|| ragged::ragged_gemm(spec, &spec.pattern))
        }
        Pattern::AxisReduce { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::axis_spec(&tg, spec))
                .unwrap_or_else(|| dense::axis_reduce(spec, &spec.pattern))
        }
        Pattern::TopK { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::topk_spec(&tg, spec))
                .unwrap_or_else(|| dense::topk(spec, &spec.pattern))
        }
        Pattern::SegmentReduce { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::seg_spec(&tg, spec))
                .unwrap_or_else(|| dense::segment_reduce(spec, &spec.pattern))
        }
        Pattern::Scan { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::scan_spec(&tg, spec))
                .unwrap_or_else(|| dense::scan(spec, &spec.pattern))
        }
        _ => return None,
    })
}

fn body(spec: &KernelSpec) -> String {
    let mut s = emit::arg_struct(spec);
    if let Some(code) = body_special(spec) {
        s.push_str(&code);
        return s;
    }
    if let Some(code) = body_dense(spec) {
        s.push_str(&code);
        return s;
    }
    s.push_str(&match &spec.pattern {
        Pattern::FlashAttn { .. } => {
            if let Ok(Some(tg)) =
                ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
            {
                tile_ops::flash_spec(&tg, spec)
            } else {
                String::new()
            }
        }
        Pattern::BlockSparseAttn { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::sparse_spec(&tg, spec))
                .unwrap_or_else(|| attn::sparse_attn(spec, &spec.pattern))
        }
        Pattern::SparseAttnPull { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::spull_spec(&tg, spec))
                .unwrap_or_else(|| attn::sparse_pull(spec, &spec.pattern))
        }
        Pattern::SmallSpd { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::spd_spec(&tg, spec))
                .unwrap_or_else(|| special::small_spd(spec, &spec.pattern))
        }
        Pattern::Sink4 { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::sink_spec(&tg, spec))
                .unwrap_or_else(|| special::sink4(spec, &spec.pattern))
        }
        Pattern::MhcUpd { .. } => {
            ::tiles::tile::lower_opt(spec, &[], ::tiles::tile::TileTarget::metal_apple())
                .ok()
                .flatten()
                .and_then(|tg| tile_ops::mhc_spec(&tg, spec))
                .unwrap_or_else(|| special::mhcupd(spec, &spec.pattern))
        }
        _ => unreachable!(),
    });
    s
}

/// Renders one kernel as a complete Metal 4 source (entry point `spec.name`).
pub fn emit_metal(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let head = if emit::uses_tops(spec) {
        emit::HEAD_TOPS
    } else if emit::uses_simd(spec) {
        emit::HEAD_SIMD
    } else {
        emit::HEAD
    };
    let mut s = format!("{head}\n");
    if matches!(spec.pattern, Pattern::Gemm { .. }) {
        s.push_str(emit::SNAKE);
        s.push('\n');
    }
    s.push_str(&body(spec));
    Ok(s)
}

/// Renders every kernel of a program into one translation unit.
pub fn emit_program(prog: &Program) -> Result<String, String> {
    for k in &prog.kernels {
        k.validate()?;
    }
    let head = if prog.kernels.iter().any(emit::uses_tops) {
        emit::HEAD_TOPS
    } else if prog.kernels.iter().any(emit::uses_simd) {
        emit::HEAD_SIMD
    } else {
        emit::HEAD
    };
    let mut s = format!("{head}\n");
    if prog
        .kernels
        .iter()
        .any(|k| matches!(k.pattern, Pattern::Gemm { .. }))
    {
        s.push_str(emit::SNAKE);
        s.push('\n');
    }
    for k in &prog.kernels {
        s.push_str(&body(k));
        s.push('\n');
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::emit::{arg_struct, signature_ex};
    use super::*;
    use crate::uop::{
        Access, BinOp, BufParam, DType, Dim, Expr, ReduceOp, ScalarParam, Shape, TileSchedule,
    };
    fn testspec() -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m"],
            bufs: vec![BufParam {
                name: "a",
                dtype: DType::F32,
                shape: Shape::Vec(Dim::Sym("m")),
                access: Access::Read,
            }],
            scalars: vec![ScalarParam {
                name: "s",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("m"),
                stores: vec![],
            },
        }
    }

    #[test]
    fn argstruct_golden() {
        assert_eq!(
            arg_struct(&testspec()),
            "struct kArg {\n    uint m;\n    float s;\n};\n\n"
        );
    }

    #[test]
    fn signature_golden() {
        assert_eq!(
            signature_ex(&testspec(), &[], &[]),
            "kernel void k(\n    device const float* b_a [[buffer(0)]],\n    constant kArg& arg [[buffer(1)]]\n) {\n"
        );
    }

    fn fnv(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn mapspec(vec_width: u32) -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "a",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Read,
                },
                BufParam {
                    name: "b",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule {
                vec_width,
                ..TileSchedule::default()
            },
            pattern: Pattern::Map {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("n"),
                stores: vec![(
                    1,
                    Expr::Bin(
                        BinOp::Add,
                        alloc::boxed::Box::new(Expr::Load(0, alloc::boxed::Box::new(Expr::Idx))),
                        alloc::boxed::Box::new(Expr::Row),
                    ),
                )],
            },
        }
    }

    #[test]
    fn scalar_golden() {
        assert_eq!(
            fnv(emit_metal(&mapspec(1)).unwrap().as_bytes()),
            394_125_437_764_342_611
        );
    }

    #[test]
    fn vector_golden() {
        assert_eq!(
            fnv(emit_metal(&mapspec(4)).unwrap().as_bytes()),
            2_640_395_605_500_896_679
        );
    }

    fn reducespec(op: ReduceOp) -> KernelSpec {
        KernelSpec {
            name: "k",
            dims: vec!["m", "n"],
            bufs: vec![
                BufParam {
                    name: "a",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                    access: Access::Read,
                },
                BufParam {
                    name: "colout",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("n")),
                    access: Access::Write,
                },
                BufParam {
                    name: "rowout",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
                BufParam {
                    name: "main",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::RowReduce {
                rows: Dim::Sym("m"),
                cols: Dim::Sym("n"),
                op,
                map_in: Expr::Load(0, alloc::boxed::Box::new(Expr::Idx)),
                out_buf: 3,
                post: vec![(1, Expr::RedVal), (2, Expr::RedVal)],
            },
        }
    }

    #[test]
    fn sum_golden() {
        assert_eq!(
            fnv(emit_metal(&reducespec(ReduceOp::Sum)).unwrap().as_bytes()),
            16_005_434_108_975_832_998
        );
    }

    #[test]
    fn max_golden() {
        assert_eq!(
            fnv(emit_metal(&reducespec(ReduceOp::Max)).unwrap().as_bytes()),
            6_469_260_839_596_627_582
        );
    }

    #[test]
    fn segment_emit() {
        use crate::ops;
        let src = emit_metal(&ops::segment_reduce(ReduceOp::Sum)).unwrap();
        assert!(src.contains("kernel void segment_sum"));
        assert!(src.contains("b_off[seg]"));
        assert!(src.contains("b_off[seg + 1u]"));
        assert!(src.contains("b_out[seg] ="));
    }

    #[test]
    fn var_emit() {
        use crate::ops;
        // Var-encoded canonical specs must render dims as arg.<name>
        // fields (arg_struct names fields after spec.dims), never the
        // bare arg_var<i> spelling Dim::expr() produces without dims.
        let src = emit_metal(&ops::axpby()).expect("axpby emit");
        assert!(
            !src.contains("arg_var"),
            "Var dims leaked arg_var spellings"
        );
        assert!(src.contains("arg.m"), "axpby arg.m missing");
    }

    #[test]
    fn scan_emit() {
        use crate::ops;
        let src = emit_metal(&ops::scan_lin()).unwrap();
        assert!(src.contains("kernel void scan_lin"));
        assert!(src.contains("uint steps = arg.steps;"));
        assert!(src.contains("uint lane = arg.lane;"));
        assert!(src.contains("b_a[at]"));
        assert!(src.contains("b_b[at]"));
        assert!(src.contains("b_h0[ulong(row) * lane + l]"));
        assert!(src.contains("b_out[at] ="));
    }

    #[test]
    fn test_u32exact() {
        let big = 16_777_217u32;
        let cond = Expr::sub(Expr::Row, Expr::ConstF32(0.5));
        let sel_u32 = Expr::sel(cond.clone(), Expr::load(0, Expr::Idx), Expr::ConstU32(big));
        let let_u32 = Expr::let_in(
            0,
            Expr::load(0, Expr::Idx),
            Expr::add(Expr::Var(0), Expr::mul(Expr::Var(0), Expr::ConstU32(big))),
        );
        let idx_sel = Expr::sel(cond, Expr::load(0, Expr::Idx), Expr::ConstU32(big));
        let spec = KernelSpec {
            name: "u32_exact",
            dims: vec!["m"],
            bufs: vec![
                BufParam {
                    name: "ids",
                    dtype: DType::U32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Read,
                },
                BufParam {
                    name: "out_sel",
                    dtype: DType::U32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
                BufParam {
                    name: "out_let",
                    dtype: DType::U32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
                BufParam {
                    name: "out_idx",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Write,
                },
                BufParam {
                    name: "vals",
                    dtype: DType::F32,
                    shape: Shape::Vec(Dim::Sym("m")),
                    access: Access::Read,
                },
            ],
            scalars: vec![],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Sym("m"),
                cols: Dim::Lit(1),
                stores: vec![(1, sel_u32), (2, let_u32), (3, Expr::load(4, idx_sel))],
            },
        };
        let src = emit_metal(&spec).expect("u32_exact emit");
        assert!(
            src.contains("const uint st_0 ="),
            "missing uint st_0:\n{src}"
        );
        assert!(
            src.contains("16777217u"),
            "missing exact u32 literal:\n{src}"
        );
        assert!(
            src.contains("const uint _v0 = b_ids["),
            "let bound as float:\n{src}"
        );
        assert!(
            src.contains("16777217ul"),
            "fallback idx truncated via float:\n{src}"
        );
        assert!(
            !src.contains("16777217.0f"),
            "u32 literal rounded via float:\n{src}"
        );
        assert!(
            !src.contains("ulong(uint("),
            "select idx cast through float:\n{src}"
        );
    }
}
