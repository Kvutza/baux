use crate::lower::emit::make_view;
use ::executor::target::{CTRL_ACC, CTRL_LEN, State, Target};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::YarnConfig;
use semantics::real::Real;
use semantics::real::simd4::FloatQuad as f32x4;

/// Gathers `rows` token columns from transposed persistent cache
/// `table: Mat(width, vocab)` (`[kvh * hd, context]`) into token-major
/// `out: Mat(rows, width)` (`[chunk_rows, kvh * hd]`) using exact 64-bit
/// integer indexing across CPU, Metal 4, and CUDA TileIR.
#[must_use]
pub fn col_gather() -> KernelSpec {
    let (rows, width, vocab) = (Dim::Sym("rows"), Dim::Sym("width"), Dim::Sym("vocab"));
    let tok = Expr::load(1, Expr::Row);
    let idx = Expr::fma(Expr::Col, Expr::dim(vocab), tok);
    KernelSpec {
        name: "col_gather",
        dims: vec!["rows", "width", "vocab"],
        bufs: vec![
            buf("table", DType::F32, Shape::Mat(width, vocab), Access::Read),
            buf("ids", DType::U32, Shape::Vec(rows), Access::Read),
            buf("out", DType::F32, Shape::Mat(rows, width), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: width,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}

/// Extracts past-window credits `dk_past: [t, kvh * hd]` (`0..t` per KV head)
/// from `dk_win: [kvh * 2 * t, hd]` for zero-atomic `ops::lbl_accum` scatter
/// into persistent `(dk_cache, dv_cache)`.
#[must_use]
pub fn dkv_past() -> KernelSpec {
    let (t, kw, wkvt, wseq, hd) = (
        Dim::Sym("t"),
        Dim::Sym("kw"),
        Dim::Sym("wkvt"),
        Dim::Sym("wseq"),
        Dim::Sym("hd"),
    );
    let kh = Expr::load(1, Expr::Col);
    let cd = Expr::load(2, Expr::Col);
    let w_row = Expr::fma(kh, Expr::dim(wseq), Expr::Row);
    let w_idx = Expr::fma(w_row, Expr::dim(hd), cd);
    KernelSpec {
        name: "dkv_past",
        dims: vec!["t", "kw", "wkvt", "wseq", "hd"],
        bufs: vec![
            buf("dk_win", DType::F32, Shape::Mat(wkvt, hd), Access::Read),
            buf("kw_h", DType::U32, Shape::Vec(kw), Access::Read),
            buf("kw_d", DType::U32, Shape::Vec(kw), Access::Read),
            buf("dk_past", DType::F32, Shape::Mat(t, kw), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: kw,
            stores: vec![(3, Expr::load(0, w_idx))],
        },
    }
}

/// Scales a persistent gradient accumulator `dst = ctrl[CTRL_ACC] * dst` prior
/// to sparse `ops::lbl_accum` scatter across streaming chunks.
#[must_use]
pub fn scale_mat() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let af = Expr::load(1, Expr::ConstU32(CTRL_ACC as u32));
    KernelSpec {
        name: "scale_mat",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::mul(af, Expr::mat(0)))],
        },
    }
}

#[inline(always)]
fn gemm_fixed<const N: usize>(
    q0: &[f32; N],
    q1: &[f32; N],
    q2: &[f32; N],
    q3: &[f32; N],
    kp: &[[[f32; 4]; 4]; N],
) -> [[f32x4; 4]; 4] {
    let mut acc = [[f32x4::splat(0.0); 4]; 4];
    for d in 0..N {
        let vk = [
            f32x4::from_array(kp[d][0]),
            f32x4::from_array(kp[d][1]),
            f32x4::from_array(kp[d][2]),
            f32x4::from_array(kp[d][3]),
        ];
        let qs = [
            f32x4::splat(q0[d]),
            f32x4::splat(q1[d]),
            f32x4::splat(q2[d]),
            f32x4::splat(q3[d]),
        ];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] = qs[r].mul_add(vk[c], acc[r][c]);
            }
        }
    }
    acc
}

#[inline(always)]
fn gemm_gen(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    kp: &[[[f32; 4]; 4]],
) -> [[f32x4; 4]; 4] {
    let n = kp.len();
    let (q0, q1, q2, q3) = (&q0[..n], &q1[..n], &q2[..n], &q3[..n]);
    let mut acc = [[f32x4::splat(0.0); 4]; 4];
    for d in 0..n {
        let vk = [
            f32x4::from_array(kp[d][0]),
            f32x4::from_array(kp[d][1]),
            f32x4::from_array(kp[d][2]),
            f32x4::from_array(kp[d][3]),
        ];
        let qs = [
            f32x4::splat(q0[d]),
            f32x4::splat(q1[d]),
            f32x4::splat(q2[d]),
            f32x4::splat(q3[d]),
        ];
        for r in 0..4 {
            for c in 0..4 {
                acc[r][c] = qs[r].mul_add(vk[c], acc[r][c]);
            }
        }
    }
    acc
}

/// Zero-bounds-check 4-query x 16-column FMA microkernel (`16` `f32x4`
/// accumulators = 64 dot products per tile, 0 horizontal reductions),
/// specialized for canonical `hd = 64` and `2 * hd = 128`.
#[inline(always)]
pub fn gemm_quad(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    kp: &[[[f32; 4]; 4]],
) -> [[f32x4; 4]; 4] {
    match kp.len() {
        64 => gemm_fixed::<64>(
            q0.try_into().unwrap(),
            q1.try_into().unwrap(),
            q2.try_into().unwrap(),
            q3.try_into().unwrap(),
            kp.try_into().unwrap(),
        ),
        128 => gemm_fixed::<128>(
            q0.try_into().unwrap(),
            q1.try_into().unwrap(),
            q2.try_into().unwrap(),
            q3.try_into().unwrap(),
            kp.try_into().unwrap(),
        ),
        _ => gemm_gen(q0, q1, q2, q3, kp),
    }
}

/// Extracts `q: [qh * t, hd]` (`BatchedMat(qh, t, hd)`) with exact YaRN rotary
/// embeddings from fused `qkv: [t, qc]`.
#[must_use]
pub fn q_split() -> KernelSpec {
    let (ht, t, qc, hd) = (
        Dim::Sym("ht"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("hd"),
    );
    let h_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let pc = Expr::load(3, Expr::Col);
    let sgn = Expr::load(4, Expr::Col);
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let cs = Expr::load(5, r_idx.clone());
    let sn = Expr::load(6, r_idx);
    let q_off = Expr::fma(t_i, Expr::dim(qc), Expr::mul(h_i, Expr::dim(hd)));
    let qx = Expr::load(0, Expr::add(q_off.clone(), Expr::Col));
    let qp = Expr::load(0, Expr::add(q_off, pc));
    let q_rot = Expr::fma(qx, cs, Expr::mul(sgn, Expr::mul(qp, sn)));
    KernelSpec {
        name: "q_split",
        dims: vec!["ht", "t", "qc", "hd"],
        bufs: vec![
            buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("q", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(7, q_rot)],
        },
    }
}

/// Persistent SSA handles for YaRN RoPE and PISA block-sparse index tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PisaSlots {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub sel_k: u32,
    pub q_blocks: u32,
    pub kv_blocks: u32,
    pub ht_h: ValId,
    pub ht_t: ValId,
    pub kv_h: ValId,
    pub kv_t: ValId,
    pub pair_c: ValId,
    pub pair_s: ValId,
    pub rcos: ValId,
    pub rsin: ValId,
    pub d_h: ValId,
    pub d_c: ValId,
    pub ckind: ValId,
    pub chead: ValId,
    pub cdim: ValId,
    pub cpair: ValId,
    pub cisgn: ValId,
    pub sel: ValId,
    pub cnt: ValId,
    pub rev_off: ValId,
    pub rev_q: ValId,
    pub q_route: Option<ValId>,
    pub k_route: Option<ValId>,
}

fn alloc_rope(
    b: PlanBuilder,
    seq: u32,
    qh: u32,
    kvh: u32,
    hd: u32,
) -> Result<(PlanBuilder, [ValId; 8]), String> {
    let v_ht = make_view(&[u64::from(qh.saturating_mul(seq))], "ps_ht")?;
    let v_kvt = make_view(&[u64::from(kvh.saturating_mul(seq))], "ps_kvt")?;
    let v_hd = make_view(&[u64::from(hd)], "ps_hd")?;
    let v_thd = make_view(&[u64::from(seq), u64::from(hd)], "ps_thd")?;
    let (b, ht_h) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_t) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, kv_h) = b.persistent(BlockLayout::f32(), v_kvt, Sharding::Replicated);
    let (b, kv_t) = b.persistent(BlockLayout::f32(), v_kvt, Sharding::Replicated);
    let (b, pair_c) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, pair_s) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, rcos) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, rsin) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    Ok((b, [ht_h, ht_t, kv_h, kv_t, pair_c, pair_s, rcos, rsin]))
}

fn alloc_cols(b: PlanBuilder, width: u32, qc: u32) -> Result<(PlanBuilder, [ValId; 7]), String> {
    let v_d = make_view(&[u64::from(width)], "ps_d")?;
    let v_qc = make_view(&[u64::from(qc)], "ps_qc")?;
    let (b, d_h) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, d_c) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, ckind) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, chead) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cdim) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cpair) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cisgn) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    Ok((b, [d_h, d_c, ckind, chead, cdim, cpair, cisgn]))
}

fn alloc_sel(
    b: PlanBuilder,
    q_blocks: u32,
    kv_blocks: u32,
    sel_k: u32,
) -> Result<(PlanBuilder, [ValId; 4]), String> {
    let v_sel = make_view(&[u64::from(q_blocks), u64::from(sel_k)], "ps_sel")?;
    let v_cnt = make_view(&[u64::from(q_blocks)], "ps_cnt")?;
    let v_roff = make_view(&[u64::from(kv_blocks) + 1], "ps_roff")?;
    let v_rq = make_view(&[u64::from(q_blocks) * u64::from(sel_k)], "ps_rq")?;
    let (b, sel) = b.persistent(BlockLayout::f32(), v_sel, Sharding::Replicated);
    let (b, cnt) = b.persistent(BlockLayout::f32(), v_cnt, Sharding::Replicated);
    let (b, rev_off) = b.persistent(BlockLayout::f32(), v_roff, Sharding::Replicated);
    let (b, rev_q) = b.persistent(BlockLayout::f32(), v_rq, Sharding::Replicated);
    Ok((b, [sel, cnt, rev_off, rev_q]))
}

#[allow(clippy::too_many_arguments)]
pub fn alloc_pisa(
    b: PlanBuilder,
    seq: u32,
    width: u32,
    qh: u32,
    kvh: u32,
    hd: u32,
    bs: u32,
    sel_k: u32,
    kv_mult: u32,
    raw: bool,
) -> Result<(PlanBuilder, PisaSlots), String> {
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let q_blocks = seq.div_ceil(bs.max(1)).max(1);
    let kv_blocks = q_blocks.saturating_mul(kv_mult.max(1));
    let (b, rp) = alloc_rope(b, seq, qh, kvh, hd)?;
    let (b, cl) = alloc_cols(b, width, qc)?;
    let (b, sl) = alloc_sel(b, q_blocks, kv_blocks, sel_k)?;
    let (b, q_route, k_route) = if raw {
        let v_q = make_view(&[u64::from(qh * seq), u64::from(hd)], "ps_qraw")?;
        let v_k = make_view(&[u64::from(kvh * seq), u64::from(hd)], "ps_kraw")?;
        let (b, qr) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
        let (b, kr) = b.persistent(BlockLayout::f32(), v_k, Sharding::Replicated);
        (b, Some(qr), Some(kr))
    } else {
        (b, None, None)
    };
    Ok((
        b,
        PisaSlots {
            q_heads: qh,
            kv_heads: kvh,
            head_dim: hd,
            block_size: bs,
            sel_k,
            q_blocks,
            kv_blocks,
            ht_h: rp[0],
            ht_t: rp[1],
            kv_h: rp[2],
            kv_t: rp[3],
            pair_c: rp[4],
            pair_s: rp[5],
            rcos: rp[6],
            rsin: rp[7],
            d_h: cl[0],
            d_c: cl[1],
            ckind: cl[2],
            chead: cl[3],
            cdim: cl[4],
            cpair: cl[5],
            cisgn: cl[6],
            sel: sl[0],
            cnt: sl[1],
            rev_off: sl[2],
            rev_q: sl[3],
            q_route,
            k_route,
        },
    ))
}

/// Writes YaRN (`[PQP+24]`) rotary cos/sin tables for token offsets
/// `[pos_base .. pos_base + seq)`.
pub fn write_yarn<T: Target>(
    st: &mut State<T>,
    rcos_id: ValId,
    rsin_id: ValId,
    yarn: YarnConfig,
    seq: u32,
    hd: u32,
    pos_base: u32,
) -> Result<(), T::Err> {
    let mut rcos = Vec::with_capacity((seq * hd) as usize);
    let mut rsin = Vec::with_capacity((seq * hd) as usize);
    for ti in 0..seq {
        let pos = f64::from(pos_base.saturating_add(ti));
        for c_i in 0..hd {
            let inv_f = yarn.inv_freq(c_i / 2, hd);
            let ang = pos * inv_f;
            rcos.push(Real::cos(ang) as f32);
            rsin.push(Real::sin(ang) as f32);
        }
    }
    st.write_f32(rcos_id, &rcos)?;
    st.write_f32(rsin_id, &rsin)
}

fn write_heads<T: Target>(
    st: &mut State<T>,
    h_id: ValId,
    t_id: ValId,
    heads: u32,
    seq: u32,
) -> Result<(), T::Err> {
    let mut hv = Vec::with_capacity((heads * seq) as usize);
    let mut tv = Vec::with_capacity((heads * seq) as usize);
    for h in 0..heads {
        for ti in 0..seq {
            hv.push(h);
            tv.push(ti);
        }
    }
    st.write_u32(h_id, &hv)?;
    st.write_u32(t_id, &tv)
}

fn write_cols<T: Target>(
    st: &mut State<T>,
    ps: PisaSlots,
    pair_c: &[u32],
    pair_s: &[f32],
) -> Result<(), T::Err> {
    let (qh, kvh, hd) = (ps.q_heads, ps.kv_heads, ps.head_dim);
    let qc = ((qh + 2 * kvh) * hd) as usize;
    let (mut ckind, mut chead, mut cdim, mut cpair, mut cisgn) = (
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
        Vec::with_capacity(qc),
    );
    for h in 0..qh {
        for c_i in 0..hd {
            ckind.push(0);
            chead.push(h);
            cdim.push(c_i);
            cpair.push(pair_c[c_i as usize]);
            cisgn.push(-pair_s[c_i as usize]);
        }
    }
    for kind in 1..=2u32 {
        for kh in 0..kvh {
            for c_i in 0..hd {
                ckind.push(kind);
                chead.push(kh);
                cdim.push(c_i);
                cpair.push(pair_c[c_i as usize]);
                cisgn.push(-pair_s[c_i as usize]);
            }
        }
    }
    st.write_u32(ps.ckind, &ckind)?;
    st.write_u32(ps.chead, &chead)?;
    st.write_u32(ps.cdim, &cdim)?;
    st.write_u32(ps.cpair, &cpair)?;
    st.write_f32(ps.cisgn, &cisgn)
}

pub fn write_pisa<T: Target>(
    st: &mut State<T>,
    ps: PisaSlots,
    seq: u32,
    width: u32,
    yarn: YarnConfig,
) -> Result<(), T::Err> {
    let hd = ps.head_dim;
    write_heads(st, ps.ht_h, ps.ht_t, ps.q_heads, seq)?;
    write_heads(st, ps.kv_h, ps.kv_t, ps.kv_heads, seq)?;
    let pair_c: Vec<u32> = (0..hd)
        .map(|c| {
            if c % 2 == 0 {
                (c + 1).min(hd - 1)
            } else {
                c - 1
            }
        })
        .collect();
    let pair_s: Vec<f32> = (0..hd)
        .map(|c| if c % 2 == 0 { -1.0f32 } else { 1.0f32 })
        .collect();
    let d_h: Vec<u32> = (0..width).map(|c| c / hd.max(1)).collect();
    let d_c: Vec<u32> = (0..width).map(|c| c % hd.max(1)).collect();
    st.write_u32(ps.pair_c, &pair_c)?;
    st.write_f32(ps.pair_s, &pair_s)?;
    st.write_u32(ps.d_h, &d_h)?;
    st.write_u32(ps.d_c, &d_c)?;
    write_cols(st, ps, &pair_c, &pair_s)?;
    write_yarn(st, ps.rcos, ps.rsin, yarn, seq, hd, 0)
}
