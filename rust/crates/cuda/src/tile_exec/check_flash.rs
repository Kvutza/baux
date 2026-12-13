use baux_ir::ops;
use baux_ir::uop::{Access, AttnMask, BufParam, DType, Dim, Shape, TileSchedule};

use super::bits::fill_vec;
use super::parity_ctx::ParityCtx;
use crate::capture::CudaResult;

struct FlashBufs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    do_in: Vec<f32>,
    k_exp: Vec<f32>,
    v_exp: Vec<f32>,
    dummy_sel: Vec<u32>,
    heads: u32,
    kv_heads: u32,
    sq: u32,
    sk: u32,
    hd: u32,
    scale: f32,
}

fn expand_kv(src: &[f32], heads: u32, kv_heads: u32, sk: u32, hd: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity((heads * sk * hd) as usize);
    let stride = (sk * hd) as usize;
    for h in 0..heads as usize {
        let kvh = (h * kv_heads as usize) / heads as usize;
        out.extend_from_slice(&src[kvh * stride..(kvh + 1) * stride]);
    }
    out
}

fn flash_row(
    f: &FlashBufs,
    h: usize,
    kvh: usize,
    qi: usize,
    keys: &[usize],
    scale_log2: f64,
) -> (f32, f32) {
    let (sq, sk, hd) = (f.sq as usize, f.sk as usize, f.hd as usize);
    let q_off = (h * sq + qi) * hd;
    let sc: Vec<f64> = keys
        .iter()
        .map(|&j| {
            let k_off = (kvh * sk + j) * hd;
            (0..hd)
                .map(|d| f64::from(f.q[q_off + d]) * f64::from(f.k[k_off + d]))
                .sum::<f64>()
                * scale_log2
        })
        .collect();
    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let l: f64 = if mx.is_finite() {
        sc.iter().map(|s| (s - mx).exp2()).sum()
    } else {
        0.0
    };
    let lse = if l > 0.0 { (mx + l.log2()) as f32 } else { 0.0 };
    let mut acc = vec![0.0f64; hd];
    if l > 0.0 {
        for (idx, &j) in keys.iter().enumerate() {
            let p = (sc[idx] - mx).exp2() / l;
            let v_off = (kvh * sk + j) * hd;
            for d in 0..hd {
                acc[d] += p * f64::from(f.v[v_off + d]);
            }
        }
    }
    let dot = (0..hd)
        .map(|d| acc[d] * f64::from(f.do_in[q_off + d]))
        .sum::<f64>() as f32;
    (lse, dot)
}

fn flash_ref(f: &FlashBufs, mask: AttnMask, c0: u32) -> (Vec<f32>, Vec<f32>) {
    let (heads, kv_heads, sq, sk) = (
        f.heads as usize,
        f.kv_heads as usize,
        f.sq as usize,
        f.sk as usize,
    );
    let mut lse = vec![0.0f32; heads * sq];
    let mut d_dot = vec![0.0f32; heads * sq];
    let scale_log2 = f64::from(f.scale) * std::f64::consts::LOG2_E;
    for h in 0..heads {
        let kvh = (h * kv_heads) / heads;
        for qi in 0..sq {
            let qa = qi as isize + sk as isize - sq as isize;
            let ok: Vec<usize> = (0..sk)
                .filter(|&j| !mask.masked() || (qa >= 0 && mask.visible(c0, qa as u32, j as u32)))
                .collect();
            let (l_val, d_val) = flash_row(f, h, kvh, qi, &ok, scale_log2);
            lse[h * sq + qi] = l_val;
            d_dot[h * sq + qi] = d_val;
        }
    }
    (lse, d_dot)
}

fn check_fcase(
    p: &mut ParityCtx<'_>,
    f: &FlashBufs,
    def: TileSchedule,
    causal: bool,
) -> CudaResult<(Vec<f32>, Vec<f32>)> {
    let flse = ops::flash_lse(causal, def);
    p.check_spec(
        &flse,
        &[
            ("heads", f.heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
        ],
        &[f.scale],
        &[
            f.q.clone(),
            f.k_exp.clone(),
            f.v_exp.clone(),
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.heads * f.sq) as usize],
        ],
        5e-2,
    )?;
    let mask = if causal {
        AttnMask::Causal
    } else {
        AttnMask::None
    };
    let (lse, d_dot) = flash_ref(f, mask, 0);
    p.check_spec(
        &ops::flash_dot(),
        &[("ht", f.heads * f.sq), ("hd", f.hd)],
        &[],
        &[
            f.q.clone(),
            f.do_in.clone(),
            vec![0.0; (f.heads * f.sq) as usize],
        ],
        1e-4,
    )?;
    let mut u32_fp = vec![vec![]; 10];
    u32_fp[4] = f.dummy_sel.clone();
    p.check_u32(
        &ops::flash_pull(causal, def),
        &[
            ("heads", f.heads),
            ("kv_heads", f.kv_heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
            ("block_size", 16),
            ("sel_k", 1),
        ],
        &[f.scale],
        &[
            f.q.clone(),
            f.k.clone(),
            f.v.clone(),
            f.do_in.clone(),
            vec![],
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            lse.clone(),
            d_dot.clone(),
        ],
        &u32_fp,
        5e-2,
    )?;
    Ok((lse, d_dot))
}

fn check_fbf16(
    p: &mut ParityCtx<'_>,
    f: FlashBufs,
    def: TileSchedule,
    lse_true: Vec<f32>,
    dot_true: Vec<f32>,
) -> CudaResult<()> {
    let mut fdot_bf = ops::flash_dot();
    fdot_bf.bufs[0].dtype = DType::Bf16;
    fdot_bf.bufs[1].dtype = DType::Bf16;
    p.check_spec(
        &fdot_bf,
        &[("ht", f.heads * f.sq), ("hd", f.hd)],
        &[],
        &[
            f.q.clone(),
            f.do_in.clone(),
            vec![0.0; (f.heads * f.sq) as usize],
        ],
        1e-2,
    )?;
    let mut flse_bf = ops::flash_lse(true, def);
    for idx in [0usize, 1, 2, 3] {
        flse_bf.bufs[idx].dtype = DType::Bf16;
    }
    p.check_spec(
        &flse_bf,
        &[
            ("heads", f.heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
        ],
        &[f.scale],
        &[
            f.q.clone(),
            f.k_exp,
            f.v_exp,
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.heads * f.sq) as usize],
        ],
        8e-2,
    )?;
    let mut fp_bf = ops::flash_pull(true, def);
    for idx in [0usize, 1, 2, 3, 5, 6, 7] {
        fp_bf.bufs[idx].dtype = DType::Bf16;
    }
    let mut u32_fp = vec![vec![]; 10];
    u32_fp[4] = f.dummy_sel;
    p.check_u32(
        &fp_bf,
        &[
            ("heads", f.heads),
            ("kv_heads", f.kv_heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
            ("block_size", 16),
            ("sel_k", 1),
        ],
        &[f.scale],
        &[
            f.q,
            f.k,
            f.v,
            f.do_in,
            vec![],
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            lse_true,
            dot_true,
        ],
        &u32_fp,
        8e-2,
    )
}

fn check_canvas(p: &mut ParityCtx<'_>, f: &FlashBufs, def: TileSchedule) -> CudaResult<()> {
    let c0 = 44u32;
    let mut flse_c = ops::flash_canvas(def);
    flse_c.name = "flash_lse_canvas";
    flse_c.bufs.push(BufParam {
        name: "lse",
        dtype: DType::F32,
        shape: Shape::Mat(Dim::Var(0), Dim::Var(1)),
        access: Access::Write,
    });
    p.check_spec(
        &flse_c,
        &[
            ("heads", f.heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
            ("canvas0", c0),
        ],
        &[f.scale],
        &[
            f.q.clone(),
            f.k_exp.clone(),
            f.v_exp.clone(),
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.heads * f.sq) as usize],
        ],
        5e-2,
    )?;
    let (lse, d_dot) = flash_ref(f, AttnMask::Canvas, c0);
    let mut u32_fp = vec![vec![]; 10];
    u32_fp[4] = f.dummy_sel.clone();
    p.check_u32(
        &ops::canvas_pull(def),
        &[
            ("heads", f.heads),
            ("kv_heads", f.kv_heads),
            ("seq_q", f.sq),
            ("seq_kv", f.sk),
            ("head_dim", f.hd),
            ("block_size", 16),
            ("sel_k", 1),
            ("canvas0", c0),
        ],
        &[f.scale],
        &[
            f.q.clone(),
            f.k.clone(),
            f.v.clone(),
            f.do_in.clone(),
            vec![],
            vec![0.0; (f.heads * f.sq * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            vec![0.0; (f.kv_heads * f.sk * f.hd) as usize],
            lse,
            d_dot,
        ],
        &u32_fp,
        5e-2,
    )
}

pub(super) fn check_flash(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let def = TileSchedule::default();
    let (heads, kv_heads, sq, sk, hd) = (6u32, 2u32, 40u32, 56u32, 64u32);
    let k = fill_vec((kv_heads * sk * hd) as usize, 972, 0.35);
    let v = fill_vec((kv_heads * sk * hd) as usize, 973, 0.35);
    let f = FlashBufs {
        q: fill_vec((heads * sq * hd) as usize, 971, 0.35),
        k_exp: expand_kv(&k, heads, kv_heads, sk, hd),
        v_exp: expand_kv(&v, heads, kv_heads, sk, hd),
        k,
        v,
        do_in: fill_vec((heads * sq * hd) as usize, 974, 0.35),
        dummy_sel: vec![0u32; sq as usize],
        heads,
        kv_heads,
        sq,
        sk,
        hd,
        scale: 1.0f32 / (hd as f32).sqrt(),
    };
    check_canvas(p, &f, def)?;
    let _ = check_fcase(p, &f, def, false)?;
    let (lse_true, dot_true) = check_fcase(p, &f, def, true)?;
    check_fbf16(p, f, def, lse_true, dot_true)
}
