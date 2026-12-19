use ::cpu::cpu;
use ::ops::ops;
use ::uop::uop::{DType, TileSchedule};

use super::bits::fill_vec;
use super::parity_ctx::ParityCtx;
use crate::capture::CudaResult;

fn check_lbl(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (width, vocab, nrows) = (64u32, 48u32, 20u32);
    let uniq = vec![3u32, 17, 5, 47, 0, 22, 31];
    let cnt = vec![3u32, 0, 5, 1, 4, 2, 6];
    let slots = uniq.len() as u32;
    let off: Vec<u32> = cnt
        .iter()
        .scan(0u32, |acc, &c| {
            let cur = *acc;
            *acc += c;
            Some(cur)
        })
        .collect();
    let total: u32 = cnt.iter().sum();
    let rows: Vec<u32> = (0..total).map(|i| (i * 7 + 3) % nrows).collect();
    let dst0 = fill_vec((width * vocab) as usize, 941, 0.5);
    let src = fill_vec((nrows * width) as usize, 942, 0.5);
    let env = [
        ("width", width),
        ("vocab", vocab),
        ("slots", slots),
        ("tokens", nrows),
        ("pairs", total),
    ];
    let u32s = vec![vec![], uniq, vec![], off, cnt, rows];
    p.check_u32(
        &ops::lbl_accum(),
        &env,
        &[-0.25],
        &[dst0, vec![], src, vec![], vec![], vec![]],
        &u32s,
        1e-4,
    )
}

fn check_ragged(p: &mut ParityCtx<'_>, def: TileSchedule) -> CudaResult<()> {
    let (experts, rows, n, k) = (5u32, 48u32, 40u32, 32u32);
    let off = vec![0u32, 17, 50, 50, 53, 89];
    let tokens = *off.last().unwrap_or(&0);
    let tok: Vec<u32> = (0..tokens).map(|idx| (idx * 7 + 3) % rows).collect();
    let a = fill_vec((rows * k) as usize, 951, 0.4);
    let b = fill_vec((experts * k * n) as usize, 952, 0.4);
    let c0 = fill_vec((tokens * n) as usize, 953, 0.4);
    let env = [
        ("experts", experts),
        ("experts_p1", experts + 1),
        ("rows", rows),
        ("tokens", tokens),
        ("n", n),
        ("k", k),
    ];
    let u32s = vec![vec![], vec![], vec![], off, tok];
    for (tb, accum) in [(false, false), (true, false), (true, true)] {
        p.check_u32(
            &ops::ragged_gemm(tb, accum, def),
            &env,
            &[0.8],
            &[a.clone(), b.clone(), c0.clone(), vec![], vec![]],
            &u32s,
            5e-2,
        )?;
    }
    Ok(())
}

struct SparseBufs {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    do_in: Vec<f32>,
    env: [(&'static str, u32); 8],
    heads: u32,
    kv_heads: u32,
    sq: u32,
    sk: u32,
    hd: u32,
    scale: f32,
}

fn check_sbf16(
    p: &mut ParityCtx<'_>,
    s: &SparseBufs,
    def: TileSchedule,
    bufs_lse: &[Vec<f32>],
    u32_lse: &[Vec<u32>],
    bufs_bwd: &[Vec<f32>],
    u32_bwd: &[Vec<u32>],
    lse_s: &[f32],
    d_dot: &[f32],
) -> CudaResult<()> {
    let mut slse_bf = ops::sparse_lse(true, def);
    slse_bf.name = "sparse_lse_bf16";
    for idx in [0usize, 1, 2, 5] {
        slse_bf.bufs[idx].dtype = DType::Bf16;
    }
    p.check_u32(&slse_bf, &s.env, &[s.scale], bufs_lse, u32_lse, 8e-2)?;

    let mut sbwd_bf = ops::sparse_bwd(true, def);
    sbwd_bf.name = "sparse_bwd_bf16";
    for idx in [0usize, 1, 2, 3, 6, 7, 8] {
        sbwd_bf.bufs[idx].dtype = DType::Bf16;
    }
    p.check_u32(&sbwd_bf, &s.env, &[s.scale], bufs_bwd, u32_bwd, 8e-2)?;

    let mut shbwd_bf = ops::sparse_hbwd(true, def);
    shbwd_bf.name = "sparse_hbwd_bf16";
    for idx in [0usize, 1, 2, 3, 6, 7, 8] {
        shbwd_bf.bufs[idx].dtype = DType::Bf16;
    }
    let bufs_hbwd = vec![
        s.q.clone(),
        s.k.clone(),
        s.v.clone(),
        s.do_in.clone(),
        vec![],
        vec![],
        vec![0.0; (s.heads * s.sq * s.hd) as usize],
        vec![0.0; (s.heads * s.sk * s.hd) as usize],
        vec![0.0; (s.heads * s.sk * s.hd) as usize],
        lse_s.to_vec(),
        d_dot.to_vec(),
    ];
    p.check_u32(&shbwd_bf, &s.env, &[s.scale], &bufs_hbwd, u32_bwd, 8e-2)?;

    let mut gsum_bf = ops::gqa_sum();
    gsum_bf.name = "gqa_sum_bf16";
    for b in &mut gsum_bf.bufs {
        b.dtype = DType::Bf16;
    }
    let gsum_env = [
        ("outer", s.kv_heads),
        ("reduce", s.heads / s.kv_heads),
        ("inner", s.sk * s.hd),
    ];
    let gsum_bufs = vec![
        fill_vec((s.heads * s.sk * s.hd) as usize, 981, 0.3),
        fill_vec((s.heads * s.sk * s.hd) as usize, 982, 0.3),
        vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
        vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
    ];
    p.check_spec(&gsum_bf, &gsum_env, &[], &gsum_bufs, 3e-2)
}

fn check_scase(
    p: &mut ParityCtx<'_>,
    s: &SparseBufs,
    def: TileSchedule,
    causal: bool,
) -> CudaResult<()> {
    let mut u32_fwd = vec![vec![]; 6];
    u32_fwd[3] = vec![0u32, 2, 3, 0, 1, 3];
    u32_fwd[4] = vec![2u32, 3];
    p.check_u32(
        &ops::sparse_attn(causal, def),
        &s.env,
        &[s.scale],
        &[
            s.q.clone(),
            s.k.clone(),
            s.v.clone(),
            vec![],
            vec![],
            vec![0.0; (s.heads * s.sq * s.hd) as usize],
        ],
        &u32_fwd,
        5e-2,
    )?;

    let mut u32_pull = vec![vec![]; 9];
    u32_pull[4] = vec![1u32, 1, 2, 0, 2, 3];
    u32_pull[5] = vec![3u32, 2];
    p.check_u32(
        &ops::sparse_pull(causal, def),
        &s.env,
        &[s.scale],
        &[
            s.q.clone(),
            s.k.clone(),
            s.v.clone(),
            s.do_in.clone(),
            vec![],
            vec![],
            vec![0.0; (s.heads * s.sq * s.hd) as usize],
            vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
            vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
        ],
        &u32_pull,
        5e-2,
    )?;

    let slse = ops::sparse_lse(causal, def);
    let mut u32_lse = vec![vec![]; 7];
    u32_lse[3] = vec![1u32, 1, 2, 0, 2, 3];
    u32_lse[4] = vec![3u32, 2];
    let mut bufs_lse = vec![
        s.q.clone(),
        s.k.clone(),
        s.v.clone(),
        vec![],
        vec![],
        vec![0.0; (s.heads * s.sq * s.hd) as usize],
        vec![0.0; (s.heads * s.sq) as usize],
    ];
    p.check_u32(&slse, &s.env, &[s.scale], &bufs_lse, &u32_lse, 5e-2)?;
    cpu::eval_kernel(&slse, &s.env, &[s.scale], &mut bufs_lse, &u32_lse)?;
    let out_s = &bufs_lse[5];
    let lse_s = &bufs_lse[6];
    let d_dot: Vec<f32> = (0..(s.heads * s.sq) as usize)
        .map(|r| {
            (0..s.hd as usize)
                .map(|dd| out_s[r * s.hd as usize + dd] * s.do_in[r * s.hd as usize + dd])
                .sum()
        })
        .collect();
    let mut u32_bwd = vec![vec![]; 11];
    u32_bwd[4] = u32_lse[3].clone();
    u32_bwd[5] = u32_lse[4].clone();
    let bufs_bwd = vec![
        s.q.clone(),
        s.k.clone(),
        s.v.clone(),
        s.do_in.clone(),
        vec![],
        vec![],
        vec![0.0; (s.heads * s.sq * s.hd) as usize],
        vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
        vec![0.0; (s.kv_heads * s.sk * s.hd) as usize],
        lse_s.clone(),
        d_dot.clone(),
    ];
    p.check_u32(
        &ops::sparse_bwd(causal, def),
        &s.env,
        &[s.scale],
        &bufs_bwd,
        &u32_bwd,
        5e-2,
    )?;
    if causal {
        check_sbf16(
            p, s, def, &bufs_lse, &u32_lse, &bufs_bwd, &u32_bwd, lse_s, &d_dot,
        )?;
    }
    Ok(())
}

pub(super) fn check_sparse(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let def = TileSchedule::default();
    check_lbl(p)?;
    check_ragged(p, def)?;
    let (heads, kv_heads, sq, sk, hd, bs, sel_k) = (8u32, 2u32, 32u32, 64u32, 64u32, 16u32, 3u32);
    let qb = sq.div_ceil(bs);
    let s = SparseBufs {
        q: fill_vec((heads * sq * hd) as usize, 961, 0.4),
        k: fill_vec((kv_heads * sk * hd) as usize, 962, 0.4),
        v: fill_vec((kv_heads * sk * hd) as usize, 963, 0.4),
        do_in: fill_vec((heads * sq * hd) as usize, 964, 0.4),
        env: [
            ("heads", heads),
            ("kv_heads", kv_heads),
            ("seq_q", sq),
            ("seq_kv", sk),
            ("head_dim", hd),
            ("block_size", bs),
            ("sel_k", sel_k),
            ("q_blocks", qb),
        ],
        heads,
        kv_heads,
        sq,
        sk,
        hd,
        scale: 1.0f32 / (hd as f32).sqrt(),
    };
    for causal in [false, true] {
        check_scase(p, &s, def, causal)?;
    }
    Ok(())
}
