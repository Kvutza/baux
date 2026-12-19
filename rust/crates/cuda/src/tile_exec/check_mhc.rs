use ::ops::ops;
use ::uop::uop::ReduceOp;
use ::uop::uop::{
    Access, BufParam, DType, Dim, Expr, KernelSpec, MhcOp, Pattern, ScalarParam, Shape,
    TileSchedule,
};

use super::bits::{decode_bf16_bits, encode_bf16_bits, fill_vec, pos_vals};
use super::parity_ctx::ParityCtx;
use crate::capture::CudaResult;

fn check_readout(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (m, n) = (64u32, 128u32);
    let env = [("m", m), ("n", n)];
    let x = fill_vec((m * n) as usize, 721, 2.0);
    let mut lmax = ops::lse_max();
    lmax.name = "lse_max_bf";
    lmax.bufs[0].dtype = DType::Bf16;
    p.check_spec(&lmax, &env, &[], &[x.clone(), vec![0.0; m as usize]], 2e-2)?;

    let mut rowmax = Vec::with_capacity(m as usize);
    for r in 0..m as usize {
        let row = &x[r * n as usize..(r + 1) * n as usize];
        let mx = row
            .iter()
            .map(|&v| decode_bf16_bits(encode_bf16_bits(v)))
            .fold(f32::NEG_INFINITY, f32::max);
        rowmax.push(mx);
    }
    let mut lrow = ops::lse_row();
    lrow.name = "lse_row_bf";
    lrow.bufs[0].dtype = DType::Bf16;
    p.check_spec(
        &lrow,
        &env,
        &[],
        &[
            x.clone(),
            rowmax.clone(),
            vec![0.0; m as usize],
            vec![0.0; m as usize],
        ],
        3e-2,
    )?;
    let lse: Vec<f32> = (0..m as usize)
        .map(|r| {
            let row = &x[r * n as usize..(r + 1) * n as usize];
            let sum: f32 = row
                .iter()
                .map(|&v| (decode_bf16_bits(encode_bf16_bits(v)) - rowmax[r]).exp())
                .sum();
            rowmax[r] + sum.ln()
        })
        .collect();
    let lbls: Vec<u32> = (0..m).map(|r| (r * 7 + 3) % n).collect();
    let mut nll = ops::nll_loss();
    nll.name = "nll_bf16";
    nll.bufs[0].dtype = DType::Bf16;
    p.check_u32(
        &nll,
        &env,
        &[],
        &[x.clone(), lse.clone(), vec![], vec![0.0; m as usize]],
        &[vec![], vec![], lbls.clone(), vec![]],
        2e-2,
    )?;
    let mut smax = ops::softmax_delta();
    smax.name = "smax_bbf";
    smax.bufs[0].dtype = DType::Bf16;
    smax.bufs[3].dtype = DType::Bf16;
    smax.schedule = TileSchedule::wide_map();
    p.check_u32(
        &smax,
        &env,
        &[1.0 / (m as f32)],
        &[x, lse, vec![], vec![0.0; (m * n) as usize]],
        &[vec![], vec![], lbls, vec![]],
        2e-2,
    )
}

fn check_axis2d(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (ao, ar, ai) = (3u32, 19u32, 160u32);
    let (d_o, d_r, d_i) = (Dim::Sym("o"), Dim::Sym("r"), Dim::Sym("i"));
    let ax2d = KernelSpec {
        name: "axis2d_chk",
        dims: vec!["o", "r", "i"],
        bufs: vec![
            BufParam {
                name: "x",
                dtype: DType::F32,
                shape: Shape::BatchedMat(d_o, d_r, d_i),
                access: Access::Read,
            },
            BufParam {
                name: "s",
                dtype: DType::F32,
                shape: Shape::Mat(d_o, d_r),
                access: Access::Read,
            },
            BufParam {
                name: "out",
                dtype: DType::F32,
                shape: Shape::Mat(d_o, d_i),
                access: Access::Write,
            },
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::AxisReduce {
            outer: d_o,
            reduce: d_r,
            inner: d_i,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::mul(Expr::mat(0), Expr::mat(1))],
            out_bufs: vec![2],
        },
    };
    p.check_spec(
        &ax2d,
        &[("o", ao), ("r", ar), ("i", ai)],
        &[],
        &[
            fill_vec((ao * ar * ai) as usize, 731, 0.5),
            fill_vec((ao * ar) as usize, 732, 0.5),
            vec![0.0; (ao * ai) as usize],
        ],
        1e-3,
    )
}

fn buf(name: &'static str, dtype: DType, shape: Shape, access: Access) -> BufParam {
    BufParam {
        name,
        dtype,
        shape,
        access,
    }
}

fn upd_spec() -> KernelSpec {
    let (d_t, d_d, d_d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let (c4, c16) = (Dim::Lit(4), Dim::Lit(16));
    KernelSpec {
        name: "mhc_updbf",
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            buf("st", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Read),
            buf("branch", DType::F32, Shape::Mat(d_t, d_d), Access::Read),
            buf("hres", DType::F32, Shape::Mat(d_t, c16), Access::Read),
            buf("hpost", DType::F32, Shape::Mat(d_t, c4), Access::Read),
            buf("out", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 256,
            ..TileSchedule::default()
        },
        pattern: Pattern::MhcUpd {
            tokens: d_t,
            dim: d_d,
            op: MhcOp::Fwd,
        },
    }
}

fn bwd_spec(name: &'static str, st_dt: DType) -> KernelSpec {
    let (d_t, d_d, d_d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let (c4, c16) = (Dim::Lit(4), Dim::Lit(16));
    KernelSpec {
        name,
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            buf("dout", st_dt, Shape::Mat(d_t, d_d4), Access::Read),
            buf("st_in", st_dt, Shape::Mat(d_t, d_d4), Access::Read),
            buf("branch", DType::F32, Shape::Mat(d_t, d_d), Access::Read),
            buf("hres", DType::F32, Shape::Mat(d_t, c16), Access::Read),
            buf("hpost", DType::F32, Shape::Mat(d_t, c4), Access::Read),
            buf("dst", st_dt, Shape::Mat(d_t, d_d4), Access::Write),
            buf("dbr", DType::Bf16, Shape::Mat(d_t, d_d), Access::Write),
            buf("dhpost", DType::F32, Shape::Mat(d_t, c4), Access::Write),
            buf("dhres", DType::F32, Shape::Mat(d_t, c16), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule {
            threads: 128,
            ..TileSchedule::default()
        },
        pattern: Pattern::MhcUpd {
            tokens: d_t,
            dim: d_d,
            op: MhcOp::Bwd,
        },
    }
}

fn sdst_spec() -> KernelSpec {
    let (d_t, d_d, d_d4) = (Dim::Sym("t"), Dim::Sym("d"), Dim::Sym("d4"));
    let c4 = Dim::Lit(4);
    KernelSpec {
        name: "sdst_bf",
        dims: vec!["t", "d", "d4"],
        bufs: vec![
            buf("dres", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Read),
            buf("ddots", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Read),
            buf("st_in", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Read),
            buf("dmix", DType::F32, Shape::Mat(d_t, d_d), Access::Read),
            buf("hpre", DType::F32, Shape::Mat(d_t, c4), Access::Read),
            buf("scale", DType::F32, Shape::Vec(d_t), Access::Read),
            buf("dsc", DType::F32, Shape::Vec(d_t), Access::Read),
            buf("dst_in", DType::Bf16, Shape::Mat(d_t, d_d4), Access::Write),
        ],
        scalars: vec![ScalarParam {
            name: "neg_inv_d4",
            dtype: DType::F32,
        }],
        schedule: TileSchedule {
            threads: 256,
            ..TileSchedule::default()
        },
        pattern: Pattern::MhcUpd {
            tokens: d_t,
            dim: d_d,
            op: MhcOp::Pull,
        },
    }
}

fn check_upd(p: &mut ParityCtx<'_>, mt: u32, md: u32) -> CudaResult<()> {
    let md4 = md * 4;
    let menv = [("t", mt), ("d", md), ("d4", md4)];
    let st_in = fill_vec((mt * md4) as usize, 741, 0.5);
    let dout = fill_vec((mt * md4) as usize, 742, 0.5);
    let br = fill_vec((mt * md) as usize, 743, 0.5);
    let hres = fill_vec((mt * 16) as usize, 744, 0.25);
    let hpost = fill_vec((mt * 4) as usize, 745, 0.5);
    p.check_spec(
        &upd_spec(),
        &menv,
        &[],
        &[
            st_in.clone(),
            br.clone(),
            hres.clone(),
            hpost.clone(),
            vec![0.0; (mt * md4) as usize],
        ],
        3e-2,
    )?;
    for (nm, st_dt) in [("mhc_bwdb", DType::F32), ("mhc_bwdbo", DType::Bf16)] {
        p.check_spec(
            &bwd_spec(nm, st_dt),
            &menv,
            &[],
            &[
                dout.clone(),
                st_in.clone(),
                br.clone(),
                hres.clone(),
                hpost.clone(),
                vec![0.0; (mt * md4) as usize],
                vec![0.0; (mt * md) as usize],
                vec![0.0; (mt * 4) as usize],
                vec![0.0; (mt * 16) as usize],
            ],
            3e-2,
        )?;
    }
    p.check_spec(
        &sdst_spec(),
        &menv,
        &[-1.0 / (md4 as f32)],
        &[
            dout,
            fill_vec((mt * md4) as usize, 746, 0.5),
            st_in,
            br,
            hpost,
            pos_vals(mt as usize, 747, 0.2, 1.5),
            fill_vec(mt as usize, 748, 0.5),
            vec![0.0; (mt * md4) as usize],
        ],
        3e-2,
    )
}

pub(super) fn check_mhc(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    check_readout(p)?;
    check_axis2d(p)?;
    for (mt, md) in [(40u32, 64u32), (40u32, 160u32)] {
        check_upd(p, mt, md)?;
    }
    Ok(())
}
