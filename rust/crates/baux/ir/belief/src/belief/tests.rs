use alloc::format;

use super::quad::c;
use super::*;
use crate::cpu::eval_kernel;
use crate::uop::Program;
use crate::{hlo, metal, tileir};

fn unary_map(name: &'static str, body: Expr) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(1, body)],
        },
    }
}

#[test]
fn prox_moreau() {
    let sign = prox_step(ProxKind::Sign, "p_sign");
    let mut bs = vec![
        vec![-0.5, -5.0, 0.4, 0.5],
        vec![1.0, 1.0, -1.0, 1.0],
        vec![0.0; 4],
        vec![0.0; 4],
    ];
    let z4 = vec![Vec::<u32>::new(); 4];
    let z5 = vec![Vec::<u32>::new(); 5];
    eval_kernel(&sign, &[("m", 2), ("n", 2)], &[1.0, 1.0], &mut bs, &z4).unwrap();
    assert!(
        (bs[2][0] - 0.0).abs() < 1e-6,
        "Sign jumps across 0 from -0.5"
    );
    assert!((bs[3][0] - 0.5).abs() < 1e-6, "Sign displacement +0.5");
    assert!(
        (bs[2][1] + 5.0).abs() < 1e-6,
        "Far Sign stays in trust region"
    );
    assert!(
        (bs[2][2] + 1.0e-4).abs() < 1e-6,
        "Positive Sign flips negative"
    );
    assert!((bs[2][3] - 0.5).abs() < 1e-6, "Aligned Sign unchanged");

    let relu = prox_step(ProxKind::Relu, "p_relu");
    let mut br = vec![
        vec![-0.5, -4.0, 1.0],
        vec![2.0, 0.5, 3.0],
        vec![0.0; 3],
        vec![0.0; 3],
    ];
    eval_kernel(&relu, &[("m", 1), ("n", 3)], &[1.0, 1.0], &mut br, &z4).unwrap();
    assert!((br[2][0] - 0.75).abs() < 1e-6, "Dead ReLU revived to +0.75");
    assert!((br[2][1] + 4.0).abs() < 1e-6, "Deep dead ReLU stays fixed");
    assert!((br[2][2] - 2.0).abs() < 1e-6, "Active ReLU blends midpoint");

    let clamp = prox_step(ProxKind::Clamp, "p_clamp");
    let mut bc = vec![vec![-1.5, 0.0], vec![1.0, 0.5], vec![0.0; 2], vec![0.0; 2]];
    eval_kernel(&clamp, &[("m", 1), ("n", 2)], &[1.0, 4.0], &mut bc, &z4).unwrap();
    assert!(
        (bc[2][0] - 0.5).abs() < 1e-6,
        "Saturated clamp escapes to 0.5"
    );
    assert!((bc[2][1] - 0.4).abs() < 1e-6, "Interior clamp blends 4/5");

    let guard = ctrl_guard("p_guard");
    let mut bg = vec![vec![10.0], vec![0.0], vec![0.0], vec![0.0], vec![0.0]];
    eval_kernel(&guard, &[], &[0.5, 0.9, 1.5, 1.0], &mut bg, &z5).unwrap();
    assert!(
        (bg[1][0] - 5.0).abs() < 1e-6
            && (bg[3][0] - 1.0).abs() < 1e-6
            && (bg[4][0] - 1.0).abs() < 1e-6
    );
    bg[0][0] = 20.0;
    eval_kernel(&guard, &[], &[0.5, 0.9, 1.5, 1.0], &mut bg, &z5).unwrap();
    assert!((bg[3][0] - 0.0).abs() < 1e-6, "Spike sets scale=0");
    assert!((bg[2][0] - 1.0).abs() < 1e-6, "Backoff incremented");
    assert!((bg[1][0] - 5.0).abs() < 1e-6, "EMA preserved on spike");
}

#[test]
fn belief_tileir() {
    let specs = canonical_belief();
    assert!(specs.len() >= 28);
    let env = [
        ("m", 8u32),
        ("n", 8),
        ("k", 8),
        ("slots", 4),
        ("width", 8),
        ("vocab", 16),
        ("rows", 8),
    ];
    let mut errs = Vec::new();
    for spec in &specs {
        if let Err(e) = spec.validate() {
            errs.push(format!("validate {}: {e}", spec.name));
        }
        let msl = metal::emit_program(&Program {
            name: spec.name,
            kernels: vec![spec.clone()],
        })
        .unwrap_or_default();
        if msl.is_empty() {
            errs.push(format!("empty msl for {}", spec.name));
        }
        if let Err(e) = hlo::emit_hlo(spec, &env) {
            errs.push(format!("hlo {}: {e}", spec.name));
        }
        for (sm, ver) in [
            (80u32, tileir::TileIrVersion::V13_2),
            (90u32, tileir::TileIrVersion::V13_3),
            (100u32, tileir::TileIrVersion::V13_2),
        ] {
            match tileir::emit_bytecode(spec, sm, ver) {
                Ok(bc) if bc.is_empty() => errs.push(format!("empty bc sm_{sm} {}", spec.name)),
                Ok(_) => {}
                Err(e) => errs.push(format!("tileir sm_{sm} {}: {e}", spec.name)),
            }
        }
    }
    assert!(
        errs.is_empty(),
        "canonical_belief emission failures:\n{}",
        errs.join("\n")
    );
}

#[test]
fn quad_moments() {
    for order in [Order::Gh3, Order::Gh5] {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s4 = 0.0f64;
        for &(t, w, lw) in order.nodes() {
            let (td, wd) = (f64::from(t), f64::from(w));
            assert!((wd.ln() - f64::from(lw)).abs() < 1e-6);
            s0 += wd;
            s1 += wd * td;
            s2 += wd * td * td;
            s4 += wd * td.powi(4);
        }
        assert!((s0 - 1.0).abs() < 1e-6, "order={order:?} s0={s0}");
        assert!(s1.abs() < 1e-6, "order={order:?} s1={s1}");
        assert!((s2 - 1.0).abs() < 1e-6, "order={order:?} s2={s2}");
        assert!((s4 - 3.0).abs() < 1e-5, "order={order:?} s4={s4}");
    }
}

#[test]
fn silu_adjoint() {
    // SiLU(x) = x / (1 + exp(-x))
    let x = Expr::mat(0);
    let sig = Expr::div(
        c(1.0),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x.clone()))),
    );
    let silu = unary_map("silu", Expr::mul(x, sig));
    let lifted = lift_map(&silu, 0, Order::Gh3, "silu_bfwd", "silu_bbwd").unwrap();

    let env = [("m", 1u32), ("n", 5u32)];
    let mu = vec![-1.5f32, -0.3, 0.0, 0.6, 1.8];
    let var = vec![1.0e-5f32; 5];
    let r_out = vec![0.8f32, -0.4, 1.2, 0.3, -0.9];
    let rho_out = vec![0.5f32, 0.8, 0.6, 0.4, 1.0];

    let mut bf = vec![mu.clone(), vec![0.0; 5], var.clone(), vec![0.0; 5]];
    eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();

    let mut bb = vec![
        mu.clone(),
        bf[1].clone(),
        var,
        r_out.clone(),
        rho_out,
        vec![0.0; 5],
        vec![0.0; 5],
    ];
    eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();

    for i in 0..5 {
        let z = mu[i];
        let s = 1.0 / (1.0 + (-z).exp());
        let dsilu = s * (1.0 + z * (1.0 - s));
        let want = dsilu * r_out[i];
        let got = bb[5][i];
        assert!(
            (got - want).abs() < 2.0e-3,
            "i={i} z={z}: got={got} want={want}"
        );
        assert!(bb[6][i] >= 0.0);
    }
}

#[test]
fn sign_credit() {
    let sign = unary_map("sign", Expr::sel(Expr::mat(0), c(1.0), c(-1.0)));
    let lifted = lift_map(&sign, 0, Order::Gh5, "sign_bfwd", "sign_bbwd").unwrap();

    let env = [("m", 1u32), ("n", 4u32)];
    let mu = vec![-0.4f32, 0.0, 0.3, 0.8];
    let var = vec![0.6f32; 4];
    let r_out = vec![1.0f32, -1.0, 0.8, -0.5];
    let rho_out = vec![0.5f32; 4];

    let mut bf = vec![mu.clone(), vec![0.0; 4], var.clone(), vec![0.0; 4]];
    eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();

    let mut bb = vec![
        mu,
        bf[1].clone(),
        var,
        r_out.clone(),
        rho_out,
        vec![0.0; 4],
        vec![0.0; 4],
    ];
    eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();

    for i in 0..4 {
        // Backward residual must match the sign of r_out and be strictly
        // nonzero
        assert!(
            bb[5][i] * r_out[i] > 0.05,
            "i={i}: sign credit collapsed got={} r_out={}",
            bb[5][i],
            r_out[i]
        );
    }
}

#[test]
fn stein_linear() {
    // 1. Scale equivariance on SiLU even at r_out = 50.0 (where discrete 3-point
    //    softmax collapsed cv -> 1e-3 and exploded by 201x).
    let x = Expr::mat(0);
    let sig = Expr::div(
        c(1.0),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x.clone()))),
    );
    let silu = unary_map("silu", Expr::mul(x, sig));
    for order in [Order::Gh3, Order::Gh5] {
        let lifted = lift_map(&silu, 0, order, "silu_bfwd", "silu_bbwd").unwrap();
        let env = [("m", 1u32), ("n", 3u32)];
        let mu = vec![-1.2f32, 0.8, 10.0];
        let var = vec![0.04f32, 0.04, 1.0e-5];
        let rho = vec![0.05f32; 3];
        let mut b1 = vec![
            mu.clone(),
            vec![0.0; 3],
            var.clone(),
            vec![1.0; 3],
            rho.clone(),
            vec![0.0; 3],
            vec![0.0; 3],
        ];
        let mut b50 = vec![
            mu.clone(),
            vec![0.0; 3],
            var.clone(),
            vec![50.0; 3],
            rho,
            vec![0.0; 3],
            vec![0.0; 3],
        ];
        eval_kernel(&lifted.bwd, &env, &[], &mut b1, &vec![Vec::new(); 7]).unwrap();
        eval_kernel(&lifted.bwd, &env, &[], &mut b50, &vec![Vec::new(); 7]).unwrap();
        for i in 0..3 {
            assert!(
                (b50[5][i] - 50.0 * b1[5][i]).abs() < 1.0e-4,
                "order={order:?} i={i}: r50={} 50*r1={}",
                b50[5][i],
                50.0 * b1[5][i]
            );
            assert!((b50[6][i] - b1[6][i]).abs() < 1.0e-6);
        }
        // Large-offset small-variance forward variance avoids m2 - m1^2
        // cancellation.
        let mut bf = vec![mu, vec![0.0; 3], var, vec![0.0; 3]];
        eval_kernel(&lifted.fwd, &env, &[], &mut bf, &vec![Vec::new(); 4]).unwrap();
        assert!(
            (bf[3][2] - 1.0e-5).abs() < 5.0e-7,
            "order={order:?}: var_out at z=10,v=1e-5 got {}",
            bf[3][2]
        );
    }

    // 2. Exact affine identity: v_res == 0, r_in == a * r_out, rho_in == a^2 *
    //    rho_out.
    let aff = unary_map("aff", Expr::fma(c(2.5), Expr::mat(0), c(-1.3)));
    let lifted = lift_map(&aff, 0, Order::Gh3, "aff_bfwd", "aff_bbwd").unwrap();
    let env = [("m", 1u32), ("n", 2u32)];
    let mut bb = vec![
        vec![0.4, -3.1],
        vec![0.0; 2],
        vec![0.25, 1.5],
        vec![-7.0, 42.0],
        vec![0.8, 3.0],
        vec![0.0; 2],
        vec![0.0; 2],
    ];
    eval_kernel(&lifted.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();
    assert!((bb[5][0] - (-17.5)).abs() < 1.0e-4);
    assert!((bb[5][1] - 105.0).abs() < 1.0e-3);
    assert!((bb[6][0] - 5.0).abs() < 1.0e-4);
    assert!((bb[6][1] - 18.75).abs() < 1.0e-3);
}

#[test]
fn gemm_lower() {
    let relu = unary_map("relu", Expr::max(Expr::mat(0), c(0.0)));
    let mb = lift_map(&relu, 0, Order::Gh3, "relu_bfwd", "relu_bbwd").unwrap();
    let gb = lift_gemm(Route::Adjoint, TileSchedule::default());
    let sm = softmax_msg();

    let env_mk = [("m", 2u32), ("k", 3u32)];
    let env_nk = [("n", 2u32), ("k", 3u32)];
    let env_mnk = [("m", 2u32), ("n", 2u32), ("k", 3u32)];
    let x = vec![1.0f32, 2.0, 0.0, -1.0, 0.0, 3.0];
    let w = vec![1.0f32, -1.0, 2.0, 0.5, 0.5, 0.0];
    let mut bx = vec![x, vec![0.0; 2]];
    let mut bw = vec![w, vec![0.0; 2]];
    eval_kernel(&gb.row_sq_x, &env_mk, &[], &mut bx, &vec![Vec::new(); 2]).unwrap();
    eval_kernel(&gb.row_sq_w, &env_nk, &[], &mut bw, &vec![Vec::new(); 2]).unwrap();
    assert!((bx[1][0] - 5.0).abs() < 1e-6);
    assert!((bx[1][1] - 10.0).abs() < 1e-6);
    assert!((bw[1][0] - 6.0).abs() < 1e-6);
    assert!((bw[1][1] - 0.5).abs() < 1e-6);

    let vx = vec![0.1f32, 0.2];
    let vw = vec![0.5f32, 0.25];
    let mut bvz = vec![bx[1].clone(), vx, bw[1].clone(), vw, vec![0.0; 4]];
    eval_kernel(&gb.fwd_var, &env_mnk, &[], &mut bvz, &vec![Vec::new(); 5]).unwrap();
    // v_z[0,0] = 5*0.5 + 0.1*6 + 3*0.1*0.5 = 2.5 + 0.6 + 0.15 = 3.25
    assert!((bvz[4][0] - 3.25).abs() < 1e-5, "got {}", bvz[4][0]);

    // Verify zero-backend-change emission to Metal 4 MSL, StableHLO, and
    // CUDA TileIR.
    let env_mn = [("m", 2u32), ("n", 2u32)];
    let mlir_fwd = hlo::emit_hlo(&mb.fwd, &env_mn).unwrap();
    let mlir_bwd = hlo::emit_hlo(&mb.bwd, &env_mn).unwrap();
    let mlir_sm = hlo::emit_hlo(&sm, &env_mn).unwrap();
    assert!(mlir_fwd.contains("relu_bfwd") && mlir_bwd.contains("relu_bbwd"));
    assert!(mlir_sm.contains("amp_softmax_msg"));

    // Verify [SHH25] spectral prior + fused linear AMP damping + bwd_prec +
    // prec_col.
    let vp = prior_var(512, 512);
    assert!((vp - 0.003_012_6).abs() < 1e-5, "vp={vp}");
    let dl = damp_linear("amp_damp_lin", DType::F32, true);
    let sc = scale_cols("amp_scale_cols");
    let rsq_h = row_sq("amp_rsq_h16", DType::F16);
    let mut bdl = vec![
        vec![2.0f32, -4.0, 1.0, 3.0], // r_z [2, 2]
        vec![0.5f32, 2.0],            // rho_z [2]
        vec![3.0f32, 6.0],            // x_sq [2]
        vec![0.1f32, 0.2],            // v_x [2]
        vec![3.0f32, 1.5],            // w_sq [2]
        vec![2.0f32, 4.0],            // rho_w [2] -> vw = [0.5, 0.25]
        vec![0.0f32; 4],              // r_t
        vec![0.0f32; 4],              // rho_t
    ];
    eval_kernel(&dl, &env_mnk, &[], &mut bdl, &vec![Vec::new(); 8]).unwrap();
    // i=0, j=0: cav = 2/3, v_raw = 3*0.5 + 0.1*3 + 3*0.1*0.5 = 1.95, vz =
    // 1.3 inv_d = 1 / (1 + 0.5*1.3) = 1 / 1.65
    assert!((bdl[6][0] - (2.0 / 1.65)).abs() < 1e-5, "r_t={}", bdl[6][0]);
    assert!(
        (bdl[7][0] - (0.5 / 1.65)).abs() < 1e-5,
        "rho_t={}",
        bdl[7][0]
    );
    let mut bbp = vec![
        bdl[7].clone(),
        vec![3.0f32, 1.5],
        vec![2.0f32, 4.0],
        vec![0.0f32; 2],
    ];
    eval_kernel(&gb.bwd_prec, &env_mnk, &[], &mut bbp, &vec![Vec::new(); 4]).unwrap();
    // i=0: rho_t[0,0]*(3/3 + 0.5) + rho_t[0,1]*(1.5/3 + 0.25)
    let want_bp0 = bdl[7][0] * 1.5 + bdl[7][1] * 0.75;
    assert!(
        (bbp[3][0] - want_bp0).abs() < 1e-5,
        "bp0={} want={want_bp0}",
        bbp[3][0]
    );
    let mut bpc = vec![
        bdl[7].clone(),
        vec![3.0f32, 6.0],
        vec![0.1f32, 0.2],
        vec![0.0f32; 2],
        vec![2.0f32, 4.0],
    ];
    eval_kernel(
        &gb.prec_col,
        &[("n", 2u32), ("m", 2u32), ("k", 3u32)],
        &[10.0, 0.9, 1.0],
        &mut bpc,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    let dr0 = bdl[7][0] * 1.1 + bdl[7][2] * 2.2;
    assert!((bpc[4][0] - (10.0 + 0.9 * (2.0 - 10.0) + dr0)).abs() < 1e-4);

    let bwp = bw_prox("amp_bw_prox");
    let mona = mona_blend("amp_mona");
    let sdot = snoo_dot("amp_snoo_dot");
    let sstp = snoo_step("amp_snoo_step");

    // Verify BW proximal Nesterov stays strictly positive even for negative
    // m.
    let mut bwb = vec![vec![0.1f32, 1.0], vec![2.0, 0.5], vec![10.0, 0.5]];
    eval_kernel(
        &bwp,
        &[("m", 1u32), ("n", 2u32)],
        &[0.8, 0.25],
        &mut bwb,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    assert!(bwb[0][0] > 0.0 && bwb[0][1] > 0.0);
    assert!((bwb[1][0] - 0.1).abs() < 1e-6);

    // Verify exact MONA 50/50 dual-EMA blend.
    let mut bmb = vec![vec![2.0f32, -4.0], vec![0.0, 2.0]];
    eval_kernel(
        &mona,
        &[("m", 1u32), ("n", 2u32)],
        &[0.9],
        &mut bmb,
        &vec![Vec::new(); 2],
    )
    .unwrap();
    assert!((bmb[0][0] - 1.0).abs() < 1e-6 && (bmb[0][1] - (-1.0)).abs() < 1e-6);
    assert!((bmb[1][0] - 0.2).abs() < 1e-6 && (bmb[1][1] - 1.4).abs() < 1e-6);

    // Verify SNOO dot + angle restart.
    let mut bsd = vec![
        vec![10.0f32, 0.0],
        vec![8.0, 1.0],
        vec![1.0, 3.0],
        vec![0.0],
    ];
    eval_kernel(
        &sdot,
        &[("m", 1u32), ("n", 2u32)],
        &[],
        &mut bsd,
        &vec![Vec::new(); 4],
    )
    .unwrap();
    assert!((bsd[3][0] - (-1.0)).abs() < 1e-6);
    let mut bss = vec![vec![8.0f32], vec![10.0], vec![5.0], vec![0.0]];
    eval_kernel(
        &sstp,
        &[("m", 1u32), ("n", 1u32)],
        &[0.7, 0.6, 1.0], // restart = 1 -> b_new = s = 2, w_new = 10 - 0.6*(1.4 + 2) = 7.96
        &mut bss,
        &vec![Vec::new(); 4],
    )
    .unwrap();
    assert!((bss[2][0] - 2.0).abs() < 1e-5);
    assert!((bss[0][0] - 7.96).abs() < 1e-4);

    let prog = Program::new("belief_smoke")
        .with_kernel(mb.fwd)
        .with_kernel(mb.bwd)
        .with_kernel(gb.row_sq_x)
        .with_kernel(gb.row_sq_w)
        .with_kernel(gb.fwd_var)
        .with_kernel(gb.damp)
        .with_kernel(gb.weight_stat)
        .with_kernel(gb.act_pull.unwrap())
        .with_kernel(gb.prec_update)
        .with_kernel(gb.bwd_prec)
        .with_kernel(gb.prec_col)
        .with_kernel(dl)
        .with_kernel(sc)
        .with_kernel(rsq_h)
        .with_kernel(bwp)
        .with_kernel(mona)
        .with_kernel(sdot)
        .with_kernel(sstp)
        .with_kernel(sm);
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("relu_bfwd") && msl.contains("relu_bbwd"));
    assert!(msl.contains("amp_gemm_var") && msl.contains("amp_softmax_msg"));
    let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
    assert!(tir.contains("relu_bfwd") && tir.contains("amp_softmax_msg"));
}

#[test]
fn reduce_lift() {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    // 1. Quadratic RowReduce::Sum (norm-like): E[Z^2] = mu^2 + v, Var(Z^2) =
    //    4*mu^2*v + 2*v^2, alpha = 2*mu, v_res = 2*v^2.
    let sq_sum = KernelSpec {
        name: "sq_sum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let rb = lift_reduce(
        &sq_sum,
        0,
        Order::Gh3,
        ["sq_rfwd_m", "sq_rfwd_v", "sq_rnorm", "sq_rbwd"],
    )
    .unwrap();
    assert!(rb.norm_sum.is_none());
    let env = [("m", 2u32), ("n", 2u32)];
    let x = vec![1.0f32, -2.0, 0.5, 3.0];
    let v = vec![0.25f32, 0.5, 0.1, 0.2];
    let mut bm = vec![x.clone(), vec![0.0; 2], v.clone()];
    eval_kernel(&rb.fwd_mean, &env, &[], &mut bm, &vec![Vec::new(); 3]).unwrap();
    // row 0: (1 + 0.25) + (4 + 0.5) = 5.75; row 1: (0.25 + 0.1) + (9 + 0.2)
    // = 9.55
    assert!((bm[1][0] - 5.75).abs() < 1e-4, "m0={}", bm[1][0]);
    assert!((bm[1][1] - 9.55).abs() < 1e-4, "m1={}", bm[1][1]);
    let mut bv = vec![x.clone(), vec![0.0; 2], v.clone()];
    eval_kernel(&rb.fwd_var, &env, &[], &mut bv, &vec![Vec::new(); 3]).unwrap();
    // row 0: (4*1*0.25 + 2*0.0625) + (4*4*0.5 + 2*0.25) = 1.125 + 8.5 =
    // 9.625
    assert!((bv[1][0] - 9.625).abs() < 1e-3, "v0={}", bv[1][0]);
    let mut bb = vec![
        x,
        bm[1].clone(),
        v,
        vec![2.0, -1.0],
        vec![0.5, 0.25],
        vec![0.0; 4],
        vec![0.0; 4],
    ];
    eval_kernel(&rb.bwd, &env, &[], &mut bb, &vec![Vec::new(); 7]).unwrap();
    // (0,0): alpha=2, v_res=2*0.25^2=0.125, denom=1+0.5*0.125=1.0625
    assert!(
        (bb[5][0] - (4.0 / 1.0625)).abs() < 1e-3,
        "r_in0={}",
        bb[5][0]
    );
    assert!(
        (bb[6][0] - (2.0 / 1.0625)).abs() < 1e-3,
        "rho_in0={}",
        bb[6][0]
    );

    // 2. RowReduce::Max: symmetric tie split + sharp argmax limit.
    let rmax = KernelSpec {
        name: "row_max",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    };
    let mb = lift_reduce(
        &rmax,
        0,
        Order::Gh3,
        ["mx_rfwd_m", "mx_rfwd_v", "mx_rnorm", "mx_rbwd"],
    )
    .unwrap();
    let norm_k = mb.norm_sum.as_ref().unwrap();
    let env2 = [("m", 2u32), ("n", 3u32)];
    // row 0: exact 2-way tie (2.0, 2.0, -5.0); row 1: unique max at col 2
    // with small v
    let xm = vec![2.0f32, 2.0, -5.0, -1.0, 0.0, 3.0];
    let vm = vec![0.25f32, 0.25, 0.25, 1.0e-4, 1.0e-4, 1.0e-4];
    let mut mm = vec![xm.clone(), vec![0.0; 2], vm.clone()];
    eval_kernel(&mb.fwd_mean, &env2, &[], &mut mm, &vec![Vec::new(); 3]).unwrap();
    assert!((mm[1][0] - 2.0).abs() < 1e-5 && (mm[1][1] - 3.0).abs() < 1e-5);
    let mut mv = vec![xm.clone(), vec![0.0; 2], vm.clone()];
    eval_kernel(&mb.fwd_var, &env2, &[], &mut mv, &vec![Vec::new(); 3]).unwrap();
    let mut mn = vec![
        xm.clone(),
        mm[1].clone(),
        vm.clone(),
        mv[1].clone(),
        vec![0.0; 2],
    ];
    eval_kernel(norm_k, &env2, &[], &mut mn, &vec![Vec::new(); 5]).unwrap();
    let mut mbw = vec![
        xm,
        mm[1].clone(),
        vm,
        mv[1].clone(),
        mn[4].clone(),
        vec![1.0, 1.0],
        vec![0.5, 0.5],
        vec![0.0; 6],
        vec![0.0; 6],
    ];
    eval_kernel(&mb.bwd, &env2, &[], &mut mbw, &vec![Vec::new(); 9]).unwrap();
    // Row 0 tie: cols 0 and 1 split credit equally (~0.5 each)
    assert!((mbw[7][0] - 0.5).abs() < 1e-3 && (mbw[7][1] - 0.5).abs() < 1e-3);
    assert!(mbw[7][2] < 1e-4);
    // Row 1 sharp max: col 2 takes ~1.0, others ~0.0
    assert!((mbw[7][5] - 1.0).abs() < 1e-4 && mbw[7][3] < 1e-4 && mbw[7][4] < 1e-4);

    // Verify zero-backend-change emission to HLO, Metal 4 MSL, and CUDA
    // TileIR.
    let _ = hlo::emit_hlo(&rb.fwd_mean, &env).unwrap();
    let _ = hlo::emit_hlo(&rb.fwd_var, &env).unwrap();
    let _ = hlo::emit_hlo(&rb.bwd, &env).unwrap();
    let _ = hlo::emit_hlo(&mb.fwd_mean, &env2).unwrap();
    let _ = hlo::emit_hlo(norm_k, &env2).unwrap();
    let _ = hlo::emit_hlo(&mb.bwd, &env2).unwrap();
    let prog = Program::new("reduce_belief")
        .with_kernel(rb.fwd_mean)
        .with_kernel(rb.fwd_var)
        .with_kernel(rb.bwd)
        .with_kernel(mb.fwd_mean)
        .with_kernel(mb.fwd_var)
        .with_kernel(mb.norm_sum.unwrap())
        .with_kernel(mb.bwd);
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("sq_rfwd_m") && msl.contains("mx_rbwd"));
    let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
    assert!(tir.contains("sq_rfwd_m") && tir.contains("mx_rnorm"));
}

#[test]
fn csr_lift() {
    let base = crate::ops::lbl_accum();
    let cb = lift_csr(&base, ["emb_cfwd_m", "emb_cfwd_v", "emb_cbwd"]).unwrap();
    let env = [
        ("width", 2u32),
        ("vocab", 4u32),
        ("slots", 2u32),
        ("tokens", 3u32),
        ("pairs", 3u32),
    ];
    // Rows [0, 2] -> tok 1, row [1] -> tok 3
    let u32_f = vec![
        Vec::new(),
        vec![1u32, 3],
        Vec::new(),
        vec![0u32, 2],
        vec![2u32, 1],
        vec![0u32, 2, 1],
    ];
    let src_m = vec![1.0f32, 2.0, -3.0, 4.0, 5.0, -1.0];
    let src_v = vec![0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6];
    let mut bm = vec![
        vec![0.0; 8],
        Vec::new(),
        src_m,
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    let mut bv = vec![
        vec![0.0; 8],
        Vec::new(),
        src_v,
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    eval_kernel(&cb.fwd_mean, &env, &[2.0], &mut bm, &u32_f).unwrap();
    eval_kernel(&cb.fwd_var, &env, &[4.0], &mut bv, &u32_f).unwrap();
    // tok 1 (rows 0, 2): col 0 -> 2*(1+5)=12, col 1 -> 2*(2-1)=2; var:
    // 4*(0.1+0.5)=2.4
    assert!((bm[0][1] - 12.0).abs() < 1e-5 && (bm[0][4 + 1] - 2.0).abs() < 1e-5);
    assert!((bv[0][1] - 2.4).abs() < 1e-5 && (bv[0][4 + 3] - 1.6).abs() < 1e-5);

    let bwd_env = [("tokens", 3u32), ("width", 2u32), ("vocab", 4u32)];
    let r_dst = vec![0.0, 1.0, 0.0, -2.0, 0.0, 3.0, 0.0, 4.0];
    let rho_dst = vec![0.0, 0.5, 0.0, 1.0, 0.0, 0.5, 0.0, 1.0];
    let mut bb = vec![
        Vec::new(),
        r_dst,
        rho_dst,
        bv[0].clone(),
        vec![0.0; 6],
        vec![0.0; 6],
    ];
    let u32_b = vec![
        vec![1u32, 3, 1],
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ];
    eval_kernel(&cb.bwd, &bwd_env, &[2.0], &mut bb, &u32_b).unwrap();
    // row 0, col 0 -> tok 1: denom = 1 + 0.5 * 2.4 = 2.2, r_src = 2 * 1.0 /
    // 2.2
    assert!((bb[4][0] - (2.0 / 2.2)).abs() < 1e-4, "r0={}", bb[4][0]);
    assert!((bb[5][0] - (2.0 / 2.2)).abs() < 1e-4, "rho0={}", bb[5][0]);

    let _ = hlo::emit_hlo(&cb.fwd_mean, &env).unwrap();
    let _ = hlo::emit_hlo(&cb.fwd_var, &env).unwrap();
    let _ = hlo::emit_hlo(&cb.bwd, &bwd_env).unwrap();
    let prog = Program::new("csr_belief")
        .with_kernel(cb.fwd_mean)
        .with_kernel(cb.fwd_var)
        .with_kernel(cb.bwd);
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("emb_cfwd_m") && msl.contains("emb_cbwd"));
    let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
    assert!(tir.contains("emb_cfwd_v") && tir.contains("emb_cbwd"));
}

#[test]
fn mnd_gauge() {
    let mr = mnd_rows("mnd_r");
    let mc = mnd_cols("mnd_c");
    let ms = mnd_scale("mnd_s");
    let env_mn = [("m", 2u32), ("n", 3u32)];
    let env_nm = [("n", 3u32), ("m", 2u32)];
    // Anisotropic 2x3 gradient (row 0 is 10x larger than row 1).
    let g = vec![10.0f32, -20.0, 30.0, 1.0, 2.0, -3.0];
    let mean = vec![0.0f32; 6];
    let mut br = vec![g.clone(), mean.clone(), vec![0.0; 2], vec![0.0; 2]];
    eval_kernel(&mr, &env_mn, &[0.0], &mut br, &vec![Vec::new(); 4]).unwrap();
    let mut bc = vec![g.clone(), mean, vec![0.0; 3], vec![0.0; 3]];
    eval_kernel(&mc, &env_nm, &[0.0], &mut bc, &vec![Vec::new(); 4]).unwrap();
    let r_mean = (br[3][0] + br[3][1]) * 0.5;
    let c_mean = (bc[3][0] + bc[3][1] + bc[3][2]) / 3.0;
    let mut bg = vec![g.clone(), br[3].clone(), bc[3].clone()];
    eval_kernel(
        &ms,
        &env_mn,
        &[r_mean, c_mean, 1.0e-6],
        &mut bg,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    // Verify double pullback strict descent:
    // <G, D^{-1/2} G_tilde D^{-1/2}> == ||G_tilde||_F^2 > 0
    let g_tilde = bg[0].clone();
    let mut bp = vec![g_tilde.clone(), br[3].clone(), bc[3].clone()];
    eval_kernel(
        &ms,
        &env_mn,
        &[r_mean, c_mean, 1.0e-6],
        &mut bp,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let inner: f32 = g.iter().zip(&bp[0]).map(|(a, b)| a * b).sum();
    let sq: f32 = g_tilde.iter().map(|v| v * v).sum();
    assert!(
        inner > 0.0 && (inner - sq).abs() / sq.max(1.0) < 1.0e-4,
        "inner={inner} sq={sq}"
    );
    // Verify row-balance reduction: scaled row RMS ratio << raw 10.0x.
    let r0 = (g_tilde[0].powi(2) + g_tilde[1].powi(2) + g_tilde[2].powi(2)).sqrt();
    let r1 = (g_tilde[3].powi(2) + g_tilde[4].powi(2) + g_tilde[5].powi(2)).sqrt();
    assert!(
        (r0 / r1) < 3.5,
        "expected MND bi-diagonal balancing to cut 10x row ratio, got {}",
        r0 / r1
    );
    // Verify multi-target lowering (HLO, Metal 4 MSL, CUDA TileIR).
    let _ = hlo::emit_hlo(&mr, &env_mn).unwrap();
    let _ = hlo::emit_hlo(&mc, &env_nm).unwrap();
    let _ = hlo::emit_hlo(&ms, &env_mn).unwrap();
    let prog = Program::new("mnd_belief")
        .with_kernel(mr)
        .with_kernel(mc)
        .with_kernel(ms);
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("mnd_r") && msl.contains("mnd_c") && msl.contains("mnd_s"));
    let tir = tileir::emit_program(&prog, 100, tileir::TileIrVersion::V13_4).unwrap();
    assert!(tir.contains("mnd_r") && tir.contains("mnd_s"));
}
