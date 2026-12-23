//! Pure IR kernel specifications and Metal 4 runner for the TCV tokamak
//! policy rollout (`93 -> 256 -> 256 -> 256 -> 19`, WPO Table 6 reward, and
//! coupled magnetic response dynamics).
//!
//! Because `sin((i+1)*0.17)` and `cos((i*7+j*13)*0.11)` depend only on static
//! mode/harmonic indices, they are precomputed once on the host (`mode [72]`,
//! `harm [72, 19]`), leaving the entire closed-loop rollout in existing
//! `ir::uop` primitives (`Pattern::RowReduce` and `Pattern::Map`) with zero
//! hand-written `.metal` code.

use baux::iruop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, Shape, TileSchedule,
    UnOp, buf, sp,
};

use crate::{ACTION_DIM, COMBINER_ALPHA, OBS_DIM, ZETA};

const SHAPE_DIM: usize = 72;
const PF_COUNT: usize = 16;

const LCFS_GOOD: f32 = 0.001;
const LCFS_BAD: f32 = 0.01;
const IP_GOOD: f32 = 100.0;
const IP_BAD: f32 = 2000.0;
const PF_GOOD: f32 = 100.0;
const PF_BAD: f32 = 50.0;
const VOLT_GOOD: f32 = 0.0;
const VOLT_BAD: f32 = 1.0;
const OH_GOOD: f32 = 50.0;
const OH_BAD: f32 = 1050.0;

fn c(v: f32) -> Expr {
    Expr::c(v)
}

fn clamp01(x: Expr) -> Expr {
    Expr::bin(BinOp::Min, Expr::max(x, c(0.0)), c(1.0))
}

fn softplus(x: Expr, good: f32, bad: f32) -> Expr {
    let slope = (ZETA as f32) / (bad - good);
    let scale = Expr::mul(c(slope), Expr::sub(x, c(good)));
    let sigma = Expr::mul(
        c(0.5),
        Expr::add(c(1.0), Expr::un(UnOp::Tanh, Expr::mul(c(0.5), scale))),
    );
    clamp01(Expr::mul(c(2.0), sigma))
}

fn smax5(cs: [Expr; 5], alpha: f32) -> Expr {
    let mut num = c(0.0);
    let mut den = c(0.0);
    for (i, ci) in cs.into_iter().enumerate() {
        let id = (i as u32) * 2;
        let wi = Expr::un(UnOp::Exp, Expr::mul(c(alpha), Expr::var(id)));
        let term = Expr::let_in(id + 1, wi, Expr::mul(Expr::var(id), Expr::var(id + 1)));
        let w = Expr::un(UnOp::Exp, Expr::mul(c(alpha), Expr::var(id)));
        let next_num = Expr::add(num, term);
        let next_den = Expr::add(den, w);
        num = Expr::let_in(id, ci.clone(), next_num);
        den = Expr::let_in(id, ci, next_den);
    }
    Expr::div(num, den)
}

fn fc_spec(name: &'static str, is_tanh: bool) -> KernelSpec {
    let rows = Dim::Sym("rows");
    let ind = Dim::Sym("ind");
    let outd = Dim::Sym("outd");
    let woff = Dim::Sym("woff");
    let boff = Dim::Sym("boff");
    let stride = Dim::Sym("stride");

    let p = Expr::load(2, Expr::Row);
    let j = Expr::load(3, Expr::Row);
    let wbase = Expr::fma(p.clone(), Expr::dim(stride), Expr::dim(woff));
    let widx = Expr::add(wbase, Expr::fma(Expr::Col, Expr::dim(outd), j.clone()));
    let xidx = Expr::fma(p.clone(), Expr::dim(ind), Expr::Col);
    let bidx = Expr::add(Expr::fma(p, Expr::dim(stride), Expr::dim(boff)), j);
    let sum = Expr::add(Expr::RedVal, Expr::load(0, bidx));
    let act = if is_tanh {
        Expr::un(UnOp::Tanh, sum)
    } else {
        Expr::let_in(
            0,
            sum,
            Expr::sel(
                Expr::var(0),
                Expr::var(0),
                Expr::sub(Expr::un(UnOp::Exp, Expr::var(0)), c(1.0)),
            ),
        )
    };
    KernelSpec {
        name,
        dims: vec!["rows", "ind", "outd", "woff", "boff", "stride"],
        bufs: vec![
            buf("weights", DType::F32, Shape::Vec(stride), Access::Read),
            buf("inp", DType::F32, Shape::Mat(rows, ind), Access::Read),
            buf("pids", DType::U32, Shape::Vec(rows), Access::Read),
            buf("jids", DType::U32, Shape::Vec(rows), Access::Read),
            buf("raw", DType::F32, Shape::Vec(rows), Access::Write),
            buf("out", DType::F32, Shape::Vec(rows), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows,
            cols: ind,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(1, xidx), Expr::load(0, widx)),
            out_buf: 4,
            post: vec![(5, act)],
        },
    }
}

pub fn tk_elu() -> KernelSpec {
    fc_spec("tk_elu", false)
}

pub fn tk_tanh() -> KernelSpec {
    fc_spec("tk_tanh", true)
}

pub fn tk_shape() -> KernelSpec {
    let b = Dim::Sym("batch");
    let cols = Dim::Lit(SHAPE_DIM as u32);
    let obs = Dim::Lit(OBS_DIM as u32);
    let at = Expr::fma(Expr::Row, Expr::dim(obs), Expr::Col);
    let v = Expr::load(0, at);
    KernelSpec {
        name: "tk_shape",
        dims: vec!["batch"],
        bufs: vec![
            buf("state", DType::F32, Shape::Mat(b, obs), Access::Read),
            buf("lcfs", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols,
            op: ReduceOp::Sum,
            map_in: Expr::mul(v.clone(), v),
            out_buf: 1,
            post: vec![],
        },
    }
}

pub fn tk_pfabs() -> KernelSpec {
    let b = Dim::Sym("batch");
    let cols = Dim::Lit(PF_COUNT as u32);
    let obs = Dim::Lit(OBS_DIM as u32);
    let at = Expr::add(
        Expr::fma(Expr::Row, Expr::dim(obs), Expr::Col),
        Expr::ConstU32(SHAPE_DIM as u32),
    );
    KernelSpec {
        name: "tk_pfabs",
        dims: vec!["batch"],
        bufs: vec![
            buf("state", DType::F32, Shape::Mat(b, obs), Access::Read),
            buf("pfabs", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols,
            op: ReduceOp::Sum,
            map_in: Expr::mul(c(1000.0), Expr::un(UnOp::Abs, Expr::load(0, at))),
            out_buf: 1,
            post: vec![],
        },
    }
}

pub fn tk_pfmean() -> KernelSpec {
    let b = Dim::Sym("batch");
    let cols = Dim::Lit(PF_COUNT as u32);
    let act = Dim::Lit(ACTION_DIM as u32);
    let at = Expr::fma(Expr::Row, Expr::dim(act), Expr::Col);
    KernelSpec {
        name: "tk_pfmean",
        dims: vec!["batch"],
        bufs: vec![
            buf("action", DType::F32, Shape::Mat(b, act), Access::Read),
            buf("pfmean", DType::F32, Shape::Vec(b), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols,
            op: ReduceOp::Sum,
            map_in: Expr::mul(c(1.0 / (PF_COUNT as f32)), Expr::load(0, at)),
            out_buf: 1,
            post: vec![],
        },
    }
}

pub fn tk_harm() -> KernelSpec {
    let bh = Dim::Sym("bh");
    let hdim = Dim::Lit(SHAPE_DIM as u32);
    let act = Dim::Lit(ACTION_DIM as u32);
    let p = Expr::load(2, Expr::Row);
    let i = Expr::load(3, Expr::Row);
    let aidx = Expr::fma(p, Expr::dim(act), Expr::Col);
    let hidx = Expr::fma(i, Expr::dim(act), Expr::Col);
    KernelSpec {
        name: "tk_harm",
        dims: vec!["bh"],
        bufs: vec![
            buf("action", DType::F32, Shape::Vec(bh), Access::Read),
            buf("harm", DType::F32, Shape::Mat(hdim, act), Access::Read),
            buf("pids", DType::U32, Shape::Vec(bh), Access::Read),
            buf("iids", DType::U32, Shape::Vec(bh), Access::Read),
            buf("hdot", DType::F32, Shape::Vec(bh), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: bh,
            cols: act,
            op: ReduceOp::Sum,
            map_in: Expr::mul(
                c(1.0 / (ACTION_DIM as f32)),
                Expr::mul(Expr::load(1, hidx), Expr::load(0, aidx)),
            ),
            out_buf: 4,
            post: vec![],
        },
    }
}

fn sbase(idx: u32) -> Expr {
    Expr::fma(
        Expr::Row,
        Expr::ConstU32(OBS_DIM as u32),
        Expr::ConstU32(idx),
    )
}

fn abase(idx: u32) -> Expr {
    Expr::fma(
        Expr::Row,
        Expr::ConstU32(ACTION_DIM as u32),
        Expr::ConstU32(idx),
    )
}

pub fn tk_rew() -> KernelSpec {
    let b = Dim::Sym("batch");
    let obs = Dim::Lit(OBS_DIM as u32);
    let act = Dim::Lit(ACTION_DIM as u32);
    let a = Expr::mat(0);
    let u = Expr::un(UnOp::Abs, a);
    let vterm = Expr::add(
        Expr::max(Expr::sub(u.clone(), c(0.15)), c(0.0)),
        Expr::mul(c(0.5), Expr::mul(u.clone(), u)),
    );
    let lcfs = Expr::mul(
        c(0.05),
        Expr::un(
            UnOp::Sqrt,
            Expr::mul(Expr::load(2, Expr::Row), c(1.0 / 72.0)),
        ),
    );
    let ip_err = Expr::mul(c(1000.0), Expr::un(UnOp::Abs, Expr::load(1, sbase(91))));
    let pf_avg = Expr::mul(Expr::load(3, Expr::Row), c(1.0 / 16.0));
    let volt = Expr::mul(Expr::RedVal, c(1.0 / (ACTION_DIM as f32)));
    let oh_diff = Expr::mul(
        c(1000.0),
        Expr::un(
            UnOp::Abs,
            Expr::sub(Expr::load(1, sbase(88)), Expr::load(1, sbase(89))),
        ),
    );
    let rstep = smax5(
        [
            softplus(lcfs, LCFS_GOOD, LCFS_BAD),
            softplus(ip_err, IP_GOOD, IP_BAD),
            softplus(pf_avg, PF_GOOD, PF_BAD),
            softplus(volt, VOLT_GOOD, VOLT_BAD),
            softplus(oh_diff, OH_GOOD, OH_BAD),
        ],
        COMBINER_ALPHA as f32,
    );
    let acc = Expr::add(Expr::load(5, Expr::Row), rstep);
    KernelSpec {
        name: "tk_rew",
        dims: vec!["batch"],
        bufs: vec![
            buf("action", DType::F32, Shape::Mat(b, act), Access::Read),
            buf("state", DType::F32, Shape::Mat(b, obs), Access::Read),
            buf("lcfs", DType::F32, Shape::Vec(b), Access::Read),
            buf("pfabs", DType::F32, Shape::Vec(b), Access::Read),
            buf("vtmp", DType::F32, Shape::Vec(b), Access::Write),
            buf("rewards", DType::F32, Shape::Vec(b), Access::ReadWrite),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: b,
            cols: act,
            op: ReduceOp::Sum,
            map_in: vterm,
            out_buf: 4,
            post: vec![(5, acc)],
        },
    }
}

pub fn tk_dyn() -> KernelSpec {
    let b = Dim::Sym("batch");
    let obs = Dim::Lit(OBS_DIM as u32);
    let act = Dim::Lit(ACTION_DIM as u32);
    let hdim = Dim::Lit(SHAPE_DIM as u32);

    let st = Expr::mat(0);
    let a16 = Expr::load(1, abase(16));
    let a17 = Expr::load(1, abase(17));
    let a18 = Expr::load(1, abase(18));
    let pfm = Expr::load(2, Expr::Row);
    let c71 = Expr::bin(BinOp::Min, Expr::Col, c(71.0));
    let hidx = Expr::fma(Expr::Row, Expr::ConstU32(SHAPE_DIM as u32), c71.clone());
    let hdot = Expr::load(3, hidx);
    let mode = Expr::load(4, c71);

    let s_shape = Expr::sub(
        Expr::add(
            Expr::mul(c(1.018), st.clone()),
            Expr::mul(mode, Expr::sub(c(0.0045), Expr::mul(c(0.045), pfm))),
        ),
        Expr::mul(c(0.04), hdot),
    );
    let kcl = Expr::bin(
        BinOp::Min,
        Expr::max(Expr::sub(Expr::Col, c(72.0)), c(0.0)),
        c(15.0),
    );
    let apf = Expr::load(
        1,
        Expr::fma(Expr::Row, Expr::ConstU32(ACTION_DIM as u32), kcl),
    );
    let s_pf = Expr::add(
        Expr::add(Expr::mul(c(0.965), st.clone()), c(0.001)),
        Expr::mul(c(0.045), apf),
    );
    let s88 = Expr::sub(
        Expr::add(Expr::mul(c(1.008), st.clone()), c(0.006)),
        Expr::mul(c(0.06), a16.clone()),
    );
    let s89 = Expr::add(
        Expr::sub(Expr::mul(c(0.985), st.clone()), c(0.003)),
        Expr::mul(c(0.06), a17.clone()),
    );
    let s90 = Expr::add(Expr::mul(c(0.92), st), Expr::mul(c(0.10), a18.clone()));
    let oh_drv = Expr::add(
        Expr::mul(c(0.5), Expr::add(a16, a17)),
        Expr::mul(c(0.4), a18),
    );
    let s91_old = Expr::load(0, sbase(91));
    let s91 = Expr::sub(
        Expr::add(Expr::mul(c(1.015), s91_old), c(0.015)),
        Expr::mul(c(0.16), oh_drv),
    );
    let step1 = Expr::Param(0);
    let s92 = Expr::div(
        Expr::add(
            Expr::mul(step1.clone(), Expr::load(0, sbase(92))),
            s91.clone(),
        ),
        Expr::add(step1, c(1.0)),
    );

    let eq = |k: f32| Expr::sub(c(0.5), Expr::un(UnOp::Abs, Expr::sub(Expr::Col, c(k))));
    let out = Expr::sel(
        Expr::sub(c(71.5), Expr::Col),
        s_shape,
        Expr::sel(
            Expr::sub(c(87.5), Expr::Col),
            s_pf,
            Expr::sel(
                eq(88.0),
                s88,
                Expr::sel(
                    eq(89.0),
                    s89,
                    Expr::sel(eq(90.0), s90, Expr::sel(eq(91.0), s91, s92)),
                ),
            ),
        ),
    );
    KernelSpec {
        name: "tk_dyn",
        dims: vec!["batch"],
        bufs: vec![
            buf("state", DType::F32, Shape::Mat(b, obs), Access::Read),
            buf("action", DType::F32, Shape::Mat(b, act), Access::Read),
            buf("pfmean", DType::F32, Shape::Vec(b), Access::Read),
            buf("hdot", DType::F32, Shape::Mat(b, hdim), Access::Read),
            buf("mode", DType::F32, Shape::Vec(hdim), Access::Read),
            buf("next", DType::F32, Shape::Mat(b, obs), Access::Write),
        ],
        scalars: vec![sp("step1")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: b,
            cols: obs,
            stores: vec![(5, out)],
        },
    }
}

pub fn ir_specs() -> Vec<KernelSpec> {
    vec![
        tk_elu(),
        tk_tanh(),
        tk_shape(),
        tk_pfabs(),
        tk_pfmean(),
        tk_harm(),
        tk_rew(),
        tk_dyn(),
    ]
}

pub fn ir_program() -> Program {
    Program {
        name: "tokamak_ir",
        kernels: ir_specs(),
    }
}

pub fn static_tables() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let init = crate::init_state();
    let init_f32: Vec<f32> = init.iter().map(|&v| v as f32).collect();
    let mode: Vec<f32> = (0..SHAPE_DIM)
        .map(|i| (((i + 1) as f32) * 0.17).sin())
        .collect();
    let mut harm = Vec::with_capacity(SHAPE_DIM * ACTION_DIM);
    for i in 0..SHAPE_DIM {
        for j in 0..ACTION_DIM {
            harm.push((((i * 7 + j * 13) as f32) * 0.11).cos());
        }
    }
    (init_f32, mode, harm)
}

#[cfg(all(target_os = "macos", feature = "metal"))]
mod runner {
    use baux::iruop::KernelSpec;

    use super::{SHAPE_DIM, ir_program, ir_specs, static_tables};
    use crate::{ACTION_DIM, HIDDEN_DIM, OBS_DIM, STEPS, TOTAL_PARAMS};

    const W1_OFF: u32 = 0;
    const B1_OFF: u32 = (OBS_DIM * HIDDEN_DIM) as u32;
    const W2_OFF: u32 = B1_OFF + HIDDEN_DIM as u32;
    const B2_OFF: u32 = W2_OFF + (HIDDEN_DIM * HIDDEN_DIM) as u32;
    const W3_OFF: u32 = B2_OFF + HIDDEN_DIM as u32;
    const B3_OFF: u32 = W3_OFF + (HIDDEN_DIM * HIDDEN_DIM) as u32;
    const W4_OFF: u32 = B3_OFF + HIDDEN_DIM as u32;
    const B4_OFF: u32 = W4_OFF + (HIDDEN_DIM * ACTION_DIM) as u32;

    fn pair_ids(batch: usize, outd: usize) -> (Vec<u32>, Vec<u32>) {
        let mut pids = Vec::with_capacity(batch * outd);
        let mut jids = Vec::with_capacity(batch * outd);
        for p in 0..batch {
            for j in 0..outd {
                pids.push(p as u32);
                jids.push(j as u32);
            }
        }
        (pids, jids)
    }

    fn enc_spec(
        encoder: &metal::ComputeCommandEncoderRef,
        pipe: &metal::ComputePipelineState,
        spec: &KernelSpec,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[&metal::Buffer],
    ) -> Result<(), String> {
        let l = baux::irmsl::launch(spec, env)?;
        let words = baux::irmsl::arg_words(spec, env, scalars)?;
        encoder.set_compute_pipeline_state(pipe);
        for (i, b) in bufs.iter().enumerate() {
            encoder.set_buffer(i as u64, Some(b), 0);
        }
        encoder.set_bytes(
            bufs.len() as u64,
            (words.len() * 4) as u64,
            words.as_ptr().cast(),
        );
        encoder.dispatch_thread_groups(
            metal::MTLSize::new(
                u64::from(l.groups[0]),
                u64::from(l.groups[1]),
                u64::from(l.groups[2]),
            ),
            metal::MTLSize::new(u64::from(l.threads), 1, 1),
        );
        Ok(())
    }

    pub fn eval_ir(
        runtime: &baux::apple_gpu::Runtime,
        weights_batch: &[f32],
        count: usize,
    ) -> Result<Vec<f32>, String> {
        assert_eq!(weights_batch.len(), count * TOTAL_PARAMS);
        if count == 0 {
            return Ok(Vec::new());
        }
        let specs = ir_specs();
        let msl = baux::irmsl::emit_program(&ir_program())?;
        let p_elu = runtime.precise(&msl, "tokamak-ir", specs[0].name)?;
        let p_tanh = runtime.precise(&msl, "tokamak-ir", specs[1].name)?;
        let p_shape = runtime.precise(&msl, "tokamak-ir", specs[2].name)?;
        let p_pfabs = runtime.precise(&msl, "tokamak-ir", specs[3].name)?;
        let p_pfmean = runtime.precise(&msl, "tokamak-ir", specs[4].name)?;
        let p_harm = runtime.precise(&msl, "tokamak-ir", specs[5].name)?;
        let p_rew = runtime.precise(&msl, "tokamak-ir", specs[6].name)?;
        let p_dyn = runtime.precise(&msl, "tokamak-ir", specs[7].name)?;

        let (init_one, mode_v, harm_v) = static_tables();
        let mut state_v = Vec::with_capacity(count * OBS_DIM);
        for _ in 0..count {
            state_v.extend_from_slice(&init_one);
        }
        let (ph_v, ih_v) = pair_ids(count, SHAPE_DIM);
        let (pa_v, ja_v) = pair_ids(count, ACTION_DIM);
        let (ph2_v, jh2_v) = pair_ids(count, HIDDEN_DIM);

        let weights_b = runtime.buffer_with(weights_batch);
        let state_a = runtime.buffer_with(&state_v);
        let state_b = runtime.buffer::<f32>(count * OBS_DIM);
        let h1 = runtime.buffer::<f32>(count * HIDDEN_DIM);
        let h2 = runtime.buffer::<f32>(count * HIDDEN_DIM);
        let h3 = runtime.buffer::<f32>(count * HIDDEN_DIM);
        let raw = runtime.buffer::<f32>(count * HIDDEN_DIM);
        let action = runtime.buffer::<f32>(count * ACTION_DIM);
        let lcfs = runtime.buffer::<f32>(count);
        let pfabs = runtime.buffer::<f32>(count);
        let pfmean = runtime.buffer::<f32>(count);
        let hdot = runtime.buffer::<f32>(count * SHAPE_DIM);
        let vtmp = runtime.buffer::<f32>(count);
        let rewards = runtime.buffer_with(&vec![0.0f32; count]);
        let mode_b = runtime.buffer_with(&mode_v);
        let harm_b = runtime.buffer_with(&harm_v);
        let ph_b = runtime.buffer_with(&ph_v);
        let ih_b = runtime.buffer_with(&ih_v);
        let pa_b = runtime.buffer_with(&pa_v);
        let ja_b = runtime.buffer_with(&ja_v);
        let ph2_b = runtime.buffer_with(&ph2_v);
        let jh2_b = runtime.buffer_with(&jh2_v);

        let b_u = count as u32;
        let bh_u = (count * SHAPE_DIM) as u32;
        let bh2_u = (count * HIDDEN_DIM) as u32;
        let ba_u = (count * ACTION_DIM) as u32;
        let stride = TOTAL_PARAMS as u32;
        let env_b = [("batch", b_u)];
        let env_bh = [("bh", bh_u)];
        let env_fc1 = [
            ("rows", bh2_u),
            ("ind", OBS_DIM as u32),
            ("outd", HIDDEN_DIM as u32),
            ("woff", W1_OFF),
            ("boff", B1_OFF),
            ("stride", stride),
        ];
        let env_fc2 = [
            ("rows", bh2_u),
            ("ind", HIDDEN_DIM as u32),
            ("outd", HIDDEN_DIM as u32),
            ("woff", W2_OFF),
            ("boff", B2_OFF),
            ("stride", stride),
        ];
        let env_fc3 = [
            ("rows", bh2_u),
            ("ind", HIDDEN_DIM as u32),
            ("outd", HIDDEN_DIM as u32),
            ("woff", W3_OFF),
            ("boff", B3_OFF),
            ("stride", stride),
        ];
        let env_fc4 = [
            ("rows", ba_u),
            ("ind", HIDDEN_DIM as u32),
            ("outd", ACTION_DIM as u32),
            ("woff", W4_OFF),
            ("boff", B4_OFF),
            ("stride", stride),
        ];

        let cmd = runtime.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        for step in 0..STEPS {
            let (cur, nxt) = if step % 2 == 0 {
                (&state_a, &state_b)
            } else {
                (&state_b, &state_a)
            };
            enc_spec(
                enc,
                &p_elu,
                &specs[0],
                &env_fc1,
                &[],
                &[&weights_b, cur, &ph2_b, &jh2_b, &raw, &h1],
            )?;
            enc_spec(
                enc,
                &p_elu,
                &specs[0],
                &env_fc2,
                &[],
                &[&weights_b, &h1, &ph2_b, &jh2_b, &raw, &h2],
            )?;
            enc_spec(
                enc,
                &p_elu,
                &specs[0],
                &env_fc3,
                &[],
                &[&weights_b, &h2, &ph2_b, &jh2_b, &raw, &h3],
            )?;
            enc_spec(
                enc,
                &p_tanh,
                &specs[1],
                &env_fc4,
                &[],
                &[&weights_b, &h3, &pa_b, &ja_b, &raw, &action],
            )?;
            enc_spec(enc, &p_shape, &specs[2], &env_b, &[], &[cur, &lcfs])?;
            enc_spec(enc, &p_pfabs, &specs[3], &env_b, &[], &[cur, &pfabs])?;
            enc_spec(enc, &p_pfmean, &specs[4], &env_b, &[], &[&action, &pfmean])?;
            enc_spec(
                enc,
                &p_harm,
                &specs[5],
                &env_bh,
                &[],
                &[&action, &harm_b, &ph_b, &ih_b, &hdot],
            )?;
            enc_spec(
                enc,
                &p_rew,
                &specs[6],
                &env_b,
                &[],
                &[&action, cur, &lcfs, &pfabs, &vtmp, &rewards],
            )?;
            enc_spec(
                enc,
                &p_dyn,
                &specs[7],
                &env_b,
                &[(step + 1) as f32],
                &[cur, &action, &pfmean, &hdot, &mode_b, nxt],
            )?;
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        if cmd.status() != metal::MTLCommandBufferStatus::Completed {
            return Err(format!("tokamak IR command failed: {:?}", cmd.status()));
        }
        let mut out = vec![0.0f32; count];
        unsafe {
            std::ptr::copy_nonoverlapping(
                rewards.contents() as *const f32,
                out.as_mut_ptr(),
                count,
            );
        }
        Ok(out)
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub use runner::eval_ir;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate() {
        ir_program().validate().expect("tokamak IR validates");
        let msl = baux::irmsl::emit_program(&ir_program()).expect("tokamak IR MSL emits");
        for spec in ir_specs() {
            assert!(msl.contains(spec.name), "missing {}", spec.name);
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    #[test]
    fn test_parity() {
        use crate::TOTAL_PARAMS;

        let rt = baux::apple_gpu::Runtime::shared().expect("shared Metal runtime");
        for &count in &[1usize, 4, 8] {
            let mut weights = vec![0.0f32; count * TOTAL_PARAMS];
            for k in 1..count {
                for i in 0..TOTAL_PARAMS {
                    let u = baux::splitmix_f32((42 + k * TOTAL_PARAMS + i) as u64);
                    weights[k * TOTAL_PARAMS + i] = (u - 0.5) * 0.16;
                }
            }
            let got = eval_ir(&rt, &weights, count).expect("ir metal");
            let cpu_w: Vec<f64> = weights.iter().map(|&v| f64::from(v)).collect();
            let mut cpu_r = vec![0.0f64; count];
            crate::evaluate_batch(&cpu_w, count, &mut cpu_r);
            for k in 0..count {
                assert!(got[k].is_finite());
                assert!(
                    (got[k] - cpu_r[k] as f32).abs() < 1e-3,
                    "count={count} k={k} ir={} cpu={}",
                    got[k],
                    cpu_r[k]
                );
            }
        }
    }
}
