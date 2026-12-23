use super::{Experiment, Workload};
use crate::BenchConfig;
use ::executor::target::{Cpu, State};
use ::plan::plan::CompiledPlan;
use ::synth::synth::{Algorithm, Choice, Executable, Graph, Kernels, Module, Policy, Recipe};
use ::uop::uop::BinOp;
use baux::semantics::autotune::HardwareProfile;
use std::time::Duration;

fn fast_bench() -> BenchConfig {
    BenchConfig {
        warmup: 2,
        iters: 3,
        pairs: 3,
        rel_margin: 0.02,
        min_margin: 0.0,
        max_tail: 5.0,
        tail_weight: 0.1,
    }
}

#[test]
fn test_arguments() -> Result<(), String> {
    let mut g = Graph::default();
    let x = g.input(2, 3)?;
    let mut test = Experiment::new(Policy::new(HardwareProfile::CpuNeon), "test", 2);
    test.tolerance.absolute = f64::NAN;
    assert!(test.compile(&g, &[x], [&[], &[]], || Ok(Cpu)).is_err());
    Ok(())
}

struct MockModel {
    module: Module,
    exec: Executable,
    delay_us: u64,
    corrupt: bool,
    nan_out: bool,
}

struct MockJob {
    good: Module,
    bad: Module,
    nan: Module,
    inputs: [Vec<Vec<f32>>; 2],
}

impl MockJob {
    fn new() -> Result<Self, String> {
        let build = |scale: f32| -> Result<Module, String> {
            let mut g = Graph::default();
            let x = g.input(2, 4)?;
            let k = g.scalar(scale)?;
            let y = g.binary(BinOp::Mul, x, k)?;
            g.lower(&[y], Default::default())
        };
        let build_nan = || -> Result<Module, String> {
            let mut g = Graph::default();
            let x = g.input(2, 4)?;
            let z = g.scalar(0.0)?;
            let nan = g.binary(BinOp::Div, z, z)?;
            let y = g.binary(BinOp::Add, x, nan)?;
            g.lower(&[y], Default::default())
        };
        Ok(Self {
            good: build(2.0)?,
            bad: build(3.0)?,
            nan: build_nan()?,
            inputs: [
                vec![vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.5, 0.25, -0.75]],
                vec![vec![-0.5, 4.0, 1.5, -3.0, 2.0, 0.1, -2.2, 1.8]],
            ],
        })
    }
}

impl Workload for MockJob {
    type Device = Cpu;
    type Model = MockModel;

    fn choices(&self, _policy: Policy) -> Vec<Choice> {
        vec![
            Choice {
                algorithm: Algorithm::Chain,
                recipe: Recipe::Separate,
                rank: Some(0),
            }, // corrupt -> rejected
            Choice {
                algorithm: Algorithm::Chain,
                recipe: Recipe::Fuse,
                rank: Some(0),
            }, // NaN -> rejected
            Choice {
                algorithm: Algorithm::Original,
                recipe: Recipe::Separate,
                rank: Some(1),
            }, // duplicate of baseline -> counted in duplicates
            Choice {
                algorithm: Algorithm::Original,
                recipe: Recipe::Fuse,
                rank: None,
            }, // valid & fast -> promoted
        ]
    }

    fn build(&self, choice: Choice, _policy: Policy) -> Result<MockModel, String> {
        let (module, delay_us, corrupt, nan_out) = match (choice.algorithm, choice.recipe) {
            (Algorithm::Chain, Recipe::Separate) => (&self.bad, 10, true, false),
            (Algorithm::Chain, Recipe::Fuse) => (&self.nan, 10, false, true),
            (Algorithm::Original, Recipe::Fuse) => (&self.good, 0, false, false),
            _ => (&self.good, 800, false, false),
        };
        let recipe = if choice.recipe == Recipe::Fuse && choice.algorithm == Algorithm::Original {
            Recipe::Sink
        } else {
            Recipe::Separate
        };
        let mut exec = module.graph.clone().compile(recipe)?;
        if choice.recipe == Recipe::Fuse && choice.algorithm == Algorithm::Original {
            exec.specs[0].0.schedule.vec_width = 4;
        }
        Ok(MockModel {
            module: module.clone(),
            exec,
            delay_us,
            corrupt,
            nan_out,
        })
    }

    fn parts(model: &MockModel) -> (&CompiledPlan, &Kernels) {
        (&model.exec.plan, &model.exec.specs)
    }

    fn load(&self, model: &MockModel, case: usize) -> Result<State<Cpu>, String> {
        let mut st = State::new(Cpu, model.exec.plan.clone(), &model.exec.specs, vec![])?;
        model.module.bind(&mut st, &self.inputs[case % 2])?;
        Ok(st)
    }

    fn run(&self, model: &MockModel, st: State<Cpu>) -> Result<State<Cpu>, String> {
        if model.delay_us > 0 {
            std::thread::sleep(Duration::from_micros(model.delay_us));
        }
        let _ = (model.corrupt, model.nan_out);
        st.run()
    }
}

#[test]
fn test_mockrace() -> Result<(), String> {
    let job = MockJob::new()?;
    let hist = std::env::temp_dir().join(format!("baux_synth_mock_{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&hist);
    let mut exp = Experiment::new(Policy::new(HardwareProfile::CpuNeon), "mock-cpu", 8);
    exp.bench = fast_bench();
    exp.history = Some(hist.clone());

    let sel = exp.select(&job)?;
    assert_eq!(sel.winner.recipe, Recipe::Fuse);
    assert_eq!(sel.duplicates, 1, "expected 1 duplicate baseline choice");
    assert_eq!(sel.trials.len(), 3, "2 rejected + 1 promoted");
    assert!(
        sel.trials[0].rejection.is_some(),
        "corrupt candidate rejected"
    );
    assert!(sel.trials[1].rejection.is_some(), "NaN candidate rejected");
    assert!(sel.trials[2].verdict.is_some_and(|v| v.promoted));
    assert!(sel.cache_error.is_none());

    // Fresh-state restoration: winner runs cleanly from step 0.
    let fresh = job.load(&sel.model, 0)?;
    assert_eq!(fresh.step(), 0);
    let done = job.run(&sel.model, fresh)?;
    assert_eq!(done.step(), 1);
    let out = sel.model.module.read(&done)?;
    assert_eq!(out[0][0], 2.0);

    // Second run replays history hint and prioritizes winner first.
    let sel2 = exp.select(&job)?;
    assert_eq!(sel2.hint, Some(sel.winner));
    assert_eq!(sel2.winner, sel.winner);
    let _ = std::fs::remove_file(&hist);
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn test_metalchain() -> Result<(), String> {
    use crate::plan_metal::Metal;
    use ::uop::uop::FpMode;
    use ::uop::uop::GemmOp;
    use ::uop::uop::UnOp;
    let Ok(metal) = Metal::shared() else {
        return Ok(());
    };
    let mut g = Graph::default();
    let a = g.input(64, 8)?;
    let b = g.input(8, 256)?;
    let c = g.input(256, 8)?;
    let ab = g.dot(GemmOp::Nn, a, b)?;
    let abc = g.dot(GemmOp::Nn, ab, c)?;
    let out = g.unary(UnOp::Tanh, abc)?;
    let mk = |seed: usize| -> Vec<Vec<f32>> {
        [64 * 8, 8 * 256, 256 * 8]
            .into_iter()
            .enumerate()
            .map(|(k, n)| {
                (0..n)
                    .map(|i| (((i * 7 + k * 13 + seed) % 19) as f32 - 9.0) * 0.05)
                    .collect()
            })
            .collect()
    };
    let (in0, in1) = (mk(1), mk(2));
    let mut policy = Policy::new(HardwareProfile::Metal4);
    policy.arithmetic = FpMode::Relaxed;
    let mut exp = Experiment::new(policy, "apple-m4", 4);
    exp.bench = fast_bench();
    exp.tolerance.absolute = 5e-3;
    exp.tolerance.relative = 5e-3;
    let sel = exp.compile(&g, &[out], [&in0, &in1], || Ok(metal.clone()))?;
    for t in &sel.trials {
        println!(
            "metal_chain {:?}: launches={} scratch={}B err=({:.2e},{:.2e}) verdict={:?} rej={:?}",
            t.choice,
            t.launches,
            t.scratch,
            t.error.max_abs,
            t.error.max_rel,
            t.verdict,
            t.rejection
        );
    }
    assert!(sel.trials.iter().any(|t| t.rejection.is_none()));
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn test_metaldense() -> Result<(), String> {
    use super::DenseCfg;
    use crate::plan_metal::Metal;
    use ::uop::uop::TileSchedule;
    use bayesop::lower::{OptMode, TrainCfg, dense::train_source};
    use bayesop::model::GraphSpec;

    let Ok(metal) = Metal::shared() else {
        return Ok(());
    };
    let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
    let seq = 32u32;
    let t0: Vec<u32> = (0..seq).map(|i| (i * 5 + 1) % 48).collect();
    let l0: Vec<u32> = (0..seq).map(|i| (i * 5 + 2) % 48).collect();
    let t1: Vec<u32> = (0..seq).map(|i| (i * 7 + 3) % 48).collect();
    let l1: Vec<u32> = (0..seq).map(|i| (i * 7 + 4) % 48).collect();
    let cfg = TrainCfg::for_seq(seq, OptMode::EquilDiag);
    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
    let src = train_source(&g, cfg, sched)?;
    let policy = Policy::new(HardwareProfile::Metal4);
    let mut exp = Experiment::new(policy, "apple-m4", 3);
    exp.bench = fast_bench();
    exp.tolerance.absolute = 5e-3;
    exp.tolerance.relative = 5e-3;
    let dcfg = DenseCfg {
        seed: 42,
        lr: 0.025,
        elr: 0.025,
        batches: [(&t0, &l0), (&t1, &l1)],
    };
    let sel = exp.select_train(src, dcfg, || Ok(metal.clone()))?;
    for t in &sel.trials {
        println!(
            "metal_dense {:?}: launches={} scratch={}B err=({:.2e},{:.2e}) verdict={:?} rej={:?}",
            t.choice,
            t.launches,
            t.scratch,
            t.error.max_abs,
            t.error.max_rel,
            t.verdict,
            t.rejection
        );
    }
    assert!(sel.trials.iter().any(|t| t.rejection.is_none()));
    Ok(())
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn test_metalmhc() -> Result<(), String> {
    use super::MhcJobCfg;
    use crate::plan_metal::Metal;
    use ::belief::belief::ProxKind;
    use ::uop::uop::TileSchedule;
    use bayesop::lower::{MhcCfg, mhc::mhc_source};
    use bayesop::model::{HeadKind, ModelConfig, YarnConfig};

    let Ok(metal) = Metal::shared() else {
        return Ok(());
    };
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::UniformNegs {
            vocab: 256,
            negs: 8,
        },
        arch: Default::default(),
    };
    let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
    let src = mhc_source(&model, cfg, sched, 0)?;
    let t0: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 256).collect();
    let l0: Vec<u32> = (0..16).map(|i| (i * 11 + 7) % 256).collect();
    let t1: Vec<u32> = (0..16).map(|i| (i * 13 + 5) % 256).collect();
    let l1: Vec<u32> = (0..16).map(|i| (i * 13 + 9) % 256).collect();
    let policy = Policy::new(HardwareProfile::Metal4);
    let mut exp = Experiment::new(policy, "apple-m4", 3);
    exp.bench = fast_bench();
    exp.tolerance.absolute = 5e-3;
    exp.tolerance.relative = 5e-3;
    let mcfg = MhcJobCfg {
        seed: 42,
        lr: 0.08,
        elr: 0.22,
        batches: [(&t0, &l0), (&t1, &l1)],
    };
    let sel = exp.select_mhc(src, mcfg, || Ok(metal.clone()))?;
    for t in &sel.trials {
        println!(
            "metal_mhc {:?}: launches={} scratch={}B err=({:.2e},{:.2e}) verdict={:?} rej={:?}",
            t.choice,
            t.launches,
            t.scratch,
            t.error.max_abs,
            t.error.max_rel,
            t.verdict,
            t.rejection
        );
    }
    assert!(sel.trials.iter().any(|t| t.rejection.is_none()));
    Ok(())
}

/// Slice-1 measurement for self-adjusting plan execution: chained step
/// signatures `(op + spec content + producer signatures)` across synthesis
/// candidates from one shared source. Prints cross-candidate hit rate and
/// common-prefix lengths; asserts only that candidates were built.
#[test]
fn test_reuse() -> Result<(), String> {
    use ::plan::plan::{CompiledPlan, PlanOp, PlanStep};
    use ::uop::uop::FpMode;
    use ::uop::uop::TileSchedule;
    use bayesop::lower::{OptMode, TrainCfg, dense::train_source};
    use bayesop::model::GraphSpec;
    use std::collections::{BTreeSet, HashMap};

    fn h64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn collw(steps: &[PlanStep], out: &mut Vec<u32>) {
        for s in steps {
            for w in &s.writes {
                out.push(w.0);
            }
            if let PlanOp::Repeat { body, .. } = &s.op {
                collw(body, out);
            }
        }
    }

    fn stepsig(
        step: &PlanStep,
        specs: &Kernels,
        prod: &HashMap<u32, u64>,
        ext: &HashMap<u32, u64>,
    ) -> u64 {
        let getp = |id: u32| prod.get(&id).or_else(|| ext.get(&id)).copied().unwrap_or(0);
        let mut key = String::new();
        match &step.op {
            PlanOp::Kernel {
                name,
                spec_idx,
                dims,
                scalars,
            } => {
                key += &format!(
                    "K{name}|{dims:?}|{scalars:?}|{:?}|{:?}",
                    specs[*spec_idx].0, specs[*spec_idx].1
                );
            }
            PlanOp::Opaque { name, symbol } => {
                key += &format!("O{name}|{symbol}");
            }
            PlanOp::Collective { kind, axis } => {
                key += &format!("C{kind:?}|{axis}");
            }
            PlanOp::Indirect {
                name,
                grid_val,
                spec_idx,
            } => {
                key += &format!(
                    "I{name}|{}|{:?}|{:?}",
                    getp(grid_val.0),
                    specs[*spec_idx].0,
                    specs[*spec_idx].1
                );
            }
            PlanOp::Repeat { name, trips, body } => {
                let mut inner = prod.clone();
                let mut chain = String::new();
                for st in body {
                    let sg = stepsig(st, specs, &inner, ext);
                    chain += &format!("{sg}|");
                    let mut ws = Vec::new();
                    collw(std::slice::from_ref(st), &mut ws);
                    for w in ws {
                        inner.insert(w, sg);
                    }
                }
                key += &format!("R{name}|{trips}|{chain}");
            }
        }
        for r in &step.reads {
            key += &format!("|r{}", getp(r.0));
        }
        h64(key.as_bytes())
    }

    fn sigs(plan: &CompiledPlan, specs: &Kernels) -> Vec<u64> {
        let mut written: BTreeSet<u32> = BTreeSet::new();
        let mut all = Vec::new();
        collw(&plan.steps, &mut all);
        for w in all {
            written.insert(w);
        }
        let mut ext: HashMap<u32, u64> = HashMap::new();
        let mut ord = 0u32;
        for v in &plan.values {
            if !written.contains(&v.id.0) {
                let key = format!(
                    "ext{ord}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{:?}|{}",
                    v.dtype, v.layout, v.view, v.sharding, v.ownership, v.bytes, v.lane, v.epoch
                );
                ext.insert(v.id.0, h64(key.as_bytes()));
                ord += 1;
            }
        }
        let mut prod: HashMap<u32, u64> = HashMap::new();
        let mut out = Vec::new();
        for step in &plan.steps {
            let sg = stepsig(step, specs, &prod, &ext);
            out.push(sg);
            let mut ws = Vec::new();
            collw(std::slice::from_ref(step), &mut ws);
            for w in ws {
                prod.insert(w, sg);
            }
        }
        out
    }

    let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
    let cfg = TrainCfg::for_seq(32, OptMode::EquilDiag);
    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
    let src = train_source(&g, cfg, sched)?;
    let mut crelaxed = Policy::new(HardwareProfile::CpuNeon);
    crelaxed.arithmetic = FpMode::Relaxed;
    let mut mrelaxed = Policy::new(HardwareProfile::Metal4);
    mrelaxed.arithmetic = FpMode::Relaxed;
    let policies: Vec<(&str, Policy)> = vec![
        ("cpu", Policy::new(HardwareProfile::CpuNeon)),
        ("cpurelx", crelaxed),
        ("metal", Policy::new(HardwareProfile::Metal4)),
        ("mtlrelx", mrelaxed),
        ("cuda", Policy::new(HardwareProfile::CudaSm90a)),
    ];
    let mut cands: Vec<(String, CompiledPlan, Kernels)> = Vec::new();
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        for (pname, pol) in &policies {
            for rank in [None, Some(0), Some(1)] {
                let mut tp = src.clone().compile(recipe)?;
                match pol.specialize(&mut tp.plan, &mut tp.specs, rank) {
                    Ok(()) => {}
                    Err(e) => {
                        eprintln!("reuse skip {recipe:?}/{pname}/{rank:?}: {e}");
                        continue;
                    }
                }
                cands.push((format!("{recipe:?}/{pname}/{rank:?}"), tp.plan, tp.specs));
            }
        }
    }
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut base: Vec<u64> = Vec::new();
    let mut total = 0usize;
    let mut hits = 0usize;
    for (idx, (name, plan, specs)) in cands.iter().enumerate() {
        let ss = sigs(plan, specs);
        if idx == 0 {
            base = ss.clone();
        }
        let prefix = ss.iter().zip(&base).take_while(|(a, b)| a == b).count();
        let mut hit = 0usize;
        for s in &ss {
            if seen.contains(s) {
                hit += 1;
            }
            seen.insert(*s);
        }
        eprintln!(
            "reuse cand {name}: steps={} hits_vs_prev={} prefix_vs_first={}",
            ss.len(),
            hit,
            prefix
        );
        total += ss.len();
        hits += hit;
    }
    eprintln!(
        "reuse total steps={total} cross_hits={hits} rate={:.3} unique={} cands={}",
        if total == 0 {
            0.0
        } else {
            hits as f64 / total as f64
        },
        seen.len(),
        cands.len()
    );
    assert!(total > 0);
    Ok(())
}
