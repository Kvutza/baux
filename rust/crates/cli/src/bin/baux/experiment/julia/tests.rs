use crate::experiment::julia::config::{Config, is_ocean, opt_cfg};
use crate::experiment::julia::metal::objective_policy;
use crate::experiment::julia::metal_step::{MetalFiber, MetalJobSpec, typed_warmup};
use baux::artifact::inc::EvalOutcome;
use baux::config::OptimizerSpec;
use baux::{AffineKey, DomainFrame, prng};
use engine::{AnyBackend, OptBackend};
use ndarray::Array2;
use std::fs;

fn unit_domain(num_dim: usize) -> DomainFrame {
    let bounds = Array2::from_shape_fn((num_dim, 2), |(_, j)| if j == 0 { 0.0 } else { 1.0 });
    DomainFrame::new(bounds).expect("unit domain")
}

fn quad_score(row: &[u16], shift: f64) -> f64 {
    row.iter()
        .map(|&w| {
            let u = f64::from(baux::shm_slab::decode_half(w)).clamp(0.0, 1.0);
            -(u - shift).powi(2)
        })
        .sum()
}

#[test]
fn test_configs() {
    let oc_toml = r#"
version = 4
experiment = "oceananigans"
rounds = 2

[ocean]
task = "kelvin-helmholtz"
nx = 512
ny = 1
nz = 512
actuators = 4
steps = 10
disk = true

[optimizer]
algorithm = "bayesian-search"
candidates = 2
arms = 1
acquisition = "random"

[optimizer.perturbation]
sampler = "raasp"
num-pert = 4096

[optimizer.trust-region]
initial = 0.8
min = 0.0078125
max = 1.6
"#;
    let cfg: Config = baux::artifact::toml::from_str(oc_toml).expect("parse ocean v4");
    assert!(is_ocean(&cfg));
    assert_eq!(cfg.ocean.nx * cfg.ocean.nz * cfg.ocean.actuators, 1_048_576);
    assert!(cfg.ocean.disk);

    let fu_toml = r#"
version = 4
experiment = "fuse"
rounds = 2

[fuse]
case = "ARC"
workflow = "whole-facility"
objective = "min_capital_cost"
penalty = 50.0

[optimizer]
algorithm = "bayesian-search"
candidates = 4
arms = 2
acquisition = "upper-confidence-bound"
"#;
    let fcfg: Config = baux::artifact::toml::from_str(fu_toml).expect("parse fuse v4");
    assert!(!is_ocean(&fcfg));
    assert_eq!(fcfg.fuse.case, "ARC");
    assert_eq!(fcfg.fuse.workflow, "whole-facility");
}

#[test]
fn test_diskopt() {
    let toml_str = r#"
algorithm = "bayesian-search"
candidates = 4
arms = 2
acquisition = "random"

[perturbation]
sampler = "raasp"
num-pert = 128
raasp-fast = true

[trust-region]
initial = 0.8
min = 0.0078125
max = 1.6

[regional-search]
count = 2
sharing = "ellipsoid-ball"
allocation = "incumbent-ucb1"
controller = "turbo"
success-tolerance = 2
failure-tolerance = 3
"#;
    let spec: OptimizerSpec =
        baux::artifact::toml::from_str(toml_str).expect("parse optimizer spec");
    let cfg_opt = baux::OptimizerConfig::from_spec(&spec).expect("cfg_opt");
    let dim = 2048;
    let bounds = Array2::from_shape_fn((dim, 2), |(_, j)| if j == 0 { -1.0 } else { 1.0 });
    let domain = DomainFrame::new(bounds).expect("domain");
    let dir = std::env::temp_dir().join(format!("baux_disk_opt_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let job = MetalJobSpec::with_backend(
        42,
        domain,
        1,
        &spec,
        cfg_opt,
        None,
        AnyBackend::disk(dir.clone()),
    )
    .expect("disk job spec");
    let mut eng = job.prototype;
    assert_eq!(eng.device_name(), "disk");
    for r in 0..3 {
        let (next, u, _) = eng.ask(2, prng(42 + r as u64)).expect("ask");
        assert_eq!(u.nrows(), 2);
        let y = Array2::from_shape_fn((2, 1), |(i, _)| -((r + i) as f64));
        let (done, _) = next
            .tell(&u.view(), &y.view(), None, prng(100 + r as u64))
            .expect("tell");
        eng = done;
    }
    let _ = fs::remove_dir_all(&dir);
}

fn eval_unit(row: ndarray::ArrayView1<'_, f64>, shift: f64) -> f64 {
    row.iter()
        .map(|&u| -(u.clamp(0.0, 1.0) - shift).powi(2))
        .sum()
}

fn drive_julia<B: OptBackend>(
    cfg: &Config,
    n_obj: usize,
    backend: B,
    seed: u64,
) -> (&'static str, usize, f64, [u8; 32]) {
    let cfg_opt = opt_cfg(cfg, n_obj).expect("opt_cfg");
    let pol = objective_policy(cfg, n_obj, seed);
    let (warm, mut k) = typed_warmup(
        unit_domain(12),
        &cfg.optimizer,
        cfg_opt,
        pol,
        backend,
        AffineKey::new(seed),
    )
    .expect("warmup");
    let dev = warm.device_name();
    let eng = warm.into_engine();
    let (k1, k2) = k.split();
    k = k2;
    let init_n = eng.init_progress().map_or(2, |(_, g)| g.max(2));
    let (next, init_u, _) = eng.ask(init_n, prng(k1.into_key().0)).expect("init ask");
    let y0 = Array2::from_shape_fn((init_u.nrows(), n_obj), |(i, m)| {
        eval_unit(init_u.row(i), 0.3 + 0.1 * (m as f64))
    });
    let (k1, k2) = k.split();
    k = k2;
    let (mut cur, _) = next
        .tell(&init_u.view(), &y0.view(), None, prng(k1.into_key().0))
        .expect("init tell");
    for _ in 0..4 {
        let (k1, k2) = k.split();
        k = k2;
        let (r1, u, _) = cur.ask(2, prng(k1.into_key().0)).expect("ask");
        let y = Array2::from_shape_fn((u.nrows(), n_obj), |(i, m)| {
            eval_unit(u.row(i), 0.3 + 0.1 * (m as f64))
        });
        let (k1, k2) = k.split();
        k = k2;
        let (r2, _) = r1
            .tell(&u.view(), &y.view(), None, prng(k1.into_key().0))
            .expect("tell");
        cur = r2;
    }
    (
        dev,
        cur.num_obs(),
        cur.best_y().expect("best_y"),
        cur.digest(),
    )
}

#[test]
fn test_unified() {
    let morbo_toml = r#"
version = 4
experiment = "oceananigans"
rounds = 4

[manifold]
scale-x = true
metric-learning = true
noise-aware = true

[morbo]
regions = 4
alpha = 0.05
rescalarize = "on-propose"

[optimizer]
algorithm = "bayesian-search"
candidates = 64
arms = 2
acquisition = "upper-confidence-bound"

[optimizer.perturbation]
sampler = "raasp"
num-pert = 6

[optimizer.surrogate]
neighbors = 4
metric = "hyperbolic"
local-neighbors = 4

[optimizer.regional-search]
count = 2
sharing = "box-contain"
allocation = "incumbent-ucb1"
controller = "turbo"
success-tolerance = 2
failure-tolerance = 3
"#;
    let cfg: Config = baux::artifact::toml::from_str(morbo_toml).expect("parse unified morbo");
    let (d_cpu, n_cpu, b_cpu, dig_cpu) = drive_julia(&cfg, 2, engine::CpuBackend, 909);
    let (d_any, n_any, b_any, dig_any) = drive_julia(&cfg, 2, AnyBackend::Cpu, 909);
    assert_eq!(d_cpu, "cpu");
    assert_eq!(d_any, "cpu");
    assert_eq!(n_cpu, 10);
    assert_eq!(n_any, 10);
    assert_eq!(dig_cpu, dig_any);
    assert_eq!(b_cpu, b_any);
    assert!(b_cpu.is_finite());

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let (d_met, n_met, b_met, dig_met) = drive_julia(&cfg, 2, engine::MetalBackend, 909);
        let (d_am, n_am, b_am, dig_am) = drive_julia(&cfg, 2, AnyBackend::Metal, 909);
        assert_eq!(d_met, "metal");
        assert_eq!(d_am, "metal");
        assert_eq!(n_met, 12);
        assert_eq!(n_am, 12);
        assert_eq!(dig_met, dig_am);
        assert_eq!(b_met, b_am);
        assert!(b_met.is_finite());

        let single_toml = r#"
version = 4
experiment = "oceananigans"
backend = "metal"
rounds = 4

[optimizer]
algorithm = "single-state-bo"
distribution = "rademacher"

[optimizer.surrogate]
neighbors = 4
neighbor-rule = "risk-prefix"
metric = "hyperbolic"
local-neighbors = 4
fit = "fixed"
"#;
        let scfg: Config = baux::artifact::toml::from_str(single_toml).expect("parse single");
        let socfg = opt_cfg(&scfg, 1).expect("single opt");
        let sspec = MetalJobSpec::with_backend(
            314,
            unit_domain(12),
            1,
            &scfg.optimizer,
            socfg,
            None,
            AnyBackend::Metal,
        )
        .expect("spec");
        let mut sfiber = MetalFiber::new(sspec);
        assert_eq!(sfiber.engine.as_ref().unwrap().device_name(), "metal");
        for _ in 0..4 {
            let row = sfiber.prepare_proposal().expect("single prepare");
            let out = EvalOutcome {
                scores: vec![quad_score(&row, 0.5)],
                viol: 0.0,
                cost_us: 5,
            };
            let _ = sfiber
                .commit_eval(&out, &|s| (-s).max(0.0))
                .expect("single commit");
        }
        assert!(sfiber.best_score.is_finite());
    }
}
