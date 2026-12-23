//! Configuration schemas for Julia experiments.

use baux::config::{AcquisitionSpec, OptimizerSpec};
use deser::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[deser(rename_all = "kebab-case")]
pub enum Backend {
    #[default]
    Auto,
    Metal,
    HostRam,
    HostDisk,
}

#[derive(Clone, Deserialize, Serialize)]
#[deser(deny_unknown_fields, rename_all = "kebab-case")]
pub struct MorboCfg {
    #[deser(default = def_mreg())]
    pub regions: usize,
    #[deser(default = def_alpha())]
    pub alpha: f64,
    #[deser(default)]
    pub preferences: Vec<f32>,
    #[deser(default)]
    pub scales: Vec<f32>,
    #[deser(default = def_rescal())]
    pub rescalarize: baux::Rescalarize,
}

impl Default for MorboCfg {
    fn default() -> Self {
        Self {
            regions: def_mreg(),
            alpha: def_alpha(),
            preferences: Vec::new(),
            scales: Vec::new(),
            rescalarize: def_rescal(),
        }
    }
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[deser(default, deny_unknown_fields, rename_all = "kebab-case")]
pub struct ManifoldCfg {
    pub scale_x: bool,
    pub metric_learning: bool,
    pub stiefel_rank: Option<usize>,
    pub calibrate_alpha: Option<f64>,
    pub noise_aware: bool,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[deser(default, deny_unknown_fields, rename_all = "kebab-case")]
pub struct PerturbCfg {
    pub scale: Option<f64>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
#[deser(default, deny_unknown_fields, rename_all = "kebab-case")]
pub struct DistributionCfg {
    pub uniform: bool,
}

#[derive(Clone, Deserialize, Serialize)]
#[deser(deny_unknown_fields, rename_all = "kebab-case")]
pub struct OceanCfg {
    #[deser(default = def_task())]
    pub task: String,
    #[deser(default = def_64())]
    pub nx: usize,
    #[deser(default = one_usize())]
    pub ny: usize,
    #[deser(default = def_64())]
    pub nz: usize,
    #[deser(default = def_act())]
    pub actuators: usize,
    #[deser(default = def_steps())]
    pub steps: usize,
    #[deser(default = def_dt())]
    pub dt: f64,
    #[deser(default = def_bound())]
    pub bound: f64,
    #[deser(default)]
    pub objectives: Vec<String>,
    #[deser(default)]
    pub disk: bool,
}

impl Default for OceanCfg {
    fn default() -> Self {
        Self {
            task: def_task(),
            nx: def_64(),
            ny: one_usize(),
            nz: def_64(),
            actuators: def_act(),
            steps: def_steps(),
            dt: def_dt(),
            bound: def_bound(),
            objectives: Vec::new(),
            disk: false,
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[deser(deny_unknown_fields, rename_all = "kebab-case")]
pub struct FuseCfg {
    #[deser(default = def_case())]
    pub case: String,
    #[deser(default = def_workflow())]
    pub workflow: String,
    #[deser(default = def_obj())]
    pub objective: String,
    #[deser(default)]
    pub objectives: Vec<String>,
    #[deser(default)]
    pub constraints: Vec<String>,
    #[deser(default = def_penalty())]
    pub penalty: f64,
}

impl Default for FuseCfg {
    fn default() -> Self {
        Self {
            case: def_case(),
            workflow: def_workflow(),
            objective: def_obj(),
            objectives: Vec::new(),
            constraints: Vec::new(),
            penalty: def_penalty(),
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
#[deser(deny_unknown_fields, rename_all = "kebab-case")]
pub struct Config {
    pub version: u32,
    pub experiment: String,
    pub rounds: usize,
    #[deser(default = one_u32())]
    pub repetitions: u32,
    #[deser(default)]
    pub backend: Backend,
    pub optimizer: OptimizerSpec,
    #[deser(default)]
    pub ocean: OceanCfg,
    #[deser(default)]
    pub fuse: FuseCfg,
    pub morbo: Option<MorboCfg>,
    pub manifold: Option<ManifoldCfg>,
    pub perturbation: Option<PerturbCfg>,
    pub distribution: Option<DistributionCfg>,
}

const fn def_mreg() -> usize {
    4
}
const fn def_alpha() -> f64 {
    0.05
}
const fn def_rescal() -> baux::Rescalarize {
    baux::Rescalarize::OnRestart
}
fn def_task() -> String {
    "kelvin-helmholtz".into()
}
const fn def_64() -> usize {
    64
}
const fn one_usize() -> usize {
    1
}
const fn def_act() -> usize {
    2
}
const fn def_steps() -> usize {
    20
}
const fn def_dt() -> f64 {
    0.04
}
const fn def_bound() -> f64 {
    0.25
}
fn def_case() -> String {
    "ARC".into()
}
fn def_workflow() -> String {
    "stationary-plasma".into()
}
fn def_obj() -> String {
    "max_fusion".into()
}
const fn def_penalty() -> f64 {
    25.0
}
const fn one_u32() -> u32 {
    1
}

#[inline]
pub fn is_ocean(cfg: &Config) -> bool {
    cfg.experiment == "oceananigans"
}

pub fn obj_count(cfg: &Config) -> usize {
    let explicit = if is_ocean(cfg) {
        cfg.ocean.objectives.len()
    } else {
        cfg.fuse.objectives.len()
    };
    if explicit > 0 {
        return explicit;
    }
    if let Some(m) = &cfg.morbo {
        if !m.scales.is_empty() {
            return m.scales.len();
        }
        if !m.preferences.is_empty() {
            return m.preferences.len();
        }
    }
    if let OptimizerSpec::BayesianSearch {
        acquisition: AcquisitionSpec::Pareto { scales },
        ..
    } = &cfg.optimizer
        && !scales.is_empty()
    {
        return scales.len();
    }
    1
}

pub fn fuse_objs(cfg: &Config) -> String {
    if cfg.fuse.objectives.is_empty() {
        cfg.fuse.objective.clone()
    } else {
        cfg.fuse.objectives.join(",")
    }
}

pub fn fuse_key(cfg: &Config) -> String {
    let fc = &cfg.fuse;
    format!(
        "{}|{}|{}|{}|{}",
        fc.case,
        fc.workflow,
        fuse_objs(cfg),
        fc.penalty,
        fc.constraints.join(",")
    )
}

pub fn ocean_key(cfg: &Config) -> String {
    let oc = &cfg.ocean;
    format!(
        "{}|{}|{}|{}|{}|{}|{}|{}",
        oc.task,
        oc.nx,
        oc.ny,
        oc.nz,
        oc.actuators,
        oc.steps,
        oc.dt,
        obj_count(cfg)
    )
}

pub fn scalar_score(scores: &[f64], row: usize, n_obj: usize) -> f64 {
    let base = row * n_obj;
    scores[base..base + n_obj].iter().sum()
}

fn check_manifold(cfg: &Config) -> Result<(), String> {
    let Some(ref mf) = cfg.manifold else {
        return Ok(());
    };
    if mf.stiefel_rank == Some(0) {
        return Err("manifold.stiefel-rank must be positive".into());
    }
    if let Some(alpha) = mf.calibrate_alpha
        && (!alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0)
    {
        return Err("manifold.calibrate-alpha must lie in (0, 1)".into());
    }
    Ok(())
}

fn check_morbo(cfg: &Config) -> Result<(), String> {
    let Some(ref m) = cfg.morbo else {
        return Ok(());
    };
    let n_obj = obj_count(cfg);
    if m.regions == 0 {
        return Err("morbo.regions must be positive".into());
    }
    if !m.alpha.is_finite() || m.alpha < 0.0 {
        return Err("morbo.alpha must be finite and nonnegative".into());
    }
    if !m.preferences.is_empty()
        && (m.preferences.len() != n_obj
            || m.preferences.iter().any(|w| !w.is_finite() || *w <= 0.0))
    {
        return Err(
            "morbo.preferences must supply one positive finite weight per objective".into(),
        );
    }
    if !m.scales.is_empty()
        && (m.scales.len() != n_obj || m.scales.iter().any(|s| !s.is_finite() || *s <= 0.0))
    {
        return Err("morbo.scales must supply one positive finite scale per objective".into());
    }
    Ok(())
}

pub fn metal_ok(cfg: &Config) -> Result<(), String> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return Err("metal backend requires macOS with Metal feature".into());
    }
    check_manifold(cfg)?;
    check_morbo(cfg)?;
    engine::UnifiedEngine::check_metal(&cfg.optimizer).map_err(|e| e.to_string())
}

fn configure_manifold(
    cfg_opt: &mut baux::optimizer_config::OptimizerConfig,
    manifold: Option<&ManifoldCfg>,
) {
    let Some(mf) = manifold else {
        return;
    };
    if mf.noise_aware {
        cfg_opt.noise_aware = true;
    }
    let baux::optimizer_config::SurrogateConfig::ENN(ref mut enn) = cfg_opt.surrogate else {
        return;
    };
    if mf.scale_x {
        enn.scale_x = true;
    }
    if mf.metric_learning {
        enn.metric_learning = baux::layout::MetricLearning::Auto;
    }
    if let Some(rank) = mf.stiefel_rank {
        enn.stiefel_rank = Some(rank);
    }
    if let Some(alpha) = mf.calibrate_alpha {
        enn.calibrate_alpha = Some(alpha);
    }
}

fn configure_morbo(
    cfg_opt: &mut baux::optimizer_config::OptimizerConfig,
    n_obj: usize,
    morbo: Option<&MorboCfg>,
    noise: bool,
) {
    if n_obj < 2 {
        if noise
            && let baux::trust_region::TrustRegionConfig::Morbo(ref mut ms) = cfg_opt.trust_region
        {
            ms.noise_aware = true;
        }
        return;
    }
    let len = match cfg_opt.trust_region.clone() {
        baux::trust_region::TrustRegionConfig::Turbo(l) => l,
        baux::trust_region::TrustRegionConfig::Morbo(ms) => ms.length,
    };
    let (alpha, rescal) = match morbo {
        Some(m) => (m.alpha, m.rescalarize),
        None => (0.05, baux::Rescalarize::OnRestart),
    };
    cfg_opt.trust_region =
        baux::trust_region::TrustRegionConfig::Morbo(baux::trust_region::MorboTRSettings {
            num_metrics: n_obj,
            alpha,
            length: len,
            rescalarize: rescal,
            noise_aware: noise || cfg_opt.noise_aware,
        });
}

pub fn opt_cfg(
    cfg: &Config,
    n_obj: usize,
) -> Result<baux::optimizer_config::OptimizerConfig, String> {
    let mut cfg_opt = baux::optimizer_config::OptimizerConfig::from_spec(&cfg.optimizer)
        .map_err(|e| e.to_string())?;
    let noise = cfg.manifold.as_ref().is_some_and(|m| m.noise_aware);
    configure_manifold(&mut cfg_opt, cfg.manifold.as_ref());
    configure_morbo(&mut cfg_opt, n_obj, cfg.morbo.as_ref(), noise);
    Ok(cfg_opt)
}
