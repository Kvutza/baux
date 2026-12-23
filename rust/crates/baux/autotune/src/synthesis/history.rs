//! Reusable plan hints keyed by execution signature.

use super::super::code_digest;
use super::Workload;
use ::msl::metal;
use ::plan::plan::{PlanOp, PlanStep};
use ::synth::synth::{Choice, Kernels, Policy};
use ::tileir::tileir;
use ::uop::uop::KernelSpec;
use baux::artifact::autotune::{append_jsonl, read_manifest};
use baux::semantics::autotune::HardwareProfile;
use std::fmt::Write;
use std::path::Path;

#[derive(deser::Serialize, deser::Deserialize)]
pub(super) struct Entry {
    pub exact: String,
    pub family: String,
    pub decision: String,
    pub base_ns: f64,
    pub time_ns: f64,
    pub tail_ns: f64,
    pub max_error: f64,
    pub approved: bool,
    pub rejection: Option<String>,
}

pub(super) struct Key {
    pub exact: String,
    pub family: String,
}

fn sm(hw: HardwareProfile) -> Option<u32> {
    match hw {
        HardwareProfile::CudaSm80 => Some(80),
        HardwareProfile::CudaSm90a => Some(90),
        HardwareProfile::CudaSm100a => Some(100),
        _ => None,
    }
}

fn code(spec: &KernelSpec, hw: HardwareProfile) -> Result<String, String> {
    if hw == HardwareProfile::Metal4 {
        let source = metal::emit_metal(spec)?;
        return Ok(code_digest(&[
            source.as_bytes(),
            &[u8::from(spec.schedule.relax_fp)],
        ]));
    }
    if let Some(sm) = sm(hw) {
        let bytes = tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3)?;
        return Ok(code_digest(&[&bytes]));
    }
    Ok(code_digest(&[format!("{spec:?}").as_bytes()]))
}

fn grids(
    hw: HardwareProfile,
    steps: &[PlanStep],
    specs: &Kernels,
    out: &mut String,
) -> Result<(), String> {
    for step in steps {
        match &step.op {
            PlanOp::Repeat { body, .. } => grids(hw, body, specs, out)?,
            PlanOp::Kernel { spec_idx, dims, .. } => {
                let spec = &specs.get(*spec_idx).ok_or("undefined kernel")?.0;
                if hw == HardwareProfile::Metal4 {
                    let _ = write!(out, "{:?}", metal::launch(spec, dims)?);
                } else if sm(hw).is_some() {
                    let _ = write!(out, "{:?}", tileir::tile_grid(spec, dims)?);
                }
            }
            _ => (),
        }
    }
    Ok(())
}

/// Match the emitted program and launch, including operand bindings, layout,
/// phase barriers, scalar values and loop counts. A nominal tile change that
/// generates identical code and dispatches earns no measurement credit.
pub(super) fn digest<W: Workload>(model: &W::Model, hw: HardwareProfile) -> Result<String, String> {
    let (plan, specs) = W::parts(model);
    let mut program = format!("{plan:?}");
    for (spec, _) in specs {
        program.push_str(&code(spec, hw)?);
    }
    grids(hw, &plan.steps, specs, &mut program)?;
    Ok(code_digest(&[program.as_bytes()]))
}

impl Key {
    pub fn new<W: Workload>(model: &W::Model, digest: &str, policy: Policy, device: &str) -> Self {
        let (_, specs) = W::parts(model);
        let mut family = String::new();
        for (spec, _) in specs {
            let _ = write!(family, "{}:{:?};", spec.pattern.kind(), spec.bufs);
        }
        let space = format!(
            "synthesis-v1/{}/{:?}/{device}",
            option_env!("CARGO_PKG_VERSION").unwrap_or("0.0.8"),
            policy
        );
        Self {
            exact: code_digest(&[space.as_bytes(), digest.as_bytes()]),
            family: code_digest(&[space.as_bytes(), family.as_bytes()]),
        }
    }

    /// A hit is exclusively an ordering hint. Every reuse recompiles,
    /// differentially validates and competes with the live incumbent.
    pub fn prioritize(
        &self,
        path: &Path,
        choices: &mut [Choice],
    ) -> Result<Option<Choice>, String> {
        if !path.exists() {
            return Ok(None);
        }
        let raw = read_manifest(path)?;
        let mut prior = None;
        for line in raw.lines().rev() {
            let Ok(entry) = deser_json::from_str::<Entry>(line) else {
                continue;
            };
            if !entry.approved || entry.family != self.family {
                continue;
            }
            let Some(pos) = choices
                .iter()
                .position(|c| format!("{c:?}") == entry.decision)
            else {
                continue;
            };
            if entry.exact == self.exact {
                prior = Some(pos);
                break;
            }
            prior.get_or_insert(pos);
        }
        if let Some(pos) = prior {
            choices[..=pos].rotate_right(1);
            return Ok(Some(choices[0]));
        }
        Ok(None)
    }

    pub fn record(&self, path: &Path, trial: &super::search::Trial) -> Result<(), String> {
        let v = trial.verdict;
        let record = Entry {
            exact: self.exact.clone(),
            family: self.family.clone(),
            decision: format!("{:?}", trial.choice),
            base_ns: v.map_or(0., |r| r.base.p50_ns),
            time_ns: v.map_or(0., |r| r.cand.p50_ns),
            tail_ns: v.map_or(0., |r| r.cand.p99_ns),
            max_error: trial.error.max_abs,
            approved: v.is_some_and(|r| r.promoted),
            rejection: trial.rejection.clone(),
        };
        let line = deser_json::to_string(&record).map_err(|e| e.to_string())?;
        append_jsonl(path, &line)
    }
}
