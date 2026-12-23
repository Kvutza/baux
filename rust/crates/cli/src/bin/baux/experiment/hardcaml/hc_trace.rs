use super::architecture::Design;
use super::worker::Worker;
use super::{flow, matvec};
use baux::artifact::json::{self, Value, json};
use deser::Serialize;
use std::collections::HashSet;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

pub(super) fn number(value: &Value, key: &str) -> Result<f64, String> {
    value[key]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("missing or nonfinite worker field {key}"))
}

#[derive(Default, Serialize)]
pub(super) struct OptimizerProfile {
    pub(super) create_seconds: f64,
    pub(super) ask_seconds: f64,
    pub(super) tell_seconds: f64,
}

pub(super) fn timed<T>(
    seconds: &mut f64,
    action: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    let start = Instant::now();
    let result = action();
    *seconds += start.elapsed().as_secs_f64();
    result
}

pub(super) struct Trace {
    pub(super) file: fs::File,
    pub(super) evaluations: usize,
    pub(super) cycles: usize,
    pub(super) construction_seconds: f64,
    pub(super) simulation_seconds: f64,
    pub(super) cache_misses: usize,
    pub(super) designs: HashSet<Design>,
    pub(super) inner: OptimizerProfile,
    pub(super) outer: OptimizerProfile,
}

impl Trace {
    pub(super) fn new(path: &Path) -> Result<Self, String> {
        Ok(Self {
            file: fs::File::create(path).map_err(|e| e.to_string())?,
            evaluations: 0,
            cycles: 0,
            construction_seconds: 0.0,
            simulation_seconds: 0.0,
            cache_misses: 0,
            designs: HashSet::new(),
            inner: OptimizerProfile::default(),
            outer: OptimizerProfile::default(),
        })
    }

    pub(super) fn evaluate(
        &mut self,
        worker: &mut Worker,
        d: Design,
        target: u32,
        weights: &[f64],
        context: &Value,
    ) -> Result<Value, String> {
        let start = Instant::now();
        let observation = worker.evaluate(d, target, weights, context)?;
        let cycles = observation["cycles"].as_u64().ok_or("missing cycles")? as usize
            + observation["reset_and_check_cycles"]
                .as_u64()
                .ok_or("missing overhead cycles")? as usize;
        if worker.is_flow() {
            flow::check_cycles(&observation, cycles)?;
        }
        if worker.is_matrix() {
            matvec::check_cycles(&observation, cycles)?;
        }
        if worker
            .expected_cycles(d, weights.len(), context)
            .is_some_and(|expected| cycles != expected)
        {
            return Err("cycle budget disagrees with simulated circuit".into());
        }
        self.evaluations += 1;
        self.designs.insert(d);
        self.cycles += cycles;
        self.construction_seconds += number(&observation["construction"], "seconds")?;
        self.simulation_seconds +=
            number(&observation["simulation_and_reference_check"], "seconds")?;
        self.cache_misses += usize::from(observation["cache_hit"].as_bool() == Some(false));
        json::write_line(
            &mut self.file,
            &json!({"context": context, "evaluation": self.evaluations,
            "roundtrip_seconds": start.elapsed().as_secs_f64(), "observation": observation}),
        )
        .map_err(|e| e.to_string())?;
        Ok(observation)
    }
}

pub(super) fn provenance(output: &Path) -> Result<(), String> {
    let switch = std::env::var("BAUX_OCAML_SWITCH").unwrap_or_else(|_| "5.2.0+ox".into());
    for (name, arguments) in [
        (
            "compiler.txt",
            vec![
                "exec",
                "--switch",
                switch.as_str(),
                "--",
                "ocamlopt",
                "-config",
            ],
        ),
        (
            "packages.txt",
            vec![
                "list",
                "--switch",
                switch.as_str(),
                "--installed",
                "--columns=name,version",
            ],
        ),
    ] {
        let result = Command::new("opam")
            .args(arguments)
            .output()
            .map_err(|e| e.to_string())?;
        if !result.status.success() {
            return Err(format!("cannot record {name}"));
        }
        fs::write(output.join(name), result.stdout).map_err(|e| e.to_string())?;
    }
    let system = Command::new("uname")
        .arg("-a")
        .output()
        .map_err(|e| e.to_string())?;
    if !system.status.success() {
        return Err("cannot record host platform".into());
    }
    fs::write(output.join("host.txt"), system.stdout).map_err(|e| e.to_string())
}
