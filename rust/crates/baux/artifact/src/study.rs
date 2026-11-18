//! Canonical `baux.manifest.v1` study execution IR lowered from Python specs.

use std::collections::BTreeSet;

use deser::{Deserialize, Serialize};
use deser_value::Value;

pub const MANIFEST_SCHEMA: &str = "baux.manifest.v1";

/// Single executable configuration cell in a flat lowered study.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[deser(deny_unknown_fields)]
pub struct StudyCell {
    pub env_id: String,
    pub arm_id: String,
    pub cell_id: String,
    #[deser(default)]
    pub baseline: bool,
    #[deser(default)]
    pub factors: Vec<(String, String)>,
    pub experiment: String,
    pub rounds: u32,
    pub repetitions: u32,
    #[deser(default)]
    pub canonical_toml: String,
    pub value: crate::artifact::json::Value,
}

/// Flat compiled study specification containing rungs, policy, and lowered
/// cells.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[deser(deny_unknown_fields)]
pub struct CompiledStudy {
    #[deser(default)]
    pub is_multi: bool,
    #[deser(default)]
    pub rungs: Vec<u32>,
    #[deser(default)]
    pub seed: u64,
    pub cells: Vec<StudyCell>,
}

impl CompiledStudy {
    /// Parse a flat JSON study manifest and canonicalize every cell's TOML
    /// body.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let mut study: Self = crate::artifact::json::from_str(text)
            .map_err(|e| format!("parse study manifest: {e}"))?;
        study.normalize()?;
        Ok(study)
    }

    /// Parse a JSON value into a canonicalized study.
    pub fn from_value(value: Value) -> Result<Self, String> {
        let text = crate::artifact::json::to_string(&value)
            .map_err(|e| format!("encode study value: {e}"))?;
        Self::from_json(&text)
    }

    /// Apply uniform execution-time scalar overrides and recanonicalize cells.
    pub fn apply_overrides(
        &mut self,
        rounds: Option<u32>,
        reps: Option<u32>,
        device: Option<&str>,
        seed: Option<u64>,
    ) -> Result<(), String> {
        if let Some(s) = seed {
            self.seed = s;
        }
        for cell in &mut self.cells {
            if let Some(r) = rounds {
                cell.rounds = r;
                if let Some(map) = cell.value.as_map_mut() {
                    map.insert("rounds", Value::from(u64::from(r)));
                }
            }
            if let Some(rep) = reps {
                cell.repetitions = rep;
                if let Some(map) = cell.value.as_map_mut() {
                    map.insert("repetitions", Value::from(u64::from(rep)));
                }
            }
            if let Some(dev) = device {
                let norm = match dev {
                    "metal" | "resident-metal" => "resident-metal",
                    "cpu" | "host-ram" => "host-ram",
                    "disk" | "host-disk" => "host-disk",
                    "auto" => "auto",
                    other => {
                        return Err(format!(
                            "unsupported study device '{other}'; expected auto/metal/cpu/disk"
                        ));
                    }
                };
                if let Some(map) = cell.value.as_map_mut() {
                    map.insert("backend", Value::from(norm));
                }
            }
            cell.canonical_toml.clear();
        }
        self.normalize()
    }

    /// Filter study cells to requested arm IDs and/or task IDs, preserving each
    /// selected environment's baseline cell for paired statistical validity.
    pub fn filter_cells(&mut self, arms: &[String], tasks: &[String]) -> Result<(), String> {
        if !tasks.is_empty() {
            let known_tasks: BTreeSet<String> =
                self.cells.iter().map(|c| c.env_id.clone()).collect();
            for req in tasks {
                let matched = known_tasks
                    .iter()
                    .any(|k| k == req || k.contains(req.as_str()));
                if !matched {
                    let avail = known_tasks.into_iter().collect::<Vec<_>>().join(", ");
                    return Err(format!("unknown task filter '{req}'; available: [{avail}]"));
                }
            }
            self.cells.retain(|c| {
                tasks
                    .iter()
                    .any(|req| &c.env_id == req || c.env_id.contains(req.as_str()))
            });
        }
        if !arms.is_empty() {
            let known_arms: BTreeSet<String> =
                self.cells.iter().map(|c| c.arm_id.clone()).collect();
            for req in arms {
                if !known_arms.contains(req) {
                    let avail = known_arms.into_iter().collect::<Vec<_>>().join(", ");
                    return Err(format!("unknown arm filter '{req}'; available: [{avail}]"));
                }
            }
            let keep: BTreeSet<&str> = arms.iter().map(String::as_str).collect();
            self.cells
                .retain(|c| c.baseline || keep.contains(c.arm_id.as_str()));
        }
        self.normalize()
    }

    fn normalize(&mut self) -> Result<(), String> {
        if self.cells.is_empty() {
            return Err("study manifest contains no cells".into());
        }
        let mut envs: Vec<String> = Vec::new();
        for cell in &self.cells {
            if !envs.contains(&cell.env_id) {
                envs.push(cell.env_id.clone());
            }
        }
        for env in &envs {
            let has_base = self.cells.iter().any(|c| &c.env_id == env && c.baseline);
            if !has_base
                && let Some(first) = self
                    .cells
                    .iter()
                    .find(|c| &c.env_id == env)
                    .map(|c| c.arm_id.clone())
            {
                for cell in &mut self.cells {
                    if &cell.env_id == env && cell.arm_id == first {
                        cell.baseline = true;
                    }
                }
            }
        }
        let mut seen = BTreeSet::new();
        for cell in &mut self.cells {
            if !seen.insert(cell.cell_id.clone()) {
                return Err(format!("duplicate study cell_id '{}'", cell.cell_id));
            }
            if cell.rounds == 0 {
                return Err(format!("cell '{}' requires rounds > 0", cell.cell_id));
            }
            if cell.repetitions == 0 {
                return Err(format!("cell '{}' requires repetitions > 0", cell.cell_id));
            }
            if cell.canonical_toml.is_empty() {
                let mut header = String::new();
                if self.seed != 0 {
                    header = format!("# study-seed = {}\n", self.seed);
                }
                let body = crate::artifact::toml::pretty_string(&cell.value)
                    .map_err(|e| format!("serialize cell '{}': {e}", cell.cell_id))?;
                cell.canonical_toml = format!("{header}{body}");
            }
        }
        self.is_multi = self.is_multi || self.cells.len() > 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
        "rungs": [5, 10],
        "seed": 7,
        "cells": [
            {
                "env_id": "tokamak-tokagym",
                "arm_id": "base",
                "cell_id": "tokamak-tokagym__base",
                "baseline": false,
                "experiment": "tokamak-tokagym",
                "rounds": 10,
                "repetitions": 4,
                "value": {
                    "version": 4,
                    "experiment": "tokamak-tokagym",
                    "backend": "resident-metal",
                    "rounds": 10,
                    "repetitions": 4,
                    "optimizer": {
                        "algorithm": "bayesian-search",
                        "acquisition": "random",
                        "candidates": 4,
                        "arms": 1
                    }
                }
            },
            {
                "env_id": "tokamak-tokagym",
                "arm_id": "enn",
                "cell_id": "tokamak-tokagym__enn",
                "baseline": false,
                "experiment": "tokamak-tokagym",
                "rounds": 10,
                "repetitions": 4,
                "value": {
                    "version": 4,
                    "experiment": "tokamak-tokagym",
                    "backend": "resident-metal",
                    "rounds": 10,
                    "repetitions": 4,
                    "optimizer": {
                        "algorithm": "bayesian-search",
                        "acquisition": "upper-confidence-bound",
                        "candidates": 4,
                        "arms": 1
                    }
                }
            }
        ]
    }"#;

    #[test]
    fn json_roundtrip() {
        let mut study = CompiledStudy::from_json(SAMPLE).expect("valid study json");
        assert!(study.is_multi);
        assert_eq!(study.seed, 7);
        assert_eq!(study.cells.len(), 2);
        assert!(study.cells[0].baseline);
        assert!(!study.cells[1].baseline);
        assert!(study.cells[0].canonical_toml.contains("tokamak-tokagym"));

        study
            .apply_overrides(Some(25), Some(5), Some("cpu"), Some(0))
            .expect("overrides");
        assert_eq!(study.seed, 0);
        assert_eq!(study.cells[0].rounds, 25);
        assert_eq!(study.cells[0].repetitions, 5);
        assert!(study.cells[0].canonical_toml.contains("host-ram"));

        study
            .filter_cells(&["base".into()], &["tokagym".into()])
            .expect("filter");
        assert_eq!(study.cells.len(), 1);
        assert!(study.filter_cells(&["missing".into()], &[]).is_err());
    }

    #[test]
    fn rejects_unknown() {
        let bad = r#"{"bogus": 1, "cells": []}"#;
        assert!(CompiledStudy::from_json(bad).is_err());
    }
}
