use std::path::Path;

use tooling::build::BuildSystem;

pub(crate) mod hardcaml;
pub(crate) mod julia;
pub(crate) mod ocaml;
mod pretrain;
pub(crate) mod tokamak;

pub(crate) fn prepare_pretrain(
    root: &Path,
    spec: &mut baux::config::ExperimentSpec,
    rounds: Option<u32>,
    engine: BuildSystem,
) -> Result<(), String> {
    if spec.experiment != baux::ExperimentKind::Pretrain {
        return Err("pretraining accepts version-4 pretraining experiments".into());
    }
    validate_authored(spec)?;
    if let Some(generation) = spec.generation.take() {
        spec.generation = Some(generation.resolve(root)?);
    }
    if let Some(rounds) = rounds {
        spec.rounds = rounds;
    } else if spec.rounds < 128 {
        return Err("pretraining experiments require at least 128 rounds".into());
    }
    pretrain::prepare(root, spec, engine)?;
    pretrain::resolve(root, spec)
}

fn validate_authored(spec: &baux::config::ExperimentSpec) -> Result<(), String> {
    if spec.output.is_some() || spec.train.is_some() || spec.validation.is_some() {
        return Err(
            "authored pretraining configs select recipe; output, train, and validation exist only in frozen run records"
                .into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_authored;

    const BASE: &str = "version=4\n\
        experiment='pretrain'\n\
        model='mhc4'\n\
        recipe='stack-v3-rust-go-v1'\n\
        objective='cross-entropy'\n\
        [optimizer]\n\
        algorithm='muon'\n";

    #[test]
    fn authored_paths() {
        let clean = baux::config::ExperimentSpec::parse(BASE).unwrap();
        assert!(validate_authored(&clean).is_ok());
        for field in [
            "output='run'\n",
            "train='train.bauxptn'\n",
            "validation='validation.bauxptn'\n",
        ] {
            let text = if field.starts_with("output") {
                BASE.replacen(
                    "experiment='pretrain'\n",
                    &format!("experiment='pretrain'\n{field}"),
                    1,
                )
            } else {
                BASE.replacen(
                    "recipe='stack-v3-rust-go-v1'\n",
                    &format!("recipe='stack-v3-rust-go-v1'\n{field}"),
                    1,
                )
            };
            let spec = baux::config::ExperimentSpec::parse(&text).unwrap();
            assert!(validate_authored(&spec).is_err());
        }
    }
}
