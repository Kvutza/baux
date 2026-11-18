//! Persistent native rewards across BO candidates.

use super::decode::Rollout;
use crate::config::{GenerationReward, GenerationTask};
use crate::text::ByteDecoder;
use baux::artifact::json::Value;
use std::path::Path;

#[allow(clippy::large_enum_variant)]
pub(super) enum Evaluator {
    Reconstruction(super::reconstruction::Reconstruction),
    Contrast(super::code_contrast::Scorer),
    Execution(super::code_environment::Executor),
}

impl Evaluator {
    pub(super) fn new(
        reward: &GenerationReward,
        tasks: &[GenerationTask],
        tokenizer: Option<&ByteDecoder>,
    ) -> Result<Option<Self>, String> {
        if let GenerationReward::CodeExecution {
            environment,
            interpreter,
            timeout_ms,
        } = reward
        {
            return Ok(Some(Self::Execution(
                super::code_environment::Executor::new(environment, interpreter, *timeout_ms)?,
            )));
        }
        if let GenerationReward::CodeContrastive { max_ngram, .. }
        | GenerationReward::DraftedCode { max_ngram, .. } = reward
        {
            return Ok(Some(Self::Contrast(super::code_contrast::Scorer::new(
                *max_ngram,
            ))));
        }
        if matches!(
            reward,
            GenerationReward::CodeReconstruction | GenerationReward::CodeObjectives { .. }
        ) {
            return Ok(Some(Self::Reconstruction(
                super::reconstruction::Reconstruction::new(
                    tasks,
                    tokenizer.ok_or("code_reconstruction requires the corpus tokenizer")?,
                )?,
            )));
        }
        if matches!(reward, GenerationReward::FrozenQwen { .. }) {
            return Err("frozen_qwen evaluator has been retired; use native Pisa-1 rewards".into());
        }
        Ok(None)
    }

    pub(super) fn score(
        &mut self,
        tokenizer: Option<&ByteDecoder>,
        tasks: &[GenerationTask],
        rollouts: &[Rollout],
        path: &Path,
    ) -> Result<Vec<f32>, String> {
        match self {
            Self::Execution(_) => {
                Err("execution requires independent objective observations".into())
            }
            Self::Contrast(evaluator) => evaluator.score(
                tokenizer.ok_or("code contrast requires the corpus tokenizer")?,
                tasks,
                rollouts,
                path,
            ),
            Self::Reconstruction(evaluator) => evaluator.score(
                tokenizer.ok_or("code_reconstruction requires the corpus tokenizer")?,
                tasks,
                rollouts,
                path,
            ),
        }
    }

    pub(super) fn audit(
        &mut self,
        tasks: &[GenerationTask],
        tokenizer: Option<&ByteDecoder>,
    ) -> Result<Option<Value>, String> {
        match self {
            Self::Execution(executor) => executor.audit().map(Some),
            Self::Contrast(scorer) => scorer
                .audit(
                    tasks,
                    tokenizer.ok_or("code contrast requires a tokenizer")?,
                )
                .map(Some),
            Self::Reconstruction(_) => Ok(None),
        }
    }

    pub(super) fn execute(
        &mut self,
        tokenizer: &ByteDecoder,
        rollouts: &[Rollout],
        path: &Path,
    ) -> Result<super::code_environment::RewardResult, String> {
        let Self::Execution(executor) = self else {
            return Err("missing execution evaluator".into());
        };
        executor.score(tokenizer, rollouts, path)
    }
}
