//! macOS Metal job runner, extracted from `metal.rs`.
//!
//! Included only where the Metal execution path or its tests compile
//! (see the `job` module declaration in `metal.rs`); no per-item cfg
//! flags inside this module.

use std::path::Path;
use std::time::Instant;

use crate::experiment::julia::metal_step::{MetalFiber, MetalJobSpec};
use crate::experiment::tokamak::ckpt;

impl MetalFiber {
    pub fn prepare_batch(&mut self) -> Result<Vec<Vec<u16>>, String> {
        self.prepare_n(self.spec.arms())
    }
}

pub(crate) fn metal_job<F, L>(
    spec: &MetalJobSpec,
    ckpt_dir: Option<&Path>,
    loss_fn: L,
    mut eval_fn: F,
) -> Result<(ckpt::LiveCkpt, Vec<u16>), String>
where
    F: FnMut(&[Vec<u16>]) -> Result<(Vec<f64>, Vec<f64>, u64), String>,
    L: Fn(f64) -> f64,
{
    let saved = match ckpt_dir {
        Some(dir) => ckpt::load_meta(dir, spec.rep)?,
        None => None,
    };
    let saved_n = saved
        .as_ref()
        .map_or(0, |s| s.completed_round.min(spec.rounds));
    let mut st = ckpt::LiveCkpt::empty(spec.rounds);
    st.elapsed_seconds = saved.as_ref().map_or(0.0, |s| s.elapsed_seconds);
    st.worker_seconds = saved.as_ref().map_or(0.0, |s| s.worker_seconds);
    let mut fiber = MetalFiber::new(spec.clone());
    let every = ckpt::ckpt_interval();
    let mut chunk_t0 = Instant::now();

    for round in 1..=spec.rounds {
        if round == saved_n + 1 {
            chunk_t0 = Instant::now();
        }
        let rows = fiber.prepare_batch()?;
        let (scores, viols, dt_us) = if let Some(ref sv) = saved
            && round <= saved_n
        {
            let vl = sv.eval_viols.get(round - 1).copied().unwrap_or(0.0);
            (sv.eval_scores[round - 1].clone(), vec![vl; rows.len()], 0)
        } else {
            eval_fn(&rows)?
        };
        let rec = fiber.commit_batch(&scores, &viols, dt_us, &loss_fn)?;
        st.worker_seconds += (dt_us as f64) * 1.0e-6;
        st.best_score = rec.best_score;
        st.initial_error = fiber.initial_error;
        st.total_accepts = fiber.total_accepts as usize;
        st.best_scores.push(rec.best_score);
        st.best_viols.push(rec.best_viol);
        st.eval_scores.push(scores);
        st.eval_viols.push(rec.eval_viol);
        st.completed_round = round;
        if let Some(dir) = ckpt_dir
            && round > saved_n
            && round % every == 0
            && round < spec.rounds
        {
            st.elapsed_seconds += chunk_t0.elapsed().as_secs_f64();
            chunk_t0 = Instant::now();
            ckpt::save_meta(dir, spec.rep, &st)?;
        }
    }
    if spec.rounds > saved_n {
        st.elapsed_seconds += chunk_t0.elapsed().as_secs_f64();
    }
    Ok((st, fiber.best_row))
}
