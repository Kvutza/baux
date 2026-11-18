//! Host-side distance readout and selected candidate materialization for
//! `SearchState`.

use super::propose::fresh_scratch;
use super::*;
use crate::apple_gpu::thread_group;

impl SearchState {
    pub fn sample_distances(mut self, root_seed: u64) -> Result<(Self, Vec<Vec<f64>>), String> {
        autoreleasepool(|| {
            self.check_idle()?;
            if self.history == 0 {
                return Err(
                    "Measure the initial Metal BF16 incumbent before sampling distances".into(),
                );
            }
            self = self.prepare_scratch();
            unsafe {
                self.decision.contents().cast::<Decision>().write(Decision {
                    root_seed,
                    valid: 0,
                    ..Decision::default()
                });
            }
            let pool_count = self.pool_layout.count() as usize;
            let cand_groups = pool_count.div_ceil(4).max(1) as u64;
            let pairs = self.resident_history.div_ceil(2).max(1);
            let base_index = self.identities[..self.history]
                .iter()
                .position(|&identity| identity == self.base_id)
                .unwrap_or(0);
            let command = self.runtime.queue.new_command_buffer();
            self.encode_pool(command, self.pool_params(root_seed));
            let select_params = self.select_params(root_seed, RoundConfig::default(), None);
            let reducer = command.new_compute_command_encoder();
            reducer.set_compute_pipeline_state(&self.reduction_pipeline);
            for (index, buffer) in [
                &*self.partials,
                &*self.pool_geometry,
                &*self.pool_aggregates,
            ]
            .iter()
            .enumerate()
            {
                reducer.set_buffer(index as u64, Some(buffer), 0);
            }
            reducer.set_bytes(
                3,
                size_of::<SelectionParams>() as u64,
                (&select_params as *const SelectionParams).cast(),
            );
            reducer.dispatch_thread_groups(
                metal::MTLSize {
                    width: pairs as u64,
                    height: cand_groups,
                    depth: 1,
                },
                thread_group(256),
            );
            reducer.end_encoding();
            finish(command)?;

            let aggregates = read::<Partial>(&self.pool_aggregates, pairs * pool_count);
            let matrix = self.distance_matrix(
                &select_params,
                &aggregates,
                base_index,
                pool_count,
                root_seed,
            );
            Ok((self, matrix))
        })
    }

    fn distance_matrix(
        &self,
        select_params: &SelectionParams,
        aggregates: &[Partial],
        base_index: usize,
        pool_count: usize,
        root_seed: u64,
    ) -> Vec<Vec<f64>> {
        let mut matrix_f64 = vec![vec![0.0_f64; self.history]; pool_count];
        unsafe {
            let dst = self.pool_distances.contents().cast::<f32>();
            for (candidate, row_f64) in matrix_f64.iter_mut().enumerate() {
                let norm = aggregates[candidate].squared;
                for (row, cell) in row_f64.iter_mut().enumerate() {
                    let base_d = if self.implicit_history {
                        self.pairwise_distances[base_index * MAX_HISTORY + row]
                    } else {
                        0.0
                    };
                    *cell = f64::from(base_d + norm);
                }
                for row in (0..self.resident_history).step_by(2) {
                    let aggregate = aggregates[(row / 2) * pool_count + candidate];
                    let first_index = if self.implicit_history {
                        select_params.resident_indices[row] as usize
                    } else {
                        row
                    };
                    if first_index < self.history {
                        row_f64[first_index] = f64::from(aggregate.anchor);
                    }
                    if row + 1 < self.resident_history {
                        let second_index = if self.implicit_history {
                            select_params.resident_indices[row + 1] as usize
                        } else {
                            row + 1
                        };
                        if second_index < self.history {
                            row_f64[second_index] = f64::from(aggregate.rejected);
                        }
                    }
                }
                if select_params.axis_enabled != 0 {
                    let axis_cand = self.axis_candidate(root_seed, candidate).unwrap_or(0.0);
                    for (row, cell) in row_f64.iter_mut().enumerate() {
                        let delta = axis_cand - select_params.axis_history[row];
                        let val = (*cell as f32) + select_params.axis_weight * delta * delta;
                        *cell = f64::from(val);
                    }
                }
                for (row, &val) in row_f64.iter().enumerate() {
                    dst.add(candidate * self.history + row).write(val as f32);
                }
            }
        }
        matrix_f64
    }

    #[allow(clippy::too_many_arguments)]
    pub fn materialize_selected(
        mut self,
        root_seed: u64,
        selected: usize,
        score: f32,
        predicted_mean: f32,
        predicted_standard_error: f32,
        incumbent_mean: f32,
        incumbent_standard_error: f32,
        neighbors: u32,
        incumbent_neighbors: u32,
        pool_predictions: &[(f32, f32, f32)],
    ) -> Result<(Self, (Buffer, Proposals)), String> {
        autoreleasepool(|| {
            self.check_idle()?;
            let pool_count = self.pool_layout.count() as usize;
            if selected >= pool_count {
                return Err("Selected candidate index exceeds pool count".into());
            }
            let prev = read::<Decision>(&self.decision, 1)[0];
            let already_materialized =
                pool_count == 1 && selected == 0 && prev.valid == 0 && prev.root_seed == root_seed;
            let mut candidate_means = [f32::NAN; 4];
            let mut candidate_standard_errors = [f32::NAN; 4];
            let mut candidate_scores = [f32::NAN; 4];
            for (slot, &(mean, se, cand_score)) in pool_predictions.iter().take(4).enumerate() {
                candidate_means[slot] = mean;
                candidate_standard_errors[slot] = se;
                candidate_scores[slot] = cand_score;
            }
            fresh_scratch(&self.runtime, &mut self.candidate_scores);
            fresh_scratch(&self.runtime, &mut self.selected_indices_gpu);
            unsafe {
                let cs_ptr = self.candidate_scores.contents().cast::<CandidateScore>();
                for cand in 0..pool_count {
                    let (mean, se, cand_score) = pool_predictions.get(cand).copied().unwrap_or((
                        f32::NAN,
                        f32::NAN,
                        f32::NAN,
                    ));
                    cs_ptr.add(cand).write(CandidateScore {
                        mean,
                        standard_error: se,
                        score: cand_score,
                        neighbors: if cand == selected { neighbors } else { 0 },
                        changed: 1,
                        invalid: u32::from(!cand_score.is_finite()),
                    });
                }
                self.selected_indices_gpu
                    .contents()
                    .cast::<u32>()
                    .write(selected as u32);
            }
            let decision = Decision {
                index: selected as u32,
                valid: 1,
                root_seed,
                seed: self.procedural_seed(root_seed, selected),
                radius: self.radius(selected),
                score,
                mode: self.sampler.shader(),
                num_selected: 1,
                predicted_mean,
                predicted_standard_error,
                incumbent_mean,
                incumbent_standard_error,
                neighbors,
                incumbent_neighbors,
                candidate_means,
                candidate_standard_errors,
                candidate_scores,
            };
            fresh_scratch(&self.runtime, &mut self.decision);
            unsafe {
                self.decision.contents().cast::<Decision>().write(decision);
            }
            let start = Instant::now();
            if !already_materialized {
                fresh_scratch(&self.runtime, &mut self.proposal);
                let command = self.runtime.queue.new_command_buffer();
                self.encode_row(command);
                finish(command)?;
            }
            let (state, proposal) = self.publish_start(start)?;
            let row = (*state.proposal).clone();
            Ok((state, (row, proposal)))
        })
    }

    pub fn materialize_selection(
        self,
        root_seed: u64,
        selection: &baux::semantics::optimizer::PoolSelection,
    ) -> Result<(Self, (Buffer, Proposals)), String> {
        self.materialize_selected(
            root_seed,
            selection.selected,
            selection.candidate.score,
            selection.candidate.mean,
            selection.candidate.standard_error,
            selection.incumbent.mean,
            selection.incumbent.standard_error,
            selection.candidate.neighbors as u32,
            selection.incumbent.neighbors as u32,
            &selection.pool_predictions,
        )
    }
}
