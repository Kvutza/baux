//! Generate and rank a trial parameter row without evaluating its objective.

use super::*;
use crate::apple_gpu::gpu_interval;
use metal::MTLResourceOptions;
use std::sync::Arc;

pub(super) fn fresh_scratch(runtime: &Runtime, buf: &mut Arc<Buffer>) {
    if Arc::strong_count(buf) > 1 {
        let fresh = runtime.device.new_buffer(
            buf.length(),
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked,
        );
        *buf = Arc::new(fresh);
    }
}

pub(super) fn cow_buffer(runtime: &Runtime, buf: &mut Arc<Buffer>) -> Result<(), String> {
    if Arc::strong_count(buf) > 1 {
        let fresh = runtime.device.new_buffer(
            buf.length(),
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked,
        );
        let command = runtime.queue.new_command_buffer();
        let blit = command.new_blit_command_encoder();
        blit.copy_from_buffer(buf, 0, &fresh, 0, buf.length());
        blit.end_encoding();
        finish(command)?;
        *buf = Arc::new(fresh);
    }
    Ok(())
}

impl SearchState {
    pub(super) fn prepare_scratch(mut self) -> Self {
        fresh_scratch(&self.runtime, &mut self.proposal);
        fresh_scratch(&self.runtime, &mut self.partials);
        fresh_scratch(&self.runtime, &mut self.pool_geometry);
        fresh_scratch(&self.runtime, &mut self.pool_aggregates);
        fresh_scratch(&self.runtime, &mut self.candidate_scores);
        fresh_scratch(&self.runtime, &mut self.selected_indices_gpu);
        fresh_scratch(&self.runtime, &mut self.axis_candidates_gpu);
        fresh_scratch(&self.runtime, &mut self.decision);
        fresh_scratch(&self.runtime, &mut self.pool_distances);
        if let Some(selector) = &mut self.objective_selector {
            fresh_scratch(&self.runtime, &mut selector.parameters);
            fresh_scratch(&self.runtime, &mut selector.report);
            fresh_scratch(&self.runtime, &mut selector.vectors);
        }
        self
    }

    pub fn propose(
        self,
        seed: u64,
        mut config: RoundConfig,
        initial_slot: usize,
        forced: Option<usize>,
    ) -> Result<(Self, (Buffer, Proposals, bool)), String> {
        let history = self.history_len()?;
        let initializing = history < config.surrogate.neighbors;
        let pool_count = self.pool_layout.count() as usize;
        let arms = self.pool_layout.arms() as usize;
        let slots = self.pool_layout.slots() as usize;
        let initial_slot = initial_slot % pool_count;
        let (state, row) = if initializing {
            self.begin_initial(seed, initial_slot)?
        } else {
            config.surrogate.neighbors = config.surrogate.neighbors.min(history);
            match forced {
                Some(slot) => self.begin_forced(seed, config, slot % pool_count)?,
                None => self.begin_ask(arms, slots, seed, config)?,
            }
        };
        let (state, proposal) = state.finish_ask()?;
        Ok((state, (row, proposal, initializing)))
    }

    pub fn ask_round(
        self,
        arms: usize,
        candidates: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, Proposals), String> {
        autoreleasepool(|| self.ask_inner(arms, candidates, seed, config))
    }

    pub fn begin_ask(
        self,
        arms: usize,
        candidates: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, Buffer), String> {
        self.begin_mode(arms, candidates, seed, config, None)
    }

    /// Enqueue asynchronous pool evaluation + materialization and return a
    /// fenced write-once [`DeviceRow`] without waiting on the CPU.
    pub fn fenced_ask(
        self,
        arms: usize,
        candidates: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, DeviceRow), String> {
        let (state, _buf) = self.begin_mode(arms, candidates, seed, config, None)?;
        let row = DeviceRow::new(
            Arc::clone(&state.proposal),
            state.async_command.clone(),
            state.dimensions,
        );
        Ok((state, row))
    }

    pub fn begin_forced(
        self,
        seed: u64,
        config: RoundConfig,
        candidate: usize,
    ) -> Result<(Self, Buffer), String> {
        if candidate >= self.pool_layout.count() as usize {
            return Err("Diagnostic candidate must be within pool".into());
        }
        let arms = self.pool_layout.arms() as usize;
        let slots = self.pool_layout.slots() as usize;
        self.begin_mode(arms, slots, seed, config, Some(candidate))
    }

    pub fn diagnostic_row(
        &self,
        round: &Proposals,
        root: u64,
        config: RoundConfig,
        candidate: usize,
    ) -> Result<Buffer, String> {
        self.check_round(round)?;
        let decision = read::<Decision>(&self.decision, 1)[0];
        if candidate >= self.pool_layout.count() as usize || root != decision.root_seed {
            return Err("Diagnostic pool candidate or root mismatch".into());
        }
        let out = self.runtime.buffer::<u16>(self.dimensions);
        let command = self.runtime.queue.new_command_buffer();
        self.encode_select(command, root, config, Some(candidate));
        let encoder =
            command.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        self.dispatch_candidate(encoder, &out, candidate as u32, 0, round.sobol_offset);
        encoder.end_encoding();
        finish(command)?;
        Ok(out)
    }

    /// Materialize all multi-arm selected candidates from
    /// `round.selected_indices` into independent write-once fenced
    /// [`DeviceRow`] buffers on a single pipelined `MTLCommandBuffer`.
    pub fn materialize_batch(&self, round: &Proposals) -> Result<Vec<DeviceRow>, String> {
        self.check_round(round)?;
        if round.selected_indices.len() <= 1 {
            return Ok(vec![round.device_row().clone()]);
        }
        let mut rows = Vec::with_capacity(round.selected_indices.len());
        let mut out_arcs = Vec::with_capacity(round.selected_indices.len());
        for (arm_pos, &_idx) in round.selected_indices.iter().enumerate() {
            if arm_pos == 0 {
                out_arcs.push(Arc::clone(round.device_row().arc()));
            } else {
                out_arcs.push(Arc::new(self.runtime.buffer::<u16>(self.dimensions)));
            }
        }
        let command = self.runtime.queue.new_command_buffer();
        let encoder =
            command.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        for (arm_pos, &cand_idx) in round.selected_indices.iter().enumerate() {
            if arm_pos == 0 {
                continue;
            }
            self.dispatch_candidate(
                encoder,
                &out_arcs[arm_pos],
                cand_idx as u32,
                0,
                round.sobol_offset,
            );
        }
        encoder.end_encoding();
        command.commit();
        let fence = Arc::new(command.to_owned());
        for (arm_pos, arc) in out_arcs.into_iter().enumerate() {
            let f = if arm_pos == 0 {
                None
            } else {
                Some(Arc::clone(&fence))
            };
            rows.push(DeviceRow::new(arc, f, self.dimensions));
        }
        Ok(rows)
    }

    pub fn begin_initial(self, seed: u64, candidate: usize) -> Result<(Self, Buffer), String> {
        if !self.implicit_history
            || self.initial_observations == 0
            || self.history >= self.initial_observations
        {
            return Err("Metal ENN initialization is complete or not configured".into());
        }
        if candidate >= self.pool_layout.count() as usize {
            return Err("Metal initialization candidate must be within pool".into());
        }
        if !self.profiling
            && self.resident_history == 1
            && self.resident_identities[0] == self.base_id
        {
            return self.initial_row(seed, candidate);
        }
        let arms = self.pool_layout.arms() as usize;
        let slots = self.pool_layout.slots() as usize;
        self.begin_mode(arms, slots, seed, RoundConfig::default(), Some(candidate))
    }

    pub fn initial_row(mut self, root: u64, candidate: usize) -> Result<(Self, Buffer), String> {
        self.check_idle()?;
        self = self.activate_morbo()?;
        self = self.prepare_scratch();
        unsafe {
            std::ptr::write_bytes(
                self.partials.contents().cast::<u8>(),
                0,
                self.partials.length() as usize,
            );
            std::ptr::write_bytes(
                self.pool_geometry.contents().cast::<u8>(),
                0,
                self.pool_geometry.length() as usize,
            );
        }
        let radius = self.radius(candidate);
        let params = Params {
            seed: self.procedural_seed(root, candidate),
            stream_seed: root,
            radius,
            candidate: candidate as u32,
            ..self.pool_params(root)
        };
        let command = self.runtime.queue.new_command_buffer();
        self.encode_proposal(command, params);
        self.encode_select(command, root, RoundConfig::default(), Some(candidate));
        command.commit();
        self.async_command = Some(Arc::new(command.to_owned()));
        let row = (*self.proposal).clone();
        Ok((self, row))
    }

    pub fn begin_mode(
        mut self,
        arms: usize,
        candidates: usize,
        seed: u64,
        config: RoundConfig,
        forced_candidate: Option<usize>,
    ) -> Result<(Self, Buffer), String> {
        self.check_idle()?;
        self = self.activate_morbo()?;
        if self.history == 0 {
            return Err("Measure the initial Metal BF16 incumbent before asking".into());
        }
        if !((arms == 1 && (candidates == 1 || candidates == self.pool_layout.count() as usize))
            || (arms == self.pool_layout.arms() as usize
                && candidates == self.pool_layout.slots() as usize))
        {
            return Err(
                "Metal ask shape must match its configured procedural layout or use 1xN flat view"
                    .into(),
            );
        }
        check_ask(config)?;
        self.validate_selector()?;
        self.last_profile = None;
        self = self.prepare_scratch();

        if self.profiling {
            self.profile_commands.clear();
            let command = self.runtime.queue.new_command_buffer().to_owned();
            self.encode_pool(&command, self.pool_params(seed));
            command.set_label("BF16 proposal pool");
            command.commit();
            self.profile_commands.push(Arc::new(command));
            let command = self.runtime.queue.new_command_buffer().to_owned();
            self.encode_select(&command, seed, config, forced_candidate);
            command.set_label("BF16 proposal selection");
            command.commit();
            self.profile_commands.push(Arc::new(command));
            if self.pool_layout.count() > 1 {
                let command = self.runtime.queue.new_command_buffer().to_owned();
                self.encode_row(&command);
                command.set_label("BF16 proposal materialization");
                command.commit();
                self.profile_commands.push(Arc::new(command));
            }
            self.async_command = self.profile_commands.last().cloned();
            let row = (*self.proposal).clone();
            return Ok((self, row));
        }
        let command = self.runtime.queue.new_command_buffer();
        self.encode_ask(command, seed, config, forced_candidate);
        command.set_label("BF16 resident proposal");
        command.commit();
        self.async_command = Some(Arc::new(command.to_owned()));
        let row = (*self.proposal).clone();
        Ok((self, row))
    }

    pub fn finish_ask(mut self) -> Result<(Self, Proposals), String> {
        let command = self
            .async_command
            .take()
            .ok_or_else(|| "No asynchronous Metal BF16 ask is pending".to_string())?;
        command.wait_until_completed();
        if command.status() != MTLCommandBufferStatus::Completed {
            self.profile_commands.clear();
            return Err(format!(
                "Metal BF16 asynchronous ask failed: {:?}",
                command.status()
            ));
        }
        self.finish_profile()?.publish_ask()
    }

    /// Drain any outstanding ask without corrupting or poisoning committed
    /// state.
    pub fn abort_ask(mut self) -> Self {
        if let Some(command) = self.async_command.take() {
            command.wait_until_completed();
        }
        self.profile_commands.clear();
        self.pending = None;
        self.evaluation = None;
        self
    }

    pub fn ask_inner(
        self,
        arms: usize,
        candidates: usize,
        seed: u64,
        config: RoundConfig,
    ) -> Result<(Self, Proposals), String> {
        let start = Instant::now();
        let (state, _row) = self.begin_ask(arms, candidates, seed, config)?;
        state.finish_askat(start)
    }

    pub fn finish_askat(mut self, start: Instant) -> Result<(Self, Proposals), String> {
        let command = self
            .async_command
            .take()
            .ok_or_else(|| "No asynchronous Metal BF16 ask is pending".to_string())?;
        command.wait_until_completed();
        if command.status() != MTLCommandBufferStatus::Completed {
            self.profile_commands.clear();
            return Err(format!(
                "Metal BF16 asynchronous ask failed: {:?}",
                command.status()
            ));
        }
        self.finish_profile()?.publish_start(start)
    }

    pub fn finish_profile(mut self) -> Result<Self, String> {
        if !self.profiling {
            self.last_profile = None;
            return Ok(self);
        }
        if !matches!(self.profile_commands.len(), 2 | 3) {
            return Err("Metal BF16 controller trace is incomplete".into());
        }
        let intervals: Vec<_> = self
            .profile_commands
            .iter()
            .map(|command| {
                if command.status() != MTLCommandBufferStatus::Completed {
                    return Err(format!(
                        "Metal BF16 traced ask failed: {:?}",
                        command.status()
                    ));
                }
                gpu_interval(command)
                    .ok_or_else(|| "Metal did not expose a controller GPU interval".to_string())
            })
            .collect::<Result<_, _>>()?;
        let milliseconds =
            |index: usize| ((intervals[index].1 - intervals[index].0) * 1000.0) as f32;
        let last = intervals.len() - 1;
        let (score_ms, pick_ms, materialize_ms, total_ms) = (
            milliseconds(0),
            milliseconds(1),
            if intervals.len() == 3 {
                milliseconds(2)
            } else {
                0.0
            },
            ((intervals[last].1 - intervals[0].0) * 1000.0) as f32,
        );
        self.last_profile = Some(ProposalProfile {
            score_ms,
            pick_ms,
            materialize_ms,
            total_ms,
        });
        self.profile_commands.clear();
        Ok(self)
    }
}
