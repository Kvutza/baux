use super::*;

impl Trainer {
    /// Score and differentiate the same teacher-forced corpus batch. Keeping
    /// the forward here prevents intervening validation or speculative replay
    /// from replacing the activations consumed by the readout/final norm.
    pub(in crate::moe) fn backward_corpus(
        &self,
        runtime: &Runtime,
        decoder: &decode::Decoder,
        scorer: &block_decode::BlockDecoder,
        batch: &crate::pretrain_data::CausalBatch,
    ) -> Result<(block_decode::CausalScore, f64), String> {
        let rows = u32::try_from(batch.tokens.len()).map_err(|error| error.to_string())?;
        if !self.row.architecture.is_mhc4() {
            return Err("corpus gradients require MHC4".into());
        }
        // The existing replay consumes a complete, unchunked activation window.
        // Cached long-context replay needs a separate adjoint qualification.
        if rows == 0
            || rows % 128 != 0
            || rows > self.rows
            || rows != scorer.context
            || rows > ROWS
            || decoder.cache()[0].kv.is_some()
        {
            return Err("corpus gradients require one complete unchunked context".into());
        }
        if batch.labels.len() != rows as usize
            || batch.loss_mask.len() != rows as usize
            || batch.loss_mask.iter().any(|&mask| mask != 1)
            || batch
                .tokens
                .iter()
                .chain(&batch.labels)
                .any(|&token| token >= self.row.architecture.vocabulary())
        {
            return Err("corpus gradients require valid tokens and fully scored labels".into());
        }
        if self.row.architecture.is_hnet() {
            scorer.clear_pair();
            let score = scorer.score_batch(runtime, decoder, self.row(), batch)?;
            let command = runtime.queue.new_command_buffer();
            self.clear(command);
            let encoder = command.new_compute_command_encoder();
            scorer.pipelines.train_grad()?.readout(
                encoder,
                dense::ReadoutShape {
                    rows,
                    width: WIDTH,
                    vocab: 256,
                    start: 0,
                    scale: 1.0 / rows as f32,
                    rounded: 0,
                },
                dense::ReadoutGrad {
                    hidden: (&scorer.buffers.normalized, 0),
                    readout: (&self.weights, self.row.readout),
                    expected: (&scorer.buffers.labels, 0),
                    mask: (&self.activations.mask, 0),
                    hidden_grad: (&self.activations.normalized, 0),
                    readout_grad: (&self.gradients.flat, grad_offset(self.row.readout)),
                },
            );
            encoder.end_encoding();
            let seconds = self.reverse_core(runtime, scorer, rows, command)?;
            return Ok((score, seconds));
        }
        scorer.clear_pair();
        let score = scorer.score_batch(runtime, decoder, self.row(), batch)?;
        let command = runtime.queue.new_command_buffer();
        self.clear(command);
        let encoder = command.new_compute_command_encoder();
        scorer.pipelines.train_grad()?.readout(
            encoder,
            train_grad::ReadoutShape {
                rows,
                width: WIDTH,
                vocab: self.row.architecture.vocabulary(),
                start: 0,
                scale: 1.0 / rows as f32,
                rounded: 0,
            },
            train_grad::ReadoutGrad {
                hidden: (&scorer.buffers.normalized, 0),
                readout: (&self.weights, self.row.readout),
                expected: (&scorer.buffers.labels, 0),
                mask: (&self.activations.mask, 0),
                hidden_grad: (&self.activations.normalized, 0),
                readout_grad: (&self.gradients.flat, grad_offset(self.row.readout)),
            },
        );
        encoder.end_encoding();
        let seconds = self.reverse_core(runtime, scorer, rows, command)?;
        Ok((score, seconds))
    }

    pub(in crate::moe) fn capture_sites(
        &self,
        runtime: &Runtime,
        decoder: &decode::Decoder,
        scorer: &block_decode::BlockDecoder,
        batch: &crate::pretrain_data::CausalBatch,
    ) -> Result<CapturedSites, String> {
        let rows = u32::try_from(batch.tokens.len()).map_err(|e| e.to_string())?;
        let t = rows as usize;
        let d = WIDTH as usize;
        let s = routing::SHARED_WIDTH as usize;
        let steps = self.row.architecture.layer_steps();
        let visits = steps.len();

        // 1. Capture exact forward activations at every site.
        scorer.clear_pair();
        // SAFETY: Host-synchronized token/label upload before forward capture.
        unsafe {
            crate::apple_gpu::slice_mut::<u32>(&scorer.buffers.tokens, t)?
                .copy_from_slice(&batch.tokens[..t]);
            crate::apple_gpu::slice_mut::<u32>(&scorer.buffers.labels, t)?
                .copy_from_slice(&batch.labels[..t]);
        }
        let fwd_acts = scorer_replay::ForwardActivations::new(runtime, visits, rows);
        let cmd = runtime.queue.new_command_buffer();
        scorer_replay::capture_forward(
            cmd,
            &scorer.pipelines,
            &scorer.tensorops,
            &scorer.pisa,
            &scorer.buffers,
            self.row(),
            0,
            rows,
            None,
            &fwd_acts,
        )?;
        complete(cmd)?;

        let read_h16 = |buf: &BufferRef, count: usize| -> Result<Vec<f32>, String> {
            let raw = crate::apple_gpu::buffer_slice::<u16>(buf, count)?;
            Ok(raw.iter().map(|&h| from_half(h)).collect())
        };
        let x_ro = read_h16(&fwd_acts.x_ro, t * d)?;
        let mut x_out = Vec::with_capacity(visits);
        let mut x_sdown = Vec::with_capacity(visits);
        let mut traces = Vec::with_capacity(visits);
        for (vi, step) in steps.iter().enumerate() {
            x_out.push(read_h16(&fwd_acts.x_out[vi], t * d)?);
            x_sdown.push(read_h16(&fwd_acts.x_sdown[vi], t * s)?);
            traces.push(fwd_trace(&fwd_acts, vi, step.layer as usize, t)?);
        }
        // Gather tied input token embeddings X_0[t, d] from E_ro[d, VOCAB].
        let ro_start = (self.row.readout / 2) as usize;
        let w_all = crate::apple_gpu::buffer_slice::<u16>(
            &self.weights,
            (self.weights.length() / 2) as usize,
        )?;
        let vocab = VOCAB as usize;
        let mut x0 = vec![0.0f32; t * d];
        for row in 0..t {
            let tok = batch.tokens[row] as usize;
            for col in 0..d {
                x0[row * d + col] = from_half(w_all[ro_start + col * vocab + tok]);
            }
        }

        // 2. Compute exact full-262K softmax readout gradient `dL / d x_ro` via BO-EP's
        //    verified Metal 4 TensorOps Flash-Readout (~1.5s vs legacy O(T d^2 V)).
        scorer.clear_pair();
        let score = scorer.score_batch(runtime, decoder, self.row(), batch)?;
        let cmd = runtime.queue.new_command_buffer();
        self.clear(cmd);
        complete(cmd)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RoArg {
            t_rows: u32,
            m_dim: u32,
            n_dim: u32,
            k_dim: u32,
            offset: u32,
            aux: u32,
            accum: u32,
            scale: f32,
        }
        let arg_bytes = std::mem::size_of::<RoArg>() as u64;
        let boep_src = crate::moe::bayes_op::state::metal_src();
        let tops_src = crate::moe::bayes_op::state::tops_src();
        let b_lse = runtime.metal4_precise(&boep_src, "b_lse", "boep_exact_lse", &[])?;
        let b_peq = runtime.metal4_precise(&boep_src, "b_peq", "boep_ro_prob_eq", &[])?;
        let b_dacc = runtime.metal4_precise(&boep_src, "b_dacc", "boep_delta_acc", &[])?;
        let t_rlog = runtime.metal4_pipeline(&tops_src, "t_rlog", "boep_ro_logits", &[])?;
        let t_rdel = runtime.metal4_pipeline(&tops_src, "t_rdel", "boep_ro_delta", &[])?;

        let tile_v = 4096u32;
        let ro_tiles = (VOCAB / tile_v) as usize;
        let lse_buf = runtime.buffer::<f32>(t);
        let logits_buf = runtime.buffer::<f32>(t * tile_v as usize);
        let peq_buf = runtime.buffer::<u16>(t * tile_v as usize);
        let xeq_buf = runtime.buffer::<u16>(t * d);
        let row_s_buf = runtime.buffer::<f32>(t);
        let dtmp_buf = runtime.buffer::<f32>(t * d);
        let delta_raw_buf = runtime.buffer::<f32>(t * d);
        let tg_sg = metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        };
        let tg_256 = metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };

        let cmd = runtime.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let loss_partials = scorer.buffers.loss_partials()?;
        let ro_shape = [rows, VOCAB];
        enc.set_compute_pipeline_state(&scorer.tensorops.readout_loss_tiles);
        enc.set_buffer(0, Some(&fwd_acts.x_ro), 0);
        enc.set_buffer(1, Some(&self.weights), self.row.readout);
        enc.set_buffer(2, Some(&scorer.buffers.labels), 0);
        enc.set_buffer(3, Some(loss_partials), 0);
        enc.set_bytes(
            4,
            std::mem::size_of_val(&ro_shape) as u64,
            ro_shape.as_ptr().cast(),
        );
        let ro_tiles_n = if VOCAB.is_multiple_of(512) {
            VOCAB / 512
        } else {
            VOCAB / 64
        };
        enc.dispatch_thread_groups(
            metal::MTLSize {
                width: u64::from(ro_tiles_n),
                height: u64::from(rows.div_ceil(128)),
                depth: 1,
            },
            tg_256,
        );
        let lse_arg = RoArg {
            t_rows: 0,
            m_dim: rows,
            n_dim: ro_tiles_n,
            k_dim: 0,
            offset: 0,
            aux: 0,
            accum: 0,
            scale: 1.0,
        };
        enc.set_compute_pipeline_state(&b_lse);
        enc.set_buffer(0, Some(loss_partials), 0);
        enc.set_buffer(1, Some(&lse_buf), 0);
        enc.set_buffer(2, Some(&scorer.buffers.losses), 0);
        enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&lse_arg).cast());
        enc.dispatch_thread_groups(
            metal::MTLSize {
                width: u64::from(rows),
                height: 1,
                depth: 1,
            },
            tg_sg,
        );

        for ti in 0..ro_tiles {
            let v0 = (ti as u32) * tile_v;
            let log_arg = RoArg {
                t_rows: 0,
                m_dim: rows,
                n_dim: tile_v,
                k_dim: WIDTH,
                offset: ro_start as u32 + v0,
                aux: VOCAB,
                accum: 0,
                scale: 1.0,
            };
            enc.set_compute_pipeline_state(&t_rlog);
            enc.set_buffer(0, Some(&fwd_acts.x_ro), 0);
            enc.set_buffer(1, Some(&self.weights), 0);
            enc.set_buffer(2, Some(&logits_buf), 0);
            enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&log_arg).cast());
            enc.dispatch_thread_groups(
                metal::MTLSize {
                    width: u64::from(tile_v).div_ceil(64),
                    height: u64::from(rows).div_ceil(128),
                    depth: 1,
                },
                tg_sg,
            );
            let peq_arg = RoArg {
                t_rows: 0,
                m_dim: rows,
                n_dim: tile_v,
                k_dim: 0,
                offset: 0,
                aux: 0,
                accum: 0,
                scale: 1.0,
            };
            enc.set_compute_pipeline_state(&b_peq);
            enc.set_buffer(0, Some(&logits_buf), 0);
            enc.set_buffer(1, Some(&lse_buf), 0);
            enc.set_buffer(2, Some(&fwd_acts.x_ro), 0);
            enc.set_buffer(3, Some(&peq_buf), 0);
            enc.set_buffer(4, Some(&xeq_buf), 0);
            enc.set_buffer(5, Some(&row_s_buf), 0);
            enc.set_bytes(6, arg_bytes, std::ptr::from_ref(&peq_arg).cast());
            enc.dispatch_thread_groups(
                metal::MTLSize {
                    width: u64::from(rows),
                    height: 1,
                    depth: 1,
                },
                tg_256,
            );

            let del_arg = RoArg {
                t_rows: 0,
                m_dim: rows,
                n_dim: WIDTH,
                k_dim: tile_v,
                offset: ro_start as u32 + v0,
                aux: VOCAB,
                accum: 0,
                scale: 1.0,
            };
            enc.set_compute_pipeline_state(&t_rdel);
            enc.set_buffer(0, Some(&peq_buf), 0);
            enc.set_buffer(1, Some(&self.weights), 0);
            enc.set_buffer(2, Some(&dtmp_buf), 0);
            enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&del_arg).cast());
            enc.dispatch_thread_groups(
                metal::MTLSize {
                    width: u64::from(WIDTH).div_ceil(64),
                    height: u64::from(rows).div_ceil(128),
                    depth: 1,
                },
                tg_sg,
            );
            let dacc_arg = RoArg {
                t_rows: rows,
                m_dim: WIDTH,
                n_dim: 0,
                k_dim: 0,
                offset: 0,
                aux: 0,
                accum: u32::from(ti > 0),
                scale: 1.0,
            };
            enc.set_compute_pipeline_state(&b_dacc);
            enc.set_buffer(0, Some(&dtmp_buf), 0);
            enc.set_buffer(1, Some(&row_s_buf), 0);
            enc.set_buffer(2, Some(&delta_raw_buf), 0);
            enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&dacc_arg).cast());
            enc.dispatch_thread_groups(
                metal::MTLSize {
                    width: u64::from(rows),
                    height: 1,
                    depth: 1,
                },
                tg_256,
            );
        }
        enc.end_encoding();
        complete(cmd)?;

        // delta_raw_buf holds -(E @ p_t); add +E[:, y_t] to form exact
        // delta_raw = E[:, y_t] - E @ p_t. Seed `self.activations.normalized`
        // with exact dL/dx_ro = -delta_raw / T, and form exact BO-EP residual
        // `delta_perp = proj_perp(delta_raw, x_ro)`.
        let d_neg_ep = crate::apple_gpu::buffer_slice::<f32>(&delta_raw_buf, t * d)?;
        // SAFETY: Host-synchronized read/write of activation buffer after GPU
        // completion.
        let dst_dro =
            unsafe { crate::apple_gpu::slice_mut::<f32>(&self.activations.normalized, t * d)? };
        let mut delta_raw = vec![0.0f32; t * d];
        let mut delta_perp = vec![0.0f32; t * d];
        let tf = rows as f32;
        let inv_tf = 1.0f32 / tf;
        for row in 0..t {
            let base = row * d;
            let y_tok = batch.labels[row] as usize;
            let mut dh = 0.0f64;
            let mut hh = 0.0f64;
            for col in 0..d {
                let dv = f64::from(d_neg_ep[base + col])
                    + f64::from(from_half(w_all[ro_start + col * vocab + y_tok]));
                let hv = f64::from(x_ro[base + col]);
                delta_raw[base + col] = dv as f32;
                dst_dro[base + col] = -(dv as f32) * inv_tf;
                dh += dv * hv;
                hh += hv * hv;
            }
            let proj = if hh > 1.0e-7 { dh / hh } else { 0.0 };
            for col in 0..d {
                let dv = f64::from(delta_raw[base + col]);
                let hv = f64::from(x_ro[base + col]);
                delta_perp[base + col] = (dv - proj * hv) as f32;
            }
        }
        let fn_off = (self.row.final_norm / 2) as usize;
        let gamma_fn: Vec<f32> = w_all[fn_off..fn_off + d]
            .iter()
            .map(|&h| from_half(h))
            .collect();
        let inv_rms_fin = stream_rms(&scorer.buffers.mhc_streams[0], None, t)?;

        let shape = mhc::Shape {
            rows,
            width: WIDTH,
            architecture: self.row.architecture.kernel_code(),
            reserved: 0,
        };
        let cmd = runtime.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        scorer.pipelines.mhc_grad()?.mean(
            enc,
            shape,
            mhc::Mean {
                streams: (&scorer.buffers.mhc_streams[0], 0),
                weight: (&self.weights, self.row.final_norm),
                output_grad: (&self.activations.normalized, 0),
                stream_grad: (&self.activations.stream[0], 0),
                weight_grad: (&self.gradients.flat, grad_offset(self.row.final_norm)),
            },
        );
        enc.end_encoding();
        complete(cmd)?;

        let mut g_xout: Vec<Vec<f32>> = vec![Vec::new(); visits];
        let mut g_xsdown: Vec<Vec<f32>> = vec![Vec::new(); visits];
        for (vi, step) in steps.iter().enumerate().rev() {
            let cmd = runtime.queue.new_command_buffer();
            scorer_replay::replay_site(
                cmd,
                &scorer.pipelines,
                &scorer.tensorops,
                &scorer.pisa,
                &scorer.buffers,
                self.row(),
                rows,
                scorer::ReplaySite::Moe(step.execution),
            )?;
            let output = ((step.execution * 2 + 2) % 2) as usize;
            let source = 1 - output;
            self.reverse_moe(
                cmd,
                &scorer.pipelines,
                &scorer.buffers,
                *step,
                rows,
                &self.activations.stream[output],
                &self.activations.stream[source],
            )?;
            complete(cmd)?;
            let g_sd = crate::apple_gpu::buffer_slice::<f32>(
                scorer.buffers.moe_grad()?.shared_activation(),
                t * s,
            )?;
            g_xsdown[vi] = g_sd.iter().map(|&v| -tf * v).collect();
            moe_trace(
                &mut traces[vi],
                scorer,
                &self.activations,
                w_all,
                self.mhc_offsets(step.layer, false).3,
                self.row.gate_up,
                t,
                tf,
            )?;

            let cmd = runtime.queue.new_command_buffer();
            scorer_replay::replay_site(
                cmd,
                &scorer.pipelines,
                &scorer.tensorops,
                &scorer.pisa,
                &scorer.buffers,
                self.row(),
                rows,
                scorer::ReplaySite::Attention(step.execution),
            )?;
            let output = ((step.execution * 2 + 1) % 2) as usize;
            let source = 1 - output;
            self.reverse_attention(
                cmd,
                &scorer.pipelines,
                &scorer.pisa,
                &scorer.buffers,
                *step,
                rows,
                &self.activations.stream[output],
                &self.activations.stream[source],
            )?;
            complete(cmd)?;
            let g_att = crate::apple_gpu::buffer_slice::<f32>(&self.activations.attention, t * d)?;
            g_xout[vi] = g_att.iter().map(|&v| -tf * v).collect();
            att_trace(
                &mut traces[vi],
                scorer,
                &self.activations,
                w_all,
                self.mhc_offsets(step.layer, true).3,
                t,
                tf,
            )?;
        }

        let cmd = runtime.queue.new_command_buffer();
        self.reverse_embed(cmd, scorer, rows)?;
        complete(cmd)?;
        let g_in = crate::apple_gpu::buffer_slice::<f32>(&self.activations.input, t * d)?;
        let g_x0: Vec<f32> = g_in.iter().map(|&v| -tf * v).collect();

        Ok(CapturedSites {
            nll: f64::from(score.quality.mean_nll),
            rows: t,
            x_ro,
            x_ro_h16: crate::apple_gpu::buffer_slice::<u16>(&fwd_acts.x_ro, t * d)?.to_vec(),
            delta_raw,
            delta_perp,
            gamma_fn,
            inv_rms_fin,
            x0,
            g_x0,
            x_out,
            g_xout,
            x_sdown,
            g_xsdown,
            traces,
            tokens: batch.tokens[..t].to_vec(),
        })
    }
}

pub(in crate::moe) struct VisitTrace {
    pub(in crate::moe) layer: usize,
    pub(in crate::moe) x_qkv: Vec<f32>,
    pub(in crate::moe) y_qkv: Vec<u16>,
    pub(in crate::moe) pisa_blocks: Vec<u32>,
    pub(in crate::moe) y_proj: Vec<f32>,
    pub(in crate::moe) x_moe: Vec<f32>,
    pub(in crate::moe) y_sdown: Vec<f32>,
    pub(in crate::moe) y_moe: Vec<f32>,
    pub(in crate::moe) route_scores: Vec<f32>,
    pub(in crate::moe) r_act: Vec<u16>,
    pub(in crate::moe) r_out: Vec<u16>,
    pub(in crate::moe) r_off: Vec<u32>,
    pub(in crate::moe) r_load: Vec<u32>,
    pub(in crate::moe) r_tok: Vec<u32>,
    pub(in crate::moe) r_wt: Vec<u16>,
    pub(in crate::moe) r_rows: Vec<u32>,
    pub(in crate::moe) r_exp: Vec<u32>,
    pub(in crate::moe) r_rwt: Vec<u16>,
    pub(in crate::moe) pre_gu: Vec<f32>,
    pub(in crate::moe) r_pre_gu: Vec<f32>,
    pub(in crate::moe) coef_att: Vec<f32>,
    pub(in crate::moe) inv_rms_att: Vec<f32>,
    pub(in crate::moe) gamma_att: Vec<f32>,
    pub(in crate::moe) coef_moe: Vec<f32>,
    pub(in crate::moe) inv_rms_moe: Vec<f32>,
    pub(in crate::moe) gamma_moe: Vec<f32>,
    pub(in crate::moe) g_battn: Vec<f32>,
    pub(in crate::moe) g_bmoe: Vec<f32>,
    pub(in crate::moe) g_xqkv: Vec<f32>,
    pub(in crate::moe) g_xmoe: Vec<f32>,
}

pub(in crate::moe) struct CapturedSites {
    pub(in crate::moe) nll: f64,
    pub(in crate::moe) rows: usize,
    pub(in crate::moe) x_ro: Vec<f32>,
    pub(in crate::moe) x_ro_h16: Vec<u16>,
    pub(in crate::moe) delta_raw: Vec<f32>,
    pub(in crate::moe) delta_perp: Vec<f32>,
    pub(in crate::moe) gamma_fn: Vec<f32>,
    pub(in crate::moe) inv_rms_fin: Vec<f32>,
    pub(in crate::moe) x0: Vec<f32>,
    pub(in crate::moe) g_x0: Vec<f32>,
    pub(in crate::moe) x_out: Vec<Vec<f32>>,
    pub(in crate::moe) g_xout: Vec<Vec<f32>>,
    pub(in crate::moe) x_sdown: Vec<Vec<f32>>,
    pub(in crate::moe) g_xsdown: Vec<Vec<f32>>,
    pub(in crate::moe) traces: Vec<VisitTrace>,
    pub(in crate::moe) tokens: Vec<u32>,
}

fn stream_rms(buf: &BufferRef, coefs: Option<&[f32]>, rows: usize) -> Result<Vec<f32>, String> {
    let d = WIDTH as usize;
    let raw = crate::apple_gpu::buffer_slice::<u16>(buf, rows * 4 * d)?;
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let w = match coefs {
            Some(c) => [c[r * 24], c[r * 24 + 1], c[r * 24 + 2], c[r * 24 + 3]],
            None => [0.25f32; 4],
        };
        let mut sq = 0.0f64;
        for col in 0..d {
            let mut m = 0.0f64;
            for s in 0..4 {
                m += f64::from(w[s]) * f64::from(from_half(raw[(r * 4 + s) * d + col]));
            }
            sq += m * m;
        }
        out[r] = ((sq / d as f64 + 1.0e-5).sqrt().recip()) as f32;
    }
    Ok(out)
}

fn fwd_trace(
    fwd: &scorer_replay::ForwardActivations,
    vi: usize,
    layer: usize,
    t: usize,
) -> Result<VisitTrace, String> {
    let (d, q, re, sw) = (
        WIDTH as usize,
        QKV_WIDTH as usize,
        routing::ROUTED_EXPERTS as usize,
        routing::SHARED_WIDTH as usize,
    );
    let assign = t * routing::ROUTED_TOPK as usize;
    let read_f = |b: &BufferRef, n: usize| -> Result<Vec<f32>, String> {
        Ok(crate::apple_gpu::buffer_slice::<u16>(b, n)?
            .iter()
            .map(|&h| from_half(h))
            .collect())
    };
    Ok(VisitTrace {
        layer,
        x_qkv: read_f(&fwd.x_qkv[vi], t * d)?,
        y_qkv: crate::apple_gpu::buffer_slice::<u16>(&fwd.y_qkv[vi], t * q)?.to_vec(),
        pisa_blocks: crate::apple_gpu::buffer_slice::<u32>(&fwd.pisa_blocks[vi], t * 8)?.to_vec(),
        y_proj: read_f(&fwd.y_proj[vi], t * d)?,
        x_moe: read_f(&fwd.x_moe[vi], t * d)?,
        y_sdown: read_f(&fwd.y_sdown[vi], t * d)?,
        y_moe: Vec::new(),
        route_scores: Vec::new(),
        r_act: crate::apple_gpu::buffer_slice::<u16>(&fwd.r_act[vi], assign * sw)?.to_vec(),
        r_out: crate::apple_gpu::buffer_slice::<u16>(&fwd.r_out[vi], assign * d)?.to_vec(),
        r_off: crate::apple_gpu::buffer_slice::<u32>(&fwd.r_off[vi], re)?.to_vec(),
        r_load: crate::apple_gpu::buffer_slice::<u32>(&fwd.r_load[vi], re)?.to_vec(),
        r_tok: crate::apple_gpu::buffer_slice::<u32>(&fwd.r_tok[vi], assign)?.to_vec(),
        r_wt: crate::apple_gpu::buffer_slice::<u16>(&fwd.r_wt[vi], assign)?.to_vec(),
        r_rows: crate::apple_gpu::buffer_slice::<u32>(&fwd.r_rows[vi], assign)?.to_vec(),
        r_exp: crate::apple_gpu::buffer_slice::<u32>(&fwd.r_exp[vi], assign)?.to_vec(),
        r_rwt: crate::apple_gpu::buffer_slice::<u16>(&fwd.r_rwt[vi], assign)?.to_vec(),
        pre_gu: Vec::new(),
        r_pre_gu: Vec::new(),
        coef_att: Vec::new(),
        inv_rms_att: Vec::new(),
        gamma_att: Vec::new(),
        coef_moe: Vec::new(),
        inv_rms_moe: Vec::new(),
        gamma_moe: Vec::new(),
        g_battn: Vec::new(),
        g_bmoe: Vec::new(),
        g_xqkv: Vec::new(),
        g_xmoe: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn moe_trace(
    tr: &mut VisitTrace,
    scorer: &block_decode::BlockDecoder,
    acts: &Activations,
    w_all: &[u16],
    norm_byte_off: u64,
    gate_byte_off: u64,
    t: usize,
    tf: f32,
) -> Result<(), String> {
    use rayon::prelude::*;
    let (d, gu, re) = (
        WIDTH as usize,
        routing::MOE_GATEUP as usize,
        routing::ROUTED_EXPERTS as usize,
    );
    tr.coef_moe =
        crate::apple_gpu::buffer_slice::<f32>(&scorer.buffers.mhc_coefficients, t * 24)?.to_vec();
    tr.inv_rms_moe = stream_rms(&scorer.buffers.mhc_streams[1], Some(&tr.coef_moe), t)?;
    let noff = (norm_byte_off / 2) as usize;
    tr.gamma_moe = w_all[noff..noff + d]
        .iter()
        .map(|&h| from_half(h))
        .collect();
    tr.y_moe = crate::apple_gpu::buffer_slice::<u16>(&scorer.buffers.output, t * d)?
        .iter()
        .map(|&h| from_half(h))
        .collect();
    tr.route_scores =
        crate::apple_gpu::buffer_slice::<u16>(&scorer.buffers.fine_grained.scores, t * re)?
            .iter()
            .map(|&h| from_half(h))
            .collect();
    tr.g_bmoe = crate::apple_gpu::buffer_slice::<f32>(&acts.branch, t * d)?
        .iter()
        .map(|&v| -tf * v)
        .collect();
    tr.g_xmoe = crate::apple_gpu::buffer_slice::<f32>(&acts.normalized, t * d)?
        .iter()
        .map(|&v| -tf * v)
        .collect();
    let lg_stride = routing::MOE_EXPERTS as usize * d * gu;
    let base = (gate_byte_off / 2) as usize + tr.layer * lg_stride;
    let sg_w = &w_all[base..base + d * gu];
    tr.pre_gu = (0..t)
        .into_par_iter()
        .flat_map_iter(|r| {
            let xr = &tr.x_moe[r * d..(r + 1) * d];
            (0..gu).map(move |c| {
                let mut acc = 0.0f32;
                for k in 0..d {
                    acc += xr[k] * from_half(sg_w[k * gu + c]);
                }
                acc
            })
        })
        .collect();
    let assign = t * routing::ROUTED_TOPK as usize;
    let mut r_pre = vec![0.0f32; assign * gu];
    for e in 0..re {
        let off = tr.r_off[e] as usize;
        let load = tr.r_load[e] as usize;
        if load == 0 {
            continue;
        }
        let ew = &w_all[base + (e + 1) * d * gu..base + (e + 2) * d * gu];
        r_pre[off * gu..(off + load) * gu]
            .par_chunks_mut(gu)
            .enumerate()
            .for_each(|(i, dst)| {
                let tok = tr.r_tok[off + i] as usize;
                let xr = &tr.x_moe[tok * d..(tok + 1) * d];
                for c in 0..gu {
                    let mut acc = 0.0f32;
                    for k in 0..d {
                        acc += xr[k] * from_half(ew[k * gu + c]);
                    }
                    dst[c] = acc;
                }
            });
    }
    tr.r_pre_gu = r_pre;
    Ok(())
}

fn att_trace(
    tr: &mut VisitTrace,
    scorer: &block_decode::BlockDecoder,
    acts: &Activations,
    w_all: &[u16],
    norm_byte_off: u64,
    t: usize,
    tf: f32,
) -> Result<(), String> {
    let d = WIDTH as usize;
    tr.coef_att =
        crate::apple_gpu::buffer_slice::<f32>(&scorer.buffers.mhc_coefficients, t * 24)?.to_vec();
    tr.inv_rms_att = stream_rms(&scorer.buffers.mhc_streams[0], Some(&tr.coef_att), t)?;
    let noff = (norm_byte_off / 2) as usize;
    tr.gamma_att = w_all[noff..noff + d]
        .iter()
        .map(|&h| from_half(h))
        .collect();
    tr.g_battn = crate::apple_gpu::buffer_slice::<f32>(&acts.branch, t * d)?
        .iter()
        .map(|&v| -tf * v)
        .collect();
    tr.g_xqkv = crate::apple_gpu::buffer_slice::<f32>(&acts.normalized, t * d)?
        .iter()
        .map(|&v| -tf * v)
        .collect();
    Ok(())
}

fn from_half(h: u16) -> f32 {
    let sign = (u32::from(h & 0x8000)) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127u32 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[test]
#[ignore = "full 1.18B-parameter corpus forward/replay/backward qualification"]
fn corpus_replay() -> Result<(), String> {
    metal::objc::rc::autoreleasepool(|| {
        let runtime = Runtime::shared()?;
        let architecture = ResidualArchitecture::Mhc4;
        let initial = CandidateWeights::initialized(
            &runtime,
            17,
            crate::config::ModelInitialization::Mhc4,
            architecture,
        )?;
        let trainer = Trainer::new(&runtime, &initial, CONTEXT)?;
        drop(initial);
        let decoder = decode::Decoder::with_visits(
            &runtime,
            CONTEXT,
            false,
            architecture.layer_steps().len(),
        )?;
        let scorer =
            block_decode::BlockDecoder::with_architecture(&runtime, CONTEXT, architecture)?;
        let sequence: Vec<u32> = (0..=CONTEXT).map(|i| (i * 4099 + 17) % VOCAB).collect();
        let batch = crate::pretrain_data::CausalBatch {
            tokens: sequence[..CONTEXT as usize].to_vec(),
            labels: sequence[1..].to_vec(),
            loss_mask: vec![1; CONTEXT as usize],
            offset: 0,
        };
        let before = scorer.score_batch(&runtime, &decoder, trainer.row(), &batch)?;
        let count = CONTEXT as usize * MHC_STREAMS as usize * WIDTH as usize;
        let streams =
            crate::apple_gpu::buffer_slice::<u16>(&scorer.buffers.mhc_streams[0], count)?.to_vec();
        let last = architecture
            .layer_steps()
            .last()
            .ok_or("empty recurrent schedule")?;
        let command = runtime.queue.new_command_buffer();
        scorer_replay::replay_site(
            command,
            &scorer.pipelines,
            &scorer.tensorops,
            &scorer.pisa,
            &scorer.buffers,
            trainer.row(),
            CONTEXT,
            scorer::ReplaySite::Moe(last.execution),
        )?;
        complete(command)?;
        let replayed =
            crate::apple_gpu::buffer_slice::<u16>(&scorer.buffers.mhc_streams[0], count)?;
        let mismatches = replayed
            .iter()
            .zip(&streams)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(mismatches, 0, "forward/replay stream words differ");
        let (score, seconds) = trainer.backward_corpus(&runtime, &decoder, &scorer, &batch)?;
        assert_eq!(
            score.quality.mean_nll.to_bits(),
            before.quality.mean_nll.to_bits()
        );
        assert_eq!(score.quality.scored_tokens, CONTEXT as usize);
        check_stage("corpus backward", trainer.gradients())?;
        let gradients = crate::apple_gpu::buffer_slice::<f32>(
            trainer.gradients(),
            trainer.gradients().length() as usize / 4,
        )?;
        let nonzero = gradients.iter().filter(|&&value| value != 0.0).count();
        assert!(nonzero > 0);
        println!(
            "CORPUS_REPLAY rows={CONTEXT} stream_words={count} exact=true nll={} nonzero_gradients={nonzero} backward_seconds={seconds} full_gradient_parity=false",
            score.quality.mean_nll
        );
        if std::env::var_os("BAUX_CORPUS_DIRECTIONS").is_some() {
            directions(&runtime, &trainer, &decoder, &scorer, &batch)?;
        }
        Ok(())
    })
}

/// Diagnostic finite secants of the rounded, routed production function.
/// These are evidence about the chosen straight-through adjoint, not exact
/// derivatives of a program with quantization and discrete route selection.
fn directions(
    runtime: &Runtime,
    trainer: &Trainer,
    decoder: &decode::Decoder,
    scorer: &block_decode::BlockDecoder,
    batch: &crate::pretrain_data::CausalBatch,
) -> Result<(), String> {
    scorer.score_batch(runtime, decoder, trainer.row(), batch)?;
    let selection = Selection::read(scorer)?;
    let row = trainer.row;
    let families = [
        ("final_norm", row.final_norm, WIDTH),
        ("readout", row.readout, VOCAB),
        ("query", row.qkv, WIDTH * QKV_WIDTH),
        ("output", row.output, WIDTH * WIDTH),
        ("attention_norm", row.attention_norm, WIDTH),
        ("ffn_norm", row.ffn_norm, WIDTH),
        ("router", row.router, WIDTH * routing::ROUTED_EXPERTS),
        ("shared_gate", row.gate_up, WIDTH * routing::MOE_GATEUP),
        ("shared_down", row.down, routing::ROUTED_WIDTH * WIDTH),
        (
            "attention_predictor",
            row.mhc_attention_predictor,
            MHC_INPUT * MHC_COEFFICIENTS,
        ),
        (
            "moe_predictor",
            row.mhc_moe_predictor,
            MHC_INPUT * MHC_COEFFICIENTS,
        ),
    ];
    for (name, offset, count) in families {
        let start = offset as usize / 2;
        let end = start + count as usize;
        let original =
            crate::apple_gpu::buffer_slice::<u16>(trainer.weights(), end)?[start..].to_vec();
        let gradient = &crate::apple_gpu::buffer_slice::<f32>(trainer.gradients(), end)?[start..];
        let rms = (original
            .iter()
            .map(|&bits| decode_half(bits).powi(2))
            .sum::<f64>()
            / f64::from(count))
        .sqrt();
        for fraction in [0.03125, 0.015625, 0.0078125] {
            let mut losses = [0.0f64; 2];
            let mut predicted = 0.0;
            let mut changed = [0usize; 2];
            let mut attention = [0usize; 2];
            let mut experts = [0usize; 2];
            for (side, sign) in [-1.0, 1.0].into_iter().enumerate() {
                // SAFETY: Finite-difference test perturbs weights while no GPU work is active.
                let weights =
                    unsafe { crate::apple_gpu::slice_mut::<u16>(trainer.weights(), end)? };
                for (index, (&bits, &adjoint)) in original.iter().zip(gradient).enumerate() {
                    let direction = if adjoint == 0.0 {
                        0.0
                    } else {
                        f64::from(adjoint.signum())
                    };
                    let value = resources::half_bits(
                        (decode_half(bits) + sign * fraction * rms * direction) as f32,
                    );
                    weights[start + index] = value;
                    changed[side] += usize::from(value != bits);
                    predicted +=
                        sign * f64::from(adjoint) * (decode_half(value) - decode_half(bits));
                }
                let result = scorer.score_batch(runtime, decoder, trainer.row(), batch);
                // SAFETY: Restores weights after `score_batch` completed.
                let restore =
                    unsafe { crate::apple_gpu::slice_mut::<u16>(trainer.weights(), end)? };
                restore[start..].copy_from_slice(&original);
                losses[side] = f64::from(result?.quality.mean_nll);
                (attention[side], experts[side]) = selection.changes(&Selection::read(scorer)?);
            }
            let observed = losses[1] - losses[0];
            println!(
                "CORPUS_DIRECTION family={name} fraction={fraction} changed={changed:?} predicted={predicted:.9e} observed={observed:.9e} ratio={:.9e} last_attention_sets={attention:?} last_expert_sets={experts:?} diagnostic_only=true",
                observed / predicted
            );
        }
    }
    Ok(())
}

/// Only the final execution remains in these scratch buffers. A mismatch
/// demonstrates a changed branch; equality does not certify earlier visits.
struct Selection {
    attention: Vec<u32>,
    experts: Vec<u32>,
}

impl Selection {
    fn read(scorer: &block_decode::BlockDecoder) -> Result<Self, String> {
        use crate::apple_gpu::buffer_slice;
        Ok(Self {
            attention: buffer_slice::<u32>(&scorer.pisa.blocks, scorer.context as usize * 8)?
                .to_vec(),
            experts: buffer_slice::<u32>(
                &scorer.buffers.fine_grained.route_experts,
                scorer.context as usize * routing::ROUTED_TOPK as usize,
            )?
            .to_vec(),
        })
    }

    fn changes(&self, other: &Self) -> (usize, usize) {
        let count = |left: &[u32], right: &[u32], width| {
            left.chunks_exact(width)
                .zip(right.chunks_exact(width))
                .filter(|(a, b)| {
                    let mut a = a.to_vec();
                    let mut b = b.to_vec();
                    a.sort_unstable();
                    b.sort_unstable();
                    a != b
                })
                .count()
        };
        (
            count(&self.attention, &other.attention, 8),
            count(&self.experts, &other.experts, routing::ROUTED_TOPK as usize),
        )
    }
}
