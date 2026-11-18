//! Pure functional PyO3 bindings for unified-IR dense and `mHC4` + `PISA`
//! training on Apple Metal 4, NVIDIA CUDA Tile IR, and CPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Instant;

use baux::artifact::blake3;
use baux::artifact::pretrain::CorpusSet;
use baux::autotune::load_manifest;
use baux::semantics::bayes_op::lower::lower_ir::{LinSlots, RmtSlots, SpikeSlots};
use baux::semantics::bayes_op::lower::lower_mhc::DenseSlots;
use baux::semantics::bayes_op::lower::{MhcCfg, MhcPlan, lower_mhc};
use baux::semantics::bayes_op::protocol::shuffle_tokens;
use baux::semantics::bayes_op::{
    BlockOp, BoepConfig, EvalPlan, GraphSpec, HeadKind, LrSchedule, ModelConfig, OptMode, PullMode,
    StepGuard, TrainCfg, TrainPlan, YarnConfig, lower_eval, lower_train,
    schedule_eta as eval_schedule_eta, to_bpb,
};
use baux::semantics::ir::{DType, TileSchedule};
use baux::semantics::key::Key;
use baux::semantics::plan::ValId;
use baux::semantics::target::{CTRL_LEN, Cpu, State, Target};
use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};

#[cfg(all(target_os = "macos", feature = "metal"))]
use baux::autotune::Metal;
#[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
use baux::tensor_store::{DType as StoreDType, TensorData, encode_safetensors, parse_safetensors};
#[cfg(all(target_os = "linux", feature = "cuda"))]
use std::sync::Arc;

type MetricsTuple = (f64, f32, u32, f64, u32);
type AuditTuple = (bool, usize, usize, Vec<(String, f32)>);
type LayoutEntry = (String, usize, Vec<usize>);

/// Evaluates normalized learning-rate multiplier `eta in [0, 1]` using the
/// canonical Rust `baux::semantics::bayes_op::schedule_eta` implementation.
#[pyfunction]
#[pyo3(signature = (kind, round, total, warmup_frac=0.03, decay_frac=0.20, warmup=32, t0=512.0))]
pub fn schedule_eta(
    kind: &str,
    round: u32,
    total: u32,
    warmup_frac: f32,
    decay_frac: f32,
    warmup: u32,
    t0: f32,
) -> PyResult<f32> {
    let sched = match kind {
        "cosine" => LrSchedule::Cosine,
        "wsd" => LrSchedule::Wsd {
            warmup_frac,
            decay_frac,
        },
        "wsqd" => LrSchedule::WsdSqrt {
            warmup,
            t0,
            decay_frac,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown schedule {kind:?}; expected 'wsd', 'cosine', or 'wsqd'"
            )));
        }
    };
    Ok(eval_schedule_eta(sched, round, total))
}

/// Pure immutable step-size reliability guard (`StepGuard::observe`).
#[pyclass(name = "StepGuard", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyStepGuard {
    inner: StepGuard,
}

#[pymethods]
impl PyStepGuard {
    #[new]
    fn new() -> Self {
        Self {
            inner: StepGuard::new(),
        }
    }

    #[getter]
    fn ema_loss(&self) -> f64 {
        self.inner.ema_loss
    }

    #[getter]
    fn scale(&self) -> f32 {
        self.inner.scale
    }

    #[getter]
    fn backoffs(&self) -> u32 {
        self.inner.backoffs
    }

    fn observe(&self, loss: f64) -> (Self, f32) {
        let (next, scale) = self.inner.observe(loss);
        (Self { inner: next }, scale)
    }

    fn __repr__(&self) -> String {
        format!(
            "StepGuard(ema_loss={:.4}, scale={:.4}, backoffs={})",
            self.inner.ema_loss, self.inner.scale, self.inner.backoffs
        )
    }
}

#[derive(Clone, Copy)]
struct StepMetrics {
    loss: f64,
    scale: f32,
    backoffs: u32,
    step_wall_ms: f64,
    step: u32,
}

impl StepMetrics {
    fn into_tuple(self) -> MetricsTuple {
        (
            self.loss,
            self.scale,
            self.backoffs,
            self.step_wall_ms,
            self.step,
        )
    }
}

struct SlotMeta {
    name: String,
    shape: Vec<usize>,
    id: ValId,
}

enum PlanKind<T: Target<Err = String>> {
    Dense {
        graph: GraphSpec,
        tp: TrainPlan,
        ep: EvalPlan,
        est: Option<State<T>>,
    },
    Mhc {
        mp: MhcPlan,
        seed: u64,
    },
}

struct IrTrainer<T: Target<Err = String>> {
    kind: PlanKind<T>,
    st: Option<State<T>>,
    guard: StepGuard,
    steps: u32,
}

impl<T: Target<Err = String>> IrTrainer<T> {
    fn build_dense(
        t_train: T,
        t_eval: T,
        gsched: TileSchedule,
        graph: GraphSpec,
        mut cfg: TrainCfg,
        seed: u64,
    ) -> Result<Self, String> {
        cfg.embed_beta = 0.5;
        cfg.embed_ridge = 1.0e-4;
        let tp = lower_train(&graph, cfg, gsched)?;
        let ep = lower_eval(&graph, cfg.seq, gsched, cfg.gemm_dtype)?;
        let mut st = State::new(t_train, tp.plan.clone(), &tp.specs, Vec::new())?;
        let est = State::new(t_eval, ep.plan.clone(), &ep.specs, Vec::new())?;
        tp.init_state(&mut st, seed, 0.0, 0.0)?;
        st.write_f32(tp.slots.emb_prec, &vec![0.0f32; tp.width as usize])?;
        Ok(Self {
            kind: PlanKind::Dense {
                graph,
                tp,
                ep,
                est: Some(est),
            },
            st: Some(st),
            guard: StepGuard::new(),
            steps: 0,
        })
    }

    fn build_mhc(
        target: T,
        gsched: TileSchedule,
        model: ModelConfig,
        cfg: MhcCfg,
        seed: u64,
    ) -> Result<Self, String> {
        let mp = lower_mhc(&model, cfg, gsched)?;
        let mut st = State::new(target, mp.plan.clone(), &mp.specs, Vec::new())?;
        mp.init_mhc(&mut st, seed, 0.0, 0.0)?;
        Ok(Self {
            kind: PlanKind::Mhc { mp, seed },
            st: Some(st),
            guard: StepGuard::new(),
            steps: 0,
        })
    }

    fn seq_len(&self) -> usize {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.seq as usize,
            PlanKind::Mhc { mp, .. } => mp.model.chunk_rows as usize,
        }
    }

    fn vocab_size(&self) -> u32 {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.vocab,
            PlanKind::Mhc { mp, .. } => mp.slots.short.vocab,
        }
    }

    fn width(&self) -> u32 {
        match &self.kind {
            PlanKind::Dense { tp, .. } => tp.width,
            PlanKind::Mhc { mp, .. } => mp.model.d_model,
        }
    }

    fn check_batch(&self, tokens: &[u32], labels: &[u32]) -> Result<(), String> {
        let seq = self.seq_len();
        if tokens.len() != seq {
            return Err(format!(
                "tokens length {} does not match seq_len {seq}",
                tokens.len()
            ));
        }
        if labels.len() != seq {
            return Err(format!(
                "labels length {} does not match seq_len {seq}",
                labels.len()
            ));
        }
        let v = self.vocab_size();
        if let Some(&bad) = tokens.iter().find(|&&t| t >= v) {
            return Err(format!("token id {bad} out of range for vocab {v}"));
        }
        if let Some(&bad) = labels.iter().find(|&&t| t >= v) {
            return Err(format!("label id {bad} out of range for vocab {v}"));
        }
        Ok(())
    }

    fn step_run(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<StepMetrics, String> {
        self.check_batch(tokens, labels)?;
        let mut st = self
            .st
            .take()
            .ok_or_else(|| String::from("resident IR state missing"))?;
        let next_step = self.steps + 1;
        let eff_lr = (lr * eta).max(0.0);
        let eff_elr = (elr * eta).max(0.0);

        let (loss, dev_bk, step_wall_ms) = match &self.kind {
            PlanKind::Dense { tp, .. } => {
                let t0 = Instant::now();
                tp.set_lr(&mut st, eff_lr, eff_elr, next_step as f32)?;
                tp.write_batch(&mut st, tokens, labels)?;
                tp.rotate_kacz(&mut st, u64::from(next_step).saturating_add(1))?;

                st = st.run()?;

                let seq = tp.seq as usize;
                let nll = st.read_f32(tp.slots.nll, seq)?;
                let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / (seq as f64);
                let bk = st
                    .read_f32(tp.slots.g_bk, 1)
                    .map(|v| v[0].max(0.0) as u32)
                    .unwrap_or(0);
                (mean, bk, t0.elapsed().as_secs_f64() * 1000.0)
            }
            PlanKind::Mhc { mp, seed } => {
                let t0 = Instant::now();
                mp.set_lr(&mut st, eff_lr, eff_elr)?;
                let (ns, mean) =
                    mp.step_mhc(st, tokens, labels, seed.wrapping_add(u64::from(next_step)))?;
                st = ns;
                let bk = st
                    .read_f32(mp.slots.g_bk, 1)
                    .map(|v| v[0].max(0.0) as u32)
                    .unwrap_or(0);
                (mean, bk, t0.elapsed().as_secs_f64() * 1000.0)
            }
        };

        self.st = Some(st);
        self.steps = next_step;
        let (next_guard, scale) = self.guard.observe(loss);
        self.guard = next_guard;
        Ok(StepMetrics {
            loss,
            scale,
            backoffs: self.guard.backoffs.max(dev_bk),
            step_wall_ms,
            step: next_step,
        })
    }

    fn zero_dense(
        graph: &GraphSpec,
        tp: &TrainPlan,
        ep: &EvalPlan,
        est: &mut State<T>,
        span: &str,
    ) -> Result<(), String> {
        if matches!(span, "embedding_readout" | "embed") {
            let len = (tp.vocab as usize) * (tp.width as usize);
            est.write_f32(ep.embed, &vec![0.0f32; len])?;
            return Ok(());
        }
        let mut matched = false;
        for (bi, blk) in graph.blocks.iter().enumerate() {
            let layer = bi / 2;
            match blk {
                BlockOp::Attn { qkv, out, .. } => {
                    if span == "qkv" || span == qkv.name || span == format!("layers.{layer}.qkv") {
                        let (pw, m, n) = ep.weights[bi * 2];
                        est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
                        matched = true;
                    }
                    if matches!(span, "attention_output" | "out")
                        || span == out.name
                        || span == format!("layers.{layer}.attention_output")
                    {
                        let (pw, m, n) = ep.weights[bi * 2 + 1];
                        est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
                        matched = true;
                    }
                }
                BlockOp::SwiGluMlp { gate_up, down, .. } => {
                    if matches!(span, "expert_gate_up" | "gate_up")
                        || span == gate_up.name
                        || span == format!("layers.{layer}.expert_gate_up")
                    {
                        let (pw, m, n) = ep.weights[bi * 2];
                        est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
                        matched = true;
                    }
                    if matches!(span, "expert_down" | "mlp_down" | "down")
                        || span == down.name
                        || span == format!("layers.{layer}.expert_down")
                    {
                        let (pw, m, n) = ep.weights[bi * 2 + 1];
                        est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
                        matched = true;
                    }
                }
            }
        }
        if !matched {
            return Err(format!("unknown tensor span {span:?} for zeroing"));
        }
        Ok(())
    }

    fn mhc_spans(mp: &MhcPlan, span: &str) -> Result<Vec<(ValId, usize)>, String> {
        let d = mp.model.d_model as usize;
        let v = mp.slots.short.vocab as usize;
        if matches!(span, "embedding_readout" | "embed") {
            return Ok(vec![(mp.slots.embed, v * d)]);
        }
        let mut out = Vec::new();
        for (li, lyr) in mp.slots.layers.iter().enumerate() {
            if span == "qkv" || span == format!("layers.{li}.qkv") {
                out.push((
                    lyr.qkv.w,
                    (lyr.qkv.in_dim as usize) * (lyr.qkv.out_dim as usize),
                ));
            }
            if matches!(span, "attention_output" | "out")
                || span == format!("layers.{li}.attention_output")
            {
                out.push((
                    lyr.out.w,
                    (lyr.out.in_dim as usize) * (lyr.out.out_dim as usize),
                ));
            }
            if matches!(span, "expert_gate_up" | "gate_up")
                || span == format!("layers.{li}.expert_gate_up")
            {
                let w = lyr.moe.w_gu;
                out.push((w.w, (w.in_dim as usize) * (w.out_dim as usize)));
            }
            if matches!(span, "expert_down" | "mlp_down" | "down")
                || span == format!("layers.{li}.expert_down")
            {
                let w = lyr.moe.w_dn;
                out.push((w.w, (w.in_dim as usize) * (w.out_dim as usize)));
            }
        }
        if out.is_empty() {
            return Err(format!("unknown tensor span {span:?} for zeroing"));
        }
        Ok(out)
    }

    fn eval_nll(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<f64, String> {
        self.check_batch(tokens, labels)?;
        match &mut self.kind {
            PlanKind::Dense {
                graph, tp, ep, est, ..
            } => {
                let st = self
                    .st
                    .as_ref()
                    .ok_or_else(|| String::from("resident IR state missing"))?;
                let mut e = est
                    .take()
                    .ok_or_else(|| String::from("resident IR eval state missing"))?;
                ep.sync_train(&mut e, tp, st)?;
                if let Some(spans) = zero {
                    for span in spans {
                        Self::zero_dense(graph, tp, ep, &mut e, span.as_str())?;
                    }
                }
                let (next_est, loss) = ep.eval_loss(e, tokens, labels)?;
                *est = Some(next_est);
                Ok(loss)
            }
            PlanKind::Mhc { mp, seed } => {
                let mut st = self
                    .st
                    .take()
                    .ok_or_else(|| String::from("resident IR state missing"))?;
                let mut saved: Vec<(ValId, Vec<u8>)> = Vec::new();
                if let Some(spans) = zero {
                    for span in spans {
                        for (id, elems) in Self::mhc_spans(mp, span.as_str())? {
                            let mut raw = vec![0u8; elems * 4];
                            st.read_val(id, &mut raw)?;
                            saved.push((id, raw));
                            st.write_f32(id, &vec![0.0f32; elems])?;
                        }
                    }
                }
                let eval_res = mp.eval_mhc(st, tokens, labels, *seed ^ 0xE7A1_0001);
                match eval_res {
                    Ok((mut ns, loss)) => {
                        for (id, raw) in saved.into_iter().rev() {
                            ns.write_val(id, &raw)?;
                        }
                        self.st = Some(ns);
                        Ok(loss)
                    }
                    Err(err) => Err(err),
                }
            }
        }
    }

    fn slot_table(&self) -> Vec<SlotMeta> {
        match &self.kind {
            PlanKind::Dense { graph, tp, .. } => {
                let d = tp.width as usize;
                let v = tp.vocab as usize;
                let mut out = Vec::with_capacity(2 + graph.blocks.len() * 3);
                out.push(SlotMeta {
                    name: String::from("embedding_readout"),
                    shape: vec![v, d],
                    id: tp.slots.embed,
                });
                for (bi, blk) in graph.blocks.iter().enumerate() {
                    let layer = bi / 2;
                    match blk {
                        BlockOp::Attn { qkv, out: wo, .. } => {
                            out.push(SlotMeta {
                                name: format!("l{layer}.att_norm"),
                                shape: vec![d],
                                id: tp.slots.norms[bi].w,
                            });
                            out.push(SlotMeta {
                                name: format!("l{layer}.qkv"),
                                shape: vec![qkv.in_dim as usize, qkv.out_dim as usize],
                                id: tp.slots.linears[bi * 2].w,
                            });
                            out.push(SlotMeta {
                                name: format!("l{layer}.out"),
                                shape: vec![wo.in_dim as usize, wo.out_dim as usize],
                                id: tp.slots.linears[bi * 2 + 1].w,
                            });
                        }
                        BlockOp::SwiGluMlp { gate_up, down, .. } => {
                            out.push(SlotMeta {
                                name: format!("l{layer}.ffn_norm"),
                                shape: vec![d],
                                id: tp.slots.norms[bi].w,
                            });
                            out.push(SlotMeta {
                                name: format!("l{layer}.gate_up"),
                                shape: vec![gate_up.in_dim as usize, gate_up.out_dim as usize],
                                id: tp.slots.linears[bi * 2].w,
                            });
                            out.push(SlotMeta {
                                name: format!("l{layer}.down"),
                                shape: vec![down.in_dim as usize, down.out_dim as usize],
                                id: tp.slots.linears[bi * 2 + 1].w,
                            });
                        }
                    }
                }
                out.push(SlotMeta {
                    name: String::from("final_norm"),
                    shape: vec![d],
                    id: tp.slots.final_norm.w,
                });
                out
            }
            PlanKind::Mhc { mp, .. } => {
                let d = mp.model.d_model as usize;
                let v = mp.slots.short.vocab as usize;
                let mut out = Vec::with_capacity(2 + mp.slots.layers.len() * 6);
                out.push(SlotMeta {
                    name: String::from("embedding_readout"),
                    shape: vec![v, d],
                    id: mp.slots.embed,
                });
                for (li, lyr) in mp.slots.layers.iter().enumerate() {
                    out.push(SlotMeta {
                        name: format!("l{li}.att_norm"),
                        shape: vec![d],
                        id: lyr.attn_norm,
                    });
                    out.push(SlotMeta {
                        name: format!("l{li}.qkv"),
                        shape: vec![lyr.qkv.in_dim as usize, lyr.qkv.out_dim as usize],
                        id: lyr.qkv.w,
                    });
                    out.push(SlotMeta {
                        name: format!("l{li}.out"),
                        shape: vec![lyr.out.in_dim as usize, lyr.out.out_dim as usize],
                        id: lyr.out.w,
                    });
                    out.push(SlotMeta {
                        name: format!("l{li}.moe_norm"),
                        shape: vec![d],
                        id: lyr.moe_norm,
                    });
                    out.push(SlotMeta {
                        name: format!("l{li}.gate_up"),
                        shape: vec![lyr.moe.w_gu.in_dim as usize, lyr.moe.w_gu.out_dim as usize],
                        id: lyr.moe.w_gu.w,
                    });
                    out.push(SlotMeta {
                        name: format!("l{li}.down"),
                        shape: vec![lyr.moe.w_dn.in_dim as usize, lyr.moe.w_dn.out_dim as usize],
                        id: lyr.moe.w_dn.w,
                    });
                }
                out.push(SlotMeta {
                    name: String::from("final_norm"),
                    shape: vec![d],
                    id: mp.slots.final_norm,
                });
                out
            }
        }
    }

    /// Every persistent buffer, besides the weights in `slot_table`, that a
    /// later step reads before writing: momentum, preconditioners, row/col
    /// variances, spike and RMT bases, Kaczmarz velocity, and the guard
    /// controller scalars. Export writes all of these; resume import
    /// requires all of these. Per-step scratch (`g_acc`, `nll`, CSR and
    /// shortlist tables) is excluded: it is overwritten before it is read.
    fn state_table(&self) -> Vec<SlotMeta> {
        match &self.kind {
            PlanKind::Dense { graph, tp, .. } => {
                let d = tp.width as usize;
                let v = tp.vocab as usize;
                let sl = &tp.slots;
                let mut out = vec![
                    SlotMeta {
                        name: String::from("ctrl"),
                        shape: vec![CTRL_LEN],
                        id: sl.ctrl,
                    },
                    SlotMeta {
                        name: String::from("g_ema"),
                        shape: vec![1],
                        id: sl.g_ema,
                    },
                    SlotMeta {
                        name: String::from("g_bk"),
                        shape: vec![1],
                        id: sl.g_bk,
                    },
                    SlotMeta {
                        name: String::from("g_scale"),
                        shape: vec![1],
                        id: sl.g_scale,
                    },
                    SlotMeta {
                        name: String::from("embedding_readout.mom"),
                        shape: vec![v, d],
                        id: sl.emb_mom,
                    },
                    SlotMeta {
                        name: String::from("embedding_readout.prec"),
                        shape: vec![d],
                        id: sl.emb_prec,
                    },
                ];
                if let Some(kz) = sl.ro_kacz {
                    out.push(SlotMeta {
                        name: String::from("readout_kacz"),
                        shape: vec![v, d],
                        id: kz,
                    });
                }
                for (bi, blk) in graph.blocks.iter().enumerate() {
                    let layer = bi / 2;
                    match blk {
                        BlockOp::Attn { .. } => {
                            Self::lin_table(
                                &mut out,
                                &format!("l{layer}.qkv"),
                                &sl.linears[bi * 2],
                            );
                            Self::lin_table(
                                &mut out,
                                &format!("l{layer}.out"),
                                &sl.linears[bi * 2 + 1],
                            );
                        }
                        BlockOp::SwiGluMlp { .. } => {
                            Self::lin_table(
                                &mut out,
                                &format!("l{layer}.gate_up"),
                                &sl.linears[bi * 2],
                            );
                            Self::lin_table(
                                &mut out,
                                &format!("l{layer}.down"),
                                &sl.linears[bi * 2 + 1],
                            );
                        }
                    }
                }
                out
            }
            PlanKind::Mhc { mp, .. } => {
                let d = mp.model.d_model as usize;
                let v = mp.slots.short.vocab as usize;
                let sl = &mp.slots;
                let mut out = vec![
                    SlotMeta {
                        name: String::from("ctrl"),
                        shape: vec![CTRL_LEN],
                        id: sl.ctrl,
                    },
                    SlotMeta {
                        name: String::from("g_ema"),
                        shape: vec![1],
                        id: sl.g_ema,
                    },
                    SlotMeta {
                        name: String::from("g_bk"),
                        shape: vec![1],
                        id: sl.g_bk,
                    },
                    SlotMeta {
                        name: String::from("g_scale"),
                        shape: vec![1],
                        id: sl.g_scale,
                    },
                    SlotMeta {
                        name: String::from("embedding_readout.mom"),
                        shape: vec![v, d],
                        id: sl.emb_mom,
                    },
                    SlotMeta {
                        name: String::from("embedding_readout.prec"),
                        shape: vec![d],
                        id: sl.emb_prec,
                    },
                ];
                for (li, lyr) in mp.slots.layers.iter().enumerate() {
                    Self::dense_table(&mut out, &format!("l{li}.qkv"), &lyr.qkv);
                    Self::dense_table(&mut out, &format!("l{li}.out"), &lyr.out);
                    Self::dense_table(&mut out, &format!("l{li}.gate_up"), &lyr.moe.w_gu);
                    Self::dense_table(&mut out, &format!("l{li}.down"), &lyr.moe.w_dn);
                }
                out
            }
        }
    }

    fn spike_table(out: &mut Vec<SlotMeta>, base: &str, side: &str, sp: &SpikeSlots) {
        let dim = sp.dim as usize;
        let rank = sp.rank as usize;
        for (tag, shape, id) in [
            ("u", vec![dim, rank], sp.u_mat),
            ("c", vec![rank, rank], sp.c_mat),
            ("m", vec![rank, rank], sp.m_mat),
            ("qorth", vec![rank, rank], sp.q_orth),
            ("qcore", vec![rank, rank], sp.q_core),
            ("pcoreinv", vec![rank, rank], sp.p_core_inv),
            ("tau", vec![1], sp.tau_stats),
        ] {
            out.push(SlotMeta {
                name: format!("{base}.spike_{side}.{tag}"),
                shape,
                id,
            });
        }
    }

    fn rmt_table(out: &mut Vec<SlotMeta>, base: &str, rmt: &RmtSlots) {
        out.push(SlotMeta {
            name: format!("{base}.rmt.q"),
            shape: vec![rmt.batch as usize * rmt.dim as usize, rmt.rank as usize],
            id: rmt.q_mat,
        });
        let k = rmt.rank as usize;
        out.push(SlotMeta {
            name: format!("{base}.rmt.eye"),
            shape: vec![k, k],
            id: rmt.eye,
        });
    }

    fn dense_table(out: &mut Vec<SlotMeta>, base: &str, slot: &DenseSlots) {
        let (di, do_) = (slot.in_dim as usize, slot.out_dim as usize);
        out.push(SlotMeta {
            name: format!("{base}.mom"),
            shape: vec![di, do_],
            id: slot.mom,
        });
        if let Some(p) = slot.prec {
            out.push(SlotMeta {
                name: format!("{base}.prec"),
                shape: vec![do_],
                id: p,
            });
        }
        if let Some(rv) = slot.row_v {
            out.push(SlotMeta {
                name: format!("{base}.row_v"),
                shape: vec![di],
                id: rv,
            });
        }
        if let Some(cv) = slot.col_v {
            out.push(SlotMeta {
                name: format!("{base}.col_v"),
                shape: vec![do_],
                id: cv,
            });
        }
        if let Some(sp) = &slot.spike_l {
            Self::spike_table(out, base, "l", sp);
        }
        if let Some(sp) = &slot.spike_r {
            Self::spike_table(out, base, "r", sp);
        }
        if let Some(rmt) = &slot.rmt {
            Self::rmt_table(out, base, rmt);
        }
        if let Some(kz) = slot.kacz {
            out.push(SlotMeta {
                name: format!("{base}.kacz"),
                shape: vec![do_, di],
                id: kz,
            });
        }
    }

    fn lin_table(out: &mut Vec<SlotMeta>, base: &str, lin: &LinSlots) {
        let (di, do_) = (lin.in_dim as usize, lin.out_dim as usize);
        out.push(SlotMeta {
            name: format!("{base}.mom"),
            shape: vec![di, do_],
            id: lin.mom,
        });
        out.push(SlotMeta {
            name: format!("{base}.kacz"),
            shape: vec![do_, di],
            id: lin.kacz,
        });
        if let Some(kv) = lin.kacz_v {
            out.push(SlotMeta {
                name: format!("{base}.kacz_v"),
                shape: vec![do_, di],
                id: kv,
            });
        }
        if let Some(rv) = lin.row_v {
            out.push(SlotMeta {
                name: format!("{base}.row_v"),
                shape: vec![di],
                id: rv,
            });
        }
        if let Some(cv) = lin.col_v {
            out.push(SlotMeta {
                name: format!("{base}.col_v"),
                shape: vec![do_],
                id: cv,
            });
        }
        if let Some(m) = lin.mona {
            out.push(SlotMeta {
                name: format!("{base}.mona"),
                shape: vec![di, do_],
                id: m,
            });
        }
        if let Some(p) = lin.prec {
            out.push(SlotMeta {
                name: format!("{base}.prec"),
                shape: vec![do_],
                id: p,
            });
        }
        if let Some(sp) = &lin.spike_l {
            Self::spike_table(out, base, "l", sp);
        }
        if let Some(sp) = &lin.spike_r {
            Self::spike_table(out, base, "r", sp);
        }
        if let Some(rmt) = &lin.rmt {
            Self::rmt_table(out, base, rmt);
        }
        if let Some(ac) = lin.ada_c {
            out.push(SlotMeta {
                name: format!("{base}.ada_c"),
                shape: vec![1],
                id: ac,
            });
        }
    }

    fn inventory(&self) -> Vec<(String, Vec<usize>)> {
        self.slot_table()
            .into_iter()
            .chain(self.state_table())
            .map(|s| (s.name, s.shape))
            .collect()
    }

    fn layout(&self) -> Vec<LayoutEntry> {
        let slots = self.slot_table();
        let mut cursor = 0usize;
        let mut entries = Vec::with_capacity(slots.len());
        for slot in slots {
            let elems: usize = slot.shape.iter().product();
            entries.push((slot.name, cursor, slot.shape));
            cursor += elems;
        }
        entries
    }

    fn param_count(&self) -> usize {
        self.slot_table()
            .iter()
            .map(|s| s.shape.iter().product::<usize>())
            .sum()
    }

    fn audit(&self) -> Result<AuditTuple, String> {
        let st = self
            .st
            .as_ref()
            .ok_or_else(|| String::from("resident IR state missing"))?;
        let slots = self.slot_table();
        let mut nan_count = 0usize;
        let mut inf_count = 0usize;
        let mut max_list = Vec::with_capacity(slots.len());
        for slot in slots {
            let elems: usize = slot.shape.iter().product();
            let vals = st.read_f32(slot.id, elems)?;
            let mut hi = 0.0f32;
            for &v in &vals {
                if v.is_nan() {
                    nan_count += 1;
                } else if v.is_infinite() {
                    inf_count += 1;
                } else {
                    hi = hi.max(v.abs());
                }
            }
            max_list.push((slot.name, hi));
        }
        max_list.sort_by(|a, b| b.1.total_cmp(&a.1));
        max_list.truncate(8);
        Ok((
            nan_count == 0 && inf_count == 0,
            nan_count,
            inf_count,
            max_list,
        ))
    }

    fn digest(&self) -> Result<String, String> {
        let st = self
            .st
            .as_ref()
            .ok_or_else(|| String::from("resident IR state missing"))?;
        let slots = self.slot_table();
        let mut leaves = Vec::with_capacity(slots.len() * blake3::OUT_LEN);
        for slot in slots {
            let elems: usize = slot.shape.iter().product();
            let mut raw = vec![0u8; elems * 4];
            st.read_val(slot.id, &mut raw)?;
            leaves.extend_from_slice(&blake3::hash(&raw));
        }
        Ok(blake3::hash_hex(&leaves))
    }

    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn export_bytes(&self) -> Result<Vec<u8>, String> {
        let st = self
            .st
            .as_ref()
            .ok_or_else(|| String::from("resident IR state missing"))?;
        let mut slots = self.slot_table();
        slots.extend(self.state_table());
        let mut payloads = Vec::with_capacity(slots.len());
        for slot in &slots {
            let elems: usize = slot.shape.iter().product();
            let mut raw = vec![0u8; elems * 4];
            st.read_val(slot.id, &mut raw)?;
            payloads.push(raw);
        }
        let views: Vec<TensorData<'_>> = slots
            .iter()
            .zip(&payloads)
            .map(|(slot, raw)| TensorData {
                name: slot.name.as_str(),
                dtype: StoreDType::F32,
                shape: slot.shape.as_slice(),
                bytes: raw.as_slice(),
            })
            .collect();
        let meta = std::collections::BTreeMap::from([
            (String::from("format"), String::from("baux.ir-arena.v3")),
            (String::from("vocab"), self.vocab_size().to_string()),
            (String::from("width"), self.width().to_string()),
            (String::from("steps"), self.steps.to_string()),
            (
                String::from("guard_ema"),
                format!("{:016x}", self.guard.ema_loss.to_bits()),
            ),
            (
                String::from("guard_scale"),
                format!("{:08x}", self.guard.scale.to_bits()),
            ),
            (
                String::from("guard_backoffs"),
                self.guard.backoffs.to_string(),
            ),
        ]);
        encode_safetensors(meta, &views)
    }

    #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
    fn export_bytes(&self) -> Result<Vec<u8>, String> {
        Err(String::from("safetensors export requires disk-bpann"))
    }

    /// Restore weights, and every optimizer tensor present in the file.
    /// Files written by `export_bytes` carry the complete optimizer
    /// state, so a same-configuration load reproduces the next step
    /// exactly. Legacy weights-only files and cross-configuration
    /// loads (for example an mHC4 file loaded into a dense arena)
    /// warm-start with fresh state for the absent tensors: present
    /// tensors are always shape-checked, absent ones skipped. The
    /// host step counter and guard are restored when
    /// the file carries them (v3 metadata).
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    fn import_bytes(&mut self, blob: &[u8]) -> Result<(), String> {
        let required = self.slot_table();
        let optional = self.state_table();
        let (meta, views) = parse_safetensors(blob)?;
        let st = self
            .st
            .as_mut()
            .ok_or_else(|| String::from("resident IR state missing"))?;
        let marked = required
            .into_iter()
            .map(|s| (s, true))
            .chain(optional.into_iter().map(|s| (s, false)));
        for (slot, needed) in marked {
            let Ok(idx) = views.binary_search_by(|v| v.name.as_str().cmp(slot.name.as_str()))
            else {
                if needed {
                    return Err(format!("checkpoint missing tensor {:?}", slot.name));
                }
                continue;
            };
            let view = &views[idx];
            if view.dtype != StoreDType::F32 || view.shape != slot.shape {
                return Err(format!(
                    "tensor {:?} expected F32 {:?}, got {:?} {:?}",
                    slot.name, slot.shape, view.dtype, view.shape
                ));
            }
            st.write_val(slot.id, &blob[view.range()])?;
        }
        if let Some(raw) = meta.get("steps") {
            self.steps = raw
                .parse()
                .map_err(|_| format!("checkpoint steps {raw:?} is not a u32"))?;
        }
        if let Some(raw) = meta.get("guard_ema") {
            let bits = u64::from_str_radix(raw, 16)
                .map_err(|_| format!("checkpoint guard_ema {raw:?} is not hex"))?;
            self.guard.ema_loss = f64::from_bits(bits);
        }
        if let Some(raw) = meta.get("guard_scale") {
            let bits = u32::from_str_radix(raw, 16)
                .map_err(|_| format!("checkpoint guard_scale {raw:?} is not hex"))?;
            self.guard.scale = f32::from_bits(bits);
        }
        if let Some(raw) = meta.get("guard_backoffs") {
            self.guard.backoffs = raw
                .parse()
                .map_err(|_| format!("checkpoint guard_backoffs {raw:?} is not a u32"))?;
        }
        Ok(())
    }

    #[cfg(not(all(feature = "disk-bpann", not(target_arch = "wasm32"))))]
    fn import_bytes(&mut self, _blob: &[u8]) -> Result<(), String> {
        Err(String::from("safetensors import requires disk-bpann"))
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
struct SendCuda(Box<IrTrainer<baux_cuda::tile_exec::Cuda>>);

// SAFETY: `SendCuda` is accessed exclusively through linear
// `Mutex<Option<...>>` ownership or single-owner worker handoff in `PyPending`,
// and every CUDA driver entry point in `baux_cuda::tile_exec` binds its owning
// `CudaContext` to the calling thread before touching `CUmodule`, `CUfunction`,
// or `CUgraph`.
#[cfg(all(target_os = "linux", feature = "cuda"))]
unsafe impl Send for SendCuda {}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn cuda_sched() -> TileSchedule {
    TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    }
}

#[cfg(all(target_os = "linux", feature = "cuda"))]
fn cuda_pair() -> Result<(baux_cuda::tile_exec::Cuda, baux_cuda::tile_exec::Cuda), String> {
    let ctx = baux_cuda::CudaContext::new(0).map_err(|e| format!("CUDA context init: {e:?}"))?;
    let stream = ctx
        .new_stream()
        .map_err(|e| format!("CUDA stream init: {e:?}"))?;
    let (maj, min) = ctx
        .compute_capability()
        .map_err(|e| format!("CUDA compute capability: {e:?}"))?;
    let avail = baux_cuda::tile_exec::probe_tileiras()
        .ok_or_else(|| String::from("tileiras not found (CUDA 13.2/13.3+ required)"))?;
    let ver = baux_cuda::tile_exec::pick_version(maj as u32, min as u32, &avail)
        .ok_or_else(|| format!("no TileIR version for sm_{maj}{min} in {avail:?}"))?;
    let t_train = baux_cuda::tile_exec::Cuda::new(Arc::clone(&ctx), Arc::clone(&stream), ver);
    let t_eval = baux_cuda::tile_exec::Cuda::new(ctx, stream, ver);
    Ok((t_train, t_eval))
}

#[derive(Clone, Copy)]
enum ExecDev {
    Auto,
    Metal,
    Cuda,
    Cpu,
}

#[derive(Clone, Copy)]
enum ArchKind {
    Dense,
    Mhc4,
}

enum ArenaBox {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    Metal(Box<IrTrainer<Metal>>),
    #[cfg(all(target_os = "linux", feature = "cuda"))]
    Cuda(SendCuda),
    Cpu(Box<IrTrainer<Cpu>>),
}

impl ArenaBox {
    fn build_dense(
        graph: GraphSpec,
        cfg: TrainCfg,
        seed: u64,
        dev: ExecDev,
    ) -> Result<Self, String> {
        match dev {
            ExecDev::Cpu => Ok(Self::Cpu(Box::new(IrTrainer::build_dense(
                Cpu,
                Cpu,
                TileSchedule::default(),
                graph,
                cfg,
                seed,
            )?))),
            ExecDev::Metal => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    let metal = Metal::shared()?;
                    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
                    let tr = metal::objc::rc::autoreleasepool(|| {
                        IrTrainer::build_dense(metal.clone(), metal, sched, graph, cfg, seed)
                    })?;
                    Ok(Self::Metal(Box::new(tr)))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                Err(String::from("device='metal' requires macOS with Metal 4"))
            }
            ExecDev::Cuda => {
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    let (t_train, t_eval) = cuda_pair()?;
                    let tr =
                        IrTrainer::build_dense(t_train, t_eval, cuda_sched(), graph, cfg, seed)?;
                    Ok(Self::Cuda(SendCuda(Box::new(tr))))
                }
                #[cfg(not(all(target_os = "linux", feature = "cuda")))]
                Err(String::from(
                    "device='cuda' requires Linux with CUDA Tile IR",
                ))
            }
            ExecDev::Auto => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    if let Ok(metal) = Metal::shared() {
                        let sched = TileSchedule::metal4_tops(32, 32, 4, false);
                        let tr = metal::objc::rc::autoreleasepool(|| {
                            IrTrainer::build_dense(metal.clone(), metal, sched, graph, cfg, seed)
                        })?;
                        return Ok(Self::Metal(Box::new(tr)));
                    }
                }
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    if let Ok((t_train, t_eval)) = cuda_pair() {
                        let tr = IrTrainer::build_dense(
                            t_train,
                            t_eval,
                            cuda_sched(),
                            graph,
                            cfg,
                            seed,
                        )?;
                        return Ok(Self::Cuda(SendCuda(Box::new(tr))));
                    }
                }
                Ok(Self::Cpu(Box::new(IrTrainer::build_dense(
                    Cpu,
                    Cpu,
                    TileSchedule::default(),
                    graph,
                    cfg,
                    seed,
                )?)))
            }
        }
    }

    fn build_mhc(model: ModelConfig, cfg: MhcCfg, seed: u64, dev: ExecDev) -> Result<Self, String> {
        match dev {
            ExecDev::Cpu => Ok(Self::Cpu(Box::new(IrTrainer::build_mhc(
                Cpu,
                TileSchedule::default(),
                model,
                cfg,
                seed,
            )?))),
            ExecDev::Metal => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    let metal = Metal::shared()?;
                    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
                    let tr = metal::objc::rc::autoreleasepool(|| {
                        IrTrainer::build_mhc(metal, sched, model, cfg, seed)
                    })?;
                    Ok(Self::Metal(Box::new(tr)))
                }
                #[cfg(not(all(target_os = "macos", feature = "metal")))]
                Err(String::from("device='metal' requires macOS with Metal 4"))
            }
            ExecDev::Cuda => {
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    let (t_train, _) = cuda_pair()?;
                    let tr = IrTrainer::build_mhc(t_train, cuda_sched(), model, cfg, seed)?;
                    Ok(Self::Cuda(SendCuda(Box::new(tr))))
                }
                #[cfg(not(all(target_os = "linux", feature = "cuda")))]
                Err(String::from(
                    "device='cuda' requires Linux with CUDA Tile IR",
                ))
            }
            ExecDev::Auto => {
                #[cfg(all(target_os = "macos", feature = "metal"))]
                {
                    if let Ok(metal) = Metal::shared() {
                        let sched = TileSchedule::metal4_tops(32, 32, 4, false);
                        let tr = metal::objc::rc::autoreleasepool(|| {
                            IrTrainer::build_mhc(metal, sched, model, cfg, seed)
                        })?;
                        return Ok(Self::Metal(Box::new(tr)));
                    }
                }
                #[cfg(all(target_os = "linux", feature = "cuda"))]
                {
                    if let Ok((t_train, _)) = cuda_pair() {
                        let tr = IrTrainer::build_mhc(t_train, cuda_sched(), model, cfg, seed)?;
                        return Ok(Self::Cuda(SendCuda(Box::new(tr))));
                    }
                }
                Ok(Self::Cpu(Box::new(IrTrainer::build_mhc(
                    Cpu,
                    TileSchedule::default(),
                    model,
                    cfg,
                    seed,
                )?)))
            }
        }
    }

    fn check_batch(&self, tokens: &[u32], labels: &[u32]) -> Result<(), String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.check_batch(tokens, labels),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.check_batch(tokens, labels),
            Self::Cpu(tr) => tr.check_batch(tokens, labels),
        }
    }

    fn step_run(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        lr: f32,
        elr: f32,
        eta: f32,
    ) -> Result<StepMetrics, String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => {
                metal::objc::rc::autoreleasepool(|| tr.step_run(tokens, labels, lr, elr, eta))
            }
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.step_run(tokens, labels, lr, elr, eta),
            Self::Cpu(tr) => tr.step_run(tokens, labels, lr, elr, eta),
        }
    }

    fn eval_nll(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        zero: Option<&[String]>,
    ) -> Result<f64, String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => {
                metal::objc::rc::autoreleasepool(|| tr.eval_nll(tokens, labels, zero))
            }
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.eval_nll(tokens, labels, zero),
            Self::Cpu(tr) => tr.eval_nll(tokens, labels, zero),
        }
    }

    fn audit(&self) -> Result<AuditTuple, String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.audit(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.audit(),
            Self::Cpu(tr) => tr.audit(),
        }
    }

    fn digest(&self) -> Result<String, String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.digest(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.digest(),
            Self::Cpu(tr) => tr.digest(),
        }
    }

    fn export_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.export_bytes(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.export_bytes(),
            Self::Cpu(tr) => tr.export_bytes(),
        }
    }

    fn import_bytes(&mut self, blob: &[u8]) -> Result<(), String> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.import_bytes(blob),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.import_bytes(blob),
            Self::Cpu(tr) => tr.import_bytes(blob),
        }
    }

    fn inventory(&self) -> Vec<(String, Vec<usize>)> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.inventory(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.inventory(),
            Self::Cpu(tr) => tr.inventory(),
        }
    }

    fn layout(&self) -> Vec<LayoutEntry> {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.layout(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.layout(),
            Self::Cpu(tr) => tr.layout(),
        }
    }

    fn param_count(&self) -> usize {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.param_count(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.param_count(),
            Self::Cpu(tr) => tr.param_count(),
        }
    }

    fn seq_len(&self) -> usize {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.seq_len(),
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.seq_len(),
            Self::Cpu(tr) => tr.seq_len(),
        }
    }

    fn step_count(&self) -> u32 {
        match self {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            Self::Metal(tr) => tr.steps,
            #[cfg(all(target_os = "linux", feature = "cuda"))]
            Self::Cuda(tr) => tr.0.steps,
            Self::Cpu(tr) => tr.steps,
        }
    }
}

fn to_u32vec(arr: &PyReadonlyArray1<'_, u32>, name: &str) -> PyResult<Vec<u32>> {
    arr.as_slice()
        .map(<[u32]>::to_vec)
        .map_err(|_| PyValueError::new_err(format!("{name} must be a contiguous 1D uint32 array")))
}

fn consumed_err() -> PyErr {
    PyValueError::new_err("model state was already consumed by a prior transition")
}

fn slot_empty<T>(slot: &Mutex<Option<T>>) -> PyResult<bool> {
    let guard = slot
        .lock()
        .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
    Ok(guard.is_none())
}

/// Pending asynchronous unified-IR training step returning `(Arena, metrics)`.
#[pyclass(name = "Pending", frozen)]
pub struct PyPending {
    inner: Mutex<Option<JoinHandle<Result<(ArenaBox, StepMetrics), String>>>>,
}

#[pymethods]
impl PyPending {
    #[getter]
    fn done(&self) -> PyResult<bool> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("pending handle lock poisoned"))?;
        Ok(guard.as_ref().is_none_or(JoinHandle::is_finished))
    }

    fn wait(&self, py: Python<'_>) -> PyResult<(PyArena, MetricsTuple)> {
        let handle = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("pending handle lock poisoned"))?
            .take()
            .ok_or_else(|| PyValueError::new_err("pending handle was already waited on"))?;
        let res = py.detach(move || {
            handle
                .join()
                .map_err(|_| String::from("resident training worker panicked"))?
        });
        let (arena, metrics) = res.map_err(PyValueError::new_err)?;
        Ok((
            PyArena {
                inner: Mutex::new(Some(arena)),
            },
            metrics.into_tuple(),
        ))
    }
}

/// Pure linear-ownership unified-IR model arena (`Dense` or `mHC4` + `PISA`) on
/// Apple Metal 4, NVIDIA CUDA Tile IR, or CPU.
#[pyclass(name = "Arena", frozen)]
pub struct PyArena {
    inner: Mutex<Option<ArenaBox>>,
}

impl PyArena {
    fn with_arena<R>(&self, f: impl FnOnce(&ArenaBox) -> Result<R, String>) -> PyResult<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
        let arena = guard.as_ref().ok_or_else(consumed_err)?;
        f(arena).map_err(PyValueError::new_err)
    }

    fn with_mut<R>(&self, f: impl FnOnce(&mut ArenaBox) -> Result<R, String>) -> PyResult<R> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyValueError::new_err("model state lock poisoned"))?;
        let arena = guard.as_mut().ok_or_else(consumed_err)?;
        f(arena).map_err(PyValueError::new_err)
    }

    fn take_arena(&self) -> PyResult<ArenaBox> {
        self.inner
            .lock()
            .map_err(|_| PyValueError::new_err("model state lock poisoned"))?
            .take()
            .ok_or_else(consumed_err)
    }

    fn put_arena(&self, arena: ArenaBox) {
        if let Ok(mut guard) = self.inner.lock()
            && guard.is_none()
        {
            *guard = Some(arena);
        }
    }
}

#[pymethods]
impl PyArena {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        layers,
        width,
        q_heads,
        kv_heads,
        ff_width,
        vocab,
        seq_len,
        seed,
        mode="newton-polar",
        pull="expect",
        dtype="bf16",
        device="auto",
        ridge=0.05,
        momentum=0.9,
        decay=0.0,
        kron_rank=8,
        polar_steps=5,
        tied_cap=0.0,
        ada_ns=false,
        kacz_rows=16,
        kacz_iters=0,
        kacz_vel=0.0,
        metric_gs=false,
    ))]
    fn dense(
        py: Python<'_>,
        layers: u32,
        width: u32,
        q_heads: u32,
        kv_heads: u32,
        ff_width: u32,
        vocab: u32,
        seq_len: u32,
        seed: u64,
        mode: &str,
        pull: &str,
        dtype: &str,
        device: &str,
        ridge: f32,
        momentum: f32,
        decay: f32,
        kron_rank: u32,
        polar_steps: u32,
        tied_cap: f32,
        ada_ns: bool,
        kacz_rows: u32,
        kacz_iters: u32,
        kacz_vel: f32,
        metric_gs: bool,
    ) -> PyResult<Self> {
        let opt_mode = parse_mode(mode)?;
        let pull_mode = parse_pull(pull)?;
        let gemm_dt = parse_dtype(dtype)?;
        let dev = parse_dev(device)?;
        let graph = GraphSpec::dense_transformer(width, layers, q_heads, kv_heads, ff_width, vocab);
        let mut cfg = TrainCfg::for_seq(seq_len.max(1), opt_mode);
        cfg.pull = pull_mode;
        cfg.gemm_dtype = gemm_dt;
        cfg.ridge = ridge;
        cfg.momentum = momentum;
        cfg.decay = decay;
        cfg.kron_rank = kron_rank.clamp(1, 32);
        cfg.polar_steps = polar_steps.max(1);
        cfg.tied_cap = tied_cap.max(0.0);
        cfg.ada_ns = ada_ns;
        cfg.kacz_rows = kacz_rows.max(1);
        cfg.kacz_iters = kacz_iters;
        cfg.kacz_vel = kacz_vel;
        cfg.metric_gs = metric_gs;
        let arena = py
            .detach(move || ArenaBox::build_dense(graph, cfg, seed, dev))
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Mutex::new(Some(arena)),
        })
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        layers=5,
        d_model=512,
        q_heads=8,
        kv_heads=1,
        head_dim=64,
        ffn_width=256,
        experts=64,
        top_k=3,
        vocab=262_144,
        context=4096,
        shortlist_k=8,
        seed=42,
        mode="newton-polar",
        pull="expect",
        device="auto",
        ridge=0.01,
        momentum=0.9,
        decay=0.0,
        kacz_rows=16,
        kacz_iters=2,
        dtype="f32",
        polar_steps=5,
        kron_rank=8,
    ))]
    fn mhc(
        py: Python<'_>,
        layers: u32,
        d_model: u32,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        ffn_width: u32,
        experts: u32,
        top_k: u32,
        vocab: u32,
        context: u32,
        shortlist_k: u32,
        seed: u64,
        mode: &str,
        pull: &str,
        device: &str,
        ridge: f32,
        momentum: f32,
        decay: f32,
        kacz_rows: u32,
        kacz_iters: u32,
        dtype: &str,
        polar_steps: u32,
        kron_rank: u32,
    ) -> PyResult<Self> {
        let opt_mode = parse_mode(mode)?;
        let pull_mode = parse_pull(pull)?;
        let dev = parse_dev(device)?;
        let ctx = context.max(1);
        let model = ModelConfig {
            d_model,
            layers,
            kv_anchors: layers.min(3).max(1),
            q_heads,
            kv_heads,
            head_dim,
            ffn_width,
            experts: experts.max(1),
            top_k: top_k.clamp(1, experts.max(1)),
            context: ctx,
            chunk_rows: ctx,
            yarn: YarnConfig::for_context(4096, ctx, 10_000.0),
            head: HeadKind::GumbelSoftmax {
                vocab: vocab.max(1),
                k: shortlist_k.max(1),
            },
        };
        let mut cfg = MhcCfg::default();
        cfg.mode = opt_mode;
        cfg.gemm_dtype = parse_dtype(dtype)?;
        cfg.pull = pull_mode;
        cfg.ridge = ridge;
        cfg.momentum = momentum;
        cfg.decay = decay;
        cfg.kacz_rows = kacz_rows.max(1);
        if kacz_iters > 0 {
            cfg.kacz_iters = kacz_iters;
        }
        cfg.polar_steps = polar_steps.max(1);
        cfg.kron_rank = kron_rank.clamp(1, 32);
        let arena = py
            .detach(move || ArenaBox::build_mhc(model, cfg, seed, dev))
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Mutex::new(Some(arena)),
        })
    }

    #[pyo3(signature = (tokens, labels, lr, lr_embed, eta=1.0))]
    fn step(
        &self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        lr: f32,
        lr_embed: f32,
        eta: f32,
    ) -> PyResult<(Self, MetricsTuple)> {
        let toks = to_u32vec(&tokens, "tokens")?;
        let lbls = to_u32vec(&labels, "labels")?;
        self.with_arena(|a| a.check_batch(&toks, &lbls))?;
        let mut arena = self.take_arena()?;
        let res = py.detach(
            move || match arena.step_run(&toks, &lbls, lr, lr_embed, eta) {
                Ok(out) => Ok((arena, out)),
                Err(err) => Err((arena, err)),
            },
        );
        match res {
            Ok((arena, out)) => Ok((
                Self {
                    inner: Mutex::new(Some(arena)),
                },
                out.into_tuple(),
            )),
            Err((arena, err)) => {
                self.put_arena(arena);
                Err(PyValueError::new_err(err))
            }
        }
    }

    #[pyo3(signature = (tokens, labels, lr, lr_embed, eta=1.0))]
    fn submit(
        &self,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        lr: f32,
        lr_embed: f32,
        eta: f32,
    ) -> PyResult<PyPending> {
        let toks = to_u32vec(&tokens, "tokens")?;
        let lbls = to_u32vec(&labels, "labels")?;
        self.with_arena(|a| a.check_batch(&toks, &lbls))?;
        let mut arena = self.take_arena()?;
        let handle = std::thread::spawn(move || {
            let out = arena.step_run(&toks, &lbls, lr, lr_embed, eta)?;
            Ok((arena, out))
        });
        Ok(PyPending {
            inner: Mutex::new(Some(handle)),
        })
    }

    #[pyo3(signature = (tokens, labels, zero=None))]
    fn loss(
        &self,
        py: Python<'_>,
        tokens: PyReadonlyArray1<'_, u32>,
        labels: PyReadonlyArray1<'_, u32>,
        zero: Option<Vec<String>>,
    ) -> PyResult<f64> {
        let toks = to_u32vec(&tokens, "tokens")?;
        let lbls = to_u32vec(&labels, "labels")?;
        py.detach(|| self.with_mut(|arena| arena.eval_nll(&toks, &lbls, zero.as_deref())))
    }

    fn stats(&self, py: Python<'_>) -> PyResult<AuditTuple> {
        py.detach(|| self.with_arena(ArenaBox::audit))
    }

    fn save_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| self.with_arena(ArenaBox::export_bytes))?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn load_bytes(&self, py: Python<'_>, blob: &[u8]) -> PyResult<Self> {
        let raw = blob.to_vec();
        let mut arena = self.take_arena()?;
        let res = py.detach(move || match arena.import_bytes(&raw) {
            Ok(()) => Ok(arena),
            Err(err) => Err((arena, err)),
        });
        match res {
            Ok(arena) => Ok(Self {
                inner: Mutex::new(Some(arena)),
            }),
            Err((arena, err)) => {
                self.put_arena(arena);
                Err(PyValueError::new_err(err))
            }
        }
    }

    fn save_manager(&self, py: Python<'_>, root: String, keep: u32) -> PyResult<()> {
        let path = PathBuf::from(root);
        py.detach(|| {
            self.with_arena(|arena| {
                let step = arena.step_count();
                write_manager(arena, &path, step, keep)
            })
        })
    }

    fn load_manager(
        &self,
        py: Python<'_>,
        root: String,
        step: Option<u32>,
    ) -> PyResult<(Self, u32)> {
        let path = PathBuf::from(root);
        let mut arena = self.take_arena()?;
        let res = py.detach(move || match read_manager(&mut arena, &path, step) {
            Ok(found) => Ok((arena, found)),
            Err(err) => Err((arena, err)),
        });
        match res {
            Ok((arena, found)) => Ok((
                Self {
                    inner: Mutex::new(Some(arena)),
                },
                found,
            )),
            Err((arena, err)) => {
                self.put_arena(arena);
                Err(PyValueError::new_err(err))
            }
        }
    }

    fn digest(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.with_arena(ArenaBox::digest))
    }

    fn layout(&self) -> PyResult<Vec<LayoutEntry>> {
        self.with_arena(|arena| Ok(arena.layout()))
    }

    #[getter]
    fn param_count(&self) -> PyResult<usize> {
        self.with_arena(|arena| Ok(arena.param_count()))
    }

    #[getter]
    fn seq_len(&self) -> PyResult<usize> {
        self.with_arena(|arena| Ok(arena.seq_len()))
    }

    #[getter]
    fn step_count(&self) -> PyResult<u32> {
        self.with_arena(|arena| Ok(arena.step_count()))
    }

    #[getter]
    fn consumed(&self) -> PyResult<bool> {
        slot_empty(&self.inner)
    }
}

struct IrJob {
    preset: String,
    arch: ArchKind,
    rounds: u32,
    seq_len: u32,
    check_int: u32,
    save_int: u32,
    lr: f32,
    elr: f32,
    ridge: f32,
    decay: f32,
    momentum: f32,
    sched: LrSchedule,
    seed: Option<u64>,
    save: Option<PathBuf>,
    load: Option<PathBuf>,
    manifest: Option<PathBuf>,
    preflight: bool,
    mode: OptMode,
    pull: PullMode,
    dtype: Option<DType>,
    dev: ExecDev,
    skip_batches: u32,
    kron_rank: u32,
    polar_steps: u32,
    tied_cap: f32,
    ada_ns: bool,
    kacz_iters: u32,
    kacz_vel: f32,
    metric_gs: bool,
    layers: Option<u32>,
    width: Option<u32>,
    q_heads: Option<u32>,
    kv_heads: Option<u32>,
    head_dim: Option<u32>,
    ff_dim: Option<u32>,
    experts: Option<u32>,
    top_k: Option<u32>,
    short_k: u32,
    keep: u32,
}

fn parse_sched(kind: &str) -> PyResult<LrSchedule> {
    match kind {
        "cosine" => Ok(LrSchedule::Cosine),
        "wsd" => Ok(LrSchedule::Wsd {
            warmup_frac: 0.005,
            decay_frac: 0.20,
        }),
        "wsqd" => Ok(LrSchedule::wsqd()),
        _ => Err(PyValueError::new_err(format!(
            "unsupported schedule {kind:?}; expected 'wsd', 'cosine', or 'wsqd'"
        ))),
    }
}

fn parse_arch(raw: &str) -> PyResult<ArchKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "dense" | "transformer" => Ok(ArchKind::Dense),
        "mhc4" | "fbt" => Ok(ArchKind::Mhc4),
        other => Err(PyValueError::new_err(format!(
            "unsupported arch {other:?}; expected 'dense' or 'mhc4'"
        ))),
    }
}

fn parse_mode(raw: &str) -> PyResult<OptMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mnd-polar" | "mnd_polar" => Ok(OptMode::MndPolar),
        "mnd-diag" | "mnd_diag" => Ok(OptMode::MndDiag),
        "polar" => Ok(OptMode::Polar),
        "kron-polar" | "kron_polar" => Ok(OptMode::KronPolar),
        "kron-diag" | "kron_diag" => Ok(OptMode::KronDiag),
        "newton-polar" | "newton_polar" => Ok(OptMode::NewtonPolar),
        "rmt-polar" | "rmt_polar" => Ok(OptMode::RmtPolar),
        "polya" => Ok(OptMode::Polya),
        other => Err(PyValueError::new_err(format!(
            "unsupported mode {other:?}; expected 'polar', 'rmt-polar', 'newton-polar', 'kron-polar', 'mnd-polar', 'mnd-diag', 'kron-diag', or 'polya'"
        ))),
    }
}

fn parse_dtype(raw: &str) -> PyResult<Option<DType>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bf16" => Ok(Some(DType::Bf16)),
        "f16" | "fp16" => Ok(Some(DType::F16)),
        "f32" | "fp32" => Ok(None),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype {other:?}; expected 'f32', 'bf16', or 'f16'"
        ))),
    }
}

fn parse_pull(raw: &str) -> PyResult<PullMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "expect" => Ok(PullMode::Expect),
        "kacz" => Ok(PullMode::Kacz),
        other => Err(PyValueError::new_err(format!(
            "unsupported pull {other:?}; expected 'expect' or 'kacz'"
        ))),
    }
}

fn parse_dev(raw: &str) -> PyResult<ExecDev> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ExecDev::Auto),
        "metal" => Ok(ExecDev::Metal),
        "cuda" => Ok(ExecDev::Cuda),
        "cpu" => Ok(ExecDev::Cpu),
        other => Err(PyValueError::new_err(format!(
            "unsupported device {other:?}; expected 'auto', 'metal', 'cuda', or 'cpu'"
        ))),
    }
}

fn find_corpus(preset: &str) -> Result<PathBuf, String> {
    let direct = Path::new(preset);
    if direct.join("train.bauxptn").is_file() {
        return Ok(direct.to_path_buf());
    }
    let norm = preset.replace('_', "-");
    let mut roots = Vec::with_capacity(2);
    if let Some(ws) = std::env::var_os("BAUX_WORKSPACE") {
        roots.push(PathBuf::from(ws).join(".cache/baux/corpora"));
    }
    roots.push(PathBuf::from(".cache/baux/corpora"));
    for base in &roots {
        let named = base.join(preset);
        if named.join("train.bauxptn").is_file() {
            return Ok(named);
        }
        let Ok(entries) = std::fs::read_dir(base) else {
            continue;
        };
        for entry in entries {
            let Ok(entry) = entry else { continue };
            let dir = entry.path();
            let man_path = dir.join("manifest.json");
            if !man_path.is_file() {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&man_path) else {
                continue;
            };
            let Ok(doc) = baux::artifact::json::from_str::<baux::artifact::json::Value>(&raw)
            else {
                continue;
            };
            if doc["recipe"]["preset"]
                .as_str()
                .is_some_and(|p| p == preset || p.replace('_', "-") == norm)
            {
                return Ok(dir);
            }
        }
    }
    Err(format!(
        "no materialized corpus for preset '{preset}' under .cache/baux/corpora"
    ))
}

fn read_bpt(corpus: &Path, raw_vocab: u32) -> f64 {
    if let Ok(raw) = std::fs::read_to_string(corpus.join("manifest.json"))
        && let Ok(doc) = baux::artifact::json::from_str::<baux::artifact::json::Value>(&raw)
    {
        for v in [
            doc["recipe"]["bytes_per_token"].as_f64(),
            doc["bytes_per_token"].as_f64(),
        ]
        .into_iter()
        .flatten()
        {
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
    }
    if raw_vocab == 50_257 {
        4.440_516_257_215_304
    } else {
        4.30
    }
}

fn pad_vocab(raw_vocab: u32) -> u32 {
    if raw_vocab == 50_257 {
        50_304
    } else if raw_vocab > 64 && !raw_vocab.is_multiple_of(64) {
        raw_vocab.next_multiple_of(64)
    } else {
        raw_vocab
    }
}

fn build_spec(job: &IrJob, raw_vocab: u32) -> GraphSpec {
    let vocab = pad_vocab(raw_vocab);
    let (dl, dd, dqh, dkvh, dff) = if vocab > 65_536 {
        (6, 512, 8, 2, 1024)
    } else if vocab > 1024 {
        (12, 768, 12, 12, 2048)
    } else {
        (2, 64, 4, 2, 128)
    };
    GraphSpec::dense_transformer(
        job.width.unwrap_or(dd),
        job.layers.unwrap_or(dl),
        job.q_heads.unwrap_or(dqh),
        job.kv_heads.unwrap_or(dkvh),
        job.ff_dim.unwrap_or(dff),
        vocab,
    )
}

fn build_mhc(job: &IrJob, raw_vocab: u32) -> ModelConfig {
    let vocab = pad_vocab(raw_vocab);
    let seq = job.seq_len.max(1);
    let (dl, dd, dqh, dkvh, dff, dexp, dtk) = if vocab > 1024 {
        (5, 512, 8, 1, 256, 64, 3)
    } else {
        (2, 64, 4, 2, 64, 4, 2)
    };
    let d_model = job.width.unwrap_or(dd);
    let q_heads = job.q_heads.unwrap_or(dqh);
    let kv_heads = job.kv_heads.unwrap_or(dkvh);
    let head_dim = job.head_dim.unwrap_or((d_model / q_heads.max(1)).max(1));
    let experts = job.experts.unwrap_or(dexp).max(1);
    let top_k = job.top_k.unwrap_or(dtk).clamp(1, experts);
    let layers = job.layers.unwrap_or(dl).max(1);
    ModelConfig {
        d_model,
        layers,
        kv_anchors: layers.min(3).max(1),
        q_heads,
        kv_heads,
        head_dim,
        ffn_width: job.ff_dim.unwrap_or(dff),
        experts,
        top_k,
        context: seq,
        chunk_rows: seq,
        yarn: YarnConfig::for_context(4096, seq, 10_000.0),
        head: HeadKind::GumbelSoftmax {
            vocab,
            k: job.short_k.max(1),
        },
    }
}

fn write_ckpt(arena: &ArenaBox, path: &Path) -> Result<(), String> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    }
    let encoded = arena.export_bytes()?;
    let tmp = path.with_extension(format!("tmp.{}.safetensors", std::process::id()));
    std::fs::write(&tmp, &encoded).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
}

/// Expands a `{round}` placeholder so periodic saves keep every snapshot.
fn round_path(path: &Path, round: u32) -> PathBuf {
    let text = path.to_string_lossy();
    if text.contains("{round}") {
        PathBuf::from(text.replace("{round}", &round.to_string()))
    } else {
        path.to_path_buf()
    }
}

fn read_ckpt(arena: &mut ArenaBox, path: &Path) -> Result<(), String> {
    let raw = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    arena.import_bytes(&raw)
}

/// A save path is a manager root when it is not a `.safetensors` file
/// (and carries no `{round}` placeholder): checkpoints live in
/// `<root>/<step>/checkpoint.safetensors` with a `manifest.json`.
fn write_manager(arena: &ArenaBox, root: &Path, step: u32, keep: u32) -> Result<(), String> {
    let components = vec![baux::checkpoint::Component {
        name: String::from("arena"),
        blob: arena.export_bytes()?,
        tensors: arena.inventory(),
    }];
    baux::checkpoint::save_step(root, step, &components, keep)
}

fn check_inventory(arena: &ArenaBox, raw: &[u8], step: u32) -> Result<(), String> {
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    {
        let (_, views) = parse_safetensors(raw)?;
        for (name, _) in arena.inventory() {
            if views
                .binary_search_by(|v| v.name.as_str().cmp(name.as_str()))
                .is_err()
            {
                return Err(format!("checkpoint step {step} missing tensor {name:?}"));
            }
        }
    }
    #[allow(unused_variables)]
    let _ = (arena, raw, step);
    Ok(())
}

fn check_manifest(root: &Path, step: u32, name: &str, raw: &[u8]) -> Result<(), String> {
    #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
    {
        let manifest_path = root.join(step.to_string()).join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
        let doc: baux::artifact::json::Value =
            baux::artifact::json::from_str(&text).map_err(|e| e.to_string())?;
        let comps = doc
            .get("components")
            .and_then(|c| c.as_seq())
            .ok_or_else(|| String::from("manifest missing components"))?;
        let comp = comps
            .iter()
            .find(|c| c.get("name").and_then(|n| n.as_str()) == Some(name))
            .ok_or_else(|| format!("manifest missing component {name:?}"))?;
        let mut expected: Vec<(String, Vec<usize>)> = comp
            .get("tensors")
            .and_then(|t| t.as_seq())
            .map(|ts| {
                ts.iter()
                    .filter_map(|t| {
                        let tname = t.get("name")?.as_str()?.to_string();
                        let shape_seq = t.get("shape")?.as_seq()?;
                        let shape: Vec<usize> = shape_seq
                            .iter()
                            .filter_map(|d| d.as_u64().map(|v| v as usize))
                            .collect();
                        if shape.len() != shape_seq.len() {
                            return None;
                        }
                        Some((tname, shape))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let (_, views) = parse_safetensors(raw)?;
        let mut actual: Vec<(String, Vec<usize>)> = views
            .iter()
            .map(|v| (v.name.clone(), v.shape.clone()))
            .collect();
        expected.sort();
        actual.sort();
        if expected != actual {
            return Err(format!(
                "checkpoint step {step} manifest inventory mismatch for {name:?}"
            ));
        }
    }
    #[allow(unused_variables)]
    let _ = (root, step, name, raw);
    Ok(())
}

fn read_manager(arena: &mut ArenaBox, root: &Path, step: Option<u32>) -> Result<u32, String> {
    let step = match step {
        Some(s) => s,
        None => baux::checkpoint::latest(root)?
            .ok_or_else(|| format!("no checkpoints under {}", root.display()))?,
    };
    let raw = baux::checkpoint::load_component(root, step, "arena")?;
    check_manifest(root, step, "arena", &raw)?;
    check_inventory(arena, &raw, step)?;
    arena.import_bytes(&raw)?;
    Ok(step)
}

#[pyfunction]
pub fn checkpoint_steps(root: String) -> PyResult<Vec<u32>> {
    baux::checkpoint::steps(&PathBuf::from(root)).map_err(PyValueError::new_err)
}

#[pyfunction]
pub fn rollback(root: String, step: u32) -> PyResult<Vec<u32>> {
    baux::checkpoint::rollback(&PathBuf::from(root), step).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, root, step, keep=0))]
pub fn save_states(
    py: Python<'_>,
    items: Vec<(String, PyRef<'_, PyArena>)>,
    root: String,
    step: u32,
    keep: u32,
) -> PyResult<()> {
    let mut components = Vec::with_capacity(items.len());
    for (name, arena) in &items {
        let (blob, inv) = arena.with_arena(|a| Ok((a.export_bytes()?, a.inventory())))?;
        components.push(baux::checkpoint::Component {
            name: name.clone(),
            blob,
            tensors: inv,
        });
    }
    let path = PathBuf::from(root);
    py.detach(move || baux::checkpoint::save_step(&path, step, &components, keep))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (items, root, step=None))]
pub fn load_states(
    items: Vec<(String, PyRef<'_, PyArena>)>,
    root: String,
    step: Option<u32>,
) -> PyResult<Vec<(String, PyArena)>> {
    let rootp = PathBuf::from(root);
    let resolved = match step {
        Some(s) => s,
        None => baux::checkpoint::latest(&rootp)
            .map_err(PyValueError::new_err)?
            .ok_or_else(|| {
                PyValueError::new_err(format!("no checkpoints under {}", rootp.display()))
            })?,
    };
    let mut out: Vec<(String, PyArena)> = Vec::new();
    for (name, src) in items.iter() {
        let raw = match baux::checkpoint::load_component(&rootp, resolved, name) {
            Ok(r) => r,
            Err(e) => {
                restore_states(&items, out);
                return Err(PyValueError::new_err(e));
            }
        };
        let mut arena = match src.take_arena() {
            Ok(a) => a,
            Err(e) => {
                restore_states(&items, out);
                return Err(e);
            }
        };
        let imported = check_manifest(&rootp, resolved, name, &raw)
            .and_then(|()| check_inventory(&arena, &raw, resolved))
            .and_then(|()| arena.import_bytes(&raw));
        match imported {
            Ok(()) => {
                out.push((
                    name.clone(),
                    PyArena {
                        inner: Mutex::new(Some(arena)),
                    },
                ));
            }
            Err(err) => {
                src.put_arena(arena);
                restore_states(&items, out);
                return Err(PyValueError::new_err(err));
            }
        }
    }
    Ok(out)
}

fn restore_states(items: &[(String, PyRef<'_, PyArena>)], out: Vec<(String, PyArena)>) {
    for (j, (_, new_arena)) in out.into_iter().enumerate() {
        if let Ok(arena_box) = new_arena.take_arena() {
            items[j].1.put_arena(arena_box);
        }
    }
}

fn exec_ir(job: IrJob) -> Result<HashMap<String, f64>, String> {
    if let Some(ref mp) = job.manifest
        && mp.is_file()
    {
        let _ = load_manifest(mp)?;
    }
    let corpus = find_corpus(&job.preset)?;
    let train_set = CorpusSet::load(&corpus.join("train.bauxptn"))?;
    let val_path = corpus.join("validation.bauxptn");
    let val_set = if val_path.is_file() {
        CorpusSet::load(&val_path)?
    } else {
        CorpusSet::load(&corpus.join("train.bauxptn"))?
    };
    let raw_vocab = train_set.vocabulary()?;
    val_set.require_vocabulary(raw_vocab)?;
    let bpt = read_bpt(&corpus, raw_vocab);

    let seeds = match job.seed {
        Some(s) => BoepConfig::seeded(s),
        None => BoepConfig::entropy(),
    };
    let seq = job.seq_len.max(1);
    let skip = if job.rounds == 0 { 0 } else { job.skip_batches };

    let mut arena = match job.arch {
        ArchKind::Dense => {
            if job.short_k != 8 {
                return Err("shortlist_k is unsupported for dense arch".into());
            }
            let graph = build_spec(&job, raw_vocab);
            let mut cfg = TrainCfg::for_seq(seq, job.mode);
            cfg.pull = job.pull;
            cfg.gemm_dtype = job.dtype;
            cfg.ridge = job.ridge;
            cfg.momentum = job.momentum;
            cfg.decay = job.decay;
            cfg.kron_rank = job.kron_rank.clamp(1, 32);
            cfg.polar_steps = job.polar_steps.max(1);
            cfg.tied_cap = job.tied_cap.max(0.0);
            cfg.ada_ns = job.ada_ns;
            cfg.kacz_iters = job.kacz_iters;
            cfg.kacz_vel = job.kacz_vel;
            cfg.metric_gs = job.metric_gs;
            ArenaBox::build_dense(graph, cfg, seeds.model_seed, job.dev)?
        }
        ArchKind::Mhc4 => {
            if job.tied_cap > 0.0 || job.ada_ns || job.kacz_vel != 0.0 || job.metric_gs {
                return Err("tied_cap/ada_ns/kacz_vel/metric_gs are unsupported for mhc4".into());
            }
            let model = build_mhc(&job, raw_vocab);
            let mut cfg = MhcCfg::default();
            cfg.mode = job.mode;
            cfg.pull = job.pull;
            cfg.gemm_dtype = job.dtype;
            cfg.ridge = job.ridge;
            cfg.momentum = job.momentum;
            cfg.decay = job.decay;
            cfg.polar_steps = job.polar_steps.max(1);
            cfg.kron_rank = job.kron_rank.clamp(1, 32);
            if job.kacz_iters > 0 {
                cfg.kacz_iters = job.kacz_iters;
            }
            ArenaBox::build_mhc(model, cfg, seeds.model_seed, job.dev)?
        }
    };

    let mut start_round: u32 = 0;
    if let Some(ref lp) = job.load {
        if baux::checkpoint::is_root(lp) {
            start_round = read_manager(&mut arena, lp, None)?;
        } else {
            read_ckpt(&mut arena, lp)?;
        }
    }

    const VAL_SEED: u64 = 0x5641_4c5f_5345_4544;
    let mut val_wins = Vec::with_capacity(4);
    for w in 0..4u32 {
        val_wins.push(val_set.causal_batch(seq as usize, VAL_SEED, w)?.batch);
    }
    let shuf_tok = shuffle_tokens(&val_wins[0].tokens, Key::new(VAL_SEED).fold(1));

    let initial_val = arena.eval_nll(&val_wins[0].tokens, &val_wins[0].labels, None)?;
    if job.preflight && !initial_val.is_finite() {
        return Err(format!("preflight initial_val non-finite: {initial_val}"));
    }

    let t_all = Instant::now();
    let mut sum_ms = 0.0f64;
    let val_int = job.check_int.max(1);
    for r in start_round..job.rounds {
        let round = r + 1;
        let eta = eval_schedule_eta(job.sched, round, job.rounds);
        let b = train_set
            .causal_batch(seq as usize, seeds.sample_seed, r + skip)?
            .batch;
        let m = arena.step_run(&b.tokens, &b.labels, job.lr, job.elr, eta)?;
        sum_ms += m.step_wall_ms;

        if ((job.preflight && r < 2) || round == job.rounds || round % val_int == 0)
            && !m.loss.is_finite()
        {
            return Err(format!(
                "non-finite train loss at round {round}: {}",
                m.loss
            ));
        }
        if let Some(ref sp) = job.save
            && ((job.save_int > 0 && round % job.save_int == 0) || round == job.rounds)
        {
            if baux::checkpoint::is_root(sp) {
                write_manager(&arena, sp, round, job.keep)?;
            } else {
                write_ckpt(&arena, &round_path(sp, round))?;
            }
        }
    }
    if job.rounds == 0
        && let Some(ref sp) = job.save
    {
        if baux::checkpoint::is_root(sp) {
            write_manager(&arena, sp, arena.step_count(), job.keep)?;
        } else {
            write_ckpt(&arena, sp)?;
        }
    }

    let elapsed_secs = t_all.elapsed().as_secs_f64();
    let run_rounds = job.rounds.saturating_sub(start_round);
    let avg_step_wall_ms = if run_rounds == 0 {
        0.0
    } else {
        sum_ms / f64::from(run_rounds)
    };

    let mut vsum = 0.0f64;
    let mut final_val = initial_val;
    for (wi, wb) in val_wins.iter().enumerate() {
        let vl = arena.eval_nll(&wb.tokens, &wb.labels, None)?;
        if wi == 0 {
            final_val = vl;
        }
        vsum += vl;
    }
    let final_four = vsum / (val_wins.len() as f64);
    let final_shuf = arena.eval_nll(&shuf_tok, &val_wins[0].labels, None)?;
    let ctx_gain = final_shuf - final_val;

    let attn_ko = arena.eval_nll(
        &val_wins[0].tokens,
        &val_wins[0].labels,
        Some(&[String::from("attention_output")]),
    )? - final_val;
    let moe_ko = if matches!(job.arch, ArchKind::Mhc4) {
        Some(
            arena.eval_nll(
                &val_wins[0].tokens,
                &val_wins[0].labels,
                Some(&[String::from("expert_down")]),
            )? - final_val,
        )
    } else {
        None
    };

    let mut out = HashMap::with_capacity(10);
    out.insert(String::from("initial_val"), initial_val);
    out.insert(String::from("final_val"), final_val);
    out.insert(String::from("final_bpb"), to_bpb(final_val, bpt));
    out.insert(String::from("final_four"), final_four);
    out.insert(String::from("final_shuf"), final_shuf);
    out.insert(String::from("ctx_gain"), ctx_gain);
    out.insert(String::from("attn_ko"), attn_ko);
    if let Some(delta) = moe_ko {
        out.insert(String::from("moe_ko"), delta);
    }
    out.insert(String::from("avg_step_wall_ms"), avg_step_wall_ms);
    out.insert(String::from("elapsed_secs"), elapsed_secs);
    Ok(out)
}

/// Runs unified-IR corpus pretraining in-process (`dense` or `mhc4` + `PISA`)
/// identically on `State<Metal>`, `State<Cuda>`, or `State<Cpu>`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    preset,
    arch="dense",
    rounds=24415,
    seq_len=4096,
    check_interval=64,
    save_interval=512,
    lr=0.0025,
    lr_embed=0.008,
    ridge=0.05,
    decay=0.01,
    momentum=0.9,
    schedule="wsd",
    seed=None,
    save_path=None,
    load_path=None,
    manifest_path=None,
    skip_preflight=false,
    device="auto",
    mode="newton-polar",
    dtype="bf16",
    pull="expect",
    skip_batches=2,
    kron_rank=8,
    polar_steps=5,
    tied_cap=0.0,
    ada_ns=false,
    kacz_iters=0,
    kacz_vel=0.0,
    metric_gs=false,
    layers=None,
    width=None,
    q_heads=None,
    kv_heads=None,
    head_dim=None,
    ff_dim=None,
    experts=None,
    top_k=None,
    shortlist_k=8,
    keep_checkpoints=0,
))]
pub fn train_boep(
    py: Python<'_>,
    preset: String,
    arch: &str,
    rounds: u32,
    seq_len: u32,
    check_interval: u32,
    save_interval: u32,
    lr: f32,
    lr_embed: f32,
    ridge: f32,
    decay: f32,
    momentum: f32,
    schedule: &str,
    seed: Option<u64>,
    save_path: Option<String>,
    load_path: Option<String>,
    manifest_path: Option<String>,
    skip_preflight: bool,
    device: &str,
    mode: &str,
    dtype: &str,
    pull: &str,
    skip_batches: u32,
    kron_rank: u32,
    polar_steps: u32,
    tied_cap: f32,
    ada_ns: bool,
    kacz_iters: u32,
    kacz_vel: f32,
    metric_gs: bool,
    layers: Option<u32>,
    width: Option<u32>,
    q_heads: Option<u32>,
    kv_heads: Option<u32>,
    head_dim: Option<u32>,
    ff_dim: Option<u32>,
    experts: Option<u32>,
    top_k: Option<u32>,
    shortlist_k: u32,
    keep_checkpoints: u32,
) -> PyResult<HashMap<String, f64>> {
    let job = IrJob {
        preset,
        arch: parse_arch(arch)?,
        rounds,
        seq_len,
        check_int: check_interval,
        save_int: save_interval,
        lr,
        elr: lr_embed,
        ridge,
        decay,
        momentum,
        sched: parse_sched(schedule)?,
        seed,
        save: save_path.map(PathBuf::from),
        load: load_path.map(PathBuf::from),
        manifest: manifest_path.map(PathBuf::from),
        preflight: !skip_preflight,
        mode: parse_mode(mode)?,
        pull: parse_pull(pull)?,
        dtype: parse_dtype(dtype)?,
        dev: parse_dev(device)?,
        skip_batches,
        kron_rank,
        polar_steps,
        tied_cap,
        ada_ns,
        kacz_iters,
        kacz_vel,
        metric_gs,
        layers,
        width,
        q_heads,
        kv_heads,
        head_dim,
        ff_dim,
        experts,
        top_k,
        short_k: shortlist_k,
        keep: keep_checkpoints,
    };
    py.detach(move || exec_ir(job))
        .map_err(PyValueError::new_err)
}
