//! Diagonal Gaussian Actor-Critic PPO agent on Apple Silicon Metal GPU.

use super::{CLIP_EPS, ENT_COEF, INIT_LOGSTD, PPO_EPOCHS, VF_COEF, clipped_loss, metal_device};
use baux::Prng;
use candle_core::{Device, Tensor, Var};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};

/// Diagonal Gaussian Actor-Critic PPO agent on Apple Silicon Metal GPU
/// (`Device::new_metal(0)`) for arbitrary-dimension black-box physics domains
/// ($D \in [1, 2 \times 10^6]$) in `[0, 1]^D`.
pub struct FlatPpo {
    device: Device,
    dim: usize,
    mean: Var,
    log_std: Var,
    val_base: Var,
    opt: AdamW,
    batch_u: Vec<f32>,
    batch_r: Vec<f32>,
    batch_cap: usize,
}

fn norm_rewards(rewards: &[f32]) -> Vec<f32> {
    let n = rewards.len() as f32;
    let r_mean = rewards.iter().sum::<f32>() / n;
    let r_var = rewards
        .iter()
        .map(|&r| (r - r_mean) * (r - r_mean))
        .sum::<f32>()
        / n;
    let r_std = (r_var + 1.0e-8).sqrt();
    rewards.iter().map(|&r| (r - r_mean) / r_std).collect()
}

impl FlatPpo {
    pub fn new(dim: usize, batch_cap: usize) -> Result<Self, String> {
        if dim == 0 {
            return Err("FlatPpo requires positive dimension".into());
        }
        let device = metal_device()?;
        let mean =
            Var::from_slice(&vec![0.5f32; dim], (1, dim), &device).map_err(|e| e.to_string())?;
        let log_std = Var::from_slice(&vec![INIT_LOGSTD; dim], (1, dim), &device)
            .map_err(|e| e.to_string())?;
        let val_base = Var::from_slice(&[0.0f32], (1,), &device).map_err(|e| e.to_string())?;
        let params = ParamsAdamW {
            lr: 2.0e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-8,
            weight_decay: 0.0,
        };
        let opt = AdamW::new(
            vec![mean.clone(), log_std.clone(), val_base.clone()],
            params,
        )
        .map_err(|e| e.to_string())?;
        let cap = batch_cap.max(2);
        Ok(Self {
            device,
            dim,
            mean,
            log_std,
            val_base,
            opt,
            batch_u: Vec::with_capacity(cap * dim),
            batch_r: Vec::with_capacity(cap),
            batch_cap: cap,
        })
    }

    pub fn is_metal(&self) -> bool {
        self.device.is_metal()
    }

    pub fn sample_unit(
        &self,
        deterministic: bool,
        mut rng: Prng,
        out: &mut [f64],
    ) -> Result<(Vec<f32>, Prng), String> {
        if out.len() != self.dim {
            return Err("FlatPpo::sample_unit output length mismatch".into());
        }
        let mu = self
            .mean
            .as_tensor()
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        if deterministic {
            let mut raw = Vec::with_capacity(self.dim);
            for j in 0..self.dim {
                let c = mu[j].clamp(0.0, 1.0);
                raw.push(c);
                out[j] = f64::from(c);
            }
            return Ok((raw, rng));
        }
        let ls = self
            .log_std
            .as_tensor()
            .flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| e.to_string())?;
        let mut raw = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            let std = ls[j].clamp(-4.5, -0.5).exp();
            let (next_rng, z) = rng.standard_normal();
            rng = next_rng;
            let a = mu[j] + (z as f32) * std;
            raw.push(a);
            out[j] = f64::from(a.clamp(0.0, 1.0));
        }
        Ok((raw, rng))
    }

    pub fn observe(mut self, raw_u: &[f32], reward: f64) -> Result<(Self, bool), String> {
        if raw_u.len() != self.dim {
            return Err("FlatPpo::observe action dimension mismatch".into());
        }
        self.batch_u.extend_from_slice(raw_u);
        self.batch_r.push(reward as f32);
        if self.batch_r.len() < self.batch_cap {
            return Ok((self, false));
        }
        let mut next = self.step_ppo()?;
        next.batch_u.clear();
        next.batch_r.clear();
        Ok((next, true))
    }

    fn log_prob(&self, u_t: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        let mu = self.mean.as_tensor().clamp(0.0f32, 1.0f32)?;
        let ls = self.log_std.as_tensor().clamp(-4.5f32, -0.5f32)?;
        let std = ls.exp()?;
        let diff = u_t.broadcast_sub(&mu)?.broadcast_div(&std)?;
        let term = diff.sqr()?.broadcast_add(&ls.affine(2.0, 0.0)?)?;
        let lp = term.mean(1)?.affine(-0.5, 0.0)?;
        let ent = ls.mean_all()?;
        Ok((lp, ent))
    }

    fn flat_epoch(
        mut self,
        u_t: &Tensor,
        lp_old: &Tensor,
        adv_t: &Tensor,
        ret_t: &Tensor,
    ) -> Result<Self, String> {
        let (lp_new, ent) = self.log_prob(u_t).map_err(|e| e.to_string())?;
        let p_loss = clipped_loss(&lp_new, lp_old, adv_t, CLIP_EPS)?;
        let v_loss = ret_t
            .broadcast_sub(self.val_base.as_tensor())
            .and_then(|d| d.sqr())
            .and_then(|s| s.mean_all())
            .and_then(|m| m.affine(VF_COEF, 0.0))
            .map_err(|e| e.to_string())?;
        let e_loss = ent.affine(-ENT_COEF, 0.0).map_err(|e| e.to_string())?;
        let loss = p_loss
            .add(&v_loss)
            .and_then(|l| l.add(&e_loss))
            .map_err(|e| e.to_string())?;
        self.opt
            .backward_step(&loss)
            .map_err(|e| format!("FlatPpo Metal backward_step: {e}"))?;
        Ok(self)
    }

    fn step_ppo(mut self) -> Result<Self, String> {
        let n = self.batch_r.len();
        let u_t = Tensor::from_slice(&self.batch_u, (n, self.dim), &self.device)
            .map_err(|e| e.to_string())?;
        let norm_r = norm_rewards(&self.batch_r);
        let v0 = self
            .val_base
            .as_tensor()
            .to_vec1::<f32>()
            .map_err(|e| e.to_string())?[0];
        let adv_vec: Vec<f32> = norm_r.iter().map(|&r| r - v0).collect();
        let adv_t = Tensor::from_vec(adv_vec, n, &self.device).map_err(|e| e.to_string())?;
        let ret_t = Tensor::from_vec(norm_r, n, &self.device).map_err(|e| e.to_string())?;
        let (lp_old_t, _) = self.log_prob(&u_t).map_err(|e| e.to_string())?;
        let lp_old = lp_old_t.detach();

        for _ in 0..PPO_EPOCHS {
            self = self.flat_epoch(&u_t, &lp_old, &adv_t, &ret_t)?;
        }
        Ok(self)
    }
}
