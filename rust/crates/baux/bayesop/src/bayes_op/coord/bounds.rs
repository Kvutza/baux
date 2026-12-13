use super::super::protocol::BoepConfig;
use baux_semantics::real::Real;

/// Number of continuous BO-EP hyperparameters coordinated by
/// [`super::BoepCoord`].
pub const COORD_DIM: usize = 5;

const LOG_FLOOR: f64 = 1.0e-12;

/// Coordinate bounds for BO-EP's 5 continuous hyperparameters:
/// log-scaled `lr`, `lr_embed`, `ridge`, `decay`, and linear `forgetting`
/// (mapped to [`BoepConfig::momentum`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoordBounds {
    pub lr: (f64, f64),
    pub lr_embed: (f64, f64),
    pub ridge: (f64, f64),
    pub forgetting: (f64, f64),
    pub decay: (f64, f64),
}

impl Default for CoordBounds {
    fn default() -> Self {
        Self {
            lr: (1.0e-4, 5.0e-2),
            lr_embed: (1.0e-4, 5.0e-2),
            ridge: (1.0e-3, 5.0),
            forgetting: (0.50, 0.995),
            decay: (1.0e-6, 1.0e-1),
        }
    }
}

#[inline]
fn log_enc(val: f64, lo: f64, hi: f64) -> f64 {
    let l = lo.max(LOG_FLOOR);
    let h = hi.max(l * (1.0 + 1.0e-9));
    let c = if val.is_finite() { val.clamp(l, h) } else { l };
    let ln_l = Real::ln(l);
    let span = Real::ln(h) - ln_l;
    ((Real::ln(c) - ln_l) / span).clamp(0.0, 1.0)
}

#[inline]
fn log_dec(u: f64, lo: f64, hi: f64) -> f64 {
    let l = lo.max(LOG_FLOOR);
    let h = hi.max(l * (1.0 + 1.0e-9));
    let uc = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let ln_l = Real::ln(l);
    let span = Real::ln(h) - ln_l;
    Real::exp(ln_l + uc * span).clamp(l, h)
}

#[inline]
fn lin_enc(val: f64, lo: f64, hi: f64) -> f64 {
    let h = if hi > lo { hi } else { lo + 1.0e-9 };
    let c = if val.is_finite() {
        val.clamp(lo, h)
    } else {
        lo
    };
    ((c - lo) / (h - lo)).clamp(0.0, 1.0)
}

#[inline]
fn lin_dec(u: f64, lo: f64, hi: f64) -> f64 {
    let h = if hi > lo { hi } else { lo + 1.0e-9 };
    let uc = if u.is_finite() {
        u.clamp(0.0, 1.0)
    } else {
        0.5
    };
    (lo + uc * (h - lo)).clamp(lo, h)
}

#[inline]
fn clip_f32(val: f64, lo: f64, hi: f64) -> f32 {
    let l = lo as f32;
    let h = hi as f32;
    (val as f32).clamp(l, h)
}

impl CoordBounds {
    /// Encodes a [`BoepConfig`] into normalized `[0, 1]^5` unit coordinates.
    #[must_use]
    pub fn encode(&self, cfg: &BoepConfig) -> [f64; COORD_DIM] {
        [
            log_enc(cfg.lr as f64, self.lr.0, self.lr.1),
            log_enc(cfg.lr_embed as f64, self.lr_embed.0, self.lr_embed.1),
            log_enc(cfg.ridge as f64, self.ridge.0, self.ridge.1),
            lin_enc(cfg.momentum as f64, self.forgetting.0, self.forgetting.1),
            log_enc(cfg.decay as f64, self.decay.0, self.decay.1),
        ]
    }

    /// Decodes normalized `[0, 1]^5` unit coordinates into a [`BoepConfig`]
    /// inheriting non-coordinated fields from `base`.
    #[must_use]
    pub fn decode(&self, unit: &[f64; COORD_DIM], base: &BoepConfig) -> BoepConfig {
        let mut out = *base;
        out.lr = clip_f32(log_dec(unit[0], self.lr.0, self.lr.1), self.lr.0, self.lr.1);
        out.lr_embed = clip_f32(
            log_dec(unit[1], self.lr_embed.0, self.lr_embed.1),
            self.lr_embed.0,
            self.lr_embed.1,
        );
        out.ridge = clip_f32(
            log_dec(unit[2], self.ridge.0, self.ridge.1),
            self.ridge.0,
            self.ridge.1,
        );
        out.momentum = clip_f32(
            lin_dec(unit[3], self.forgetting.0, self.forgetting.1),
            self.forgetting.0,
            self.forgetting.1,
        );
        out.decay = clip_f32(
            log_dec(unit[4], self.decay.0, self.decay.1),
            self.decay.0,
            self.decay.1,
        );
        out
    }

    /// Checks whether all 5 coordinated knobs of `cfg` lie within `self`.
    #[must_use]
    pub fn contains(&self, cfg: &BoepConfig) -> bool {
        let in_box = |v: f32, (lo, hi): (f64, f64)| -> bool {
            v.is_finite() && v >= lo as f32 && v <= hi as f32
        };
        in_box(cfg.lr, self.lr)
            && in_box(cfg.lr_embed, self.lr_embed)
            && in_box(cfg.ridge, self.ridge)
            && in_box(cfg.momentum, self.forgetting)
            && in_box(cfg.decay, self.decay)
    }
}
