use baux::semantics::affine::Affine;
use baux::semantics::categorical::{CatSpec, code_bit, snap_row};
use baux::semantics::morbo::RescalarizeMode;
use baux::semantics::neighbor::{TopK, ard_dist, ard_sides, region_bounds};
use baux::semantics::optimizer::trust_region::{
    LifecyclePhase, PoolSampler, RegionPlan, RoundPlan,
};
use baux::semantics::stiefel::Stiefel;
use baux::semantics::ybounds;
use baux_cuda_device::{KNN_K, MAX_METRICS, MOD_AFFINE, MOD_CORR, MOD_MORBO, MOD_STIEFEL};

#[derive(Clone, Debug, PartialEq)]
pub struct CatSnap {
    pub offset: usize,
    pub card: usize,
    pub width: usize,
    pub codes: Vec<f64>,
    pub one_hot: bool,
}

impl CatSnap {
    pub fn rademacher(offset: usize, card: usize, spec: CatSpec) -> Self {
        let mut codes = Vec::with_capacity(card * spec.width);
        for cat in 0..card {
            for bit in 0..spec.width {
                codes.push(code_bit(
                    cat as i64,
                    spec.variable,
                    spec.seed,
                    bit,
                    spec.sep,
                    spec.width,
                ));
            }
        }
        Self {
            offset,
            card,
            width: spec.width,
            codes,
            one_hot: false,
        }
    }

    pub fn one_hot(offset: usize, card: usize) -> Self {
        let mut codes = vec![0.0; card * card];
        for c in 0..card {
            codes[c * card + c] = 1.0;
        }
        Self {
            offset,
            card,
            width: card,
            codes,
            one_hot: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MorboSpec {
    pub mode: RescalarizeMode,
    pub alpha: f32,
    pub y_min: Vec<f32>,
    pub y_max: Vec<f32>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub struct PoolModifiers {
    pub weights: Option<Vec<f32>>,
    pub scale_x: Option<Vec<f32>>,
    pub unscaled: Vec<usize>,
    pub tied: Vec<(usize, usize)>,
    pub cats: Vec<CatSnap>,
    pub sides: Option<Vec<f32>>,
    pub ybounds: Option<Vec<[f32; 2]>>,
    pub stiefel: Option<Stiefel>,
    pub affine: Option<Affine>,
    pub morbo: Option<MorboSpec>,
    pub local_scales: Option<Vec<f32>>,
    pub scales: Option<Vec<f32>>,
    pub dirs: Option<Vec<u32>>,
    pub correlated: bool,
    pub adaptive_k: bool,
    pub scale_k: usize,
    pub inc_mean: f32,
    pub inc_se: f32,
}

pub fn eff_weights(dims: usize, mods: Option<&PoolModifiers>) -> Vec<f32> {
    let mut out = vec![1.0_f32; dims];
    let Some(m) = mods else {
        return out;
    };
    if let Some(w) = &m.weights {
        for (j, slot) in out.iter_mut().enumerate().take(w.len().min(dims)) {
            if w[j].is_finite() && w[j] > 0.0 {
                *slot = w[j];
            }
        }
    }
    if let Some(sx) = &m.scale_x {
        for (j, slot) in out.iter_mut().enumerate().take(sx.len().min(dims)) {
            let s = sx[j];
            if s.is_finite() && s > 1.0e-12 {
                *slot /= s * s;
            }
        }
    }
    for &u in &m.unscaled {
        if u < dims {
            out[u] = 1.0;
        }
    }
    out
}

pub fn region_box(
    plan: &RoundPlan,
    center: &[f32],
    mods: Option<&PoolModifiers>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let dims = plan.num_dim;
    let mut c_vec = vec![0.5_f32; dims];
    let copy_n = center.len().min(dims);
    c_vec[..copy_n].copy_from_slice(&center[..copy_n]);

    let mut scale = vec![1.0_f32; dims];
    if let Some(m) = mods
        && let Some(sx) = &m.scale_x
    {
        for (j, slot) in scale.iter_mut().enumerate().take(sx.len().min(dims)) {
            if sx[j].is_finite() && sx[j] > 0.0 {
                *slot = sx[j];
            }
        }
    }

    if matches!(plan.phase, LifecyclePhase::Warmup { .. })
        || matches!(plan.region, RegionPlan::Global { .. })
    {
        return (c_vec, scale, vec![0.0_f32; dims], vec![1.0_f32; dims]);
    }

    let mut sides = vec![1.0_f32; dims];
    if let Some(m) = mods {
        if let Some(s) = &m.sides {
            let n = s.len().min(dims);
            sides[..n].copy_from_slice(&s[..n]);
        } else if m.weights.is_some() || m.scale_x.is_some() {
            let w = eff_weights(dims, Some(m));
            ard_sides::<f32>(&w, &mut sides);
        }
        for &u in &m.unscaled {
            if u < dims {
                sides[u] = 1.0;
            }
        }
    }
    let mut lower = vec![0.0_f32; dims];
    let mut upper = vec![1.0_f32; dims];
    region_bounds::<f32>(
        &c_vec,
        plan.region_length() as f32,
        Some(&sides),
        &mut lower,
        &mut upper,
    );
    if let LifecyclePhase::Active {
        sampler: PoolSampler::Gaussian { .. } | PoolSampler::Rademacher { .. },
        ..
    } = plan.phase
    {
        scale.copy_from_slice(&sides);
    }
    (c_vec, scale, lower, upper)
}

pub fn local_radii(rows: &[f32], count: usize, dims: usize, weights: &[f32], k: usize) -> Vec<f32> {
    if count == 0 || dims == 0 {
        return Vec::new();
    }
    let k_eff = k.clamp(1, count.saturating_sub(1).max(1)).min(KNN_K);
    let mut out = vec![1.0_f32; count];
    for i in 0..count {
        let mut tk = TopK::<f32, KNN_K>::new(k_eff);
        let ri = &rows[i * dims..(i + 1) * dims];
        for j in 0..count {
            if i == j {
                continue;
            }
            let rj = &rows[j * dims..(j + 1) * dims];
            tk = tk.push(ard_dist::<f32>(ri, rj, weights), j as u32);
        }
        if let Some(&(d2, _)) = tk.as_slice().last() {
            out[i] = d2.max(1.0e-12);
        }
    }
    out
}

fn fill_mods(buf: &mut [f32], m: usize, history: usize, md: &PoolModifiers) -> (u32, bool) {
    let mut flags = if md.correlated { MOD_CORR } else { 0 };
    let mut has_yb = false;
    if let Some(sc) = &md.scales {
        for (idx, &v) in sc.iter().enumerate().take(m) {
            buf[idx] = v;
        }
    }
    if let Some(yb) = &md.ybounds
        && !ybounds::is_identity(yb)
    {
        has_yb = true;
        for (idx, &[lo, hi]) in yb.iter().enumerate().take(m) {
            buf[m + 2 * idx] = lo;
            buf[m + 2 * idx + 1] = hi;
        }
    }
    if let Some(aff) = &md.affine {
        flags |= MOD_AFFINE;
        for idx in 0..m {
            buf[3 * m + idx] = aff.a.get(idx).copied().unwrap_or(0.0) as f32;
            buf[4 * m + idx] = aff.b.get(idx).copied().unwrap_or(1.0) as f32;
            buf[5 * m + idx] = aff.c.get(idx).copied().unwrap_or(1.0) as f32;
        }
    }
    if let Some(mb) = &md.morbo
        && m > 1
    {
        flags |= MOD_MORBO;
        for idx in 0..m {
            buf[6 * m + idx] = mb.y_min.get(idx).copied().unwrap_or(0.0);
            buf[7 * m + idx] = mb.y_max.get(idx).copied().unwrap_or(1.0);
            buf[8 * m + idx] = mb.weights.get(idx).copied().unwrap_or(1.0 / (m as f32));
        }
    }
    if let Some(st) = &md.stiefel
        && m > 1
    {
        let proj = st.projector();
        if proj.len() >= m * m {
            flags |= MOD_STIEFEL;
            let s_off = 9 * m;
            for idx in 0..m * m {
                buf[s_off + idx] = proj[idx] as f32;
            }
        }
    }
    if let Some(ls) = &md.local_scales {
        let l_off = 9 * m + m * m;
        for (idx, &v) in ls.iter().enumerate().take(history) {
            buf[l_off + idx] = v;
        }
    }
    (flags, has_yb)
}

pub fn pack_mods(
    metrics: usize,
    history: usize,
    default_scale: f32,
    mods: Option<&PoolModifiers>,
    computed_local: Option<&[f32]>,
) -> (Vec<f32>, u32, bool) {
    let m = metrics.clamp(1, MAX_METRICS);
    let l_base = 9 * m + m * m;
    let total = l_base + history;
    let mut buf = vec![0.0_f32; total];
    buf[l_base..total].fill(1.0_f32);
    for idx in 0..m {
        buf[idx] = default_scale;
        buf[m + 2 * idx] = f32::NEG_INFINITY;
        buf[m + 2 * idx + 1] = f32::INFINITY;
        buf[4 * m + idx] = 1.0;
        buf[5 * m + idx] = 1.0;
        buf[8 * m + idx] = 1.0 / (m as f32);
    }
    let (flags, has_yb) = match mods {
        Some(md) => fill_mods(&mut buf, m, history, md),
        None => (0, false),
    };
    if let Some(ls) = computed_local {
        for (idx, &v) in ls.iter().enumerate().take(history) {
            buf[l_base + idx] = v;
        }
    }
    (buf, flags, has_yb)
}

pub fn snap_rows(rows: &mut [f32], arms: usize, dims: usize, mods: Option<&PoolModifiers>) {
    let Some(m) = mods else {
        return;
    };
    if dims == 0 {
        return;
    }
    let w_f64: Option<Vec<f64>> = m
        .weights
        .as_ref()
        .map(|w| w.iter().map(|&v| f64::from(v)).collect());
    for arm in 0..arms {
        let off = arm * dims;
        if off + dims > rows.len() {
            break;
        }
        let row = &mut rows[off..off + dims];
        for &(dst, src) in &m.tied {
            if dst < dims && src < dims {
                row[dst] = row[src];
            }
        }
        for cat in &m.cats {
            if cat.card == 0 || cat.width == 0 || cat.offset + cat.width > dims {
                continue;
            }
            let sub: Vec<f64> = row[cat.offset..cat.offset + cat.width]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let w_sub = w_f64.as_ref().and_then(|w| {
                (cat.offset + cat.width <= w.len()).then(|| &w[cat.offset..cat.offset + cat.width])
            });
            let win = snap_row(&sub, &cat.codes, w_sub, cat.card, cat.width);
            for bit in 0..cat.width {
                row[cat.offset + bit] = cat.codes[win * cat.width + bit] as f32;
            }
        }
    }
}

pub fn transpose_cols(row_major: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            if r * cols + c < row_major.len() {
                out[c * rows + r] = row_major[r * cols + c];
            }
        }
    }
    out
}
