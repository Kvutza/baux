use baux::semantics::abi::{self, ArmDecision, PoolDispatch, SelectHeader};
use baux::semantics::neighbor::{MetricKind, TopK, ard_dist};
use baux::semantics::optimizer::trust_region::{LifecyclePhase, RoundPlan, SurrogateMode};
use baux::semantics::pool::DelayedPool;
use baux_cuda_device as dev;

use super::family::{PoolKind, PoolProblem, select_pool};
use super::mods::{self, PoolModifiers};
use crate::capture::{CudaResult, to_u32};

#[derive(Clone, Debug)]
pub struct ProposalHost {
    pub rows: Vec<f32>,
    pub decisions: Vec<ArmDecision>,
    pub selected: Vec<u32>,
    pub num_arms: usize,
    pub num_dim: usize,
    pub kind: &'static str,
}

pub(super) struct RoundPrep {
    pub(super) kind: PoolKind,
    pub(super) tile_rows: u32,
    pub(super) scan_k: usize,
    pub(super) dispatch: PoolDispatch,
    pub(super) header: SelectHeader,
    pub(super) mod_buf: Vec<f32>,
}

pub(super) fn plan_name(kind: PoolKind) -> &'static str {
    match kind {
        PoolKind::Direct => "cuda_pool_direct",
        PoolKind::Rows => "cuda_pool_rows",
        PoolKind::Warps => "cuda_pool_warps",
    }
}

pub(super) fn score_layout(header: &SelectHeader, arms: usize, m_cnt: usize) -> (usize, usize) {
    let score_arms = if header.acquisition == abi::ACQ_THOMPSON {
        arms.max(1)
    } else {
        1
    };
    let nds_mode =
        header.acquisition == abi::ACQ_PARETO && m_cnt > 1 && (header.mode & dev::MOD_MORBO) == 0;
    (score_arms, if nds_mode { m_cnt } else { 1 })
}

pub(super) fn prepare_headers(
    plan: &RoundPlan,
    row_count: usize,
    metrics: usize,
    incumbent: usize,
    has_yvar: bool,
    mods_in: Option<&PoolModifiers>,
    computed_local: Option<&[f32]>,
) -> CudaResult<RoundPrep> {
    let raw_neighbors = match plan.phase {
        LifecyclePhase::Active {
            surrogate: SurrogateMode::Enn { neighbors, .. },
            ..
        } if row_count > 0 => neighbors.min(row_count).min(dev::KNN_K),
        _ => 0,
    };
    let problem = PoolProblem {
        rows: row_count,
        dims: plan.num_dim,
        candidates: plan.num_candidates,
        arms: plan.num_arms,
        neighbors: raw_neighbors,
    };
    let (kind, tile_rows) = select_pool(&problem)?;

    let (metric, scale) = match plan.phase {
        LifecyclePhase::Active {
            surrogate: SurrogateMode::Enn { metric, scale, .. },
            ..
        } => (metric, scale),
        _ => (MetricKind::Euclidean, 1.0),
    };
    let scale_k = mods_in
        .map(|m| m.scale_k)
        .filter(|&k| k > 0)
        .unwrap_or(raw_neighbors.max(1))
        .min(row_count.max(1))
        .min(dev::KNN_K);
    let scan_k = if raw_neighbors == 0 {
        0
    } else if metric == MetricKind::Euclidean {
        raw_neighbors
    } else {
        row_count.min(dev::KNN_K).max(raw_neighbors).max(scale_k)
    };

    let lists = if kind == PoolKind::Direct || tile_rows == 0 {
        1
    } else {
        row_count.div_ceil(tile_rows as usize).max(1)
    };
    let mut dispatch = plan.pool_dispatch(
        to_u32(lists, "pool tile lists")?,
        to_u32(row_count, "pool history")?,
        0,
    );
    dispatch.blocks = to_u32(scan_k, "pool scan neighbors")?;

    let (mod_buf, mod_flags, has_yb) =
        mods::pack_mods(metrics, row_count, scale, mods_in, computed_local);
    let mut header = plan.select_header(
        to_u32(row_count, "select history")?,
        to_u32(incumbent.min(row_count.saturating_sub(1)), "incumbent")?,
        to_u32(scan_k.max(1), "scan_k")?,
        has_yb,
    );
    header.neighbors = to_u32(raw_neighbors, "used_k")?;
    header.num_metrics = to_u32(metrics.clamp(1, dev::MAX_METRICS), "num_metrics")?;
    header.has_yvar = u32::from(has_yvar);
    header.mode = (header.mode & 0xff) | mod_flags;
    header.scale_neighbors = to_u32(scale_k, "scale_k")?;
    if let Some(m) = mods_in {
        header.adaptive_k = u32::from(m.adaptive_k);
        header.axis_base = m.inc_mean;
        header.axis_weight = m.inc_se;
        if let Some(mb) = &m.morbo {
            header.morbo_alpha = mb.alpha;
        }
    }
    Ok(RoundPrep {
        kind,
        tile_rows,
        scan_k,
        dispatch,
        header,
        mod_buf,
    })
}

pub(super) fn auto_scales(
    plan: &RoundPlan,
    host_rows: &[f32],
    row_count: usize,
    weights: &[f32],
    mods_in: Option<&PoolModifiers>,
) -> Option<Vec<f32>> {
    let LifecyclePhase::Active {
        surrogate: SurrogateMode::Enn {
            neighbors, metric, ..
        },
        ..
    } = plan.phase
    else {
        return None;
    };
    if row_count == 0
        || metric == MetricKind::Euclidean
        || mods_in.and_then(|m| m.local_scales.as_ref()).is_some()
    {
        return None;
    }
    let raw_k = neighbors.min(row_count).min(dev::KNN_K).max(1);
    let sk = mods_in
        .map(|m| m.scale_k)
        .filter(|&k| k > 0)
        .unwrap_or(raw_k);
    Some(mods::local_radii(
        host_rows,
        row_count,
        plan.num_dim,
        weights,
        sk,
    ))
}

#[allow(clippy::too_many_arguments)]
fn score_host(
    pool: &DelayedPool<'_, f32>,
    history_rows: &[f32],
    row_count: usize,
    dims: usize,
    weights: &[f32],
    out_col: &[f32],
    var_col: &[f32],
    prep: &RoundPrep,
    cands: usize,
    score_arms: usize,
    mean_cols: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut scores = vec![0.0_f32; cands * score_arms];
    let mut means = vec![0.0_f32; cands * mean_cols];
    let mut errors = vec![0.0_f32; cands * 4];
    if prep.kind == PoolKind::Direct {
        return (scores, means, errors);
    }
    let mut cand_row = vec![0.0_f32; dims];
    let mut arm_buf = vec![0.0_f32; score_arms];
    let mut mean_buf = vec![0.0_f32; mean_cols];
    for cand in 0..cands {
        pool.write_row(cand, &mut cand_row);
        let mut tk = TopK::<f32, { dev::KNN_K }>::new(prep.scan_k);
        for r in 0..row_count {
            let h_row = &history_rows[r * dims..(r + 1) * dims];
            tk = tk.push(ard_dist::<f32>(&cand_row, h_row, weights), r as u32);
        }
        let raw_d: Vec<f32> = tk.as_slice().iter().map(|&(d, _)| d).collect();
        let raw_i: Vec<u32> = tk.as_slice().iter().map(|&(_, i)| i).collect();
        let (tot, epi, ale, count) = dev::score_cand(
            cand,
            &raw_d,
            &raw_i,
            out_col,
            var_col,
            &prep.mod_buf,
            &prep.header,
            &mut arm_buf,
            &mut mean_buf,
        );
        for arm in 0..score_arms {
            scores[arm * cands + cand] = arm_buf[arm];
        }
        means[cand * mean_cols..(cand + 1) * mean_cols].copy_from_slice(&mean_buf);
        errors[cand] = tot;
        errors[cands + cand] = epi;
        errors[2 * cands + cand] = ale;
        errors[3 * cands + cand] = count as f32;
    }
    (scores, means, errors)
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_round(
    history_rows: &[f32],
    row_count: usize,
    plan: &RoundPlan,
    center: &[f32],
    outcomes: &[f32],
    variances: Option<&[f32]>,
    metrics: usize,
    incumbent: usize,
    mods_in: Option<&PoolModifiers>,
) -> CudaResult<ProposalHost> {
    let dims = plan.num_dim;
    let m_cnt = metrics.clamp(1, dev::MAX_METRICS);
    if row_count > 0 && history_rows.len() < row_count * dims {
        return Err("history rows smaller than row_count * dims".to_string());
    }
    if row_count > 0 && outcomes.len() < row_count * m_cnt {
        return Err("outcomes smaller than row_count * metrics".to_string());
    }
    let weights = mods::eff_weights(dims, mods_in);
    let (c_vec, s_vec, lo_vec, hi_vec) = mods::region_box(plan, center, mods_in);
    let auto_local = auto_scales(plan, history_rows, row_count, &weights, mods_in);
    let prep = prepare_headers(
        plan,
        row_count,
        m_cnt,
        incumbent,
        variances.is_some(),
        mods_in,
        auto_local.as_deref(),
    )?;

    let out_col = mods::transpose_cols(outcomes, row_count, m_cnt);
    let var_col = variances
        .map(|v| mods::transpose_cols(v, row_count, m_cnt))
        .unwrap_or_default();
    let dir_slice: &[u32] = mods_in
        .and_then(|m| m.dirs.as_deref())
        .filter(|d| !d.is_empty())
        .unwrap_or(&[]);
    let pool = dev::make_pool(
        &prep.dispatch,
        &c_vec,
        &s_vec,
        &lo_vec,
        &hi_vec,
        dir_slice.as_chunks::<32>().0,
    );

    let cands = plan.num_candidates;
    let arms = plan.num_arms.min(cands);
    let (score_arms, mean_cols) = score_layout(&prep.header, arms, m_cnt);
    let (scores, means, errors) = score_host(
        &pool,
        history_rows,
        row_count,
        dims,
        &weights,
        &out_col,
        &var_col,
        &prep,
        cands,
        score_arms,
        mean_cols,
    );

    let mut state = vec![0_u32; 2 * cands];
    let mut selected = vec![0_u32; arms];
    let mut decisions = vec![ArmDecision::default(); arms];
    dev::pick_host(
        &scores,
        &means,
        &errors,
        &mut state,
        &mut selected,
        &mut decisions,
        &prep.header,
    );

    let mut rows = vec![0.0_f32; arms * dims];
    for (arm, &win) in selected.iter().enumerate() {
        pool.write_row(win as usize, &mut rows[arm * dims..(arm + 1) * dims]);
    }
    mods::snap_rows(&mut rows, arms, dims, mods_in);

    Ok(ProposalHost {
        rows,
        decisions,
        selected,
        num_arms: arms,
        num_dim: dims,
        kind: plan_name(prep.kind),
    })
}
