//! Binary checkpoint decoding for `BayesOptimizer`.

use std::sync::Arc;

use ndarray::{Array1, Array2};

use crate::candidates::SobolEngine;
use crate::config::InitStrategy;
use crate::error::ENNError;
use crate::optimizer::{BayesOptimizer, IncumbentPoint, PosteriorBackend, PosteriorStore};
use crate::scratch::ImLog;
use crate::snapshot_io::{
    MAX_DIM, MAX_METRICS, MAX_OBS, MAX_PENDING, MAX_TEXT, WireReader, bad_state,
};

use super::{HostCursor, Lifecycle, WarmupSchedule};

struct ThawedWarmup {
    budget: usize,
    completed: usize,
    generation: usize,
    mode: Lifecycle,
    reinit_left: Option<usize>,
}

struct ThawedProposals {
    sobol_base: u64,
    ticket_tag: Option<[u8; 32]>,
    sobol_eng: Option<SobolEngine>,
}

fn decode_reals(raw: &[u8], label: &str) -> Result<Vec<f64>, ENNError> {
    let count = raw.len() / 8;
    let mut vals = Vec::new();
    vals.try_reserve_exact(count)
        .map_err(|_| bad_state("allocation failed"))?;
    for &chunk in raw.as_chunks::<8>().0 {
        let v = f64::from_bits(u64::from_le_bytes(chunk));
        if !v.is_finite() {
            return Err(bad_state(format!("non-finite {label} in frozen state")));
        }
        vals.push(v);
    }
    Ok(vals)
}

fn verify_domain(opt: &BayesOptimizer, reader: &mut WireReader<'_>) -> Result<usize, ENNError> {
    let num_dim = reader.read_len(MAX_DIM)?;
    if num_dim != opt.domain.num_dim() {
        return Err(bad_state("frozen state dimension mismatch"));
    }
    if reader.read_bool()? != opt.domain.clamped() {
        return Err(bad_state("frozen state domain clamp mismatch"));
    }
    let bounds = reader.read_mat(num_dim, 2, true)?;
    if bounds.shape() != [num_dim, 2]
        || !bounds
            .iter()
            .zip(opt.domain.bounds().iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    {
        return Err(bad_state("frozen state domain bounds mismatch"));
    }
    Ok(num_dim)
}

fn read_warmup(
    expected: InitStrategy,
    reader: &mut WireReader<'_>,
) -> Result<ThawedWarmup, ENNError> {
    let kind = match reader.read_byte()? {
        0 => InitStrategy::LHD,
        1 => InitStrategy::Random,
        _ => return Err(bad_state("invalid frozen InitStrategy tag")),
    };
    if kind != expected {
        return Err(bad_state("frozen state warmup strategy mismatch"));
    }
    Ok(ThawedWarmup {
        budget: reader.read_len(MAX_OBS)?,
        completed: reader.read_len(MAX_OBS)?,
        generation: reader.read_len(MAX_OBS)?,
        mode: WarmupSchedule::from_tag(reader.read_byte()?)?,
        reinit_left: if reader.read_bool()? {
            Some(reader.read_len(MAX_OBS)?)
        } else {
            None
        },
    })
}

fn read_proposals(
    num_dim: usize,
    expect_sobol: bool,
    reader: &mut WireReader<'_>,
) -> Result<ThawedProposals, ENNError> {
    let sobol_base = reader.read_word()?;
    let ticket_tag = if reader.read_bool()? {
        let mut tag = [0u8; 32];
        tag.copy_from_slice(reader.read_bytes(32)?);
        Some(tag)
    } else {
        None
    };
    let has_sobol = reader.read_bool()?;
    if has_sobol != expect_sobol {
        return Err(bad_state("frozen state candidate sampler mismatch"));
    }
    let sobol_eng = if has_sobol {
        let consumed = reader.read_word()?;
        let shift = if reader.read_bool()? {
            Some(reader.read_vec(num_dim, true)?)
        } else {
            None
        };
        Some(SobolEngine::restore(num_dim, consumed, shift)?)
    } else {
        None
    };
    Ok(ThawedProposals {
        sobol_base,
        ticket_tag,
        sobol_eng,
    })
}

type RawMats = (usize, usize, Option<(Array2<f64>, Array2<f64>)>);

fn read_mats(
    reader: &mut WireReader<'_>,
    num_dim: usize,
    label: &str,
) -> Result<RawMats, ENNError> {
    let n = reader.read_len(MAX_OBS)?;
    let m = reader.read_len(MAX_METRICS)?;
    if (n == 0 && m != 0) || (n > 0 && m == 0) {
        return Err(bad_state(format!(
            "invalid frozen {label} observation shape"
        )));
    }
    if n == 0 {
        return Ok((0, 0, None));
    }
    let x_bytes = n
        .checked_mul(num_dim)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| bad_state(format!("{label} x byte overflow")))?;
    let y_bytes = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| bad_state(format!("{label} y byte overflow")))?;
    let x_vals = decode_reals(reader.read_bytes(x_bytes)?, label)?;
    let y_vals = decode_reals(reader.read_bytes(y_bytes)?, label)?;
    let x_mat =
        Array2::from_shape_vec((n, num_dim), x_vals).map_err(|e| bad_state(e.to_string()))?;
    let y_mat = Array2::from_shape_vec((n, m), y_vals).map_err(|e| bad_state(e.to_string()))?;
    Ok((n, m, Some((x_mat, y_mat))))
}

fn read_yvar(reader: &mut WireReader<'_>) -> Result<Option<bool>, ENNError> {
    match reader.read_byte()? {
        0 => Ok(None),
        1 => Ok(Some(false)),
        2 => Ok(Some(true)),
        _ => Err(bad_state("invalid frozen yvar_mode tag")),
    }
}

fn thaw_posterior<'a>(
    mut posterior: PosteriorStore,
    num_dim: usize,
    payload: &'a [u8],
    mut reader: WireReader<'a>,
) -> Result<(PosteriorStore, WireReader<'a>), ENNError> {
    let yvar_mode = read_yvar(&mut reader)?;
    let mismatch = || bad_state("frozen posterior backend does not match template optimizer");
    match (reader.read_byte()?, posterior.backend) {
        (0, PosteriorBackend::Empirical { .. }) => {
            let (_, _, mats) = read_mats(&mut reader, num_dim, "empirical")?;
            let (x_log, y_log) = match mats {
                Some((x, y)) => (ImLog::from_array(x), ImLog::from_array(y)),
                None => (ImLog::with_cols(num_dim), ImLog::empty()),
            };
            posterior.backend = PosteriorBackend::Empirical { x_log, y_log };
        }
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        (1, backend @ PosteriorBackend::Disk { .. }) => {
            posterior.backend = backend;
            let (_, _, mats) = read_mats(&mut reader, num_dim, "disk")?;
            posterior = posterior.clear()?;
            if let Some((x_mat, y_mat)) = mats {
                posterior = posterior.append_disk(&x_mat.view(), &y_mat.view())?;
            }
        }
        (2, PosteriorBackend::Enn(mut enn)) => {
            let mut pos = reader.position();
            Arc::make_mut(&mut enn).thaw_mut(payload, &mut pos)?;
            reader = WireReader::from_slice(payload, pos);
            posterior.backend = PosteriorBackend::Enn(enn);
        }
        (2, PosteriorBackend::Krig(mut krig)) => {
            let mut pos = reader.position();
            Arc::make_mut(&mut krig).thaw_mut(payload, &mut pos)?;
            reader = WireReader::from_slice(payload, pos);
            posterior.backend = PosteriorBackend::Krig(krig);
        }
        (2, PosteriorBackend::Coreset(mut coreset)) => {
            let mut pos = reader.position();
            Arc::make_mut(&mut coreset).thaw_mut(payload, &mut pos)?;
            reader = WireReader::from_slice(payload, pos);
            posterior.backend = PosteriorBackend::Coreset(coreset);
        }
        (2, PosteriorBackend::External(surrogate)) => {
            let mut pos = reader.position();
            let boxed = match Arc::try_unwrap(surrogate) {
                Ok(b) => b,
                Err(arc) => arc.clone_box()?,
            };
            let thawed = boxed.with_thawed(payload, &mut pos)?;
            reader = WireReader::from_slice(payload, pos);
            posterior.backend = PosteriorBackend::External(Arc::new(thawed));
        }
        _ => return Err(mismatch()),
    }
    posterior.yvar_mode = yvar_mode;
    Ok((posterior, reader))
}

fn read_incumbent(
    num_dim: usize,
    obs_count: usize,
    reader: &mut WireReader<'_>,
) -> Result<Option<IncumbentPoint>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let index = reader.read_len(MAX_OBS)?;
    if index >= obs_count {
        return Err(bad_state("frozen incumbent index out of range"));
    }
    let unit_x = reader.read_arr(num_dim, true)?;
    let y_vec = reader.read_vec(MAX_METRICS, true)?;
    if y_vec.is_empty() {
        return Err(bad_state("empty frozen incumbent y_scalar"));
    }
    Ok(Some(IncumbentPoint {
        index,
        unit_x,
        y_scalar: Array1::from_vec(y_vec),
    }))
}

fn read_host(reader: &mut WireReader<'_>) -> Result<Option<HostCursor>, ENNError> {
    if !reader.read_bool()? {
        return Ok(None);
    }
    let seed = reader.read_word()?;
    let epoch = reader.read_word()?;
    let identified = reader.read_bool()?;
    let map_len = reader.read_len(MAX_PENDING)?;
    let byte_len = map_len
        .checked_mul(16)
        .ok_or_else(|| bad_state("host id_map byte overflow"))?;
    let pair_bytes = reader.read_bytes(byte_len)?;
    let mut id_map = Vec::new();
    id_map
        .try_reserve_exact(map_len)
        .map_err(|_| bad_state("allocation failed"))?;
    for chunk in pair_bytes.as_chunks::<16>().0 {
        let mut a = [0u8; 8];
        let mut b = [0u8; 8];
        a.copy_from_slice(&chunk[..8]);
        b.copy_from_slice(&chunk[8..]);
        id_map.push((u64::from_le_bytes(a), u64::from_le_bytes(b)));
    }
    Ok(Some(HostCursor {
        seed,
        epoch,
        identified,
        id_map,
    }))
}

pub(crate) fn thaw_state(opt: &BayesOptimizer, bytes: &[u8]) -> Result<BayesOptimizer, ENNError> {
    thaw_full(opt, bytes).map(|(next, _)| next)
}

pub(crate) fn thaw_full(
    opt: &BayesOptimizer,
    bytes: &[u8],
) -> Result<(BayesOptimizer, Option<HostCursor>), ENNError> {
    thaw_inner(opt.fork()?, bytes)
}

fn thaw_inner(
    mut next: BayesOptimizer,
    bytes: &[u8],
) -> Result<(BayesOptimizer, Option<HostCursor>), ENNError> {
    let mut reader = WireReader::open_frame(bytes)?;
    let payload = &bytes[..bytes.len() - 32];

    let num_dim = verify_domain(&next, &mut reader)?;
    let warmup = read_warmup(next.warmup.kind, &mut reader)?;
    let props = read_proposals(num_dim, next.proposals.sobol_ref().is_some(), &mut reader)?;
    let (posterior, mut reader) = thaw_posterior(next.posterior, num_dim, payload, reader)?;
    next.posterior = posterior;

    next.incumbent = next.incumbent.reset();
    if let Some(y_obs) = next.posterior.y_obs() {
        next.incumbent = next.incumbent.rebuild(&y_obs.view());
    }
    let current = read_incumbent(num_dim, next.posterior.obs_count(), &mut reader)?;
    next.incumbent = next.incumbent.set_current(current);

    next = next.map_regions(|r| r.thaw_regions(&mut reader))?;

    match (reader.read_bool()?, next.local_models.take()) {
        (true, Some(models)) => {
            let mut pos = reader.position();
            next.local_models = Some(models.thaw_models(num_dim, payload, &mut pos)?);
            reader = WireReader::from_slice(payload, pos);
        }
        (false, None) => next.local_models = None,
        _ => {
            return Err(bad_state(
                "frozen regional-model configuration does not match template optimizer",
            ));
        }
    }

    if reader.read_bool()? {
        let err = reader.read_str(MAX_TEXT)?;
        return Err(bad_state(format!(
            "frozen state carries ingestion failure: {err}"
        )));
    }
    let host = read_host(&mut reader)?;
    reader.finish()?;

    next.warmup.budget = warmup.budget;
    next.warmup.completed = warmup.completed;
    next.warmup.generation = warmup.generation;
    next.warmup.mode = warmup.mode;
    next.warmup.reinit_left = warmup.reinit_left;
    next.proposals.sobol_base = props.sobol_base;
    next.proposals.ticket_tag = props.ticket_tag;
    next.proposals = next.proposals.set_sobol(props.sobol_eng);
    Ok((next, host))
}
