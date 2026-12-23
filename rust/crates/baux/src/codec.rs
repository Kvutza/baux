//! Shared FP16 codecs, ticket hashing, cursor framing, and host posterior
//! fallback shared across accelerator engines.

use ndarray::Array2;

use crate::unified_mem::decode_half;

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::error::ENNError;

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::coordinate::DomainFrame;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::hash::Prng;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::optimizer::HostCursor;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::scratch::ImLog;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use crate::snapshot_io::{MAX_PENDING, WireReader, bad_state, write_bool, write_len, write_word};

#[inline]
pub fn encode_half(val: f32) -> u16 {
    baux::semantics::half::encode_half(val)
}

pub fn decode_halves(rows: &[Vec<u16>], d: usize) -> Array2<f64> {
    let mut unit = Array2::<f64>::zeros((rows.len(), d));
    for (i, r) in rows.iter().enumerate() {
        for (j, &w) in r.iter().enumerate() {
            unit[[i, j]] = f64::from(decode_half(w)).clamp(0.0, 1.0);
        }
    }
    unit
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
type AskFn<E> = fn(E, usize, Prng) -> Result<(E, Array2<f64>, Prng), ENNError>;

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn ask_domain<E>(
    engine: E,
    num_arms: usize,
    rng: Prng,
    ask_fn: AskFn<E>,
    domain_fn: fn(&E) -> &DomainFrame,
) -> Result<(E, Array2<f64>, Prng), ENNError> {
    let (next, unit, rng) = ask_fn(engine, num_arms, rng)?;
    let natural = domain_fn(&next).from_unit(&unit.view());
    Ok((next, natural, rng))
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn write_cursor(buf: &mut Vec<u8>, host: Option<&HostCursor>) {
    match host {
        Some(h) => {
            write_bool(buf, true);
            write_word(buf, h.seed);
            write_word(buf, h.epoch);
            write_bool(buf, h.identified);
            write_len(buf, h.id_map.len());
            for &(k, v) in &h.id_map {
                write_word(buf, k);
                write_word(buf, v);
            }
        }
        None => write_bool(buf, false),
    }
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn read_cursor(r: &mut WireReader<'_>) -> Result<Option<HostCursor>, ENNError> {
    if !r.read_bool()? {
        return Ok(None);
    }
    let seed = r.read_word()?;
    let epoch = r.read_word()?;
    let identified = r.read_bool()?;
    let map_len = r.read_len(MAX_PENDING)?;
    let mut id_map = Vec::new();
    id_map
        .try_reserve_exact(map_len)
        .map_err(|_| bad_state("frozen id_map allocation failed"))?;
    for _ in 0..map_len {
        id_map.push((r.read_word()?, r.read_word()?));
    }
    Ok(Some(HostCursor {
        seed,
        epoch,
        identified,
        id_map,
    }))
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn ticket_hash(natural: &Array2<f64>) -> [u8; 32] {
    let mut raw = Vec::with_capacity(natural.len() * 8);
    for &v in natural.iter() {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    crate::artifact::blake3::hash(&raw)
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn check_origin(actual: [u8; 32], expected: Option<[u8; 32]>) -> Result<(), ENNError> {
    if let Some(exp) = expected
        && actual != exp
    {
        return Err(ENNError::InvalidParameter(
            "ProposalTicket state digest mismatch: ticket belongs to a different optimizer branch or epoch"
                .into(),
        ));
    }
    Ok(())
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn fold_tag(digest: [u8; 32], tag: Option<[u8; 32]>) -> [u8; 32] {
    match tag {
        None => digest,
        Some(t) => {
            let mut buf = [0u8; 64];
            buf[..32].copy_from_slice(&digest);
            buf[32..].copy_from_slice(&t);
            crate::artifact::blake3::hash(&buf)
        }
    }
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub struct HostQuery {
    pub k_eff: usize,
    pub epistemic: f32,
    pub aleatoric: f32,
    pub scale: f32,
    pub incumbent: usize,
    pub adaptive: bool,
}

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
pub fn host_posterior(
    x_log: &ImLog,
    train_y: &Array2<f64>,
    yvar_log: Option<&ImLog>,
    unit_q: &Array2<f64>,
    d: usize,
    query: HostQuery,
) -> Result<Array2<f64>, ENNError> {
    let n = x_log.nrows();
    let m = train_y.ncols().max(1);
    let mut out = Array2::<f64>::zeros((unit_q.nrows(), m));
    for q in 0..unit_q.nrows() {
        let q_row = unit_q.row(q);
        let dists: Vec<f64> = (0..n)
            .map(|r| {
                q_row
                    .iter()
                    .zip(x_log.row_slice(r))
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum::<f64>()
                    / (d.max(1) as f64)
            })
            .collect();
        for col in 0..m {
            let outcomes: Vec<f32> = (0..n).map(|r| train_y[[r, col]] as f32).collect();
            let vars: Vec<f32> = (0..n)
                .map(|r| {
                    yvar_log.map_or(0.0, |yv| {
                        yv.row_slice(r).get(col).copied().unwrap_or(0.0) as f32
                    })
                })
                .collect();
            let pred = (crate::semantics::neighbor::query::Query {
                distances: &dists,
                outcomes: &outcomes,
                variances: &vars,
                draws: None,
                neighbors: query.k_eff,
                epistemic: query.epistemic,
                aleatoric: query.aleatoric,
                scale: query.scale,
                beta: 1.0,
                excluded: None,
                incumbent: query.incumbent,
                adaptive: query.adaptive,
            })
            .predict()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
            out[[q, col]] = f64::from(pred.mean);
        }
    }
    Ok(out)
}
