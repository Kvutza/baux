//! Binary checkpoint encoding for `BayesOptimizer`.

use crate::config::InitStrategy;
use crate::error::ENNError;
use crate::optimizer::{BayesOptimizer, PosteriorBackend};
use crate::snapshot_io::{
    seal_frame, write_arr, write_bool, write_byte, write_header, write_len, write_mat, write_real,
    write_slice, write_word,
};
use crate::surrogate::{ENNSurrogate, Surrogate};

use super::HostCursor;

fn write_warmup(opt: &BayesOptimizer, buf: &mut Vec<u8>) {
    write_byte(
        buf,
        match opt.warmup.kind {
            InitStrategy::LHD => 0,
            InitStrategy::Random => 1,
        },
    );
    write_len(buf, opt.warmup.budget);
    write_len(buf, opt.warmup.completed);
    write_len(buf, opt.warmup.generation);
    write_byte(buf, opt.warmup.mode_tag());
    match opt.warmup.reinit_left {
        Some(left) => {
            write_bool(buf, true);
            write_len(buf, left);
        }
        None => write_bool(buf, false),
    }
}

fn write_proposals(opt: &BayesOptimizer, buf: &mut Vec<u8>) {
    write_word(buf, opt.proposals.sobol_base);
    match opt.proposals.ticket_tag {
        Some(tag) => {
            write_bool(buf, true);
            buf.extend_from_slice(&tag);
        }
        None => write_bool(buf, false),
    }
    match opt.proposals.sobol_ref() {
        Some(eng) => {
            write_bool(buf, true);
            write_word(buf, eng.consumed());
            match eng.shift() {
                Some(shift) => {
                    write_bool(buf, true);
                    write_slice(buf, shift);
                }
                None => write_bool(buf, false),
            }
        }
        None => write_bool(buf, false),
    }
}

fn write_posterior(opt: &BayesOptimizer, buf: &mut Vec<u8>) -> Result<(), ENNError> {
    write_byte(
        buf,
        match opt.posterior.yvar_mode {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
    );
    match &opt.posterior.backend {
        PosteriorBackend::Empirical { x_log, y_log } => {
            write_byte(buf, 0);
            let n = x_log.nrows();
            let m = if n > 0 { y_log.ncols() } else { 0 };
            write_len(buf, n);
            write_len(buf, m);
            for i in 0..n {
                for &v in x_log.row_slice(i) {
                    write_real(buf, v);
                }
            }
            for i in 0..n {
                for &v in y_log.row_slice(i) {
                    write_real(buf, v);
                }
            }
        }
        #[cfg(all(feature = "disk-bpann", not(target_arch = "wasm32")))]
        PosteriorBackend::Disk { .. } => {
            write_byte(buf, 1);
            let n = opt.posterior.obs_count();
            let m = if n > 0 {
                opt.posterior.y_slice(0)?.len()
            } else {
                0
            };
            write_len(buf, n);
            write_len(buf, m);
            for i in 0..n {
                for &v in opt.posterior.x_slice(i)?.iter() {
                    write_real(buf, v);
                }
            }
            for i in 0..n {
                for &v in opt.posterior.y_slice(i)?.iter() {
                    write_real(buf, v);
                }
            }
        }
        PosteriorBackend::Enn(enn) => {
            write_byte(buf, 2);
            <ENNSurrogate as Surrogate>::freeze_surrogate(enn.as_ref(), buf)?;
        }
        PosteriorBackend::Krig(krig) => {
            write_byte(buf, 2);
            krig.freeze_surrogate(buf)?;
        }
        PosteriorBackend::Coreset(coreset) => {
            write_byte(buf, 2);
            coreset.freeze_surrogate(buf)?;
        }
        PosteriorBackend::External(surrogate) => {
            write_byte(buf, 2);
            surrogate.freeze_surrogate(buf)?;
        }
    }
    Ok(())
}

fn write_host(host: Option<&HostCursor>, buf: &mut Vec<u8>) {
    let Some(h) = host else {
        write_bool(buf, false);
        return;
    };
    write_bool(buf, true);
    write_word(buf, h.seed);
    write_word(buf, h.epoch);
    write_bool(buf, h.identified);
    let mut pairs = h.id_map.clone();
    pairs.sort_unstable_by_key(|&(orig, _)| orig);
    write_len(buf, pairs.len());
    for &(orig, cur) in &pairs {
        write_word(buf, orig);
        write_word(buf, cur);
    }
}

pub(crate) fn freeze_state(opt: &BayesOptimizer) -> Result<Vec<u8>, ENNError> {
    freeze_full(opt, None)
}

pub(crate) fn freeze_full(
    opt: &BayesOptimizer,
    host: Option<&HostCursor>,
) -> Result<Vec<u8>, ENNError> {
    let mut buf = Vec::with_capacity(512);
    write_header(&mut buf);

    write_len(&mut buf, opt.domain.num_dim());
    write_bool(&mut buf, opt.domain.clamped());
    write_mat(&mut buf, opt.domain.bounds());
    write_warmup(opt, &mut buf);
    write_proposals(opt, &mut buf);
    write_posterior(opt, &mut buf)?;

    match opt.incumbent.current_point() {
        Some(pt) => {
            write_bool(&mut buf, true);
            write_len(&mut buf, pt.index);
            write_arr(&mut buf, &pt.unit_x);
            write_arr(&mut buf, &pt.y_scalar);
        }
        None => write_bool(&mut buf, false),
    }

    opt.regions.freeze_regions(&mut buf);

    match &opt.local_models {
        Some(models) => {
            write_bool(&mut buf, true);
            models.freeze_models(&mut buf)?;
        }
        None => write_bool(&mut buf, false),
    }

    write_bool(&mut buf, false);
    write_host(host, &mut buf);
    seal_frame(&mut buf);
    Ok(buf)
}
