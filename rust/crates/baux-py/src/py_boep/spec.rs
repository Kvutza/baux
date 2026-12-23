//! Structured PyO3 decoder from Python `encode_opt()` dicts into
//! `bayesop::OptPlan` (4-family orthogonal stage algebra, per-group controls,
//! exposed `GuardCfg` / `ProxPolicy`) and separated compilation settings
//! (`CompileCfg`).

use std::path::PathBuf;

use autotune::train::PlanRecipe;
use bayesop::{
    BulkKind, CompileCfg, CreditTx, DUAL_RIDGE, EmbedTx, GroupCtrl, GroupTx, GuardCfg, MatrixTx,
    Metric, Mom, NormTx, OptPlan, Post, ProxPolicy, Spectral,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::parse::{self, ExecDev};

pub(super) const EXEC_KEYS: &[&str] = &[
    "opt_spec",
    "dtype",
    "device",
    "recipe",
    "history_path",
    "manifest_path",
];

pub(super) struct CompileArgs {
    pub compile: CompileCfg,
    pub dev: ExecDev,
    pub recipe: PlanRecipe,
    pub history: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
}

fn req_dict<'py>(parent: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyDict>> {
    let item = parent
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("opt_spec missing required key '{key}'")))?;
    item.cast_into::<PyDict>()
        .map_err(|_| PyTypeError::new_err(format!("opt_spec['{key}'] must be a dict")))
}

fn opt_dict<'py>(parent: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
    match parent.get_item(key)? {
        None => Ok(None),
        Some(item) if item.is_none() => Ok(None),
        Some(item) => item
            .cast_into::<PyDict>()
            .map(Some)
            .map_err(|_| PyTypeError::new_err(format!("opt_spec['{key}'] must be a dict"))),
    }
}

fn req_str(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<String> {
    let item = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("missing required key '{key}'")))?;
    item.extract()
}

fn get_or<'py, T>(dict: &Bound<'py, PyDict>, key: &str, default: T) -> PyResult<T>
where
    T: for<'a> FromPyObject<'a, 'py>,
    for<'a> PyErr: From<<T as FromPyObject<'a, 'py>>::Error>,
{
    match dict.get_item(key)? {
        Some(val) if !val.is_none() => val.extract().map_err(PyErr::from),
        _ => Ok(default),
    }
}

fn check_dict(dict: &Bound<'_, PyDict>, allowed: &[&str], label: &str) -> PyResult<()> {
    for key in dict.keys() {
        let name: String = key.extract()?;
        if !allowed.contains(&name.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unexpected key '{name}' in {label}"
            )));
        }
    }
    Ok(())
}

fn parse_credit(dict: &Bound<'_, PyDict>) -> PyResult<CreditTx> {
    let kind = req_str(dict, "kind")?;
    let tx = match kind.as_str() {
        "backprop" => {
            check_dict(dict, &["kind"], "credit(backprop)")?;
            CreditTx::Backprop
        }
        "kacz" => {
            check_dict(
                dict,
                &[
                    "kind",
                    "rows",
                    "iters",
                    "vel",
                    "spd_steps",
                    "ridge",
                    "deflate",
                ],
                "credit(kacz)",
            )?;
            CreditTx::Kacz {
                rows: get_or(dict, "rows", 16u32)?,
                iters: get_or(dict, "iters", 0u32)?,
                vel: get_or(dict, "vel", 0.0f32)?,
                spd_steps: get_or(dict, "spd_steps", 12u32)?,
                ridge: get_or(dict, "ridge", DUAL_RIDGE)?,
                deflate: get_or(dict, "deflate", true)?,
            }
        }
        "eki" => {
            check_dict(dict, &["kind", "rows", "iters", "ridge"], "credit(eki)")?;
            CreditTx::Nat {
                rows: get_or(dict, "rows", 32u32)?,
                iters: get_or(dict, "iters", 1u32)?,
                ridge: get_or(dict, "ridge", DUAL_RIDGE)?,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported credit kind {other:?}; expected 'backprop', 'kacz', or 'eki'"
            )));
        }
    };
    tx.validate().map_err(PyValueError::new_err)
}

fn parse_mom(dict: &Bound<'_, PyDict>) -> PyResult<Mom> {
    let kind = req_str(dict, "kind")?;
    let mom = match kind.as_str() {
        "momentum" | "ema" => {
            check_dict(dict, &["kind", "beta"], "mom(momentum)")?;
            Mom::Ema {
                beta: get_or(dict, "beta", 0.9f32)?,
            }
        }
        "secant" => {
            check_dict(dict, &["kind", "beta", "alpha"], "mom(secant)")?;
            Mom::Secant {
                beta: get_or(dict, "beta", 0.9f32)?,
                alpha: get_or(dict, "alpha", 0.25f32)?,
            }
        }
        "mona" => {
            check_dict(dict, &["kind", "beta", "smooth"], "mom(mona)")?;
            Mom::Mona {
                beta: get_or(dict, "beta", 0.9f32)?,
                smooth: get_or(dict, "smooth", 0.5f32)?,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported momentum kind {other:?}; expected 'momentum', 'secant', or 'mona'"
            )));
        }
    };
    mom.validate().map_err(PyValueError::new_err)
}

fn parse_metric(dict: &Bound<'_, PyDict>) -> PyResult<Metric> {
    let kind = req_str(dict, "kind")?;
    let met = match kind.as_str() {
        "identity" => {
            check_dict(dict, &["kind"], "metric(identity)")?;
            Metric::Identity
        }
        "rms_equil" => {
            check_dict(dict, &["kind", "beta"], "metric(rms_equil)")?;
            Metric::Bidiag {
                beta: get_or(dict, "beta", 0.9f32)?,
            }
        }
        "nystrom_left" | "left" => {
            check_dict(
                dict,
                &["kind", "rank", "beta", "ridge"],
                "metric(nystrom_left)",
            )?;
            Metric::Left {
                rank: get_or(dict, "rank", 8u32)?,
                beta: get_or(dict, "beta", 0.9f32)?,
                ridge: get_or(dict, "ridge", DUAL_RIDGE)?,
            }
        }
        "nystrom_both" | "kron" => {
            check_dict(
                dict,
                &["kind", "rank", "beta", "ridge"],
                "metric(nystrom_both)",
            )?;
            Metric::Kron {
                rank: get_or(dict, "rank", 8u32)?,
                beta: get_or(dict, "beta", 0.9f32)?,
                ridge: get_or(dict, "ridge", DUAL_RIDGE)?,
            }
        }
        "diag_equil" => {
            check_dict(dict, &["kind"], "metric(diag_equil)")?;
            Metric::Gauge
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported metric kind {other:?}; expected 'identity', 'rms_equil', 'nystrom_left', 'nystrom_both', or 'diag_equil'"
            )));
        }
    };
    met.validate().map_err(PyValueError::new_err)
}

fn parse_spectral(dict: &Bound<'_, PyDict>) -> PyResult<Spectral> {
    let kind = req_str(dict, "kind")?;
    let sp = match kind.as_str() {
        "col_scale" => {
            check_dict(dict, &["kind", "ridge", "beta"], "spectral(col_scale)")?;
            Spectral::ColGamma {
                ridge: get_or(dict, "ridge", DUAL_RIDGE)?,
                beta: get_or(dict, "beta", 0.9f32)?,
            }
        }
        "spec_norm" => {
            check_dict(dict, &["kind"], "spectral(spec_norm)")?;
            Spectral::SpecNorm
        }
        "polar" => {
            check_dict(dict, &["kind", "steps"], "spectral(polar)")?;
            Spectral::Polar {
                steps: get_or(dict, "steps", 5u32)?,
            }
        }
        "spiked_polar" | "spiked" => {
            check_dict(dict, &["kind", "rank", "bulk"], "spectral(spiked_polar)")?;
            let bulk_s: String = get_or(dict, "bulk", String::from("floor"))?;
            let bulk = match bulk_s.as_str() {
                "floor" => BulkKind::Floor,
                "cut" => BulkKind::Cut,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported spiked_polar bulk {other:?}; expected 'floor' or 'cut'"
                    )));
                }
            };
            Spectral::Spiked {
                rank: get_or(dict, "rank", 8u32)?,
                bulk,
            }
        }
        "hadamard_polar" | "strip" => {
            check_dict(dict, &["kind", "width"], "spectral(hadamard_polar)")?;
            Spectral::Strip {
                width: get_or(dict, "width", 16u32)?,
            }
        }
        "block_polar" | "block" => {
            check_dict(dict, &["kind", "rank", "width"], "spectral(block_polar)")?;
            Spectral::Block {
                rank: get_or(dict, "rank", 0u32)?,
                width: get_or(dict, "width", 0u32)?,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported spectral kind {other:?}"
            )));
        }
    };
    sp.validate().map_err(PyValueError::new_err)
}

fn parse_legmat(
    kind: &str,
    d: &Bound<'_, PyDict>,
    def_mom: f32,
    def_dec: f32,
    def_lr: f32,
    def_mgs: bool,
) -> PyResult<MatrixTx> {
    let tx = match kind {
        "polar" => {
            check_dict(d, &["kind", "steps", "ada_ns"], "matrix(polar)")?;
            let ada = get_or(d, "ada_ns", false)?.then_some(0.9f32);
            MatrixTx::from_spectral(Spectral::Polar {
                steps: get_or(d, "steps", 5u32)?,
            })
            .with_ada(ada)
        }
        "equil_polar" => {
            check_dict(
                d,
                &["kind", "steps", "ada_ns", "curv_beta"],
                "matrix(mnd-polar)",
            )?;
            let beta = get_or(d, "curv_beta", 0.9f32)?;
            let ada = get_or(d, "ada_ns", false)?.then_some(beta);
            MatrixTx::from_spectral(Spectral::Polar {
                steps: get_or(d, "steps", 5u32)?,
            })
            .with_metric(Metric::Bidiag { beta })
            .with_ada(ada)
        }
        "equil_diag" => {
            check_dict(d, &["kind", "curv_beta"], "matrix(mnd-diag)")?;
            let beta = get_or(d, "curv_beta", 0.9f32)?;
            MatrixTx::from_spectral(Spectral::SpecNorm).with_metric(Metric::Bidiag { beta })
        }
        "col_scale" | "col_gamma" => {
            check_dict(d, &["kind", "ridge"], "matrix(polya)")?;
            MatrixTx::col_gamma(get_or(d, "ridge", DUAL_RIDGE)?)
        }
        "nystrom_polar" => {
            check_dict(
                d,
                &["kind", "rank", "steps", "ada_ns", "curv_beta", "ridge"],
                "matrix(kron-polar)",
            )?;
            let beta = get_or(d, "curv_beta", 0.9f32)?;
            let ada = get_or(d, "ada_ns", false)?.then_some(beta);
            MatrixTx::from_spectral(Spectral::Polar {
                steps: get_or(d, "steps", 5u32)?,
            })
            .with_metric(Metric::Kron {
                rank: get_or(d, "rank", 8u32)?,
                beta,
                ridge: get_or(d, "ridge", DUAL_RIDGE)?,
            })
            .with_ada(ada)
        }
        "nystrom_diag" => {
            check_dict(
                d,
                &["kind", "rank", "curv_beta", "ridge"],
                "matrix(kron-diag)",
            )?;
            MatrixTx::from_spectral(Spectral::SpecNorm).with_metric(Metric::Kron {
                rank: get_or(d, "rank", 8u32)?,
                beta: get_or(d, "curv_beta", 0.9f32)?,
                ridge: get_or(d, "ridge", DUAL_RIDGE)?,
            })
        }
        "nystrom_left" => {
            check_dict(
                d,
                &["kind", "rank", "steps", "ada_ns", "curv_beta", "ridge"],
                "matrix(newton-polar)",
            )?;
            let beta = get_or(d, "curv_beta", 0.9f32)?;
            let ada = get_or(d, "ada_ns", false)?.then_some(beta);
            MatrixTx::from_spectral(Spectral::Polar {
                steps: get_or(d, "steps", 5u32)?,
            })
            .with_metric(Metric::Left {
                rank: get_or(d, "rank", 8u32)?,
                beta,
                ridge: get_or(d, "ridge", DUAL_RIDGE)?,
            })
            .with_ada(ada)
        }
        "spiked_polar" => {
            check_dict(d, &["kind", "rank"], "matrix(rmt-polar)")?;
            MatrixTx::from_spectral(Spectral::Spiked {
                rank: get_or(d, "rank", 8u32)?,
                bulk: BulkKind::Floor,
            })
        }
        "secant_spiked" => {
            check_dict(
                d,
                &["kind", "rank", "secant", "curv_beta"],
                "matrix(rel-faml)",
            )?;
            let beta = get_or(d, "curv_beta", 0.9f32)?;
            MatrixTx::from_spectral(Spectral::Spiked {
                rank: get_or(d, "rank", 8u32)?,
                bulk: BulkKind::Cut,
            })
            .with_mom(Mom::Secant {
                beta: def_mom,
                alpha: get_or(d, "secant", 0.0f32)?,
            })
            .with_metric(Metric::Bidiag { beta })
            .with_ada(Some(beta))
        }
        "hadamard_polar" => {
            check_dict(d, &["kind", "width"], "matrix(strip-polar)")?;
            MatrixTx::from_spectral(Spectral::Strip {
                width: get_or(d, "width", 16u32)?,
            })
        }
        "block_polar" => {
            check_dict(d, &["kind", "rank", "width"], "matrix(poly-polar)")?;
            MatrixTx::from_spectral(Spectral::Block {
                rank: get_or(d, "rank", 0u32)?,
                width: get_or(d, "width", 0u32)?,
            })
            .with_metric(Metric::Gauge)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported matrix transform kind {other:?}"
            )));
        }
    };
    let tx = tx
        .with_mom(tx.mom.with_beta(def_mom))
        .with_decay(def_dec)
        .with_lr(def_lr)
        .with_tangent(def_mgs);
    tx.validate().map_err(PyValueError::new_err)
}

fn parse_matrix(
    dict: &Bound<'_, PyDict>,
    def_mom: f32,
    def_dec: f32,
    def_lr: f32,
    def_mgs: bool,
) -> PyResult<MatrixTx> {
    if dict.contains("spectral")? {
        check_dict(
            dict,
            &[
                "mom",
                "metric",
                "spectral",
                "ada_beta",
                "tangent_proj",
                "decay",
                "lr",
            ],
            "matrix",
        )?;
        let mom = match opt_dict(dict, "mom")? {
            Some(md) => parse_mom(&md)?,
            None => Mom::Ema { beta: def_mom },
        };
        let metric = match opt_dict(dict, "metric")? {
            Some(md) => parse_metric(&md)?,
            None => Metric::Identity,
        };
        let spectral = parse_spectral(&req_dict(dict, "spectral")?)?;
        let ada_beta: Option<f32> = get_or(dict, "ada_beta", None)?;
        let ada = match (spectral, ada_beta) {
            (
                Spectral::Spiked {
                    bulk: BulkKind::Cut,
                    ..
                },
                None,
            ) => Some(0.9),
            (_, v) => v,
        };
        let post = Post {
            ada_beta: ada,
            tangent_proj: get_or(dict, "tangent_proj", def_mgs)?,
            decay: get_or(dict, "decay", def_dec)?,
            lr: get_or(dict, "lr", def_lr)?,
        };
        return MatrixTx::new(mom, metric, spectral, post)
            .validate()
            .map_err(PyValueError::new_err);
    }
    let kind = req_str(dict, "kind")?;
    parse_legmat(&kind, dict, def_mom, def_dec, def_lr, def_mgs)
}

fn parse_embed(
    dict: &Bound<'_, PyDict>,
    def_lr: f32,
    def_dec: f32,
    def_mom: f32,
) -> PyResult<(EmbedTx, GroupCtrl)> {
    let kind = req_str(dict, "kind")?;
    let (tx, def_b) = match kind.as_str() {
        "adam" => {
            check_dict(dict, &["kind", "lr", "decay", "beta"], "embed(adam)")?;
            (EmbedTx::Adam, 0.8f32)
        }
        "col_gamma" | "col_scale" => {
            check_dict(
                dict,
                &["kind", "beta", "ridge", "lr", "decay"],
                "embed(col_gamma)",
            )?;
            let b = get_or(dict, "beta", 0.9f32)?;
            (
                EmbedTx::Polya {
                    beta: b,
                    ridge: get_or(dict, "ridge", 1.0e-2f32)?,
                },
                b,
            )
        }
        "row_polar" | "row_norm" => {
            check_dict(dict, &["kind", "lr", "decay", "beta"], "embed(row_polar)")?;
            (EmbedTx::RowPoly, def_mom)
        }
        "tied_lmo" | "tied_lmo" => {
            check_dict(
                dict,
                &["kind", "cap", "lr", "decay", "beta"],
                "embed(tied_lmo)",
            )?;
            (
                EmbedTx::TiedLmo {
                    cap: get_or(dict, "cap", 0.0f32)?,
                },
                0.9f32,
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported embed transform {other:?}; expected 'adam', 'col_gamma', 'row_polar', or 'tied_lmo'"
            )));
        }
    };
    let tx = tx.validate().map_err(PyValueError::new_err)?;
    let ctrl = GroupCtrl::new(
        get_or(dict, "lr", def_lr)?,
        get_or(dict, "decay", def_dec)?,
        get_or(dict, "beta", def_b)?,
    )
    .validate("embed")
    .map_err(PyValueError::new_err)?;
    Ok((tx, ctrl))
}

fn parse_norm(
    dict: &Bound<'_, PyDict>,
    def_lr: f32,
    def_mom: f32,
) -> PyResult<(NormTx, GroupCtrl)> {
    check_dict(dict, &["kind", "lr", "decay", "beta"], "norms")?;
    let kind = req_str(dict, "kind")?;
    let (tx, def_b) = match kind.as_str() {
        "adam" => (NormTx::Adam, 0.8f32),
        "gated_norm" | "gated" => (NormTx::Gated, 0.8f32),
        "vec_polar" | "vec_norm" => (NormTx::Pvec, def_mom),
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported norm transform {other:?}; expected 'adam', 'gated_norm', or 'vec_polar'"
            )));
        }
    };
    let ctrl = GroupCtrl::new(
        get_or(dict, "lr", def_lr)?,
        get_or(dict, "decay", 0.0f32)?,
        get_or(dict, "beta", def_b)?,
    )
    .validate("norms")
    .map_err(PyValueError::new_err)?;
    Ok((tx, ctrl))
}

fn parse_guard(dict: &Bound<'_, PyDict>, is_mhc: bool) -> PyResult<GuardCfg> {
    check_dict(dict, &["beta", "spike", "floor"], "guard")?;
    let def = if is_mhc {
        GuardCfg::mhc_default()
    } else {
        GuardCfg::dense_default()
    };
    GuardCfg {
        beta: get_or(dict, "beta", def.beta)?,
        spike: get_or(dict, "spike", def.spike)?,
        floor: get_or(dict, "floor", def.floor)?,
    }
    .validate()
    .map_err(PyValueError::new_err)
}

fn parse_prox(dict: &Bound<'_, PyDict>) -> PyResult<ProxPolicy> {
    check_dict(dict, &["kind", "gamma", "gp", "tau"], "prox")?;
    let kind_s = req_str(dict, "kind")?;
    ProxPolicy::parse(
        &kind_s,
        get_or(dict, "gamma", 1.0f32)?,
        get_or(dict, "gp", 4.0f32)?,
        get_or(dict, "tau", 0.15f32)?,
    )
    .map_err(PyValueError::new_err)
}

pub(super) fn parse_optplan(dict: &Bound<'_, PyDict>) -> PyResult<OptPlan> {
    check_dict(
        dict,
        &[
            "credit",
            "groups",
            "lr",
            "lr_embed",
            "momentum",
            "decay",
            "metric_gs",
            "guard",
            "prox",
        ],
        "opt_spec",
    )?;
    let credit = parse_credit(&req_dict(dict, "credit")?)?;
    let groups_d = req_dict(dict, "groups")?;
    check_dict(&groups_d, &["trunk", "experts", "embed", "norms"], "groups")?;
    let lr: f32 = get_or(dict, "lr", 0.0025f32)?;
    let lr_embed: f32 = get_or(dict, "lr_embed", 0.008f32)?;
    let momentum: f32 = get_or(dict, "momentum", 0.9f32)?;
    let decay: f32 = get_or(dict, "decay", 0.01f32)?;
    let metric_gs: bool = get_or(dict, "metric_gs", false)?;
    let trunk = parse_matrix(
        &req_dict(&groups_d, "trunk")?,
        momentum,
        decay,
        lr,
        metric_gs,
    )?;
    let experts = match opt_dict(&groups_d, "experts")? {
        Some(ed) => Some(parse_matrix(&ed, momentum, decay, lr, metric_gs)?),
        None => None,
    };
    let (embed, embed_ctrl) =
        parse_embed(&req_dict(&groups_d, "embed")?, lr_embed, decay, momentum)?;
    let (norms, norm_ctrl) = parse_norm(&req_dict(&groups_d, "norms")?, lr_embed, momentum)?;
    let mut plan = OptPlan::from_groups(
        credit,
        GroupTx {
            trunk,
            experts,
            embed,
            norms,
            embed_ctrl,
            norm_ctrl,
        },
    );
    if let Some(gd) = opt_dict(dict, "guard")? {
        plan = plan.with_guard(parse_guard(&gd, experts.is_some())?);
    }
    if let Some(pd) = opt_dict(dict, "prox")? {
        plan = plan.with_prox(parse_prox(&pd)?);
    }
    Ok(plan)
}

pub(super) fn extract_optplan(kw: Option<&Bound<'_, PyDict>>) -> PyResult<Option<OptPlan>> {
    let Some(dict) = kw else {
        return Ok(None);
    };
    let Some(item) = dict.get_item("opt_spec")? else {
        return Ok(None);
    };
    if item.is_none() {
        return Ok(None);
    }
    let spec_dict = item
        .cast_into::<PyDict>()
        .map_err(|_| PyTypeError::new_err("opt_spec must be a dict"))?;
    parse_optplan(&spec_dict).map(Some)
}

pub(super) fn parse_compile(
    kw: Option<&Bound<'_, PyDict>>,
    def_dtype: &str,
) -> PyResult<CompileArgs> {
    let gemm_dtype = parse::parse_dtype(&parse::kw_str(kw, "dtype", def_dtype)?)?;
    let dev = parse::parse_dev(&parse::kw_str(kw, "device", "auto")?)?;
    let recipe = parse::parse_recipe(&parse::kw_str(kw, "recipe", "fuse")?)?;
    let history = parse::kw_get::<Option<String>>(kw, "history_path", None)?
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let manifest = parse::kw_get::<Option<String>>(kw, "manifest_path", None)?
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    Ok(CompileArgs {
        compile: CompileCfg { gemm_dtype },
        dev,
        recipe,
        history,
        manifest,
    })
}
