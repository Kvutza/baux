use std::collections::{HashMap, HashSet};
use std::time::Instant;

use ::belief::belief;
use ::krig::krig;
use ::ops::ops;
use ::tileir::tileir::{self, TileIrVersion};
use ::tiles::tile;
use ::uop::uop::{self, DType, KernelSpec, Pattern, TileSchedule};
use bayesop::lower::{MhcCfg, lower_mhc};
use bayesop::{HeadKind, ModelConfig, OptMode, PullMode, canonical_train};

use super::tileiras;
use crate::capture::CudaResult;

pub(super) fn swz_bgemm(def: TileSchedule) -> KernelSpec {
    let mut spec = ops::bgemm(
        false,
        false,
        false,
        TileSchedule {
            swizzle_log: 2,
            ..def
        },
    );
    spec.name = "bgemm_nn_swz";
    spec
}

pub(super) fn f16_bgemm(def: TileSchedule) -> KernelSpec {
    let mut spec = ops::bgemm(false, false, false, def);
    spec.name = "bgemm_nn_f16";
    for b in &mut spec.bufs {
        b.dtype = DType::F16;
    }
    spec
}

fn bf16_bufs(mut spec: KernelSpec, idxs: &[usize]) -> KernelSpec {
    for &i in idxs {
        spec.bufs[i].dtype = DType::Bf16;
    }
    spec
}

/// Flash backward and canvas kernels, matching `check_flash.rs` (F32 and
/// BF16 variants plus the `flash_lse_canvas` write buffer).
fn flash_specs(def: TileSchedule) -> Vec<KernelSpec> {
    let mut canvas = ops::flash_canvas(def);
    canvas.name = "flash_lse_canvas";
    canvas.bufs.push(uop::BufParam {
        name: "lse",
        dtype: DType::F32,
        shape: uop::Shape::Mat(uop::Dim::Var(0), uop::Dim::Var(1)),
        access: uop::Access::Write,
    });
    vec![
        ops::flash_canvas(def),
        canvas,
        ops::flash_lse(false, def),
        ops::flash_lse(true, def),
        bf16_bufs(ops::flash_lse(true, def), &[0, 1, 2, 3]),
        ops::flash_dot(),
        bf16_bufs(ops::flash_dot(), &[0, 1]),
        ops::flash_pull(false, def),
        ops::flash_pull(true, def),
        bf16_bufs(ops::flash_pull(true, def), &[0, 1, 2, 3, 5, 6, 7]),
        ops::canvas_pull(def),
    ]
}

fn audit_specs() -> Vec<KernelSpec> {
    let def = TileSchedule::default();
    let mut specs = vec![
        ops::axpby(),
        ops::polya_step(),
        ops::polya_gamma(),
        ops::polya_prec(),
        ops::gaussian_nll(),
        ops::pinball_loss(),
        ops::huber_loss(),
        ops::lse_max(),
        ops::lse_row(),
        ops::rms_norm(),
        ops::rms_tangent(),
        ops::axis_stats(),
        ops::lbl_accum(),
        ops::quantile_solve(),
        ops::quantile_pull(),
        ops::spd_tiny(def),
        ops::bgemm(false, false, false, def),
        ops::bgemm(false, true, false, def),
        ops::bgemm(true, false, false, def),
        ops::bgemm(true, true, false, def),
        ops::bgemm(true, false, true, def),
        ops::bgemm_half(false, false, false, def),
        ops::bgemm_half(false, true, false, def),
        ops::bgemm_half(true, false, false, def),
        ops::bgemm_bf16(false, false, false, def),
        ops::bgemm_bf16(false, true, false, def),
        ops::bgemm_bf16(true, false, false, def),
        ops::cast_f16(),
        ops::cast_bf16(),
        ops::ftu_tau(),
        swz_bgemm(def),
        f16_bgemm(def),
        ops::gemm_epilogue(def),
        ops::flash_attn(false, def),
        ops::flash_attn(true, def),
        ops::ragged_gemm(false, false, def),
        ops::sparse_attn(true, def),
        ops::sparse_lse(true, def),
        ops::sparse_pull(true, def),
        ops::sparse_bwd(true, def),
        ops::sparse_hbwd(true, def),
        ops::gqa_sum(),
    ];
    specs.extend(flash_specs(def));
    specs.extend(belief::canonical_belief());
    specs.extend(krig::canonical_krig());
    specs.extend(canonical_train());
    specs.extend(mhc_specs());
    specs
}

fn mhc_specs() -> Vec<KernelSpec> {
    let mut model = ModelConfig::slowrun_4k();
    model.layers = 2;
    model.d_model = 64;
    model.q_heads = 4;
    model.kv_heads = 2;
    model.head_dim = 16;
    model.ffn_width = 64;
    model.experts = 4;
    model.top_k = 2;
    model.context = 64;
    model.chunk_rows = 64;
    model.head = HeadKind::UniformNegs {
        vocab: 128,
        negs: 8,
    };
    let mut out = Vec::new();
    let mut seen: HashSet<(&'static str, String)> = HashSet::new();
    for mode in [
        OptMode::Polar,
        OptMode::HadamardPolar,
        OptMode::BlockPolar,
        OptMode::NystromLeft,
        OptMode::NystromPolar,
        OptMode::SpikedPolar,
        OptMode::SecantSpiked,
    ] {
        let is_kacz = matches!(mode, OptMode::SecantSpiked | OptMode::HadamardPolar);
        let cfg = MhcCfg {
            mode,
            pull: if is_kacz {
                PullMode::Kacz
            } else {
                PullMode::Backprop
            },
            metric_gs: is_kacz,
            tied_cap: if is_kacz { 3.0 } else { 0.0 },
            kacz_vel: if is_kacz { 0.25 } else { 0.0 },
            gemm_dtype: Some(DType::Bf16),
            ..MhcCfg::default()
        };
        if let Ok(mp) = lower_mhc(&model, cfg, TileSchedule::default()) {
            for (spec, _) in mp.specs {
                if seen.insert((spec.name, format!("{:?}", spec.bufs))) {
                    out.push(spec);
                }
            }
        }
    }
    let mut sm = model;
    sm.context = 64;
    sm.chunk_rows = 32;
    sm.head = HeadKind::ExactSoftmax { vocab: 128 };
    let scfg = MhcCfg {
        mode: OptMode::Polar,
        ada_ns: true,
        metric_gs: true,
        gemm_dtype: Some(DType::Bf16),
        ..MhcCfg::default()
    };
    if let Ok(mp) = lower_mhc(&sm, scfg, TileSchedule::default()) {
        for (spec, _) in mp.specs {
            if seen.insert((spec.name, format!("{:?}", spec.bufs))) {
                out.push(spec);
            }
        }
    }
    out
}

type AuditJob = (u32, TileIrVersion, &'static str, Vec<u8>);

fn parse_sms(args: &[String]) -> CudaResult<Vec<u32>> {
    let mut sms = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--sm" && i + 1 < args.len() {
            let sm: u32 = args[i + 1]
                .trim_start_matches("sm_")
                .parse()
                .map_err(|e| format!("invalid --sm {}: {e}", args[i + 1]))?;
            sms.push(sm);
            i += 2;
        } else {
            i += 1;
        }
    }
    if sms.is_empty() {
        sms.extend_from_slice(&[80, 90, 100]);
    }
    Ok(sms)
}

fn push_warm(sms: &[u32], avail: &[TileIrVersion], jobs: &mut Vec<AuditJob>) {
    let train_sched = TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    };
    let mut warm_specs = canonical_train();
    warm_specs.extend(mhc_specs());
    for &sm in sms {
        if sm < 90 {
            continue;
        }
        let Some(ver) = tileiras::pick_version(sm / 10, sm % 10, avail) else {
            continue;
        };
        for spec in &warm_specs {
            let mut ks = spec.clone();
            ks.schedule = train_sched;
            if let Ok(bc) = tileir::emit_bytecode(&ks, sm, ver) {
                jobs.push((sm, ver, ks.name, bc));
            }
            if matches!(
                ks.pattern,
                Pattern::Gemm { .. }
                    | Pattern::FlashAttn { .. }
                    | Pattern::SparseAttnPull { .. }
                    | Pattern::RaggedGemm { .. }
                    | Pattern::Map { .. }
            ) && let Ok(bc) = tileir::emit_aligned(&ks, sm, ver, 16)
            {
                jobs.push((sm, ver, ks.name, bc));
            }
        }
    }
}

/// Pre-warm the unified `TileGraph` kernels exactly as `check_tgraph` builds
/// them (Ada target, same sizes and env), so GPU parity hits the cache.
fn warm_graphs(sms: &[u32], avail: &[TileIrVersion], jobs: &mut Vec<AuditJob>) {
    let t = tile::TileTarget::ada();
    let cfg = tile::OptConfig::default();
    let mut gemm = tile::gemm_graph(t, 32, 32, 32, DType::F32, false, false);
    let mut polar = tile::polar_graph(t, 32, 2, DType::F32);
    let mut flash = tile::flash_graph(t, DType::F32, 32);
    let k = [("k", 32u32)];
    let kv = [("seq_kv", 32u32)];
    let graphs = [
        (&mut gemm, &k[..]),
        (&mut polar, &[][..]),
        (&mut flash, &kv[..]),
    ];
    for (g, env) in graphs {
        if tile::opt_graph(g, t, cfg).is_err() {
            continue;
        }
        for &sm in sms {
            let Some(ver) = tileiras::pick_version(sm / 10, sm % 10, avail) else {
                continue;
            };
            if let Ok(bc) = tileir::emit_tilegraph(g, t, sm, ver, env) {
                jobs.push((sm, ver, g.name, bc));
            }
        }
    }
}

/// CPU-only pure-Rust Tile IR bytecode assembly audit against NVIDIA's
/// `tileiras` (`baux-cuda tile-audit`).
pub fn run_audit(args: &[String]) -> CudaResult<()> {
    let sms = parse_sms(args)?;
    let bin = tileiras::find_tileiras();
    let avail = tileiras::probe_tileiras().ok_or_else(|| {
        format!(
            "tileiras not found at {} (requires CUDA 13.2/13.3+)",
            bin.display()
        )
    })?;
    let tags: Vec<&'static str> = avail.iter().map(|v| v.tag()).collect();
    println!(
        "tile-audit: tileiras={} versions=[{}] sms={sms:?}",
        bin.display(),
        tags.join(", ")
    );
    let started = Instant::now();
    let specs = audit_specs();
    let mut jobs: Vec<AuditJob> = Vec::new();
    for &sm in &sms {
        let ver = tileiras::pick_version(sm / 10, sm % 10, &avail)
            .ok_or_else(|| format!("no compatible Tile IR version for sm_{sm}"))?;
        for spec in &specs {
            let bc = tileir::emit_bytecode(spec, sm, ver)?;
            jobs.push((sm, ver, spec.name, bc));
        }
    }
    let audit_len = jobs.len();
    if tileiras::cache_dir().is_some() {
        push_warm(&sms, &avail, &mut jobs);
        warm_graphs(&sms, &avail, &mut jobs);
    }
    let batch: Vec<(u32, &[u8])> = jobs
        .iter()
        .map(|(sm, _, _, bc)| (*sm, bc.as_slice()))
        .collect();
    let (cubins, hits, misses) = tileiras::assemble_batch(&batch);
    let mut totals: HashMap<u32, (TileIrVersion, usize)> = HashMap::new();
    for ((sm, ver, name, _), res) in jobs[..audit_len].iter().zip(&cubins[..audit_len]) {
        let cubin = res.as_ref().map_err(Clone::clone)?;
        if !cubin.starts_with(&tileiras::ELF_MAGIC) {
            return Err(format!("sm_{sm} {name}: non-ELF cubin"));
        }
        totals
            .entry(*sm)
            .and_modify(|e| e.1 += cubin.len())
            .or_insert((*ver, cubin.len()));
    }
    for &sm in &sms {
        if let Some((ver, total_cubin)) = totals.get(&sm) {
            println!(
                "tile-audit: sm_{sm} ver={} kernels={} cubin_bytes={total_cubin} ok",
                ver.tag(),
                specs.len()
            );
        }
    }
    println!(
        "tile-audit: total={} hits={hits} misses={misses} elapsed_ms={}",
        jobs.len(),
        started.elapsed().as_millis()
    );
    Ok(())
}
