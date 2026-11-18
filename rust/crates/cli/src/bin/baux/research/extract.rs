use std::fs;
use std::path::Path;
use std::process::Command;

#[path = "extract_slice.rs"]
pub(crate) mod extract_slice;

use extract_slice::{
    compare_family, compare_translation, init_probe, local_slice, resolve_source, resolve_tools,
    short_revision, tree_digest, validate_llbc,
};
const FLOAT_ROOTS: [&str; 8] = [
    "crate::random::u64_f53",
    "crate::random::box_muller",
    "crate::random::from_unit",
    "crate::random::to_unit",
    "crate::float::bits::single_from",
    "crate::float::bits::single_bits",
    "crate::float::bits::double_from",
    "crate::float::bits::double_bits",
];
const LOCAL_ROOTS: [&str; 5] = [
    "crate::coordinate_flat::from_unit",
    "crate::coordinate_flat::to_unit",
    "crate::optimizer_dispatch::ask_gate",
    "crate::optimizer_dispatch::tell_gate",
    "crate::optimizer_dispatch::variance_gate",
];
const ACTION_ROOTS: [&str; 172] = [
    "crate::gaussian::normal_bounds",
    "crate::gaussian::mix32",
    "crate::gaussian::bits",
    "crate::hazard::conflict",
    "crate::hazard::flush",
    "crate::hazard::capacity",
    "crate::memory::view_bytes",
    "crate::memory::span_end",
    "crate::memory::overlaps",
    "crate::dispatch::tiles",
    "crate::dispatch::tile_start",
    "crate::dispatch::tile_len",
    "crate::optimizer::trust_region::controller::accept_bits",
    "crate::optimizer::trust_region::controller::accept_decision",
    "crate::optimizer::provenance::same_world",
    "crate::optimizer::provenance::exact_anchored",
    "crate::optimizer::param_tree::routed_count",
    "crate::optimizer::param_tree::total_count",
    "crate::optimizer::transaction::commit_round",
    "crate::float::single_lt",
    "crate::float::double_lt",
    "crate::random::sobol_base",
    "crate::random::sobol_seed",
    "crate::arena::ArenaPlan::total_peak",
    "crate::arena::BlockLayout::f16",
    "crate::arena::BlockLayout::f32",
    "crate::arena::BlockLayout::fp8",
    "crate::arena::BlockLayout::mx_fp4",
    "crate::arena::BlockLayout::nv_fp4",
    "crate::arena::BlockLayout::scale_bytes",
    "crate::autotune::HardwareCaps::cuda_device",
    "crate::autotune::HardwareProfile::is_cpu",
    "crate::autotune::HardwareProfile::is_cuda",
    "crate::autotune::HardwareProfile::tag",
    "crate::autotune::NeighborRoute::tag",
    "crate::autotune::OpFamily::tag",
    "crate::autotune::ShapeContext::bucket_key",
    "crate::autotune::gemm_smem",
    "crate::autotune::log_bucket",
    "crate::autotune::neighbor_valid",
    "crate::autotune::roofline::OpDtype::elem_bytes",
    "crate::autotune::roofline::OpDtype::peak_gflops",
    "crate::autotune::roofline::OpWorkload::gemm",
    "crate::autotune::roofline::OpWorkload::readout",
    "crate::autotune::roofline::occ_blocks",
    "crate::autotune::roofline::wave_count",
    "crate::compute::Program::inputs",
    "crate::compute::Program::outputs",
    "crate::context::Layout::kv_bytes",
    "crate::context::Layout::leaves",
    "crate::context::Layout::nodes",
    "crate::context::Layout::tree_bytes",
    "crate::context::Layout::work_bytes",
    "crate::cut::ArefRing::consumed",
    "crate::cut::ArefRing::depth",
    "crate::cut::ArefRing::get",
    "crate::cut::ArefRing::put",
    "crate::cut::ArefRing::slot",
    "crate::cut::ArefState::consumed",
    "crate::cut::ArefState::get",
    "crate::cut::ArefState::init",
    "crate::cut::ArefState::mutex",
    "crate::cut::ArefState::put",
    "crate::float::bits::double_abs",
    "crate::float::bits::double_neg",
    "crate::float::bits::exp_double",
    "crate::float::bits::exp_single",
    "crate::float::bits::frac_double",
    "crate::float::bits::frac_single",
    "crate::float::bits::sign_double",
    "crate::float::bits::sign_single",
    "crate::float::bits::single_abs",
    "crate::float::bits::single_neg",
    "crate::float::bits::to_double",
    "crate::float::double_eq",
    "crate::float::double_finite",
    "crate::float::double_ge",
    "crate::float::double_gt",
    "crate::float::double_inf",
    "crate::float::double_le",
    "crate::float::double_nan",
    "crate::float::double_order",
    "crate::float::double_total",
    "crate::float::double_zero",
    "crate::float::single_eq",
    "crate::float::single_finite",
    "crate::float::single_ge",
    "crate::float::single_gt",
    "crate::float::single_inf",
    "crate::float::single_le",
    "crate::float::single_nan",
    "crate::float::single_order",
    "crate::float::single_total",
    "crate::float::single_zero",
    "crate::ir::layout::Swizzle::bytes",
    "crate::ir::layout::planar_snake",
    "crate::ir::schedule::tile_target",
    "crate::ir::tile::TileTarget::blackwell",
    "crate::ir::tile::TileTarget::direct_mma",
    "crate::ir::tile::TileTarget::hopper",
    "crate::ir::tile::TileTarget::metal_apple",
    "crate::ir::tile::TileTarget::sram_limit",
    "crate::ir::uop::DType::bits",
    "crate::ir::uop::DType::bytes",
    "crate::ir::uop::DType::cuda",
    "crate::ir::uop::DType::hlo",
    "crate::ir::uop::DType::metal",
    "crate::ir::uop::DType::rust",
    "crate::ir::uop::TileSchedule::metal4_tops",
    "crate::ir::uop::TileSchedule::vectorized",
    "crate::ir::uop::TileSchedule::wide_map",
    "crate::ir::uop::TileSchedule::wide_row",
    "crate::ir::uop::buf",
    "crate::ir::uop::sp",
    "crate::kernel::Access::writes",
    "crate::kernel::Elem::bytes",
    "crate::kernel::Scale::inv",
    "crate::mhc4::layout::Mhc4Layout::byte_len",
    "crate::mhc4::layout::Mhc4Layout::slots",
    "crate::mhc4::sampling_bits",
    "crate::muon::Shape::chunks",
    "crate::muon::Shape::elements",
    "crate::muon::Shape::norm_groups",
    "crate::muon::Shape::tri_tiles",
    "crate::neighbor::Dissimilarity::code",
    "crate::neighbor::Dissimilarity::kind",
    "crate::neighbor::Dissimilarity::scale_k",
    "crate::neighbor::UncertaintyLaw::code",
    "crate::neighbor::UncertaintyLaw::from_code",
    "crate::neighbor::simd::MetricKind::code",
    "crate::neighbor::simd::MetricKind::from_code",
    "crate::neighbor::simd::MetricKind::from_metric",
    "crate::numerical::Kind::code",
    "crate::numerical::Outcome::label",
    "crate::optimizer::lean_kernels::cone_scratch",
    "crate::optimizer::lean_kernels::diaginv_scratch",
    "crate::optimizer::lean_kernels::kacz_scratch",
    "crate::optimizer::lean_kernels::kron_scratch",
    "crate::optimizer::lean_kernels::polya_scratch",
    "crate::optimizer::lean_kernels::precema_scratch",
    "crate::optimizer::portfolio::ticket::RegionTicket::from_parts",
    "crate::optimizer::portfolio::ticket::RegionTicket::sequence",
    "crate::optimizer::provenance::WorldId::key",
    "crate::optimizer::transaction::TellDecision::accepted",
    "crate::optimizer::transaction::TellDecision::retained",
    "crate::optimizer::trust_region::controller::RadiusAction::name",
    "crate::optimizer::trust_region::pool::PoolShape::arms",
    "crate::optimizer::trust_region::pool::PoolShape::checked",
    "crate::optimizer::trust_region::pool::PoolShape::count",
    "crate::optimizer::trust_region::pool::PoolShape::legacy",
    "crate::optimizer::trust_region::pool::PoolShape::seed",
    "crate::optimizer::trust_region::pool::arm_seed",
    "crate::optimizer::trust_region::pool::candidate_seed",
    "crate::optimizer::trust_region::pool::legacy_seed",
    "crate::optimizer::trust_region::pool::stream_word",
    "crate::pool::forced_dim",
    "crate::pool::sobol::base_dirs",
    "crate::pool::sobol::gray_code",
    "crate::pool::sobol::joe_kuo",
    "crate::pool::sobol::sobol_dirs",
    "crate::proposal::fp16_flags",
    "crate::random::domain_seed",
    "crate::random::splitmix64",
    "crate::random::stream_seed",
    "crate::recurrence::RecurrentCore::selective_fbt",
    "crate::shape::Mhc4Shape::coeffs",
    "crate::stiefel::Stiefel::cols",
    "crate::stiefel::Stiefel::count",
    "crate::stiefel::Stiefel::loadings",
    "crate::stiefel::Stiefel::projector",
    "crate::stiefel::Stiefel::rows",
    "crate::target::PersistentMap::total_bytes",
];

#[derive(Default)]
pub struct ExtractOpts<'a> {
    pub check: bool,
    pub probe: &'a [String],
    pub floats: bool,
    pub local: bool,
    pub production: bool,
    pub opaque: &'a [String],
    pub include: &'a [String],
}

impl ExtractOpts<'_> {
    pub(super) fn tracked_local(&self) -> bool {
        self.local && self.probe.is_empty()
    }

    pub(super) fn float_backend(&self) -> bool {
        self.floats || self.tracked_local() || self.production
    }

    pub(super) fn family(&self) -> &'static str {
        if self.tracked_local() {
            "LocalCoord"
        } else if self.floats {
            "Floating"
        } else {
            "Optimizer"
        }
    }

    pub(super) fn source_mode(&self) -> &'static str {
        if self.production {
            "local-production"
        } else if self.local {
            "local"
        } else {
            "semantics"
        }
    }
}

fn charon_cmd(
    charon: &Path,
    source: &Path,
    cache: &Path,
    llbc: &Path,
    opts: &ExtractOpts,
) -> Command {
    let mut lower = Command::new(charon);
    lower
        .current_dir(source)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env_remove("RUSTC")
        .args(["cargo", "--preset=aeneas"]);
    if opts.local && !opts.production {
        lower.args(["--sysroot", "default"]);
    }
    let dir = if opts.production {
        "local-production-target"
    } else if opts.local {
        "local-default-target"
    } else {
        "semantics-target"
    };
    lower.env("CARGO_TARGET_DIR", cache.join(dir));
    let actions: Vec<&str> = if opts.probe.is_empty() {
        if opts.tracked_local() {
            LOCAL_ROOTS.to_vec()
        } else if opts.floats {
            FLOAT_ROOTS.to_vec()
        } else {
            ACTION_ROOTS.to_vec()
        }
    } else {
        opts.probe.iter().map(String::as_str).collect()
    };
    for action in actions {
        lower.args(["--start-from", action]);
    }
    for pattern in opts.opaque {
        lower.args(["--opaque", pattern]);
    }
    for pattern in opts.include {
        lower.args(["--include", pattern]);
    }
    lower
        .arg("--dest-file")
        .arg(llbc)
        .args(["--", "--no-default-features"]);
    if opts.local && !opts.production {
        lower.args(["--features", "extraction"]);
    } else if opts.production {
        lower.args(["--locked", "--lib", "--features", "extraction"]);
    }
    // Semantics-slice extraction resolves its pinned deps online: the
    // buck-vendored crates never populate the cargo registry cache that
    // --offline resolution needs.
    lower
}

fn run_charon(
    lower: Command,
    source: &Path,
    llbc: &Path,
    probe_root: Option<&Path>,
    prod_digest: Option<&str>,
) -> Result<(), String> {
    let lowered = extraction_step(lower, probe_root, "charon").and_then(|()| {
        if let Some(initial) = prod_digest
            && tree_digest(&source.join("src"))? != initial
        {
            return Err("production optimizer source changed during extraction".into());
        }
        let bytes = fs::read(llbc).map_err(|error| error.to_string())?;
        if let Some(path) = probe_root {
            fs::write(
                path.join("llbc.sha256"),
                baux::artifact::blake3::sha256_hex(&bytes),
            )
            .map_err(|error| error.to_string())?;
        }
        validate_llbc(&bytes)
    });
    if let Err(error) = &lowered
        && let Some(path) = probe_root
    {
        fs::write(
            path.join("result.txt"),
            format!("Lowering rejected: {error}\n"),
        )
        .map_err(|e| e.to_string())?;
    }
    lowered
}

pub fn extract(root: &Path, opts: &ExtractOpts) -> Result<(), String> {
    let family = opts.family();
    let namespace = format!("BauxResearch.Generated.{family}");
    let relative = format!("BauxResearch/Generated/{family}");
    let (revs, aeneas, charon) = resolve_tools(root, opts)?;

    let cache = root.join(".cache/baux/aeneas");
    fs::create_dir_all(&cache)
        .map_err(|error| format!("cannot create {}: {error}", cache.display()))?;
    let slice_info = if opts.local && !opts.production {
        Some(local_slice(root, &cache)?)
    } else {
        None
    };
    let probe_root = init_probe(
        root,
        &cache,
        opts,
        &revs,
        (&aeneas, &charon),
        slice_info.as_ref(),
    )?;
    let llbc = probe_root
        .as_deref()
        .unwrap_or(&cache)
        .join(format!("{family}.llbc"));
    let source = resolve_source(root, opts, probe_root.as_deref(), slice_info.as_ref())?;
    let prod_digest = if opts.production {
        Some(tree_digest(&source.join("src"))?)
    } else {
        None
    };
    let lower = charon_cmd(&charon, &source, &cache, &llbc, opts);
    run_charon(
        lower,
        &source,
        &llbc,
        probe_root.as_deref(),
        prod_digest.as_deref(),
    )?;

    let lean_root = root.join("research/lean");
    let check_root = cache.join(format!("check-{}", std::process::id()));
    let destination = prepare_dest(
        &lean_root,
        &check_root,
        probe_root.as_deref(),
        opts.check,
        &revs.aeneas,
    )?;
    let translated = run_aeneas(
        root,
        &aeneas,
        &llbc,
        (&namespace, &relative),
        destination,
        probe_root.as_deref(),
    );
    finish_extract(
        opts,
        family,
        &relative,
        (&lean_root, &check_root),
        probe_root.as_deref(),
        &revs,
        translated,
    )
}

fn prepare_dest<'a>(
    lean_root: &'a Path,
    check_root: &'a Path,
    probe_root: Option<&'a Path>,
    check: bool,
    aeneas_rev: &str,
) -> Result<&'a Path, String> {
    if let Some(path) = probe_root {
        return Ok(path);
    }
    if check {
        if check_root.exists() {
            fs::remove_dir_all(check_root)
                .map_err(|error| format!("cannot clear {}: {error}", check_root.display()))?;
        }
        fs::create_dir_all(check_root)
            .map_err(|error| format!("cannot create {}: {error}", check_root.display()))?;
        return Ok(check_root);
    }
    sync_aeneas(lean_root, aeneas_rev)?;
    Ok(lean_root)
}

fn run_aeneas(
    root: &Path,
    aeneas: &Path,
    llbc: &Path,
    target: (&str, &str),
    destination: &Path,
    probe_root: Option<&Path>,
) -> Result<(), String> {
    let (namespace, relative) = target;
    let mut translate = Command::new(aeneas);
    translate
        .current_dir(root)
        .args(["-backend", "lean", "-namespace", namespace, "-dest"])
        .arg(destination)
        .args(["-subdir", relative, "-split-files"])
        .arg(llbc);
    extraction_step(translate, probe_root, "aeneas").and_then(|()| {
        let generated = destination.join(relative).join("Funs.lean");
        let text = fs::read_to_string(&generated).map_err(|error| error.to_string())?;
        if text.contains(&format!("{namespace}.FunsExternal")) {
            return Err(
                "Aeneas extraction requires unsupported external functions; their semantics and correspondence must be checked before accepting this translation"
                    .into(),
            );
        }
        Ok(())
    })
}

fn finish_extract(
    opts: &ExtractOpts,
    family: &str,
    relative: &str,
    roots: (&Path, &Path),
    probe_root: Option<&Path>,
    revs: &baux_tooling::extract_ext::ToolRevs,
    translated: Result<(), String>,
) -> Result<(), String> {
    let (lean_root, check_root) = roots;
    if let Some(path) = probe_root {
        let result = match &translated {
            Ok(()) => {
                "Translation produced; Lean elaboration and correspondence are not checked.\n"
                    .to_owned()
            }
            Err(error) => format!("Translation rejected: {error}\n"),
        };
        fs::write(path.join("result.txt"), result).map_err(|error| error.to_string())?;
        return translated;
    }
    let float_backend = opts.float_backend();
    if opts.check {
        let checked = translated.and_then(|()| {
            if float_backend {
                compare_family(lean_root, check_root, relative)
            } else {
                compare_translation(lean_root, check_root)
            }
        });
        let cleaned = fs::remove_dir_all(check_root)
            .map_err(|error| format!("cannot clear {}: {error}", check_root.display()));
        checked?;
        cleaned?;
        println!("baux: generated {family} semantics are current");
        return Ok(());
    }
    translated?;
    println!(
        "baux: extracted {family} with Aeneas {}{} and Charon {}",
        short_revision(&revs.aeneas),
        if float_backend {
            " + tracked float extension"
        } else {
            ""
        },
        short_revision(&revs.charon)
    );
    Ok(())
}

fn extraction_step(
    mut command: Command,
    evidence: Option<&Path>,
    stage: &str,
) -> Result<(), String> {
    let Some(evidence) = evidence else {
        return crate::execute(command);
    };
    fs::write(
        evidence.join(format!("{stage}.command.txt")),
        format!("{command:?}\n"),
    )
    .map_err(|error| error.to_string())?;
    let output = command.output().map_err(|error| {
        format!(
            "cannot run {stage}; probe evidence at {}: {error}",
            evidence.display()
        )
    })?;
    fs::write(evidence.join(format!("{stage}.stdout.log")), &output.stdout)
        .map_err(|error| error.to_string())?;
    fs::write(evidence.join(format!("{stage}.stderr.log")), &output.stderr)
        .map_err(|error| error.to_string())?;
    fs::write(
        evidence.join(format!("{stage}.status.txt")),
        format!("{}\n", output.status),
    )
    .map_err(|error| error.to_string())?;
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{stage} failed ({}); inspect {}",
            output.status,
            evidence.display()
        ))
    }
}

fn sync_aeneas(lean_root: &Path, aeneas_rev: &str) -> Result<(), String> {
    let manifest = lean_root.join("lake-manifest.json");
    let current = fs::read_to_string(&manifest).unwrap_or_default();
    if current.contains("\"name\": \"aeneas\"") && current.contains(aeneas_rev) {
        return Ok(());
    }
    let mut update = Command::new("lake");
    update
        .current_dir(lean_root)
        .env("MATHLIB_NO_CACHE_ON_UPDATE", "1")
        .args(["update", "aeneas"]);
    crate::execute(update)
}
