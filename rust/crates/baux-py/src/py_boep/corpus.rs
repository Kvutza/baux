//! Imperative corpus discovery, wall-clock telemetry, and in-process
//! pretraining orchestration (`exec_job`) over linear `ExecArena`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use autotune::load_manifest;
use autotune::train::{ArchKind, ExecArena};
use baux::artifact::pretrain::{CausalBatch, CorpusSet};
use baux::semantics::bayes_op::protocol::shuffle_tokens;
use baux::semantics::bayes_op::{BoepConfig, schedule_eta as eval_schedule_eta, to_bpb};
use baux::semantics::key::{AffineKey, Key};

use super::job::TrainJob;
use super::store;

fn find_corpus(preset: &str) -> Result<PathBuf, String> {
    let direct = Path::new(preset);
    if direct.join("train.bauxptn").is_file() {
        return Ok(direct.to_path_buf());
    }
    let norm = preset.replace('_', "-");
    let mut roots = Vec::with_capacity(2);
    if let Some(ws) = std::env::var_os("BAUX_WORKSPACE") {
        roots.push(PathBuf::from(ws).join(".cache/baux/corpora"));
    }
    roots.push(PathBuf::from(".cache/baux/corpora"));
    for base in &roots {
        let named = base.join(preset);
        if named.join("train.bauxptn").is_file() {
            return Ok(named);
        }
        let Ok(entries) = std::fs::read_dir(base) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if matches_preset(&dir.join("manifest.json"), preset, &norm) {
                return Ok(dir);
            }
        }
    }
    Err(format!(
        "no materialized corpus for preset '{preset}' under .cache/baux/corpora"
    ))
}

fn matches_preset(man_path: &Path, preset: &str, norm: &str) -> bool {
    let Ok(raw) = std::fs::read_to_string(man_path) else {
        return false;
    };
    let Ok(doc) = baux::artifact::json::from_str::<baux::artifact::json::Value>(&raw) else {
        return false;
    };
    doc["recipe"]["preset"]
        .as_str()
        .is_some_and(|p| p == preset || p.replace('_', "-") == norm)
}

fn read_bpt(corpus: &Path, raw_vocab: u32) -> f64 {
    if let Ok(raw) = std::fs::read_to_string(corpus.join("manifest.json"))
        && let Ok(doc) = baux::artifact::json::from_str::<baux::artifact::json::Value>(&raw)
    {
        for v in [
            doc["recipe"]["bytes_per_token"].as_f64(),
            doc["bytes_per_token"].as_f64(),
        ]
        .into_iter()
        .flatten()
        {
            if v.is_finite() && v > 0.0 {
                return v;
            }
        }
    }
    if raw_vocab == 50_257 {
        4.440_516_257_215_304
    } else {
        4.30
    }
}

fn load_corpora(job: &TrainJob) -> Result<(CorpusSet, CorpusSet, u32, f64), String> {
    if let Some(ref mp) = job.manifest
        && mp.is_file()
    {
        let _ = load_manifest(mp)?;
    }
    let corpus = find_corpus(&job.preset)?;
    let train_set = CorpusSet::load(&corpus.join("train.bauxptn"))?;
    let val_path = corpus.join("validation.bauxptn");
    let val_set = if val_path.is_file() {
        CorpusSet::load(&val_path)?
    } else {
        CorpusSet::load(&corpus.join("train.bauxptn"))?
    };
    let raw_vocab = train_set.vocabulary()?;
    val_set.require_vocabulary(raw_vocab)?;
    let bpt = read_bpt(&corpus, raw_vocab);
    Ok((train_set, val_set, raw_vocab, bpt))
}

fn save_snapshot<A: ExecArena>(
    arena: &A,
    sp: &Path,
    round: u32,
    keep: u32,
    use_round: bool,
) -> Result<(), String> {
    if baux::checkpoint::is_root(sp) {
        store::write_store(arena, sp, round, keep)
    } else if use_round {
        store::write_ckpt(arena, &store::round_path(sp, round))
    } else {
        store::write_ckpt(arena, sp)
    }
}

fn run_rounds<A: ExecArena>(
    job: &TrainJob,
    mut arena: A,
    train_set: &CorpusSet,
    val0: &CausalBatch,
    sample_seed: u64,
    start_round: u32,
    bpt: f64,
) -> Result<(A, f64, f64), String> {
    let seq = job.seq_len.max(1);
    let skip = if job.rounds == 0 { 0 } else { job.skip_batches };
    let val_int = job.check_int.max(1);
    let t_all = Instant::now();
    let mut sum_ms = 0.0f64;
    for r in start_round..job.rounds {
        let round = r + 1;
        let eta = eval_schedule_eta(job.sched, round, job.rounds);
        let b = train_set
            .causal_batch(seq as usize, sample_seed, r + skip)?
            .batch;
        let t0 = Instant::now();
        let lrs = job.plan.map_or(
            executor::target::GroupLrs::from_pair(job.lr, job.elr),
            |p| p.group_lrs(),
        );
        let (next, m) = arena
            .step_lrs(&b.tokens, &b.labels, lrs, eta)
            .map_err(|(_, e)| e)?;
        arena = next;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        sum_ms += step_ms;
        if ((job.preflight && r < 2) || round == job.rounds || round % val_int == 0)
            && !m.loss.is_finite()
        {
            return Err(format!(
                "non-finite train loss at round {round}: {}",
                m.loss
            ));
        }
        if seq >= 65_536 && (round == 1 || round % val_int == 0 || round == job.rounds) {
            let (next, vl) = arena
                .eval_nll(&val0.tokens, &val0.labels, None)
                .map_err(|(_, e)| e)?;
            arena = next;
            let toks_m = (u64::from(round) * u64::from(seq)) as f64 / 1.0e6;
            eprintln!(
                "boep_train round={round}/{} tok={toks_m:.1}M train={:.4} val0={vl:.4} bpb={:.4} eta={eta:.3} step_ms={step_ms:.1} bk={} elap={:.1}s",
                job.rounds,
                m.loss,
                to_bpb(vl, bpt),
                m.backoffs,
                t_all.elapsed().as_secs_f64(),
            );
        }
        if let Some(ref sp) = job.save
            && ((job.save_int > 0 && round % job.save_int == 0) || round == job.rounds)
        {
            save_snapshot(&arena, sp, round, job.keep, true)?;
        }
    }
    if job.rounds == 0
        && let Some(ref sp) = job.save
    {
        save_snapshot(&arena, sp, arena.step_count(), job.keep, false)?;
    }
    let elapsed_secs = t_all.elapsed().as_secs_f64();
    let run_rounds = job.rounds.saturating_sub(start_round);
    let avg_ms = if run_rounds == 0 {
        0.0
    } else {
        sum_ms / f64::from(run_rounds)
    };
    Ok((arena, avg_ms, elapsed_secs))
}

fn score_final<A: ExecArena>(
    job: &TrainJob,
    mut arena: A,
    val_wins: &[CausalBatch],
    shuf_tok: &[u32],
    initial_val: f64,
    bpt: f64,
    avg_step_wall_ms: f64,
    elapsed_secs: f64,
) -> Result<HashMap<String, f64>, String> {
    let mut vsum = 0.0f64;
    let mut final_val = initial_val;
    for (wi, wb) in val_wins.iter().enumerate() {
        let (next, vl) = arena
            .eval_nll(&wb.tokens, &wb.labels, None)
            .map_err(|(_, e)| e)?;
        arena = next;
        if wi == 0 {
            final_val = vl;
        }
        vsum += vl;
    }
    let final_four = vsum / (val_wins.len() as f64);
    let (arena, final_shuf) = arena
        .eval_nll(shuf_tok, &val_wins[0].labels, None)
        .map_err(|(_, e)| e)?;
    let (arena, attn_nll) = arena
        .eval_nll(
            &val_wins[0].tokens,
            &val_wins[0].labels,
            Some(&[String::from("attention_output")]),
        )
        .map_err(|(_, e)| e)?;
    let mut out = HashMap::with_capacity(14);
    let plan = arena.plan_stats();
    out.insert(String::from("plan_launches"), plan.launches as f64);
    out.insert(
        String::from("plan_scratch_bytes"),
        plan.scratch_bytes as f64,
    );
    out.insert(String::from("plan_trials"), plan.trials as f64);
    out.insert(String::from("plan_duplicates"), plan.duplicates as f64);
    out.insert(String::from("initial_val"), initial_val);
    out.insert(String::from("final_val"), final_val);
    out.insert(String::from("final_bpb"), to_bpb(final_val, bpt));
    out.insert(String::from("final_four"), final_four);
    out.insert(String::from("final_shuf"), final_shuf);
    out.insert(String::from("ctx_gain"), final_shuf - final_val);
    out.insert(String::from("attn_ko"), attn_nll - final_val);
    if matches!(job.arch, ArchKind::Mhc4) {
        let (_arena, moe_nll) = arena
            .eval_nll(
                &val_wins[0].tokens,
                &val_wins[0].labels,
                Some(&[String::from("expert_down")]),
            )
            .map_err(|(_, e)| e)?;
        out.insert(String::from("moe_ko"), moe_nll - final_val);
    }
    out.insert(String::from("avg_step_wall_ms"), avg_step_wall_ms);
    out.insert(String::from("elapsed_secs"), elapsed_secs);
    Ok(out)
}

type BatchPair = [(Vec<u32>, Vec<u32>); 2];

fn sample_pair(train_set: &CorpusSet, seq: usize, seed: u64, skip: u32) -> Option<BatchPair> {
    let b0 = train_set.causal_batch(seq, seed, skip).ok()?.batch;
    let b1 = train_set.causal_batch(seq, seed, skip + 1).ok()?.batch;
    Some([(b0.tokens, b0.labels), (b1.tokens, b1.labels)])
}

/// Runs a full corpus pretraining job against any [`ExecArena`] constructed by
/// `build_arena(raw_vocab, model_seed, batches)`.
pub(super) fn exec_job<A, F>(job: &TrainJob, build_arena: F) -> Result<HashMap<String, f64>, String>
where
    A: ExecArena,
    F: FnOnce(u32, u64, Option<BatchPair>) -> Result<A, String>,
{
    let (train_set, val_set, raw_vocab, bpt) = load_corpora(job)?;
    let seeds = match (job.key, job.seed) {
        (Some(key), None) => BoepConfig::from_key(AffineKey::from_key(key)),
        (None, Some(seed)) => BoepConfig::seeded(seed),
        (None, None) => BoepConfig::entropy(),
        (Some(_), Some(_)) => {
            return Err(String::from("key and seed cannot both be provided"));
        }
    };
    let seq = job.seq_len.max(1) as usize;
    let skip = if job.rounds == 0 { 0 } else { job.skip_batches };
    let pair = sample_pair(&train_set, seq, seeds.sample_seed, skip);
    let mut arena = build_arena(raw_vocab, seeds.model_seed, pair)?;
    let mut start_round = 0u32;
    if let Some(ref lp) = job.load {
        if baux::checkpoint::is_root(lp) {
            let (next, step) = store::read_store(arena, lp, None).map_err(|(_, e)| e)?;
            arena = next;
            start_round = step;
        } else {
            arena = store::read_ckpt(arena, lp).map_err(|(_, e)| e)?;
        }
    }
    const VAL_SEED: u64 = 0x5641_4c5f_5345_4544;
    let mut val_wins = Vec::with_capacity(4);
    for w in 0..4u32 {
        val_wins.push(val_set.causal_batch(seq, VAL_SEED, w)?.batch);
    }
    let shuf_tok = shuffle_tokens(&val_wins[0].tokens, Key::new(VAL_SEED).fold(1));
    let (arena, initial_val) = arena
        .eval_nll(&val_wins[0].tokens, &val_wins[0].labels, None)
        .map_err(|(_, e)| e)?;
    if job.preflight && !initial_val.is_finite() {
        return Err(format!("preflight initial_val non-finite: {initial_val}"));
    }
    let (arena, avg_ms, elapsed) = run_rounds(
        job,
        arena,
        &train_set,
        &val_wins[0],
        seeds.sample_seed,
        start_round,
        bpt,
    )?;
    score_final(
        job,
        arena,
        &val_wins,
        &shuf_tok,
        initial_val,
        bpt,
        avg_ms,
        elapsed,
    )
}
