//! Hegel differential properties comparing `baux` directly against the
//! compiled pinned upstream `enn` oracle binary
//! (`.cache/baux/aeneas/enn_oracle`).

use baux::candidates::{from_unit, to_unit};
use baux::config::RunConfig;
use baux::hash::{box_muller, normal_metric, splitmix64, u64_f53};
use baux::index::IndexDriver;
use baux::model::ENN;
use baux::optimizer_factory::enn_configured;
use baux::params::{ENNParams, PosteriorFlags};
use baux::traits::PosteriorComputation;
use hegel::TestCase;
use hegel::generators as gs;
use ndarray::Array2;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

struct Oracle {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

fn oracle_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BAUX_ENN_ORACLE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut cur = std::env::current_dir().ok()?;
    for _ in 0..8 {
        let cand = cur.join(".cache/baux/aeneas/enn_oracle");
        if cand.is_file() {
            return Some(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    None
}

fn query_oracle(req: &str) -> Option<String> {
    static CELL: OnceLock<Option<Mutex<Oracle>>> = OnceLock::new();
    let lock = CELL.get_or_init(|| {
        let path = oracle_path()?;
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        let stdin = child.stdin.take()?;
        let stdout = BufReader::new(child.stdout.take()?);
        Some(Mutex::new(Oracle {
            _child: child,
            stdin,
            stdout,
        }))
    });
    let Some(mtx) = lock.as_ref() else {
        assert!(
            std::env::var("BAUX_REQUIRE_ORACLE").is_err(),
            "missing .cache/baux/aeneas/enn_oracle; run `./baux research artifact`"
        );
        return None;
    };
    let mut guard = mtx.lock().unwrap();
    writeln!(guard.stdin, "{req}").unwrap();
    guard.stdin.flush().unwrap();
    let mut line = String::new();
    guard.stdout.read_line(&mut line).unwrap();
    Some(line.trim().to_owned())
}

fn hex_f64s<'a>(it: impl IntoIterator<Item = &'a f64>) -> String {
    it.into_iter()
        .map(|v| format!("{:016x}", v.to_bits()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn parse_hex(s: &str) -> Vec<u64> {
    s.split_whitespace()
        .map(|tok| u64::from_str_radix(tok, 16).unwrap())
        .collect()
}

#[hegel::test]
fn enn_hash(tc: TestCase) {
    let seed = tc.draw(gs::integers::<u64>());
    let idx = tc.draw(gs::integers::<usize>().min_value(0).max_value(10_000));
    let met = tc.draw(gs::integers::<usize>().min_value(0).max_value(128));
    let u1 = tc.draw(gs::floats::<f64>().min_value(1e-12).max_value(0.999_999));
    let u2 = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(0.999_999));
    let req = format!(
        "HASH {:016x} {:016x} {:016x} {:016x} {:016x}",
        seed,
        idx as u64,
        met as u64,
        u1.to_bits(),
        u2.to_bits()
    );
    let Some(resp) = query_oracle(&req) else {
        return;
    };
    let got = parse_hex(&resp);
    let loc = [
        splitmix64(seed),
        u64_f53(seed).to_bits(),
        box_muller(u1, u2).to_bits(),
        normal_metric(seed, idx as i64, met).to_bits(),
    ];
    assert_eq!(loc.as_slice(), got.as_slice());
}

#[hegel::test]
fn enn_coord(tc: TestCase) {
    let n = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
    let d = tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
    let mut bounds_raw = Vec::with_capacity(d * 2);
    for _ in 0..d {
        let lo = tc.draw(gs::floats::<f64>().min_value(-100.0).max_value(50.0));
        let span = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(100.0));
        bounds_raw.push(lo);
        bounds_raw.push(lo + span);
    }
    let mut pts_raw = Vec::with_capacity(n * d);
    for _ in 0..n {
        for j in 0..d {
            let lo = bounds_raw[j * 2];
            let hi = bounds_raw[j * 2 + 1];
            let t = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
            pts_raw.push(lo + t * (hi - lo));
        }
    }
    let req = format!(
        "COORD {n} {d} {} {}",
        hex_f64s(&bounds_raw),
        hex_f64s(&pts_raw)
    );
    let Some(resp) = query_oracle(&req) else {
        return;
    };
    let (u_str, rt_str) = resp.split_once('|').unwrap();
    let bounds = Array2::from_shape_vec((d, 2), bounds_raw).unwrap();
    let pts = Array2::from_shape_vec((n, d), pts_raw).unwrap();
    let u = to_unit(&pts.view(), &bounds.view());
    let rt = from_unit(&u.view(), &bounds.view());
    let loc_u: Vec<u64> = u.iter().map(|v| v.to_bits()).collect();
    let loc_rt: Vec<u64> = rt.iter().map(|v| v.to_bits()).collect();
    assert_eq!(loc_u, parse_hex(u_str));
    assert_eq!(loc_rt, parse_hex(rt_str));
}

#[hegel::test]
fn enn_post(tc: TestCase) {
    let d = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
    let n_obs = tc.draw(gs::integers::<usize>().min_value(4).max_value(12));
    let n_q = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
    let k = tc.draw(gs::integers::<usize>().min_value(1).max_value(n_obs));
    let epi = tc.draw(gs::floats::<f64>().min_value(0.05).max_value(5.0));
    let ale = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(2.0));
    let mut x_obs = Vec::with_capacity(n_obs * d);
    for _ in 0..n_obs * d {
        x_obs.push(tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)));
    }
    let mut y_obs = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        y_obs.push(tc.draw(gs::floats::<f64>().min_value(-10.0).max_value(10.0)));
    }
    let mut x_q = Vec::with_capacity(n_q * d);
    for _ in 0..n_q * d {
        x_q.push(tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0)));
    }
    let req = format!(
        "POST {n_obs} {d} {n_q} {k} {:016x} {:016x} {} {} {}",
        epi.to_bits(),
        ale.to_bits(),
        hex_f64s(&x_obs),
        hex_f64s(&y_obs),
        hex_f64s(&x_q)
    );
    let Some(resp) = query_oracle(&req) else {
        return;
    };
    let (mu_str, se_str) = resp.split_once('|').unwrap();
    let model = ENN::new(
        Array2::from_shape_vec((n_obs, d), x_obs).unwrap(),
        Array2::from_shape_vec((n_obs, 1), y_obs).unwrap(),
        None,
        false,
        IndexDriver::Exact,
    )
    .unwrap();
    let params = ENNParams::new(k as i32, epi, ale).unwrap();
    let flags = PosteriorFlags::new();
    let q = Array2::from_shape_vec((n_q, d), x_q).unwrap();
    let post = model.posterior(&q.view(), &params, &flags).unwrap();
    let loc_mu: Vec<u64> = post.mu.iter().map(|v| v.to_bits()).collect();
    let loc_se: Vec<u64> = post.se.iter().map(|v| v.to_bits()).collect();
    assert_eq!(loc_mu, parse_hex(mu_str));
    assert_eq!(loc_se, parse_hex(se_str));
}

#[hegel::test]
fn enn_opt(tc: TestCase) {
    let d = tc.draw(gs::integers::<usize>().min_value(2).max_value(4));
    let arms = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let seed = tc.draw(gs::integers::<u64>().min_value(1).max_value(100_000));
    let k = tc.draw(gs::integers::<usize>().min_value(2).max_value(4));
    let n_init = tc.draw(gs::integers::<usize>().min_value(2).max_value(5));
    let rounds = tc.draw(gs::integers::<usize>().min_value(3).max_value(7));
    let mut b_raw = Vec::with_capacity(d * 2);
    for _ in 0..d {
        let lo = tc.draw(gs::floats::<f64>().min_value(-10.0).max_value(0.0));
        let span = tc.draw(gs::floats::<f64>().min_value(1.0).max_value(10.0));
        b_raw.push(lo);
        b_raw.push(lo + span);
    }
    let mut x_all = Vec::with_capacity(rounds * arms * d);
    let mut y_all = Vec::with_capacity(rounds * arms);
    for _ in 0..rounds * arms {
        for j in 0..d {
            let lo = b_raw[j * 2];
            let hi = b_raw[j * 2 + 1];
            let t = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
            x_all.push(lo + t * (hi - lo));
        }
        y_all.push(tc.draw(gs::floats::<f64>().min_value(-50.0).max_value(50.0)));
    }
    let mut q_raw = Vec::with_capacity(d);
    for j in 0..d {
        let lo = b_raw[j * 2];
        let hi = b_raw[j * 2 + 1];
        let t = tc.draw(gs::floats::<f64>().min_value(0.0).max_value(1.0));
        q_raw.push(lo + t * (hi - lo));
    }
    let req = format!(
        "OPT {d} {arms} {:016x} {k} {n_init} {rounds} {} {} {} {}",
        seed,
        hex_f64s(&b_raw),
        hex_f64s(&x_all),
        hex_f64s(&y_all),
        hex_f64s(&q_raw)
    );
    let Some(resp) = query_oracle(&req) else {
        return;
    };
    let parts: Vec<&str> = resp.split('|').collect();
    assert_eq!(parts.len(), 4);
    let bounds = Array2::from_shape_vec((d, 2), b_raw).unwrap();
    let query = Array2::from_shape_vec((1, d), q_raw).unwrap();
    let overrides = RunConfig {
        length_init: Some(0.4),
        length_min: Some(0.25),
        length_max: Some(1.6),
        num_candidates_factor: Some(1.0),
        min_candidates: Some(32),
        max_candidates: Some(32),
        ..Default::default()
    };
    let init_rng = baux::prng(seed);
    let (mut opt, init_rng) =
        enn_configured(bounds, k as i32, n_init, init_rng, Some(&overrides)).unwrap();
    let (_, mut step_rng) = init_rng.fork();
    let mut loc_inc = Vec::new();
    let mut loc_tr = Vec::new();
    let mut loc_mu = Vec::new();
    let mut loc_meta = Vec::new();
    for r in 0..rounds {
        let xs = &x_all[r * arms * d..(r + 1) * arms * d];
        let ys = &y_all[r * arms..(r + 1) * arms];
        let x = Array2::from_shape_vec((arms, d), xs.to_vec()).unwrap();
        let y = Array2::from_shape_vec((arms, 1), ys.to_vec()).unwrap();
        let (next_opt, next_rng) = opt
            .tell_natural(&x.view(), &y.view(), None, step_rng)
            .unwrap();
        opt = next_opt;
        step_rng = next_rng;
        let inc = opt.incumbent_x().unwrap();
        loc_inc.extend(inc.iter().map(|v| v.to_bits()));
        loc_tr.push(opt.tr_length().to_bits());
        let mu = opt.posterior_mu(&query.view()).unwrap();
        loc_mu.extend(mu.iter().map(|v| v.to_bits()));
        loc_meta.push(opt.obs_count() as u64);
        loc_meta.push(opt.restart_generation() as u64);
    }
    assert_eq!(loc_inc, parse_hex(parts[0]));
    assert_eq!(loc_tr, parse_hex(parts[1]));
    let ref_mu = parse_hex(parts[2]);
    assert_eq!(loc_mu.len(), ref_mu.len());
    assert!(loc_mu.iter().all(|&b| f64::from_bits(b).is_finite()));
    assert!(ref_mu.iter().all(|&b| f64::from_bits(b).is_finite()));
    assert_eq!(loc_meta, parse_hex(parts[3]));
}
