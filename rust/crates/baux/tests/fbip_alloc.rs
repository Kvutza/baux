//! Isolated heap-allocation and independent-oracle verification for FBIP
//! transitions in `baux`.
//!
//! Runs in its own single-threaded test binary (`RUST_TEST_THREADS=1` in
//! `rust/crates/baux/BUCK`) with a single `#[test]` entry point so no
//! background test-harness threads allocate while the `#[global_allocator]`
//! counters are armed.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use baux::backend::{EnnBackend, EnnStorage};
use baux::config::{OptimizerConfig, SurrogateConfig};
use baux::hash::Prng;
use baux::index::IndexDriver;
use baux::model::ENN;
use baux::morbo::{MorboTRSettings, Rescalarize};
use baux::optimizer::{BayesOptimizer, PosteriorStore, Strategy};
use baux::scratch::ImLog;
use baux::surrogate::{ENNSurrogateConfig, KrigConfig, SignedCoresetConfig};
use baux::trust_region::{TRLengthConfig, TrustRegionConfig};
use ndarray::{Array1, Array2, array};

struct AllocCounter;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static DEALLOCS: AtomicUsize = AtomicUsize::new(0);
static REALLOCS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: AllocCounter = AllocCounter;

// SAFETY: Delegates directly to `std::alloc::System` while recording relaxed
// atomic allocation counts and byte totals when armed on the single test
// thread.
unsafe impl GlobalAlloc for AllocCounter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::alloc` with identical `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ACTIVE.load(Ordering::Relaxed) {
            DEALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::dealloc` with identical args.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            REALLOCS.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Forwarded directly to `System::realloc` with identical args.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AllocStats {
    allocs: usize,
    deallocs: usize,
    reallocs: usize,
    bytes: usize,
}

fn measure<T, F: FnOnce() -> T>(f: F) -> (T, AllocStats) {
    ALLOCS.store(0, Ordering::SeqCst);
    DEALLOCS.store(0, Ordering::SeqCst);
    REALLOCS.store(0, Ordering::SeqCst);
    BYTES.store(0, Ordering::SeqCst);
    ACTIVE.store(true, Ordering::SeqCst);
    let out = f();
    ACTIVE.store(false, Ordering::SeqCst);
    let stats = AllocStats {
        allocs: ALLOCS.load(Ordering::SeqCst),
        deallocs: DEALLOCS.load(Ordering::SeqCst),
        reallocs: REALLOCS.load(Ordering::SeqCst),
        bytes: BYTES.load(Ordering::SeqCst),
    };
    (out, stats)
}

fn oracle_scatter(buf: &[f32], edits: &[(usize, f32)]) -> Vec<f32> {
    (0..buf.len())
        .map(|i| {
            edits
                .iter()
                .rev()
                .find(|&&(idx, _)| idx == i)
                .map_or(buf[i], |&(_, v)| v)
        })
        .collect()
}

fn update_vec(mut buf: Vec<f32>, edits: &[(usize, f32)]) -> Vec<f32> {
    for &(idx, val) in edits {
        if let Some(slot) = buf.get_mut(idx) {
            *slot = val;
        }
    }
    buf
}

fn update_arc(mut buf: Arc<Vec<f32>>, edits: &[(usize, f32)]) -> Arc<Vec<f32>> {
    if !edits.iter().any(|&(idx, _)| idx < buf.len()) {
        return buf;
    }
    let slice = Arc::make_mut(&mut buf);
    for &(idx, val) in edits {
        if let Some(slot) = slice.get_mut(idx) {
            *slot = val;
        }
    }
    buf
}

fn check_scatter() {
    let n = 4_096usize;
    let init: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let edits_a = [(0usize, -1.0f32), (17, 42.5), (17, 99.0), (n + 5, 7.0)];
    let edits_b = [(1024usize, 3.5f32), (4095, -8.25)];
    let oob_only = [(n, 1.0f32), (n + 99, 2.0)];

    // Unique owned Vec: 0 allocs, 0 deallocs, 0 bytes.
    let owned = init.clone();
    let (v1, s_vec) = measure(|| update_vec(owned, &edits_a));
    assert_eq!(
        s_vec,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(v1, oracle_scatter(&init, &edits_a));

    // Shared Arc: no-op edits must return early before Arc::make_mut.
    let shared = Arc::new(init.clone());
    let snap = Arc::clone(&shared);
    let (shared, s_empty) = measure(|| update_arc(shared, &[]));
    assert_eq!(s_empty.allocs, 0);
    assert_eq!(s_empty.bytes, 0);
    assert!(Arc::ptr_eq(&shared, &snap));

    let (shared, s_oob) = measure(|| update_arc(shared, &oob_only));
    assert_eq!(s_oob.allocs, 0);
    assert_eq!(s_oob.bytes, 0);
    assert!(Arc::ptr_eq(&shared, &snap));

    // First real write while snap is alive: exact CoW clone (1 Arc + 1 Vec).
    let (shared, s_cow) = measure(|| update_arc(shared, &edits_a));
    assert_eq!(s_cow.allocs, 2);
    assert_eq!(s_cow.deallocs, 0);
    assert_eq!(s_cow.reallocs, 0);
    assert!(s_cow.bytes >= n * std::mem::size_of::<f32>());
    assert!(s_cow.bytes <= n * std::mem::size_of::<f32>() + 128);
    assert_eq!(*snap, init);
    assert_eq!(*shared, oracle_scatter(&init, &edits_a));

    // Second write after detaching: unique again -> 0 allocs, 0 bytes.
    let expected_b = oracle_scatter(&shared, &edits_b);
    let (shared, s_after) = measure(|| update_arc(shared, &edits_b));
    assert_eq!(
        s_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(*shared, expected_b);
    assert_eq!(*snap, init);
    eprintln!(
        "[fbip] scatter: vec={s_vec:?} empty={s_empty:?} oob={s_oob:?} cow={s_cow:?} after={s_after:?}"
    );
}

fn check_imlog() {
    let (empty, s_empty_ctor) = measure(ImLog::empty);
    assert_eq!(
        s_empty_ctor,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert!(empty.is_empty());

    let mut log = ImLog::with_cols(8);
    let init_ptr = log.tail_ptr();
    let mut oracle: Vec<[f64; 8]> = Vec::new();
    let batches: Vec<Array2<f64>> = (0..10)
        .map(|b| Array2::from_shape_fn((4, 8), |(r, c)| (b * 4 + r) as f64 + c as f64 * 0.01))
        .collect();
    for batch in &batches {
        for r in 0..batch.nrows() {
            let mut row = [0.0; 8];
            for c in 0..8 {
                row[c] = batch[[r, c]];
            }
            oracle.push(row);
        }
    }

    // Unique push_rows within pre-reserved 256-row tail: 0 allocs, 0 bytes.
    let (log_out, s_unique) = measure(|| {
        let mut cur = log;
        for batch in &batches {
            cur = cur.push_rows(&batch.view()).unwrap();
        }
        cur
    });
    log = log_out;
    assert_eq!(
        s_unique,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(log.tail_ptr(), init_ptr);
    assert_eq!(log.nrows(), oracle.len());
    for (i, expected) in oracle.iter().enumerate() {
        assert_eq!(log.row_slice(i), expected.as_slice());
    }

    // Shared snapshot: zero-row batch must do 0 allocs and keep Arc sharing.
    let snap = log.clone();
    let zero_batch = Array2::<f64>::zeros((0, 8));
    let (log, s_zero) = measure(|| log.push_rows(&zero_batch.view()).unwrap());
    assert_eq!(s_zero.allocs, 0);
    assert_eq!(s_zero.bytes, 0);
    assert!(log.shares_storage(&snap));

    // Shared snapshot: non-empty batch CoW-clones only the active tail.
    let extra_a = Array2::from_shape_fn((4, 8), |(r, c)| (100 + r) as f64 + c as f64 * 0.01);
    let extra_b = Array2::from_shape_fn((4, 8), |(r, c)| (200 + r) as f64 + c as f64 * 0.01);
    let (log, s_cow) = measure(|| log.push_rows(&extra_a.view()).unwrap());
    assert!(s_cow.allocs > 0);
    assert_eq!(snap.nrows(), 40);
    assert_eq!(log.nrows(), 44);
    for (i, expected) in oracle.iter().enumerate() {
        assert_eq!(snap.row_slice(i), expected.as_slice());
        assert_eq!(log.row_slice(i), expected.as_slice());
    }

    // Detached again: second non-empty batch is 0 allocs, 0 bytes.
    let (mut log, s_after) = measure(|| log.push_rows(&extra_b.view()).unwrap());
    assert_eq!(
        s_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(log.nrows(), 48);

    // Cross 256-row slab boundary and verify sealed slab pointer sharing across
    // forks.
    let fill = Array2::from_shape_fn((252, 8), |(r, c)| (300 + r) as f64 + c as f64 * 0.01);
    log = log.push_rows(&fill.view()).unwrap();
    assert_eq!(log.nrows(), 300);
    assert_eq!(log.num_slabs(), 1);
    let slab_snap = log.clone();
    let tail_add = Array2::from_shape_fn((4, 8), |(r, c)| (900 + r) as f64 + c as f64 * 0.01);
    let (log, s_slab_cow) = measure(|| log.push_rows(&tail_add.view()).unwrap());
    assert!(log.shares_slabs(&slab_snap));
    assert_eq!(slab_snap.nrows(), 300);
    assert_eq!(log.nrows(), 304);
    eprintln!(
        "[fbip] imlog: empty={s_empty_ctor:?} unique_40rows={s_unique:?} zero_shared={s_zero:?} cow={s_cow:?} after={s_after:?} slab_cow={s_slab_cow:?}"
    );
}

fn check_regions() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];

    // 1. TuRBO region transitions on BayesOptimizer.
    let turbo_cfg = OptimizerConfig {
        surrogate: SurrogateConfig::None,
        trust_region: TrustRegionConfig::Turbo(TRLengthConfig::default()),
        ..Default::default()
    };
    let (mut opt, _rng) = BayesOptimizer::new_strategy(
        bounds.clone(),
        turbo_cfg,
        Strategy::turbo(),
        Prng::from_seed(7),
    )
    .unwrap();
    let y_batch = array![[1.5], [2.25]];
    let y_inc = array![2.25];

    let (opt_out, s_turbo) = measure(|| {
        let o = opt
            .update_regions(|r| r.set_arms(4))
            .update_regions(|r| r.set_obs(10))
            .map_regions(|r| r.update_batch(&y_batch.view(), &y_inc.view(), 12))
            .unwrap()
            .update_regions(|r| r.seed_baseline(5.0, 12));
        o
    });
    opt = opt_out;
    assert_eq!(
        s_turbo,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(opt.trust_region().turbo_obs(), 12);

    let snap = opt.clone();
    let (opt, s_turbo_cow) = measure(|| opt.update_regions(|r| r.seed_baseline(9.0, 20)));
    assert_eq!(s_turbo_cow.allocs, 1);
    assert_eq!(s_turbo_cow.deallocs, 0);
    assert_eq!(snap.trust_region().turbo_obs(), 12);
    assert_eq!(opt.trust_region().turbo_obs(), 20);

    let (_opt, s_turbo_after) = measure(|| opt.update_regions(|r| r.set_arms(8)));
    assert_eq!(
        s_turbo_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );

    // 2. MORBO region transitions (unboxed MorboTrustRegion + Arc::make_mut
    //    weights/ranges).
    let morbo_cfg = OptimizerConfig {
        surrogate: SurrogateConfig::None,
        trust_region: TrustRegionConfig::Morbo(MorboTRSettings {
            num_metrics: 3,
            alpha: 0.05,
            length: TRLengthConfig::default(),
            rescalarize: Rescalarize::OnPropose,
            noise_aware: false,
        }),
        ..Default::default()
    };
    let (mut mopt, mut mrng) =
        BayesOptimizer::new_strategy(bounds, morbo_cfg, Strategy::turbo(), Prng::from_seed(19))
            .unwrap();
    let y0 = array![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]];
    let inc0 = array![0.4, 0.5, 0.6];
    mopt = mopt
        .map_regions(|r| r.morbo_only(&y0.view()))
        .unwrap()
        .map_regions(|r| r.update_morbo(&inc0.view(), 2))
        .unwrap();

    // Steady-state unique Morbo chain: 0 Arc allocs, 0 Box allocs, 0 weight/range
    // allocs!
    let y1 = array![[0.2, 0.8, 0.1], [0.9, 0.4, 0.7]];
    let inc1 = array![0.9, 0.8, 0.7];
    let ((mopt_out, mrng_out), s_morbo) = measure(|| {
        let mut o = mopt
            .update_regions(|r| r.set_arms(4))
            .map_regions(|r| r.morbo_only(&y1.view()))
            .unwrap()
            .map_regions(|r| r.update_morbo(&inc1.view(), 4))
            .unwrap();
        let (next_o, r_out) = {
            let mut next_rng = None;
            let mut changed = false;
            o = o.update_regions(|r| {
                let (r, c, nr) = r.resample_propose(mrng);
                changed = c;
                next_rng = Some(nr);
                r
            });
            assert!(changed);
            (o, next_rng.unwrap())
        };
        let next_o = next_o.map_regions(|r| r.rescale_morbo(4, None)).unwrap();
        (next_o, r_out)
    });
    mopt = mopt_out;
    mrng = mrng_out;
    assert_eq!(
        s_morbo,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );

    // Shared MORBO snapshot: weights CoW-clone cleanly while snapshot preserves
    // exact weights.
    let msnap = mopt.clone();
    let snap_weights = msnap.trust_region().morbo().unwrap().weights().to_owned();
    let ((mopt, mrng), s_morbo_cow) = measure(|| {
        let mut next_rng = None;
        let o = mopt.update_regions(|r| {
            let (r, c, nr) = r.resample_propose(mrng);
            assert!(c);
            next_rng = Some(nr);
            r
        });
        (o, next_rng.unwrap())
    });
    assert!(s_morbo_cow.allocs > 0);
    assert_eq!(
        msnap.trust_region().morbo().unwrap().weights(),
        &snap_weights
    );
    assert_ne!(
        mopt.trust_region().morbo().unwrap().weights(),
        &snap_weights
    );

    // Detached again: next resample_propose is 0 allocs, 0 bytes.
    let ((_mopt, _mrng), s_morbo_after) = measure(|| {
        let mut next_rng = None;
        let o = mopt.update_regions(|r| {
            let (r, c, nr) = r.resample_propose(mrng);
            assert!(c);
            next_rng = Some(nr);
            r
        });
        (o, next_rng.unwrap())
    });
    assert_eq!(
        s_morbo_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    eprintln!(
        "[fbip] regions: turbo={s_turbo:?} turbo_cow={s_turbo_cow:?} turbo_after={s_turbo_after:?} morbo={s_morbo:?} morbo_cow={s_morbo_cow:?} morbo_after={s_morbo_after:?}"
    );
}

fn check_surrogates() {
    // 1. KrigSurrogate in PosteriorStore (auto_tune = false): 0 allocs on
    //    steady-state unique append.
    let krig_cfg = KrigConfig {
        auto_tune: false,
        ..KrigConfig::default()
    };
    let mut store = PosteriorStore::new(&SurrogateConfig::Krig(krig_cfg), None);
    let x_init = Array2::from_shape_fn((16, 4), |(r, c)| (r as f64 + 0.1 * c as f64) * 0.05);
    let y_init = Array2::from_shape_fn((16, 1), |(r, _)| (r as f64 * 0.2).sin());
    let (s0, rng) = store
        .append(&x_init.view(), &y_init.view(), None, Prng::from_seed(3))
        .unwrap();
    // Append one extra row to ensure Vec doubling leaves spare capacity > 1 row.
    let x_warm = array![[0.81, 0.82, 0.83, 0.84]];
    let y_warm = array![[0.5]];
    let (s1, rng) = s0
        .append(&x_warm.view(), &y_warm.view(), None, rng)
        .unwrap();
    store = s1;

    let x_step = array![[0.91, 0.92, 0.93, 0.94]];
    let y_step = array![[0.75]];
    let ((store, rng), s_krig_unique) = measure(|| {
        store
            .append(&x_step.view(), &y_step.view(), None, rng)
            .unwrap()
    });
    assert_eq!(
        s_krig_unique,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(store.obs_count(), 18);

    // Invalid-shape append on KrigSurrogate fails cleanly without partial mutation.
    let bad_x = array![[0.1, 0.2]];
    assert!(
        store
            .clone()
            .append(&bad_x.view(), &y_step.view(), None, Prng::from_seed(9))
            .is_err()
    );
    assert_eq!(store.obs_count(), 18);

    // Shared snapshot retains identical predictions across append.
    let q = array![[0.25, 0.30, 0.35, 0.40]];
    let snap = store.clone();
    let pred_before = snap.surrogate().unwrap().predict(&q.view()).unwrap();
    let x_step2 = array![[0.11, 0.12, 0.13, 0.14]];
    let y_step2 = array![[-0.4]];
    let ((store, _rng), s_krig_cow) = measure(|| {
        store
            .append(&x_step2.view(), &y_step2.view(), None, rng)
            .unwrap()
    });
    assert!(s_krig_cow.allocs > 0);
    assert_eq!(snap.obs_count(), 18);
    assert_eq!(store.obs_count(), 19);
    let pred_snap = snap.surrogate().unwrap().predict(&q.view()).unwrap();
    assert_eq!(pred_snap.mu, pred_before.mu);
    assert_eq!(pred_snap.se, pred_before.se);

    // 2. SignedCoresetSurrogate in PosteriorStore: ImLog slab sharing + zero
    //    per-row predict copy.
    let cs_cfg = SignedCoresetConfig {
        coreset_size: 8,
        lambda: 0.25,
        lengthscale: 0.5,
        noise_eta: 0.05,
        initial_radius: 2.0,
    };
    let mut cs_store = PosteriorStore::new(&SurrogateConfig::SignedCoreset(cs_cfg), None);
    let x_big = Array2::from_shape_fn((260, 4), |(r, c)| ((r * 7 + c * 3) % 97) as f64 * 0.01);
    let y_big = Array2::from_shape_fn((260, 1), |(r, _)| (r as f64 * 0.03).cos());
    let (cs_store_out, cs_rng) = cs_store
        .append(&x_big.view(), &y_big.view(), None, Prng::from_seed(5))
        .unwrap();
    cs_store = cs_store_out;
    assert_eq!(cs_store.obs_count(), 260);

    let cs_snap = cs_store.clone();
    let x_one = array![[0.42, 0.43, 0.44, 0.45]];
    let y_one = array![[0.33]];
    let (cs_store, _cs_rng) = cs_store
        .append(&x_one.view(), &y_one.view(), None, cs_rng)
        .unwrap();
    assert!(cs_store.shares_slabs(&cs_snap));
    assert_eq!(cs_snap.obs_count(), 260);
    assert_eq!(cs_store.obs_count(), 261);
    let bad_cs_x = array![[0.1, 0.2]];
    assert!(
        cs_store
            .clone()
            .append(&bad_cs_x.view(), &y_one.view(), None, Prng::from_seed(11))
            .is_err()
    );
    assert_eq!(cs_store.obs_count(), 261);
    for i in [0usize, 127, 255, 259] {
        let expected_x = x_big.row(i);
        assert_eq!(
            cs_snap.x_slice(i).unwrap().as_ref(),
            expected_x.as_slice().unwrap()
        );
        assert_eq!(
            cs_store.x_slice(i).unwrap().as_ref(),
            expected_x.as_slice().unwrap()
        );
    }

    // Contiguous 16-row predict allocates only the 2 output matrices (mu, se).
    let q16 = Array2::from_shape_fn((16, 4), |(r, c)| (r as f64 + c as f64) * 0.02);
    let (pred16, s_cs_pred) =
        measure(|| cs_store.surrogate().unwrap().predict(&q16.view()).unwrap());
    assert_eq!(pred16.mu.dim(), (16, 1));
    assert_eq!(s_cs_pred.allocs, 2);
    assert_eq!(s_cs_pred.bytes, 2 * 16 * std::mem::size_of::<f64>());
    eprintln!(
        "[fbip] surrogates: krig_unique={s_krig_unique:?} krig_cow={s_krig_cow:?} coreset_pred16={s_cs_pred:?}"
    );
}

fn check_enn() {
    let mut backend =
        EnnBackend::new_empty(4, 1, IndexDriver::Exact, EnnStorage::InMemory, None, None).unwrap();
    let batches: Vec<(Array2<f64>, Array2<f64>)> = (0..10)
        .map(|b| {
            let x =
                Array2::from_shape_fn((4, 4), |(r, c)| (b * 4 + r) as f64 * 0.1 + c as f64 * 0.01);
            let y = Array2::from_shape_fn((4, 1), |(r, _)| (b * 4 + r) as f64);
            (x, y)
        })
        .collect();
    let init_x_ptr = backend.memory_logs().unwrap().0.tail_ptr();

    // Unique exact-index InMemoryEnnBackend appends: sole-owner ImLog -> 0 allocs,
    // 0 bytes!
    let (backend_out, s_enn_unique) = measure(|| {
        let mut cur = backend;
        for (x, y) in &batches {
            cur = cur.append_rows(&x.view(), &y.view(), None).unwrap();
        }
        cur
    });
    backend = backend_out;
    assert_eq!(
        s_enn_unique,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(backend.memory_logs().unwrap().0.tail_ptr(), init_x_ptr);
    assert_eq!(backend.len(), 40);

    // Already-synced ensure_sync on shared backend: 0 allocs, no CoW.
    let ones = Array1::ones(4);
    let snap = backend.clone();
    let (backend, s_noop_sync) = measure(|| backend.ensure_sync(false, &ones).unwrap());
    assert_eq!(
        s_noop_sync,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );

    // Shared append CoW-detaches while preserving snapshot rows & nearest
    // neighbors.
    let extra_x = array![[10.0, 10.0, 10.0, 10.0]];
    let extra_y = array![[999.0]];
    let (backend, s_enn_cow) = measure(|| {
        backend
            .append_rows(&extra_x.view(), &extra_y.view(), None)
            .unwrap()
    });
    assert!(s_enn_cow.allocs > 0);
    assert_eq!(snap.len(), 40);
    assert_eq!(backend.len(), 41);

    // Independent nearest-neighbor oracle check on both snapshot and mutated
    // branch.
    let query = array![[10.0, 10.0, 10.0, 10.0]];
    let (_, idx_snap) = snap.search(&query.view(), 1, false).unwrap();
    let (_, idx_new) = backend.search(&query.view(), 1, false).unwrap();
    assert_eq!(idx_snap[[0, 0]], 39);
    assert_eq!(idx_new[[0, 0]], 40);

    // Detached again: next append is 0 allocs, 0 bytes!
    let extra_x2 = array![[20.0, 20.0, 20.0, 20.0]];
    let extra_y2 = array![[1000.0]];
    let (backend, s_enn_after) = measure(|| {
        backend
            .append_rows(&extra_x2.view(), &extra_y2.view(), None)
            .unwrap()
    });
    assert_eq!(
        s_enn_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(backend.len(), 42);
    eprintln!(
        "[fbip] enn_exact: unique_40rows={s_enn_unique:?} noop_sync={s_noop_sync:?} cow={s_enn_cow:?} after={s_enn_after:?}"
    );
}

fn check_model() {
    let x0 = Array2::from_shape_fn((8, 4), |(r, c)| (r as f64 + 1.0) * 0.1 + c as f64 * 0.05);
    let y0 = Array2::from_shape_fn((8, 2), |(r, m)| (r as f64 * 0.3 + m as f64).sin());
    let x1 = array![[0.95, 0.15, 0.25, 0.35], [0.45, 0.55, 0.65, 0.75]];
    let y1 = array![[0.8, -0.2], [0.4, 0.9]];
    let x2 = array![[0.12, 0.22, 0.32, 0.42]];
    let y2 = array![[1.25, -0.75]];

    // 1. ENN::add with scale_x = false: 0 allocs on steady-state unique add.
    let model = ENN::new(x0.clone(), y0.clone(), None, false, IndexDriver::Exact).unwrap();
    let (model, s_unscaled) = measure(|| model.add(&x1.view(), &y1.view(), None).unwrap());
    assert_eq!(
        s_unscaled,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(model.len(), 10);

    // 2. ENN::add with scale_x = true: 0 allocs on steady-state unique add (proves
    //    old_scale hidden-owner, refresh_scale, and refresh_scales fixes).
    let scaled = ENN::new(x0.clone(), y0.clone(), None, true, IndexDriver::Exact).unwrap();
    let (scaled, s_scaled) = measure(|| scaled.add(&x1.view(), &y1.view(), None).unwrap());
    assert_eq!(
        s_scaled,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(scaled.len(), 10);

    // Independent population-std oracle for x_scale and y_scale.
    let all_x = ndarray::concatenate(ndarray::Axis(0), &[x0.view(), x1.view()]).unwrap();
    let all_y = ndarray::concatenate(ndarray::Axis(0), &[y0.view(), y1.view()]).unwrap();
    let got_xs = scaled.x_scale();
    let got_ys = scaled.y_scale();
    for j in 0..4 {
        let col = all_x.column(j);
        let mean = col.mean().unwrap();
        let std = (col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / 10.0).sqrt();
        assert!((got_xs[[0, j]] - std).abs() < 1e-12);
    }
    for m in 0..2 {
        let col = all_y.column(m);
        let mean = col.mean().unwrap();
        let std = (col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / 10.0).sqrt();
        assert!((got_ys[[0, m]] - std).abs() < 1e-12);
    }

    // Shared snapshot preserves pre-fork x_scale & y_scale; detached next add is 0
    // allocs.
    let snap = scaled.clone();
    let (scaled, s_cow) = measure(|| scaled.add(&x2.view(), &y2.view(), None).unwrap());
    assert!(s_cow.allocs > 0);
    assert_eq!(snap.len(), 10);
    assert_eq!(scaled.len(), 11);
    assert_eq!(snap.x_scale(), got_xs);
    assert_eq!(snap.y_scale(), got_ys);
    assert_ne!(scaled.x_scale(), got_xs);

    let (scaled, s_after) = measure(|| scaled.add(&x2.view(), &y2.view(), None).unwrap());
    assert_eq!(
        s_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(scaled.len(), 12);
    eprintln!(
        "[fbip] enn_model: unscaled={s_unscaled:?} scaled={s_scaled:?} cow={s_cow:?} after={s_after:?}"
    );
}

fn check_tell() {
    let bounds = array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];
    let x_init = Array2::from_shape_fn((16, 4), |(r, c)| (r as f64 + 0.1 * c as f64) * 0.05);
    let y_init = Array2::from_shape_fn((16, 1), |(r, _)| (r as f64) * 0.1);
    let x_warm = array![[0.82, 0.83, 0.84, 0.85]];
    let y_warm = array![[2.0]];
    let x_low = array![[0.11, 0.12, 0.13, 0.14]];
    let y_low = array![[0.5]];
    let x_hi = array![[0.91, 0.92, 0.93, 0.94]];
    let y_hi = array![[5.0]];
    let x_hi2 = array![[0.95, 0.96, 0.97, 0.98]];
    let y_hi2 = array![[9.0]];

    // 1. End-to-end BayesOptimizer::tell on Empirical + TuRBO (both non-improving &
    //    improving).
    let emp_cfg = OptimizerConfig {
        surrogate: SurrogateConfig::None,
        trust_region: TrustRegionConfig::Turbo(TRLengthConfig::default()),
        ..Default::default()
    };
    let (opt, rng) = BayesOptimizer::new_strategy(
        bounds.clone(),
        emp_cfg,
        Strategy::turbo(),
        Prng::from_seed(31),
    )
    .unwrap();
    let (opt, rng) = opt.tell(&x_init.view(), &y_init.view(), None, rng).unwrap();
    let (opt, rng) = opt.tell(&x_warm.view(), &y_warm.view(), None, rng).unwrap();

    let ((opt, rng), s_emp) = measure(|| {
        let (o, r) = opt.tell(&x_low.view(), &y_low.view(), None, rng).unwrap();
        o.tell(&x_hi.view(), &y_hi.view(), None, r).unwrap()
    });
    assert_eq!(
        s_emp,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(opt.obs_count(), 19);
    assert_eq!(opt.y_scalar().unwrap()[0], 5.0);
    assert_eq!(
        opt.unit_incumbent().unwrap().as_slice().unwrap(),
        &[0.91, 0.92, 0.93, 0.94]
    );

    let snap = opt.fork().unwrap();
    let ((opt, rng), s_emp_cow) =
        measure(|| opt.tell(&x_hi2.view(), &y_hi2.view(), None, rng).unwrap());
    assert!(s_emp_cow.allocs > 0);
    assert_eq!(snap.obs_count(), 19);
    assert_eq!(snap.y_scalar().unwrap()[0], 5.0);
    assert_eq!(opt.obs_count(), 20);
    assert_eq!(opt.y_scalar().unwrap()[0], 9.0);
    let ((_opt, _rng), s_emp_after) =
        measure(|| opt.tell(&x_low.view(), &y_low.view(), None, rng).unwrap());
    assert_eq!(
        s_emp_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );

    // 2. End-to-end BayesOptimizer::tell on fixed-params ENN (scale_x = true,
    //    Exact) + TuRBO.
    let enn_cfg = OptimizerConfig {
        surrogate: SurrogateConfig::ENN(ENNSurrogateConfig {
            k: 4,
            num_candidates: 0,
            num_samples: 0,
            scale_x: true,
            index_driver: IndexDriver::Exact,
            ..Default::default()
        }),
        trust_region: TrustRegionConfig::Turbo(TRLengthConfig::default()),
        ..Default::default()
    };
    let (eopt, erng) = BayesOptimizer::new_strategy(
        bounds.clone(),
        enn_cfg,
        Strategy::turbo(),
        Prng::from_seed(37),
    )
    .unwrap();
    let (eopt, erng) = eopt
        .tell(&x_init.view(), &y_init.view(), None, erng)
        .unwrap();
    let (eopt, erng) = eopt
        .tell(&x_warm.view(), &y_warm.view(), None, erng)
        .unwrap();

    let ((eopt, erng), s_enn_tell) = measure(|| {
        let (o, r) = eopt.tell(&x_low.view(), &y_low.view(), None, erng).unwrap();
        o.tell(&x_hi.view(), &y_hi.view(), None, r).unwrap()
    });
    assert_eq!(
        s_enn_tell,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(eopt.obs_count(), 19);
    assert_eq!(eopt.y_scalar().unwrap()[0], 5.0);

    let esnap = eopt.fork().unwrap();
    let ((eopt, erng), s_enn_cow) =
        measure(|| eopt.tell(&x_hi2.view(), &y_hi2.view(), None, erng).unwrap());
    assert!(s_enn_cow.allocs > 0);
    assert_eq!(esnap.obs_count(), 19);
    assert_eq!(esnap.y_scalar().unwrap()[0], 5.0);
    assert_eq!(eopt.obs_count(), 20);
    assert_eq!(eopt.y_scalar().unwrap()[0], 9.0);
    let ((_eopt, _erng), s_enn_after) =
        measure(|| eopt.tell(&x_low.view(), &y_low.view(), None, erng).unwrap());
    assert_eq!(
        s_enn_after,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );

    // 3. End-to-end BayesOptimizer::tell on Krig (auto_tune = false) + TuRBO.
    let krig_cfg = OptimizerConfig {
        surrogate: SurrogateConfig::Krig(KrigConfig {
            auto_tune: false,
            ..KrigConfig::default()
        }),
        trust_region: TrustRegionConfig::Turbo(TRLengthConfig::default()),
        ..Default::default()
    };
    let (kopt, krng) =
        BayesOptimizer::new_strategy(bounds, krig_cfg, Strategy::turbo(), Prng::from_seed(41))
            .unwrap();
    let (kopt, krng) = kopt
        .tell(&x_init.view(), &y_init.view(), None, krng)
        .unwrap();
    let (kopt, krng) = kopt
        .tell(&x_warm.view(), &y_warm.view(), None, krng)
        .unwrap();

    let ((kopt, _krng), s_krig_tell) = measure(|| {
        let (o, r) = kopt.tell(&x_low.view(), &y_low.view(), None, krng).unwrap();
        o.tell(&x_hi.view(), &y_hi.view(), None, r).unwrap()
    });
    assert_eq!(
        s_krig_tell,
        AllocStats {
            allocs: 0,
            deallocs: 0,
            reallocs: 0,
            bytes: 0
        }
    );
    assert_eq!(kopt.obs_count(), 19);
    assert_eq!(kopt.y_scalar().unwrap()[0], 5.0);

    eprintln!(
        "[fbip] tell_e2e: emp={s_emp:?} emp_cow={s_emp_cow:?} emp_after={s_emp_after:?} enn={s_enn_tell:?} enn_cow={s_enn_cow:?} enn_after={s_enn_after:?} krig={s_krig_tell:?}"
    );
}

#[test]
fn test_fbipalloc() {
    check_scatter();
    check_imlog();
    check_regions();
    check_surrogates();
    check_enn();
    check_model();
    check_tell();
}
