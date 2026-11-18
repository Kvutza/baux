//! Pure `#![no_std]` `#![forbid(unsafe_code)]` megakernel boundary-cut planner
//! (`arXiv:2610.35336`) and asynchronous reference state machine (`Tawa`,
//! `arXiv:2510.14719`; `Obaleth`, `arXiv:2611.18145`).
//!
//! Mirrors the theorems proven in `BauxResearch.Semantics.Flow`:
//! - Exact contiguous cover enumeration (`2 * 3^(n - 1)` covers) and break-even
//!   fusion criterion (`savings > fixed_cost`).
//! - Event-graph simulation (`Algorithm 1`) with shared memory-bandwidth pacing
//!   `rate = min(1, B_mem / Q_tot)` and deadlock detection.
//! - Mutual-exclusion `ArefState` (`put` / `get` / `consumed`) and multi-slot
//!   ring epoch reuse (`ArefRing`).

use alloc::vec;
use alloc::vec::Vec;

/// Execution backend chosen for a contiguous region in a boundary cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Graph,
    Mega,
}

/// GPU resource-sharing policy across co-resident regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SharePolicy {
    Serial,
    Fixed(u32, u32),
    Dynamic(u32, u32),
}

/// Launch contract holding `cta` threadblocks until `release` completes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    pub cta: u32,
    pub max_tasks: u32,
    pub release: usize,
}

/// Single node in an `evGraph` (`arXiv:2610.35336`, Algorithm 1).
#[derive(Clone, Debug, PartialEq)]
pub struct EventNode {
    pub time: f64,
    pub demand: f64,
    pub launch: Option<usize>,
    pub deps: Vec<usize>,
}

/// Event-graph simulation outcome.
#[derive(Clone, Debug, PartialEq)]
pub enum SimOut {
    Done(Vec<f64>),
    Deadlock,
}

/// Exact number of contiguous backend-assigned covers over `n` ordered groups:
/// `0` for `n == 0`, else `2 * 3^(n - 1)` (`Flow.lean::coverCount_formula`).
pub fn cover_count(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut acc = 2usize;
    for _ in 1..n {
        acc = acc.saturating_mul(3);
    }
    acc
}

/// Enumerate every contiguous region cover `(start, end_excl, backend)` for `n`
/// ordered groups (`arXiv:2610.35336`, Section IV-A).
pub fn enum_covers(n: usize) -> Vec<Vec<(usize, usize, BackendKind)>> {
    if n == 0 {
        return Vec::new();
    }
    let mut cur: Vec<Vec<(usize, usize, BackendKind)>> = vec![
        vec![(0, 1, BackendKind::Graph)],
        vec![(0, 1, BackendKind::Mega)],
    ];
    for idx in 1..n {
        let mut next = Vec::with_capacity(cur.len() * 3);
        for cover in &cur {
            // 1. Join the preceding region.
            let mut joined = cover.clone();
            if let Some(last) = joined.last_mut() {
                last.1 = idx + 1;
            }
            next.push(joined);
            // 2. Start a new conventional region.
            let mut new_g = cover.clone();
            new_g.push((idx, idx + 1, BackendKind::Graph));
            next.push(new_g);
            // 3. Start a new megakernel region.
            let mut new_m = cover.clone();
            new_m.push((idx, idx + 1, BackendKind::Mega));
            next.push(new_m);
        }
        cur = next;
    }
    cur
}

/// Exact fusion break-even predicate (`Flow.lean::cut_improves_iff`):
/// making a region persistent beats conventional execution iff `savings >
/// fixed_cost`.
pub fn cut_pays(savings: f64, fixed_cost: f64) -> bool {
    savings.is_finite() && fixed_cost.is_finite() && savings > fixed_cost
}

/// Simulate an event graph under CTA admission contracts and shared memory
/// bandwidth `bw` (`arXiv:2610.35336`, Algorithm 1).
pub fn sim_events(nodes: &[EventNode], launches: &[LaunchSpec], total_cta: u32, bw: f64) -> SimOut {
    let n = nodes.len();
    if n == 0 {
        return SimOut::Done(Vec::new());
    }
    let mut rem: Vec<f64> = nodes.iter().map(|v| v.time.max(0.0)).collect();
    let mut finish = vec![0.0f64; n];
    let mut done = vec![false; n];
    let mut running = vec![false; n];
    let mut indeg: Vec<usize> = nodes.iter().map(|v| v.deps.len()).collect();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, node) in nodes.iter().enumerate() {
        for &d in &node.deps {
            if d < n {
                succ[d].push(i);
            }
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut admitted = vec![false; launches.len()];
    let mut active_tasks = vec![0u32; launches.len()];
    let mut free_cta = total_cta;
    let mut done_cnt = 0usize;
    let mut time = 0.0f64;

    while done_cnt < n {
        let mut still_ready = Vec::new();
        for v in ready.drain(..) {
            if let Some(lid) = nodes[v].launch {
                if !admitted[lid] && free_cta >= launches[lid].cta {
                    admitted[lid] = true;
                    free_cta -= launches[lid].cta;
                }
                if admitted[lid] && active_tasks[lid] < launches[lid].max_tasks {
                    running[v] = true;
                    active_tasks[lid] += 1;
                } else {
                    still_ready.push(v);
                }
            } else {
                running[v] = true;
            }
        }
        ready = still_ready;

        let mut q_tot = 0.0f64;
        let mut any_run = false;
        for v in 0..n {
            if running[v] {
                any_run = true;
                q_tot += nodes[v].demand.max(0.0);
            }
        }
        if !any_run {
            return SimOut::Deadlock;
        }

        let mut rates = vec![1.0f64; n];
        let mut dt = f64::INFINITY;
        for v in 0..n {
            if !running[v] {
                continue;
            }
            let r = if nodes[v].demand <= 0.0 || q_tot <= 0.0 {
                1.0
            } else {
                (bw / q_tot).min(1.0)
            };
            rates[v] = r;
            let step_t = if r > 0.0 { rem[v] / r } else { f64::INFINITY };
            if step_t < dt {
                dt = step_t;
            }
        }
        if !dt.is_finite() {
            return SimOut::Deadlock;
        }
        time += dt;

        let eps = 1e-12 * (1.0 + time.abs());
        for v in 0..n {
            if !running[v] {
                continue;
            }
            rem[v] = (rem[v] - rates[v] * dt).max(0.0);
            if rem[v] <= eps {
                rem[v] = 0.0;
                running[v] = false;
                done[v] = true;
                finish[v] = time;
                done_cnt += 1;
                if let Some(lid) = nodes[v].launch {
                    active_tasks[lid] = active_tasks[lid].saturating_sub(1);
                }
                for (lid, spec) in launches.iter().enumerate() {
                    if admitted[lid] && spec.release == v {
                        admitted[lid] = false;
                        free_cta += spec.cta;
                    }
                }
                for &w in &succ[v] {
                    indeg[w] -= 1;
                    if indeg[w] == 0 {
                        ready.push(w);
                    }
                }
            }
        }
    }

    SimOut::Done(finish)
}

/// Asynchronous producer-consumer reference state (`Tawa`, arXiv:2510.14719).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArefState {
    pub full: bool,
    pub empty: bool,
}

impl ArefState {
    pub const fn init() -> Self {
        Self {
            full: false,
            empty: true,
        }
    }

    pub const fn mutex(self) -> bool {
        !(self.full && self.empty)
    }

    pub const fn put(self) -> Option<Self> {
        if self.empty {
            Some(Self {
                full: true,
                empty: false,
            })
        } else {
            None
        }
    }

    pub const fn get(self) -> Option<Self> {
        if self.full {
            Some(Self {
                full: false,
                empty: false,
            })
        } else {
            None
        }
    }

    pub const fn consumed(self) -> Option<Self> {
        if !self.full && !self.empty {
            Some(Self {
                full: false,
                empty: true,
            })
        } else {
            None
        }
    }
}

/// Multi-slot ring buffer tracker combining `Tawa` `aref` states with `Obaleth`
/// epoch reuse (`arXiv:2611.18145`, `wait(t, iteration=i, reuse=P)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArefRing {
    slots: Vec<ArefState>,
}

impl ArefRing {
    pub fn new(depth: usize) -> Option<Self> {
        if depth == 0 {
            return None;
        }
        Some(Self {
            slots: vec![ArefState::init(); depth],
        })
    }

    pub fn depth(&self) -> usize {
        self.slots.len()
    }

    pub fn slot(&self, epoch: usize) -> usize {
        epoch % self.slots.len()
    }

    pub fn put(&mut self, epoch: usize) -> Result<(), &'static str> {
        let s = self.slot(epoch);
        let next = self.slots[s]
            .put()
            .ok_or("aref ring overwrite before consumed")?;
        self.slots[s] = next;
        Ok(())
    }

    pub fn get(&mut self, epoch: usize) -> Result<(), &'static str> {
        let s = self.slot(epoch);
        let next = self.slots[s]
            .get()
            .ok_or("aref ring read before producer put")?;
        self.slots[s] = next;
        Ok(())
    }

    pub fn consumed(&mut self, epoch: usize) -> Result<(), &'static str> {
        let s = self.slot(epoch);
        let next = self.slots[s]
            .consumed()
            .ok_or("aref ring consumed without active get")?;
        self.slots[s] = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cover_enumeration() {
        assert_eq!(cover_count(1), 2);
        assert_eq!(cover_count(4), 54);
        assert_eq!(enum_covers(4).len(), 54);
        assert!(cut_pays(4.0, 1.1));
        assert!(!cut_pays(0.65, 0.9));
    }

    #[test]
    fn overlap_beats() {
        // Reproduces arXiv:2610.35336 Section IV-E example:
        // chunk ready at 20 ms; remaining producer (4/6 ms) and codec (6/8 ms),
        // serial transition 0.1 ms -> 30.1 ms vs 88/44 dynamic split 0.2 ms ->
        // 28.2 ms.
        let serial_nodes = vec![
            EventNode {
                time: 20.0,
                demand: 0.0,
                launch: Some(0),
                deps: vec![],
            },
            EventNode {
                time: 0.1,
                demand: 0.0,
                launch: None,
                deps: vec![0],
            },
            EventNode {
                time: 4.0,
                demand: 0.0,
                launch: Some(1),
                deps: vec![1],
            },
            EventNode {
                time: 6.0,
                demand: 0.0,
                launch: Some(2),
                deps: vec![2],
            },
        ];
        let serial_launches = vec![
            LaunchSpec {
                cta: 132,
                max_tasks: 1,
                release: 0,
            },
            LaunchSpec {
                cta: 132,
                max_tasks: 1,
                release: 2,
            },
            LaunchSpec {
                cta: 132,
                max_tasks: 1,
                release: 3,
            },
        ];
        let SimOut::Done(fs) = sim_events(&serial_nodes, &serial_launches, 132, 3900.0) else {
            panic!("serial should not deadlock");
        };
        assert!((fs[3] - 30.1).abs() < 1e-9);

        let dyn_nodes = vec![
            EventNode {
                time: 20.0,
                demand: 0.0,
                launch: Some(0),
                deps: vec![],
            },
            EventNode {
                time: 0.2,
                demand: 0.0,
                launch: None,
                deps: vec![0],
            },
            EventNode {
                time: 6.0,
                demand: 0.0,
                launch: Some(1),
                deps: vec![1],
            },
            EventNode {
                time: 8.0,
                demand: 0.0,
                launch: Some(2),
                deps: vec![1],
            },
            EventNode {
                time: 0.0,
                demand: 0.0,
                launch: None,
                deps: vec![2, 3],
            },
        ];
        let dyn_launches = vec![
            LaunchSpec {
                cta: 132,
                max_tasks: 1,
                release: 0,
            },
            LaunchSpec {
                cta: 88,
                max_tasks: 1,
                release: 2,
            },
            LaunchSpec {
                cta: 44,
                max_tasks: 1,
                release: 3,
            },
        ];
        let SimOut::Done(fd) = sim_events(&dyn_nodes, &dyn_launches, 132, 3900.0) else {
            panic!("dynamic split should not deadlock");
        };
        assert!((fd[4] - 28.2).abs() < 1e-9);
        assert!(fd[4] < fs[3]);
    }

    #[test]
    fn ring_safety() {
        let mut ring = ArefRing::new(3).unwrap();
        // Pipeline 3 epochs in flight without overwriting any slot.
        for e in 0..3 {
            ring.put(e).unwrap();
        }
        // Epoch 3 collides with slot 0 before consumed -> rejected!
        assert!(ring.put(3).is_err());
        ring.get(0).unwrap();
        // Still blocked during consume!
        assert!(ring.put(3).is_err());
        ring.consumed(0).unwrap();
        // Now slot 0 is free for epoch 3.
        ring.put(3).unwrap();
    }
}
