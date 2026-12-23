//! Pure `#![no_std]` per-kernel GPU timeline and analytical roofline headroom
//! types shared by execution targets (`Cpu`, `Metal`, `Cuda`), profile-guided
//! autotuning, and ecosystem trace exporters (Kineto/Perfetto/HTA).

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::semantics::autotune::HardwareCaps;

/// One timed kernel dispatch captured during [`State::profile`].
#[derive(Clone, Debug, PartialEq)]
pub struct KernelSpan {
    pub name: String,
    pub spec_idx: u32,
    pub stream: u32,
    pub start_us: f64,
    pub dur_us: f64,
    pub flops: u64,
    pub min_bytes: u64,
    pub regs: u32,
    pub smem: u32,
    pub spills: u32,
}

/// Aggregated per-regime roofline bottleneck ranking used by profile-guided
/// autotuning (`headroom_ms = gpu_ms - floor_ms`).
///
/// One row covers exactly one `(spec_idx, per-launch FLOPs, per-launch minimum
/// bytes)` regime, so a `batch = 1` shared matrix and a `batch = 64` expert
/// stack never collapse into the same bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct Headroom {
    pub spec_idx: u32,
    pub name: String,
    pub calls: u32,
    pub gpu_ms: f64,
    pub compute_floor_ms: f64,
    pub mem_floor_ms: f64,
    pub floor_ms: f64,
    pub headroom_ms: f64,
    pub eff: f64,
    pub tflops: f64,
    pub gbs: f64,
    pub ai: f64,
    pub spills: u32,
}

/// Complete single-step hardware execution profile returned by
/// [`Target::profile_plan`].
///
/// `peak_gflops`/`bw_gbs` record the device capabilities the spans were
/// measured against (`0` when the target has no hardware model), so reports
/// stay self-describing instead of falling back to a host-dependent guess.
#[derive(Clone, Debug, PartialEq)]
pub struct StepProfile {
    pub target: String,
    pub wall_ms: f64,
    pub gpu_ms: f64,
    pub peak_gflops: u32,
    pub bw_gbs: u32,
    pub spans: Vec<KernelSpan>,
}

impl StepProfile {
    /// Construct an empty profile (used by targets without hardware counters).
    pub fn empty(target: impl Into<String>, wall_ms: f64) -> Self {
        Self {
            target: target.into(),
            wall_ms,
            gpu_ms: 0.0,
            peak_gflops: 0,
            bw_gbs: 0,
            spans: Vec::new(),
        }
    }

    /// Attach the device capabilities the spans were measured on.
    #[must_use]
    pub fn with_caps(mut self, caps: HardwareCaps) -> Self {
        self.peak_gflops = caps.peak_gflops;
        self.bw_gbs = caps.bw_gbs;
        self
    }

    /// Recorded capabilities when present, otherwise `fallback`.
    #[must_use]
    pub fn caps_or(&self, fallback: HardwareCaps) -> HardwareCaps {
        if self.peak_gflops == 0 || self.bw_gbs == 0 {
            fallback
        } else {
            HardwareCaps {
                peak_gflops: self.peak_gflops,
                bw_gbs: self.bw_gbs,
                ..fallback
            }
        }
    }

    /// Aggregate spans per regime and rank by recoverable roofline headroom
    /// (`gpu_ms - floor_ms`), prioritizing spilling kernels.
    pub fn headroom(&self, caps: HardwareCaps) -> Vec<Headroom> {
        let caps = self.caps_or(caps);
        let peak_f = f64::from(caps.peak_gflops.max(1)) * 1.0e6;
        let peak_b = f64::from(caps.bw_gbs.max(1)) * 1.0e6;
        type AggKey = (u32, u64, u64);
        type AggVal = (String, u32, f64, f64, f64, u32);
        let mut agg: BTreeMap<AggKey, AggVal> = BTreeMap::new();
        for s in &self.spans {
            let ms = s.dur_us / 1.0e3;
            let cf = (s.flops as f64) / peak_f;
            let mf = (s.min_bytes as f64) / peak_b;
            let e = agg
                .entry((s.spec_idx, s.flops, s.min_bytes))
                .or_insert_with(|| (s.name.clone(), 0, 0.0, 0.0, 0.0, 0));
            e.1 = e.1.saturating_add(1);
            e.2 += ms;
            e.3 += cf;
            e.4 += mf;
            e.5 = e.5.max(s.spills);
        }
        let mut out: Vec<Headroom> = agg
            .into_iter()
            .map(
                |(
                    (spec_idx, flops, bytes),
                    (name, calls, gpu_ms, compute_floor_ms, mem_floor_ms, spills),
                )| {
                    let floor_ms = compute_floor_ms.max(mem_floor_ms);
                    let headroom_ms = (gpu_ms - floor_ms).max(0.0);
                    let eff = if gpu_ms > 0.0 {
                        (floor_ms / gpu_ms).min(1.0)
                    } else {
                        1.0
                    };
                    let total = f64::from(calls);
                    Headroom {
                        spec_idx,
                        name,
                        calls,
                        gpu_ms,
                        compute_floor_ms,
                        mem_floor_ms,
                        floor_ms,
                        headroom_ms,
                        eff,
                        tflops: if gpu_ms > 0.0 {
                            (flops as f64 * total) / (gpu_ms * 1.0e9)
                        } else {
                            0.0
                        },
                        gbs: if gpu_ms > 0.0 {
                            (bytes as f64 * total) / (gpu_ms * 1.0e6)
                        } else {
                            0.0
                        },
                        ai: if bytes > 0 {
                            flops as f64 / bytes as f64
                        } else {
                            0.0
                        },
                        spills,
                    }
                },
            )
            .collect();
        out.sort_by(|a, b| {
            let sa = a.headroom_ms + if a.spills > 0 { 1.0e3 } else { 0.0 };
            let sb = b.headroom_ms + if b.spills > 0 { 1.0e3 } else { 0.0 };
            sb.total_cmp(&sa)
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::autotune::HardwareProfile;
    use alloc::vec;

    #[test]
    fn test_headroom() {
        let prof = StepProfile {
            target: String::from("metal4"),
            wall_ms: 10.0,
            gpu_ms: 8.5,
            peak_gflops: 0,
            bw_gbs: 0,
            spans: vec![
                KernelSpan {
                    name: String::from("tiny_norm"),
                    spec_idx: 0,
                    stream: 0,
                    start_us: 0.0,
                    dur_us: 50.0,
                    flops: 1_000,
                    min_bytes: 4_096,
                    regs: 16,
                    smem: 0,
                    spills: 0,
                },
                KernelSpan {
                    name: String::from("bgemm_big"),
                    spec_idx: 1,
                    stream: 0,
                    start_us: 50.0,
                    dur_us: 5_000.0,
                    flops: 2_000_000_000,
                    min_bytes: 16_000_000,
                    regs: 64,
                    smem: 16_384,
                    spills: 0,
                },
                KernelSpan {
                    name: String::from("attn_spill"),
                    spec_idx: 2,
                    stream: 0,
                    start_us: 5_050.0,
                    dur_us: 400.0,
                    flops: 10_000_000,
                    min_bytes: 1_000_000,
                    regs: 255,
                    smem: 32_768,
                    spills: 16,
                },
            ],
        };
        let caps = HardwareProfile::Metal4.caps();
        let ranked = prof.clone().with_caps(caps).headroom(caps);
        assert_eq!(ranked.len(), 3);
        assert_eq!(ranked[0].name, "attn_spill");
        assert_eq!(ranked[1].name, "bgemm_big");
        assert_eq!(ranked[2].name, "tiny_norm");
        assert!(ranked[1].headroom_ms > ranked[2].headroom_ms);
        assert_eq!(ranked[1].compute_floor_ms, 2.0e9 / (3_600.0 * 1.0e6));
        assert_eq!(ranked[1].mem_floor_ms, 16.0e6 / (120.0 * 1.0e6));
        assert!(ranked[1].eff < 1.0);
        assert!(ranked[1].ai > 100.0);
    }

    #[test]
    fn test_regime() {
        let span = |flops: u64, bytes: u64, dur_us: f64| KernelSpan {
            name: String::from("bgemm"),
            spec_idx: 7,
            stream: 0,
            start_us: 0.0,
            dur_us,
            flops,
            min_bytes: bytes,
            regs: 32,
            smem: 0,
            spills: 0,
        };
        let prof = StepProfile {
            target: String::from("metal4"),
            wall_ms: 10.0,
            gpu_ms: 10.0,
            peak_gflops: 3_600,
            bw_gbs: 120,
            spans: vec![
                span(1_000_000, 1_000_000, 1_000.0),
                span(64_000_000, 1_000_000, 2_000.0),
            ],
        };
        let rows = prof.headroom(HardwareProfile::Metal4.caps());
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r.spec_idx == 7));
        assert!(rows.iter().any(|r| r.calls == 1 && r.ai > 60.0));
    }
}
