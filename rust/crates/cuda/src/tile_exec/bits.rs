use crate::capture::CudaResult;

pub(crate) fn fill_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

pub(crate) fn encode_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        ((bits >> 16) as u16) | 0x0040
    } else {
        let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
        (round >> 16) as u16
    }
}

pub(crate) fn decode_bf16_bits(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

pub(super) fn pos_vals(len: usize, seed: u64, lo: f32, span: f32) -> Vec<f32> {
    fill_vec(len, seed, 0.5)
        .into_iter()
        .map(|v| lo + (v + 0.5) * span)
        .collect()
}

pub(super) fn max_diff(got: &[f32], want: &[f32], label: &str) -> CudaResult<f32> {
    if got.len() != want.len() {
        return Err(format!(
            "tile-parity {label}: len mismatch {} vs {}",
            got.len(),
            want.len()
        ));
    }
    let mut err = 0.0f32;
    for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() || !w.is_finite() {
            return Err(format!(
                "tile-parity {label}: non-finite at [{idx}] got={g} cpu={w}"
            ));
        }
        err = err.max((g - w).abs());
    }
    Ok(err)
}

pub(super) fn shuffle_u32(src: &[u32], seed: u64) -> Vec<u32> {
    let mut out = src.to_vec();
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    for i in (1..out.len()).rev() {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let j = ((z ^ (z >> 31)) as usize) % (i + 1);
        out.swap(i, j);
    }
    out
}
