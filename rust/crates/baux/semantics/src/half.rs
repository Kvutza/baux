//! Exact `#![no_std]` IEEE-754 binary16 encode and decode helpers.

/// Exact `#![no_std]` IEEE-754 binary16 decode to `f32`.
pub fn decode_half(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Exact `#![no_std]` round-to-nearest-even `f32` encode to IEEE-754 binary16.
pub fn encode_half(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        let nan_bit = if frac != 0 { 0x0200 } else { 0 };
        return sign | 0x7c00 | nan_bit | ((frac >> 13) as u16);
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let shift = (14 - unbiased) as u32;
        let full = frac | 0x0080_0000;
        let lsb = (full >> shift) & 1;
        let round_bias = (1u32 << (shift - 1)) - 1 + lsb;
        let mant = (full + round_bias) >> shift;
        return sign | (mant as u16);
    }
    let lsb = (frac >> 13) & 1;
    let round = (frac + 0x0000_0fff + lsb) >> 13;
    if round >= 0x0400 {
        sign | (((unbiased + 1) as u16) << 10)
    } else {
        sign | ((unbiased as u16) << 10) | (round as u16)
    }
}
