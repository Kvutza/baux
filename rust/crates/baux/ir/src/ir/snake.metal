static inline uint2 planar_snake(
    uint lin, uint m_iters, uint n_iters, bool minor_m, uint width
) {
    if (m_iters == 0u || n_iters == 0u) return uint2(0u, 0u);
    uint major_n = minor_m ? n_iters : m_iters;
    uint minor_n = minor_m ? m_iters : n_iters;
    uint w = min(max(width, 1u), major_n);
    uint panel = w * minor_n;
    uint pid = lin / panel;
    uint rem = lin - pid * panel;
    uint base = pid * w;
    uint pw = min(w, major_n - base);
    uint minor_raw = rem / pw;
    uint major_off = rem - minor_raw * pw;
    uint minor_idx = ((pid & 1u) == 1u) ? (minor_n - 1u - minor_raw) : minor_raw;
    uint major_idx = base + major_off;
    return minor_m ? uint2(minor_idx, major_idx) : uint2(major_idx, minor_idx);
}
