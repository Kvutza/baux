kernel void check_pool(constant PoolDispatch& p [[buffer(0)]],
                       constant SelectHeader& h [[buffer(1)]],
                       constant ArmDecision& a [[buffer(2)]],
                       constant TileSpan& t [[buffer(3)]],
                       device uint* out [[buffer(4)]]) {
    out[0] = uint(p.key_hi & 0xfffffffful);
    out[1] = p.num_candidates;
    out[2] = p.num_dim;
    out[3] = as_type<uint>(p.prob_pert);
    out[4] = as_type<uint>(p.radius);
    out[5] = uint(h.acq_seed >> 32);
    out[6] = h.num_arms;
    out[7] = h.forced_candidate;
    out[8] = as_type<uint>(h.beta);
    out[9] = h.has_ybounds;
    out[10] = a.index;
    out[11] = as_type<uint>(a.pred_ale);
    out[12] = t.length;
    out[13] = t.leaf;
}
