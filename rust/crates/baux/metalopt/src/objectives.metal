// Parallel arbitrary-pool-size multi-objective selector (Pareto NDS + Stiefel
// James-Stein contraction + Affine + y_bounds). Reuses `scale_neighbors`,
// `enn_posterior`, and `acq_combine` from `search.metal`; MORBO augmented
// Chebyshev scalarization executes via `ir::bo::{bo_chebmin, bo_chebsum}`.
struct ObjectiveParams {
    float outcomes[8][HISTORY_CAP], variances[8][HISTORY_CAP], draws[8][HISTORY_CAP];
    float scales[8], weights[8], minima[8], maxima[8];
    uint y_bounds_mode[8];
    float y_lower[8], y_upper[8];
    float affine_a[8], affine_b[8], affine_c[8];
    float stiefel_proj[8][8];
    uint stiefel_enabled, width, mode;
    float alpha;
    uint clip, pad;
};
struct ObjectiveSelectionReport {
    float values[4][8], weights[8];
    uint width, nondominated_mask, selected, pad;
};

// Stage 1 parallel multi-objective candidate evaluation: 1 GPU thread per candidate across 0..q.pool_count!
kernel void dense_score_objectives(
    device const Partial *aggregates [[buffer(0)]],
    device float *pool_distances [[buffer(1)]],
    device CandidateScore *candidate_scores [[buffer(2)]],
    constant SelectionParams &q [[buffer(3)]],
    constant ObjectiveParams &o [[buffer(4)]],
    device float *candidate_vectors [[buffer(5)]],
    device const float *axis_candidates [[buffer(6)]],
    device float *cheb_in [[buffer(7)]],
    uint candidate [[thread_position_in_grid]]) {
    if (candidate >= q.pool_count) return;
    float distances[HISTORY_CAP];
    float proposal_norm = aggregates[candidate].squared;
    bool changed = false;
    bool invalid = false;
    for (uint row = 0; row < q.history; row++) {
        distances[row] = q.implicit_history != 0
            ? q.base_distances[row] + proposal_norm
            : 0.0f;
    }
    for (uint row = 0; row < q.live_history; row += 2) {
        Partial aggregate = aggregates[(row / 2) * q.pool_count + candidate];
        float first = aggregate.anchor;
        float second = aggregate.rejected;
        changed = changed || aggregate.changed != 0;
        invalid = invalid || aggregate.invalid != 0;
        uint first_index = q.implicit_history != 0 ? q.live_indices[row] : row;
        if (first_index < q.history) {
            distances[first_index] = first;
        }
        if (row + 1 < q.live_history) {
            uint second_index = q.implicit_history != 0 ? q.live_indices[row + 1] : row + 1;
            if (second_index < q.history) {
                distances[second_index] = second;
            }
        }
        invalid = invalid || !isfinite(first)
            || (row + 1 < q.live_history && !isfinite(second));
    }
    if (q.axis_enabled != 0) {
        float axis_cand = axis_candidates[candidate];
        changed = changed || (axis_cand != q.axis_base);
        for (uint row = 0; row < q.history; row++) {
            float delta = axis_cand - q.axis_history[row];
            distances[row] += q.axis_weight * delta * delta;
        }
    }
    for (uint row = 0; row < q.history; row++) {
        pool_distances[candidate * q.history + row] = distances[row];
    }
    for (uint m = 0; m < 8; m++) {
        candidate_vectors[candidate * 8 + m] = NAN;
    }
    if (o.mode == 1u) {
        for (uint m = 0; m < o.width; m++) {
            cheb_in[candidate * o.width + m] = NAN;
        }
    }
    if (candidate < q.candidate_floor || invalid) {
        candidate_scores[candidate] = {NAN, NAN, NAN, 0u, uint(changed), 1u};
        return;
    }

    float scaled_distances[HISTORY_CAP];
    uint nearest[HISTORY_CAP];
    uint available = scale_neighbors(distances, q, HISTORY_CAP, scaled_distances, nearest);

    float ctrl_mean = NAN, ctrl_se = NAN, ctrl_ep = NAN, ctrl_tm = 0.0f;
    uint ctrl_nb = 0u;
    enn_posterior(
        scaled_distances, nearest, available, q,
        q.outcomes, q.variances, q.draws, q.y_scale,
        q.y_bounds_mode, q.y_lower, q.y_upper,
        q.affine_a, q.affine_b, q.affine_c,
        ctrl_mean, ctrl_se, ctrl_ep, ctrl_tm, ctrl_nb);
    float ctrl_score = acq_combine(q.acquisition, q.beta, ctrl_mean, ctrl_ep, ctrl_tm);
    bool eligible = isfinite(ctrl_score) && isfinite(ctrl_mean) && isfinite(ctrl_se);

    float means[8], ep_ses[8], t_mults[8];
    for (uint metric = 0; metric < o.width; metric++) {
        float m_mean = NAN, m_se = NAN, m_ep = NAN, m_tm = 0.0f;
        uint m_nb = 0u;
        enn_posterior(
            scaled_distances, nearest, available, q,
            o.outcomes[metric], o.variances[metric], o.draws[metric], o.scales[metric],
            o.y_bounds_mode[metric], o.y_lower[metric], o.y_upper[metric],
            o.affine_a[metric], o.affine_b[metric], o.affine_c[metric],
            m_mean, m_se, m_ep, m_tm, m_nb);
        means[metric] = m_mean;
        ep_ses[metric] = m_ep;
        t_mults[metric] = m_tm;
    }

    // Optional Stiefel Empirical-Bayes James-Stein subspace contraction
    if (o.stiefel_enabled != 0u && o.width >= 2u) {
        float p_r[8];
        float sig_sq = 0.0f, noise_var = 0.0f;
        for (uint i = 0; i < o.width; i++) {
            float pi = 0.0f;
            for (uint j = 0; j < o.width; j++) {
                pi += o.stiefel_proj[i][j] * means[j];
            }
            p_r[i] = pi;
            float diff = means[i] - pi;
            sig_sq += diff * diff;
            noise_var += max(1.0f - o.stiefel_proj[i][i], 0.0f) * ep_ses[i] * ep_ses[i];
        }
        float denom = max(sig_sq, 0.0f) + noise_var;
        float stein_a = (noise_var > 0.0f && denom > 0.0f) ? clamp(max(sig_sq, 0.0f) / denom, 0.0f, 1.0f) : 1.0f;
        float new_ep[8];
        for (uint i = 0; i < o.width; i++) {
            means[i] = p_r[i] + stein_a * (means[i] - p_r[i]);
            float acc = 0.0f;
            for (uint j = 0; j < o.width; j++) {
                float diag = (i == j) ? stein_a : 0.0f;
                float tij = (1.0f - stein_a) * o.stiefel_proj[i][j] + diag;
                float term = tij * ep_ses[j];
                acc += term * term;
            }
            new_ep[i] = sqrt(acc);
        }
        for (uint i = 0; i < o.width; i++) ep_ses[i] = new_ep[i];
    }

    for (uint metric = 0; metric < o.width; metric++) {
        float v = acq_combine(q.acquisition, q.beta, means[metric], ep_ses[metric], t_mults[metric]);
        candidate_vectors[candidate * 8 + metric] = v;
        if (o.mode == 1u) cheb_in[candidate * o.width + metric] = v;
        eligible = eligible && isfinite(v);
    }
    candidate_scores[candidate] = {
        ctrl_mean,
        ctrl_se,
        ctrl_score,
        ctrl_nb,
        uint(changed),
        uint(!eligible)
    };
}

// Stage 2 parallel 256-thread Pareto NDS / MORBO Chebyshev reduction!
kernel void dense_select_objectives(
    device const CandidateScore *scores [[buffer(0)]],
    device Decision *decision [[buffer(1)]],
    device uint *selected_indices [[buffer(2)]],
    constant SelectionParams &q [[buffer(3)]],
    constant ObjectiveParams &o [[buffer(4)]],
    device ObjectiveSelectionReport *report [[buffer(5)]],
    device const float *candidate_vectors [[buffer(6)]],
    device const float *cheb_out [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
    uint local_changed = 0u;
    for (uint c = tid; c < q.pool_count; c += 256u) {
        bool bad = scores[c].invalid != 0u || (o.mode == 1u && !isfinite(cheb_out[c]));
        if (!bad && scores[c].changed != 0u) local_changed = 1u;
    }
    threadgroup uint shared_changed[256];
    shared_changed[tid] = local_changed;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride != 0u; stride >>= 1u) {
        if (tid < stride) shared_changed[tid] |= shared_changed[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool any_changed = shared_changed[0] != 0u;

    threadgroup float inc_mean_sh;
    threadgroup float inc_se_sh;
    threadgroup uint inc_nb_sh;
    if (tid == 0u) {
        float incumbent_distances[HISTORY_CAP];
        for (uint row = 0; row < q.history; row++) {
            incumbent_distances[row] = q.base_distances[row]
                + (q.axis_enabled != 0
                    ? q.axis_weight * (q.axis_base - q.axis_history[row])
                        * (q.axis_base - q.axis_history[row])
                    : 0.0f);
        }
        float im = 0.0f, ise = 0.0f;
        uint inb = 0u;
        acquisition_score(incumbent_distances, q, HISTORY_CAP, im, ise, inb);
        inc_mean_sh = im;
        inc_se_sh = ise;
        inc_nb_sh = inb;
    }

    // Parallel non-dominated frontier bitmask (low 32 candidates) + Pareto/MORBO reduction
    uint local_nd_mask = 0u;
    for (uint c = tid; c < q.pool_count; c += 256u) {
        CandidateScore cs = scores[c];
        bool bad_c = cs.invalid != 0u || (o.mode == 1u && !isfinite(cheb_out[c]));
        if (c < q.candidate_floor || bad_c || (any_changed && cs.changed == 0u)) continue;
        bool dominated = false;
        for (uint other = 0u; other < q.pool_count; other++) {
            if (other == c) continue;
            CandidateScore os = scores[other];
            bool bad_o = os.invalid != 0u || (o.mode == 1u && !isfinite(cheb_out[other]));
            if (other < q.candidate_floor || bad_o || (any_changed && os.changed == 0u)) continue;
            bool no_worse = true, strictly_better = false;
            for (uint m = 0u; m < o.width; m++) {
                float ov = candidate_vectors[other * 8u + m];
                float cv = candidate_vectors[c * 8u + m];
                no_worse = no_worse && (ov >= cv);
                strictly_better = strictly_better || (ov > cv);
            }
            if (no_worse && strictly_better) { dominated = true; break; }
        }
        if (!dominated && c < 32u) {
            local_nd_mask |= (1u << c);
        }
    }
    shared_changed[tid] = local_nd_mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride != 0u; stride >>= 1u) {
        if (tid < stride) shared_changed[tid] |= shared_changed[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint nondominated_mask = shared_changed[0];

    uint arms_to_pick = max(min(q.num_arms, q.pool_count), 1u);
    threadgroup float red_score[256];
    threadgroup ulong red_prio[256];
    threadgroup uint red_idx[256];
    threadgroup uint picked_count;
    if (tid == 0u) picked_count = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (q.forced_candidate != 0xffffffffu) {
        if (tid == 0u) {
            uint fc = q.forced_candidate;
            bool bad_fc = fc >= q.pool_count
                || scores[fc].invalid != 0u
                || (o.mode == 1u && !isfinite(cheb_out[fc]));
            bool ok = fc < q.pool_count
                && fc >= q.candidate_floor
                && !bad_fc
                && (!any_changed || scores[fc].changed != 0u);
            if (ok) {
                selected_indices[0] = fc;
                picked_count = 1u;
            } else {
                selected_indices[0] = 0xffffffffu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (o.mode == 0u) {
        // Multi-objective Pareto NDS + priority tie-break across 0..q.pool_count
        for (uint arm = 0u; arm < arms_to_pick; arm++) {
            ulong best_prio = 0ul;
            uint best_c = 0xffffffffu;
            for (uint c = tid; c < q.pool_count; c += 256u) {
                CandidateScore cs = scores[c];
                if (c < q.candidate_floor || cs.invalid != 0u || (any_changed && cs.changed == 0u)) continue;
                bool already = false;
                for (uint prev = 0u; prev < arm; prev++) {
                    if (selected_indices[prev] == c) { already = true; break; }
                }
                if (already) continue;
                bool dominated = false;
                for (uint other = 0u; other < q.pool_count; other++) {
                    if (other == c) continue;
                    CandidateScore os = scores[other];
                    if (other < q.candidate_floor || os.invalid != 0u || (any_changed && os.changed == 0u)) continue;
                    bool prev_picked = false;
                    for (uint prev = 0u; prev < arm; prev++) {
                        if (selected_indices[prev] == other) { prev_picked = true; break; }
                    }
                    if (prev_picked) continue;
                    bool no_worse = true, strictly_better = false;
                    for (uint m = 0u; m < o.width; m++) {
                        float ov = candidate_vectors[other * 8u + m];
                        float cv = candidate_vectors[c * 8u + m];
                        no_worse = no_worse && (ov >= cv);
                        strictly_better = strictly_better || (ov > cv);
                    }
                    if (no_worse && strictly_better) { dominated = true; break; }
                }
                if (!dominated) {
                    ulong prio = mix64(q.root_seed ^ (ulong(c) * 0x9e3779b97f4a7c15ul));
                    if (best_c == 0xffffffffu || prio > best_prio || (prio == best_prio && c < best_c)) {
                        best_prio = prio;
                        best_c = c;
                    }
                }
            }
            red_prio[tid] = best_prio;
            red_idx[tid] = best_c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride != 0u; stride >>= 1u) {
                if (tid < stride) {
                    uint rc = red_idx[tid + stride];
                    ulong rp = red_prio[tid + stride];
                    uint lc = red_idx[tid];
                    ulong lp = red_prio[tid];
                    if (rc != 0xffffffffu && (lc == 0xffffffffu || rp > lp || (rp == lp && rc < lc))) {
                        red_idx[tid] = rc;
                        red_prio[tid] = rp;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                selected_indices[arm] = red_idx[0];
                if (red_idx[0] != 0xffffffffu) picked_count = arm + 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (selected_indices[arm] == 0xffffffffu) break;
        }
    } else {
        // MORBO Chebyshev parallel argmax across 0..q.pool_count
        for (uint arm = 0u; arm < arms_to_pick; arm++) {
            float best_s = -INFINITY;
            uint best_c = 0xffffffffu;
            for (uint c = tid; c < q.pool_count; c += 256u) {
                CandidateScore cs = scores[c];
                float cscore = cheb_out[c];
                if (c < q.candidate_floor || cs.invalid != 0u || !isfinite(cscore) || (any_changed && cs.changed == 0u)) continue;
                bool already = false;
                for (uint prev = 0u; prev < arm; prev++) {
                    if (selected_indices[prev] == c) { already = true; break; }
                }
                if (already) continue;
                if (best_c == 0xffffffffu || cscore > best_s || (cscore == best_s && c < best_c)) {
                    best_s = cscore;
                    best_c = c;
                }
            }
            red_score[tid] = best_s;
            red_idx[tid] = best_c;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = 128u; stride != 0u; stride >>= 1u) {
                if (tid < stride) {
                    uint rc = red_idx[tid + stride];
                    float rs = red_score[tid + stride];
                    uint lc = red_idx[tid];
                    float ls = red_score[tid];
                    if (rc != 0xffffffffu && (lc == 0xffffffffu || rs > ls || (rs == ls && rc < lc))) {
                        red_idx[tid] = rc;
                        red_score[tid] = rs;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                selected_indices[arm] = red_idx[0];
                if (red_idx[0] != 0xffffffffu) picked_count = arm + 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (selected_indices[arm] == 0xffffffffu) break;
        }
    }

    if (tid == 0u) {
        uint selected = picked_count > 0u ? selected_indices[0] : 0xffffffffu;
        bool valid = selected < q.pool_count;
        CandidateScore win = valid ? scores[selected] : CandidateScore{0.0f, 0.0f, 0.0f, 0u, 0u, 1u};
        float reported_score = valid
            ? (o.mode == 1u ? cheb_out[selected] : 0.0f)
            : 0.0f;
        for (uint c = 0u; c < 4u; c++) {
            bool bad_c = c >= q.pool_count || scores[c].invalid != 0u || (o.mode == 1u && !isfinite(cheb_out[c]));
            bool ok_c = !bad_c && (!any_changed || scores[c].changed != 0u) && c >= q.candidate_floor;
            for (uint m = 0u; m < 8u; m++) {
                report->values[c][m] = (ok_c && m < o.width) ? candidate_vectors[c * 8u + m] : NAN;
            }
        }
        for (uint m = 0u; m < 8u; m++) report->weights[m] = o.weights[m];
        report->width = o.width;
        report->nondominated_mask = nondominated_mask;
        report->selected = selected;
        report->pad = 0u;

        decision->index = selected;
        decision->valid = valid ? 1u : 0u;
        decision->root_seed = q.root_seed;
        decision->seed = valid ? candidate_seed(q.root_seed, selected, q.pool_slots) : 0ul;
        decision->radius = valid ? q.radius : 0.0f;
        decision->score = reported_score;
        decision->mode = q.mode;
        decision->num_selected = picked_count;
        decision->predicted_mean = valid ? win.mean : 0.0f;
        decision->predicted_standard_error = valid ? win.standard_error : 0.0f;
        decision->incumbent_mean = inc_mean_sh;
        decision->incumbent_standard_error = inc_se_sh;
        decision->neighbors = valid ? win.neighbors : 0u;
        decision->incumbent_neighbors = inc_nb_sh;
        for (uint c = 0u; c < 4u; c++) {
            bool bad_c = c >= q.pool_count || scores[c].invalid != 0u || (o.mode == 1u && !isfinite(cheb_out[c]));
            bool ok_c = !bad_c && (!any_changed || scores[c].changed != 0u) && c >= q.candidate_floor;
            decision->candidate_means[c] = ok_c ? scores[c].mean : NAN;
            decision->candidate_standard_errors[c] = ok_c ? scores[c].standard_error : NAN;
            decision->candidate_scores[c] = ok_c ? (o.mode == 1u ? cheb_out[c] : scores[c].score) : NAN;
        }
    }
}
