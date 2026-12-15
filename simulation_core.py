# -*- coding: utf-8 -*-
"""
simulation_core.py
==================
Core simulation and analysis engine for:
"Memory as Maintained Coupling: A Kuramoto Model Formalization of Synchronization
 Dynamics and Developmental Pruning in Neural Systems" (Alvarado et al., 2026).

Revision 2.2 (BIOSYS-D-26-01844 — High-Replicate Numba-Accelerated Edition):
  - Thread-safe deterministic SplitMix64 + Box-Muller PRNG inside `@numba.njit(parallel=True)`
    across all CPU threads (`prange`) guaranteeing bit-exact seed reproducibility.
  - Parallel Maslov-Sneppen motif surrogates (`n_nulls = 2,000` baseline; `50 x 500` ablations)
  - Strict monotonic pruning (E(t_2) subset of E(t_1)) with 7-condition ablation & 2D/ER suite
  - High-replicate (`n = 100` seeds/cell) size-controlled multi-population scaling across M in {2..5}
  - High-replicate (`n = 200` trials/intensity) multi-gradient readout & reconsolidation assay
  - High-replicate (`n = 500` trials/level, 4,000 steps) noise escape with Wilson 95% CIs
  - Parameter-free direct N = 200 Shannon mutual-information ITE(sigma) over n = 500 replicates
  - High-replicate (`n = 500` trials/condition, 10,000 steps) Kaplan-Meier survival analysis with
    Greenwood 95% confidence bands, B=2,000 bootstrap RMST CIs, 2x2 factorial + matched budget,
    and 7-point Kramers escape law verification.
"""

import warnings
import numba
import numpy as np
import scipy.sparse as sp
from scipy import stats
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")


# =====================================================================
# GLOBAL DEFAULT PARAMETERS & EMPIRICAL CONSTANTS
# =====================================================================
N_POP = 100                    # Oscillators per population
N_TOTAL = 2 * N_POP            # Total network size (200 oscillators)
LAMBDA_SPACE = 0.30            # Normalized 1D ring spatial decay scale (~120 um)
ETA_DEFAULT = 0.01             # Baseline consolidation Hebbian learning rate
LAMBDA_K_DEFAULT = 0.001       # Baseline homeostatic synaptic decay rate
K_MIN = 0.01                   # Pruning floor for plastic cross-weights
K_MAX = 10.0                   # Upper saturation cap for multi-purpose plasticity

# Corrected mouse hippocampal CA3 empirical connection densities (Vargas-Barroso et al. 2026)
RHO_P7_8 = 0.0637              # 6.37 +/- 1.28% at postnatal days P7-8
RHO_P18_25 = 0.0280            # 2.80 +/- 0.81% at P18-25
RHO_P45_50 = 0.0217            # 2.17 +/- 0.65% at P45-50

# Model-Pruned Structured reference densities for Figure 3 escape contrast
RHO_SIM_EARLY = 0.0813
RHO_SIM_MATURE = 0.0280

# Effective ensemble synaptic coupling scales
K0_YOUNG = 200.0               # Immature unitary strength regime
K0_MATURE = 1500.0             # Mature ensemble summation strength regime
K0_FIXED = 500.0               # Standard baseline intra-population scale


# =====================================================================
# DETERMINISTIC THREAD-SAFE NUMBA PRNG (SPLITMIX64 + BOX-MULLER)
# =====================================================================
@numba.njit(inline="always")
def _splitmix64(state):
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    z = z ^ (z >> np.uint64(31))
    return state, z


@numba.njit(inline="always")
def _rng_uniform(state):
    state, z = _splitmix64(state)
    u = float(z >> np.uint64(11)) * 1.1102230246251565e-16
    if u < 1e-12:
        u = 1e-12
    elif u > 1.0 - 1e-12:
        u = 1.0 - 1e-12
    return state, u


@numba.njit(inline="always")
def _rng_int(state, high):
    state, z = _splitmix64(state)
    val = int(z % np.uint64(high))
    return state, val


@numba.njit(inline="always")
def _rng_normal(state):
    state, u1 = _rng_uniform(state)
    state, u2 = _rng_uniform(state)
    r = np.sqrt(-2.0 * np.log(u1))
    return state, r * np.cos(6.283185307179586 * u2)


# =====================================================================
# NUMBA PARALLEL KERNELS (MASLOV-SNEPPEN, ESCAPE, ITE, MULTIPOP, READOUT)
# =====================================================================
@numba.njit(parallel=True)
def numba_maslov_sneppen_motifs(B_init, u_init, v_init, n_nulls, n_swaps_per_edge, seed):
    """
    Parallel degree-preserving Maslov-Sneppen null motif sampler.
    Counts M_disyn = sum_{edge (u,v)} common_neighbors(u,v) == 1/2 sum B_ij (B^2)_ij.
    """
    N = B_init.shape[0]
    E = len(u_init)
    total_swaps = E * n_swaps_per_edge
    null_counts = np.empty(n_nulls, dtype=np.float64)

    for s in numba.prange(n_nulls):
        state = np.uint64(seed * 1000003 + s + 17)
        B = B_init.copy()
        u = u_init.copy()
        v = v_init.copy()
        for _ in range(total_swaps):
            state, i1 = _rng_int(state, E)
            state, i2 = _rng_int(state, E)
            if i1 == i2:
                continue
            u1 = u[i1]
            v1 = v[i1]
            u2 = u[i2]
            v2 = v[i2]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if B[u1, v2] == 0 and B[u2, v1] == 0:
                B[u1, v1] = 0
                B[v1, u1] = 0
                B[u2, v2] = 0
                B[v2, u2] = 0
                B[u1, v2] = 1
                B[v2, u1] = 1
                B[u2, v1] = 1
                B[v1, u2] = 1
                u[i1] = u1
                v[i1] = v2
                u[i2] = u2
                v[i2] = v1

        motifs = 0
        for e in range(E):
            ua = u[e]
            va = v[e]
            for w in range(N):
                if B[ua, w] != 0 and B[va, w] != 0:
                    motifs += 1
        null_counts[s] = float(motifs)

    return null_counts


@numba.njit(fastmath=True)
def _numba_phase_corr_scores(A_bin, ei, ej, th, omega, n_steps, dt, sigma, seed):
    """Run short dynamical Kuramoto trajectory and return edge-averaged <cos(theta_j - theta_i)>."""
    N = len(th)
    E = len(ei)
    cos_acc = np.zeros(E, dtype=np.float64)
    c_th = np.empty(N, dtype=np.float64)
    s_th = np.empty(N, dtype=np.float64)
    state = np.uint64(seed)
    sqrt_dt_sig = sigma * np.sqrt(dt)
    for _ in range(n_steps):
        for i in range(N):
            c_th[i] = np.cos(th[i])
            s_th[i] = np.sin(th[i])
        for i in range(N):
            acc_c = 0.0
            acc_s = 0.0
            for j in range(N):
                w = A_bin[i, j]
                if w > 0.0:
                    acc_c += w * c_th[j]
                    acc_s += w * s_th[j]
            coup = c_th[i] * acc_s - s_th[i] * acc_c
            state, g = _rng_normal(state)
            th[i] = (th[i] + (omega[i] + coup) * dt + sqrt_dt_sig * g) % 6.283185307179586
        for e in range(E):
            cos_acc[e] += np.cos(th[ej[e]] - th[ei[e]])
    return th, cos_acc / float(n_steps)


@numba.njit(parallel=True, fastmath=True)
def numba_noise_escape_and_width(indptr, indices, data, k_cross, omega, theta_att, dp_star,
                                 sigma, dt, n_steps, n_trials, seed):
    """
    Parallel batched first-passage escape (r_lock < 0.85) & terminal circular dispersion w(sigma).
    Uses exact CSR sparse intra-population coupling + O(N) mean-field uniform cross-coupling.
    """
    N = len(omega)
    N_pop = N // 2
    inv_Npop = 1.0 / float(N_pop)
    sqrt_dt_sig = sigma * np.sqrt(dt)
    c_dp = np.cos(dp_star)
    s_dp = np.sin(dp_star)

    escaped_arr = np.zeros(n_trials, dtype=np.uint8)
    width_arr = np.empty(n_trials, dtype=np.float64)

    for b in numba.prange(n_trials):
        state = np.uint64(seed * 1000003 + b + 31)
        th = theta_att.copy()
        c_th = np.empty(N, dtype=np.float64)
        s_th = np.empty(N, dtype=np.float64)
        esc = np.uint8(0)

        for _ in range(n_steps):
            c1 = 0.0
            s1 = 0.0
            c2 = 0.0
            s2 = 0.0
            for i in range(N_pop):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c1 += ci
                s1 += si
            for i in range(N_pop, N):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c2 += ci
                s2 += si

            # Intra-population + O(N) exact cross-population sum
            for i in range(N):
                acc_c = 0.0
                acc_s = 0.0
                for idx in range(indptr[i], indptr[i + 1]):
                    j = indices[idx]
                    w = data[idx]
                    acc_c += w * c_th[j]
                    acc_s += w * s_th[j]
                if i < N_pop:
                    acc_c += k_cross * c2
                    acc_s += k_cross * s2
                else:
                    acc_c += k_cross * c1
                    acc_s += k_cross * s1
                coup = c_th[i] * acc_s - s_th[i] * acc_c
                state, g = _rng_normal(state)
                th[i] = (th[i] + (omega[i] + inv_Npop * coup) * dt + sqrt_dt_sig * g) % 6.283185307179586

            # Check r_lock = |mean(exp(i * (th1 - th2 - dp_star)))| < 0.85
            acc_re = 0.0
            acc_im = 0.0
            for i in range(N_pop):
                d = th[i] - th[N_pop + i]
                cd = np.cos(d)
                sd = np.sin(d)
                acc_re += cd * c_dp + sd * s_dp
                acc_im += sd * c_dp - cd * s_dp
            r_lock_sq = (acc_re * acc_re + acc_im * acc_im) * (inv_Npop * inv_Npop)
            if r_lock_sq < 0.7225:
                esc = np.uint8(1)
                break

        # Circular std at end of trial / escape boundary
        c1 = 0.0
        s1 = 0.0
        c2 = 0.0
        s2 = 0.0
        for i in range(N_pop):
            c1 += np.cos(th[i])
            s1 += np.sin(th[i])
            c2 += np.cos(th[N_pop + i])
            s2 += np.sin(th[N_pop + i])
        R1 = max(1e-6, np.sqrt(c1 * c1 + s1 * s1) * inv_Npop)
        R2 = max(1e-6, np.sqrt(c2 * c2 + s2 * s2) * inv_Npop)
        width_arr[b] = 0.5 * (np.sqrt(-2.0 * np.log(R1)) + np.sqrt(-2.0 * np.log(R2)))
        escaped_arr[b] = esc

    return escaped_arr, width_arr


@numba.njit(parallel=True, fastmath=True)
def numba_first_passage_escape_times(indptr, indices, data, k_cross, omega, theta_att,
                                     sigma, dt, n_steps, n_trials, seed):
    """
    Parallel exact first-passage escape times for Kaplan-Meier survival & Kramers scaling.
    Right-censored at n_steps * dt if min(r_1, r_2) >= 0.85 throughout.
    """
    N = len(omega)
    N_pop = N // 2
    inv_Npop = 1.0 / float(N_pop)
    sqrt_dt_sig = sigma * np.sqrt(dt)

    times = np.full(n_trials, n_steps * dt, dtype=np.float64)
    events = np.zeros(n_trials, dtype=np.uint8)

    for b in numba.prange(n_trials):
        state = np.uint64(seed * 1000003 + b + 53)
        th = theta_att.copy()
        c_th = np.empty(N, dtype=np.float64)
        s_th = np.empty(N, dtype=np.float64)

        for step in range(n_steps):
            c1 = 0.0
            s1 = 0.0
            c2 = 0.0
            s2 = 0.0
            for i in range(N_pop):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c1 += ci
                s1 += si
            for i in range(N_pop, N):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c2 += ci
                s2 += si

            for i in range(N):
                acc_c = 0.0
                acc_s = 0.0
                for idx in range(indptr[i], indptr[i + 1]):
                    j = indices[idx]
                    w = data[idx]
                    acc_c += w * c_th[j]
                    acc_s += w * s_th[j]
                if i < N_pop:
                    acc_c += k_cross * c2
                    acc_s += k_cross * s2
                else:
                    acc_c += k_cross * c1
                    acc_s += k_cross * s1
                coup = c_th[i] * acc_s - s_th[i] * acc_c
                state, g = _rng_normal(state)
                th[i] = (th[i] + (omega[i] + inv_Npop * coup) * dt + sqrt_dt_sig * g) % 6.283185307179586

            # Check min(r1, r2) < 0.85 directly at every single step
            c1n = 0.0
            s1n = 0.0
            c2n = 0.0
            s2n = 0.0
            for i in range(N_pop):
                c1n += np.cos(th[i])
                s1n += np.sin(th[i])
                c2n += np.cos(th[N_pop + i])
                s2n += np.sin(th[N_pop + i])
            r1_sq = (c1n * c1n + s1n * s1n) * (inv_Npop * inv_Npop)
            r2_sq = (c2n * c2n + s2n * s2n) * (inv_Npop * inv_Npop)
            if r1_sq < 0.7225 or r2_sq < 0.7225:
                times[b] = float(step + 1) * dt
                events[b] = np.uint8(1)
                break

    return times, events


@numba.njit(parallel=True, fastmath=True)
def numba_kuramoto_shannon_ite(indptr, indices, data, omega, cue_s, sigma, dt,
                               n_steps, K_bi, A_cue, c_shared, n_trials, seed):
    """
    Parallel full N=200 bistable second-harmonic Kuramoto simulation computing
    exact empirical Shannon mutual information NMI * <r_within>_t per replicate.
    Zero hard-coded curve or ad-hoc penalty function.
    """
    N = len(omega)
    N_pop = N // 2
    inv_Npop = 1.0 / float(N_pop)
    s_ind = sigma * np.sqrt((1.0 - c_shared) * dt)
    s_shr = sigma * np.sqrt(c_shared * dt)

    nmi_out = np.empty(n_trials, dtype=np.float64)
    rw_out = np.empty(n_trials, dtype=np.float64)

    for b in numba.prange(n_trials):
        state = np.uint64(seed * 1000003 + b + 97)
        th = np.zeros(N, dtype=np.float64)
        for i in range(N_pop, N):
            th[i] = 3.141592653589793  # Initialize inside anti-phase well (-1)

        c_th = np.empty(N, dtype=np.float64)
        s_th = np.empty(N, dtype=np.float64)
        c2_th = np.empty(N, dtype=np.float64)
        s2_th = np.empty(N, dtype=np.float64)

        cnt11 = 0
        cnt10 = 0
        cnt01 = 0
        cnt00 = 0
        n_samp = 0
        rw_acc = 0.0

        for step in range(n_steps):
            m1c = 0.0
            m1s = 0.0
            m2c = 0.0
            m2s = 0.0
            m1c2 = 0.0
            m1s2 = 0.0
            m2c2 = 0.0
            m2s2 = 0.0

            for i in range(N_pop):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c2i = ci * ci - si * si
                s2i = 2.0 * si * ci
                c2_th[i] = c2i
                s2_th[i] = s2i
                m1c += ci
                m1s += si
                m1c2 += c2i
                m1s2 += s2i

            for i in range(N_pop, N):
                ci = np.cos(th[i])
                si = np.sin(th[i])
                c_th[i] = ci
                s_th[i] = si
                c2i = ci * ci - si * si
                s2i = 2.0 * si * ci
                c2_th[i] = c2i
                s2_th[i] = s2i
                m2c += ci
                m2s += si
                m2c2 += c2i
                m2s2 += s2i

            m1c *= inv_Npop
            m1s *= inv_Npop
            m2c *= inv_Npop
            m2s *= inv_Npop
            m1c2 *= inv_Npop
            m1s2 *= inv_Npop
            m2c2 *= inv_Npop
            m2s2 *= inv_Npop

            if step >= 150 and (step % 3) == 0:
                c_dp = m1c * m2c + m1s * m2s
                s_true = cue_s[step]
                if s_true >= 0.0:
                    if c_dp >= 0.0:
                        cnt11 += 1
                    else:
                        cnt10 += 1
                else:
                    if c_dp >= 0.0:
                        cnt01 += 1
                    else:
                        cnt00 += 1
                rw_acc += 0.5 * (np.sqrt(m1c * m1c + m1s * m1s) + np.sqrt(m2c * m2c + m2s * m2s))
                n_samp += 1

            state, g_sh1 = _rng_normal(state)
            state, g_sh2 = _rng_normal(state)
            sh1_step = s_shr * g_sh1
            sh2_step = s_shr * g_sh2
            cue_w = A_cue * cue_s[step]

            for i in range(N):
                acc_c = 0.0
                acc_s = 0.0
                for idx in range(indptr[i], indptr[i + 1]):
                    j = indices[idx]
                    w = data[idx]
                    acc_c += w * c_th[j]
                    acc_s += w * s_th[j]
                intra_f = inv_Npop * (c_th[i] * acc_s - s_th[i] * acc_c)

                if i < N_pop:
                    cue_f = cue_w * (c_th[i] * m2s - s_th[i] * m2c)
                    bi_f = K_bi * (c2_th[i] * m2s2 - s2_th[i] * m2c2)
                    sh_n = sh1_step
                else:
                    cue_f = cue_w * (c_th[i] * m1s - s_th[i] * m1c)
                    bi_f = K_bi * (c2_th[i] * m1s2 - s2_th[i] * m1c2)
                    sh_n = sh2_step

                state, g_ind = _rng_normal(state)
                th[i] = (th[i] + (omega[i] + intra_f + cue_f + bi_f) * dt + s_ind * g_ind + sh_n) % 6.283185307179586

        inv_n = 1.0 / float(max(1, n_samp))
        p11 = float(cnt11) * inv_n
        p10 = float(cnt10) * inv_n
        p01 = float(cnt01) * inv_n
        p00 = float(cnt00) * inv_n
        px1 = p11 + p10
        px0 = p01 + p00
        py1 = p11 + p01
        py0 = p10 + p00
        mi = 0.0
        hs = 0.0
        log2_inv = 1.4426950408889634
        if p11 > 1e-12:
            mi += p11 * np.log(p11 / max(1e-12, px1 * py1)) * log2_inv
        if p10 > 1e-12:
            mi += p10 * np.log(p10 / max(1e-12, px1 * py0)) * log2_inv
        if p01 > 1e-12:
            mi += p01 * np.log(p01 / max(1e-12, px0 * py1)) * log2_inv
        if p00 > 1e-12:
            mi += p00 * np.log(p00 / max(1e-12, px0 * py0)) * log2_inv
        if px1 > 1e-12:
            hs -= px1 * np.log(px1) * log2_inv
        if px0 > 1e-12:
            hs -= px0 * np.log(px0) * log2_inv

        nmi_out[b] = (mi / hs) if hs > 1e-12 else 0.0
        rw_out[b] = rw_acc * inv_n

    return nmi_out, rw_out


@numba.njit(parallel=True, fastmath=True)
def numba_multigradient_readout(indptr, indices, data, omega, theta0, K_eq_mat,
                                Ip, eta_r, lam_r, noise_floor_freq, dt, n_steps, n_trials, seed):
    """
    Parallel full-synapse (100x100 plastic K_cross per trial) readout assay.
    Evolves n_trials = 200 independent noisy realizations simultaneously over T = 35.0 a.u.,
    tracking trial K_mean(t), r_global(t), nadir Delta K, Pop-1 readout SNR, & synapse Delta K_ij.
    """
    N = len(omega)
    N_pop = N // 2
    inv_Npop = 1.0 / float(N_pop)
    n_rec = (n_steps + 9) // 10
    sqrt_dt_sig = 0.02 * np.sqrt(dt)

    k_mean_traces = np.empty((n_rec, n_trials), dtype=np.float64)
    r_traces = np.empty((n_rec, n_trials), dtype=np.float64)
    k_nadir_trials = np.empty(n_trials, dtype=np.float64)
    snr_trials = np.empty(n_trials, dtype=np.float64)
    synapse_dK_sample = np.empty(N_pop * N_pop, dtype=np.float64)

    for b in numba.prange(n_trials):
        state = np.uint64(seed * 1000003 + b + 131)
        th = theta0.copy()
        Kc = K_eq_mat.copy()
        c_th = np.empty(N, dtype=np.float64)
        s_th = np.empty(N, dtype=np.float64)

        k_min_val = 0.0
        for ii in range(N_pop):
            for jj in range(N_pop):
                k_min_val += Kc[ii, jj]
        k_min_val /= float(N_pop * N_pop)

        # Initial phi1
        c1_prev = 0.0
        s1_prev = 0.0
        for i in range(N_pop):
            c1_prev += np.cos(th[i])
            s1_prev += np.sin(th[i])
        phi1_prev = np.arctan2(s1_prev, c1_prev)

        def_acc = 0.0
        def_cnt = 0
        rec_idx = 0

        for step in range(n_steps):
            t = float(step) * dt
            probe_active = (0.5 <= t <= 2.0)

            for i in range(N):
                c_th[i] = np.cos(th[i])
                s_th[i] = np.sin(th[i])

            # Cross-population coupling for Pop 1 and Pop 2 via Kc
            for i in range(N_pop):
                acc_c = 0.0
                acc_s = 0.0
                for idx in range(indptr[i], indptr[i + 1]):
                    j = indices[idx]
                    w = data[idx]
                    acc_c += w * c_th[j]
                    acc_s += w * s_th[j]
                for jj in range(N_pop):
                    w = Kc[i, jj]
                    acc_c += w * c_th[N_pop + jj]
                    acc_s += w * s_th[N_pop + jj]
                coup = c_th[i] * acc_s - s_th[i] * acc_c
                state, g = _rng_normal(state)
                th[i] = (th[i] + (omega[i] + inv_Npop * coup) * dt + sqrt_dt_sig * g) % 6.283185307179586

            for j in range(N_pop):
                i_full = N_pop + j
                acc_c = 0.0
                acc_s = 0.0
                for idx in range(indptr[i_full], indptr[i_full + 1]):
                    jj = indices[idx]
                    w = data[idx]
                    acc_c += w * c_th[jj]
                    acc_s += w * s_th[jj]
                for ii in range(N_pop):
                    w = Kc[ii, j]
                    acc_c += w * c_th[ii]
                    acc_s += w * s_th[ii]
                coup = c_th[i_full] * acc_s - s_th[i_full] * acc_c
                state, g = _rng_normal(state)
                drive = omega[i_full] + inv_Npop * coup + (Ip if probe_active else 0.0)
                th[i_full] = (th[i_full] + drive * dt + sqrt_dt_sig * g) % 6.283185307179586

            # Update Kc and compute mean
            for i in range(N):
                c_th[i] = np.cos(th[i])
                s_th[i] = np.sin(th[i])

            k_sum = 0.0
            for ii in range(N_pop):
                ci = c_th[ii]
                si = s_th[ii]
                for jj in range(N_pop):
                    # cos(th2 - th1) = c2*c1 + s2*s1
                    cd = ci * c_th[N_pop + jj] + si * s_th[N_pop + jj]
                    kv = Kc[ii, jj] + (eta_r * cd - lam_r * Kc[ii, jj]) * dt
                    if kv < 0.0:
                        kv = 0.0
                    elif kv > 3.5:
                        kv = 3.5
                    Kc[ii, jj] = kv
                    k_sum += kv
            k_mean = k_sum / float(N_pop * N_pop)
            if k_mean < k_min_val:
                k_min_val = k_mean

            c1_now = 0.0
            s1_now = 0.0
            for i in range(N_pop):
                c1_now += c_th[i]
                s1_now += s_th[i]
            phi1_now = np.arctan2(s1_now, c1_now)
            dphi = (phi1_now - phi1_prev + 3.141592653589793) % 6.283185307179586 - 3.141592653589793
            phi1_prev = phi1_now
            if probe_active:
                def_acc += abs(dphi / dt)
                def_cnt += 1

            if b == 0 and abs(t - 2.0) < 0.5 * dt:
                for ii in range(N_pop):
                    for jj in range(N_pop):
                        synapse_dK_sample[ii * N_pop + jj] = Kc[ii, jj] - K_eq_mat[ii, jj]

            if (step % 10) == 0 and rec_idx < n_rec:
                ct = c1_now
                st = s1_now
                for i in range(N_pop, N):
                    ct += c_th[i]
                    st += s_th[i]
                r_g = np.sqrt(ct * ct + st * st) / float(N)
                k_mean_traces[rec_idx, b] = k_mean
                r_traces[rec_idx, b] = r_g
                rec_idx += 1

        k_nadir_trials[b] = k_min_val
        snr_trials[b] = (def_acc / float(max(1, def_cnt))) / noise_floor_freq

    return k_mean_traces, r_traces, k_nadir_trials, snr_trials, synapse_dK_sample


@numba.njit(parallel=True, fastmath=True)
def numba_controlled_multipop(indptr, indices, data, M, N_pop, K_tot, centers,
                              dt, n_warmup, n_meas, n_seeds, seed_base):
    """Parallel controlled total inter-population input scaling for fixed set size M."""
    N = M * N_pop
    inv_Npop = 1.0 / float(N_pop)
    inv_N = 1.0 / float(N)
    K_pair = K_tot / float(M - 1)

    rg_out = np.empty(n_seeds, dtype=np.float64)
    rw_out = np.empty(n_seeds, dtype=np.float64)

    for s in numba.prange(n_seeds):
        state = np.uint64(seed_base * 1000003 + M * 10007 + s + 19)
        omega = np.empty(N, dtype=np.float64)
        th = np.empty(N, dtype=np.float64)
        for p in range(M):
            c_val = centers[p]
            for k in range(N_pop):
                idx = p * N_pop + k
                state, g = _rng_normal(state)
                state, u = _rng_uniform(state)
                omega[idx] = c_val + 0.1 * g
                th[idx] = 6.283185307179586 * u

        c_th = np.empty(N, dtype=np.float64)
        s_th = np.empty(N, dtype=np.float64)
        pop_c = np.empty(M, dtype=np.float64)
        pop_s = np.empty(M, dtype=np.float64)

        rg_acc = 0.0
        rw_acc = 0.0
        total_steps = n_warmup + n_meas

        for step in range(total_steps):
            tot_c = 0.0
            tot_s = 0.0
            for p in range(M):
                pc = 0.0
                ps = 0.0
                base = p * N_pop
                for k in range(N_pop):
                    idx = base + k
                    ci = np.cos(th[idx])
                    si = np.sin(th[idx])
                    c_th[idx] = ci
                    s_th[idx] = si
                    pc += ci
                    ps += si
                pop_c[p] = pc * inv_Npop
                pop_s[p] = ps * inv_Npop
                tot_c += pop_c[p]
                tot_s += pop_s[p]

            if step >= n_warmup:
                # note tot_c = sum_p <cos>_p = M * <cos>_global
                rg_acc += np.sqrt(tot_c * tot_c + tot_s * tot_s) / float(M)
                rw_sum = 0.0
                for p in range(M):
                    rw_sum += np.sqrt(pop_c[p] * pop_c[p] + pop_s[p] * pop_s[p])
                rw_acc += rw_sum / float(M)

            for p in range(M):
                oth_c = tot_c - pop_c[p]
                oth_s = tot_s - pop_s[p]
                base = p * N_pop
                for k in range(N_pop):
                    i = base + k
                    acc_c = 0.0
                    acc_s = 0.0
                    for idx in range(indptr[i], indptr[i + 1]):
                        j = indices[idx]
                        w = data[idx]
                        acc_c += w * c_th[j]
                        acc_s += w * s_th[j]
                    f_intra = inv_Npop * (c_th[i] * acc_s - s_th[i] * acc_c)
                    f_inter = K_pair * (c_th[i] * oth_s - s_th[i] * oth_c)
                    th[i] = (th[i] + (omega[i] + f_intra + f_inter) * dt) % 6.283185307179586

        rg_out[s] = rg_acc / float(n_meas)
        rw_out[s] = rw_acc / float(n_meas)

    return rg_out, rw_out


# =====================================================================
# STATISTICAL HELPERS (WILSON CI, BOOTSTRAP CI)
# =====================================================================
def wilson_binomial_ci(k_success, n_total, z=1.959963984540054):
    """Exact Wilson score 95% confidence interval for a binomial proportion."""
    p = float(k_success) / max(1, n_total)
    n = float(max(1, n_total))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half_width = (z / denom) * np.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return p, max(0.0, center - half_width), min(1.0, center + half_width)


def bootstrap_mean_ci(values, n_boot=2000, seed=42):
    """Non-parametric percentile bootstrap 95% CI for sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) <= 1 or np.allclose(arr, arr[0]):
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


# =====================================================================
# NETWORK GENERATION WITH EXACT TARGET DENSITY
# =====================================================================
def ring_distance_matrix(N):
    """Pairwise shortest distances on a 1-D periodic ring in [0, 1)."""
    pos = np.linspace(0.0, 1.0, N, endpoint=False)
    diff = np.abs(pos[:, None] - pos[None, :])
    return np.minimum(diff, 1.0 - diff)


def euclidean_2d_distance_matrix(N, seed=42):
    """Pairwise periodic Euclidean distances on a 2-D unit torus [0, 1)^2."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(N, 2))
    dx = np.abs(coords[:, 0:1] - coords[:, 0:1].T)
    dy = np.abs(coords[:, 1:2] - coords[:, 1:2].T)
    dx = np.minimum(dx, 1.0 - dx)
    dy = np.minimum(dy, 1.0 - dy)
    return np.sqrt(dx * dx + dy * dy)


def build_exact_density_matrix(N, rho_target, K0, lambda_space=LAMBDA_SPACE,
                               sigma_weight=0.3, seed=None, geometry="1d_ring"):
    """
    Generate an undirected, symmetric coupling matrix with EXACT off-diagonal density
    rho_target and zero diagonal (no self-loops).
    """
    rng = np.random.default_rng(seed)
    max_undirected = N * (N - 1) // 2
    n_target_edges = max(1, min(int(np.round(rho_target * max_undirected)), max_undirected))
    tri_i, tri_j = np.triu_indices(N, k=1)

    if geometry == "erdos_renyi":
        chosen_idx = rng.choice(len(tri_i), size=n_target_edges, replace=False)
        weights = np.full(n_target_edges, float(K0), dtype=np.float64)
    elif geometry == "2d_torus":
        dist = euclidean_2d_distance_matrix(N, seed=seed if seed is not None else 42)
        cand_dist = dist[tri_i, tri_j]
        prob_weights = np.exp(-(cand_dist ** 2) / (2.0 * (0.22 ** 2)))
        prob_norm = prob_weights / np.sum(prob_weights)
        chosen_idx = rng.choice(len(tri_i), size=n_target_edges, replace=False, p=prob_norm)
        base_weight = K0 * np.exp(-cand_dist[chosen_idx] / 0.25)
        var = rng.lognormal(mean=0.0, sigma=sigma_weight, size=n_target_edges)
        weights = base_weight * var
    else:
        dist = ring_distance_matrix(N)
        cand_dist = dist[tri_i, tri_j]
        prob_weights = np.exp(-cand_dist / lambda_space)
        prob_norm = prob_weights / np.sum(prob_weights)
        chosen_idx = rng.choice(len(tri_i), size=n_target_edges, replace=False, p=prob_norm)
        base_weight = K0 * np.exp(-cand_dist[chosen_idx] / lambda_space)
        var = rng.lognormal(mean=0.0, sigma=sigma_weight, size=n_target_edges)
        weights = base_weight * var

    A = np.zeros((N, N), dtype=np.float64)
    A[tri_i[chosen_idx], tri_j[chosen_idx]] = weights
    A[tri_j[chosen_idx], tri_i[chosen_idx]] = weights
    return A


def build_two_population_matrix(N_pop, rho_intra, K0, K_cross_val=0.0, seed_base=100):
    """Build symmetric 2-population adjacency matrix with exact internal density."""
    N = 2 * N_pop
    A = np.zeros((N, N), dtype=np.float64)
    A[:N_pop, :N_pop] = build_exact_density_matrix(N_pop, rho_intra, K0, seed=seed_base)
    A[N_pop:, N_pop:] = build_exact_density_matrix(N_pop, rho_intra, K0, seed=seed_base + 1)
    if K_cross_val > 0.0:
        A[:N_pop, N_pop:] = K_cross_val
        A[N_pop:, :N_pop] = K_cross_val
    return A


# =====================================================================
# GRAPH THEORY: CLUSTERING COEFFICIENTS, MOTIFS & NULL MODELS
# =====================================================================
def compute_clustering_coefficients(A):
    """Compute Watts-Strogatz binary & Onnela (2005) weighted clustering coefficients."""
    N = A.shape[0]
    B = (A > 0).astype(np.float64)
    deg = np.sum(B, axis=1)
    B3_diag = np.diag(B @ B @ B)
    denom_bin = deg * (deg - 1.0)
    valid_bin = denom_bin > 0
    C_i_bin = np.zeros(N)
    C_i_bin[valid_bin] = B3_diag[valid_bin] / denom_bin[valid_bin]
    C_binary = float(np.mean(C_i_bin))

    w_max = np.max(A)
    if w_max > 0:
        W_norm = A / w_max
        W_cbrt = np.cbrt(W_norm)
        W3_diag = np.diag(W_cbrt @ W_cbrt @ W_cbrt)
        C_i_wt = np.zeros(N)
        C_i_wt[valid_bin] = W3_diag[valid_bin] / denom_bin[valid_bin]
        C_weighted = float(np.mean(C_i_wt))
    else:
        C_weighted = 0.0

    return C_binary, C_weighted


def erdos_renyi_null_clustering(N, rho, n_surrogates=200, seed=123):
    """Mean and 95% CI of clustering for density-matched Erdos-Renyi random graphs."""
    rng = np.random.default_rng(seed)
    max_edges = N * (N - 1) // 2
    n_edges = int(np.round(rho * max_edges))
    tri_i, tri_j = np.triu_indices(N, k=1)

    c_vals = []
    for _ in range(n_surrogates):
        idx = rng.choice(max_edges, size=n_edges, replace=False)
        B = np.zeros((N, N), dtype=np.float64)
        B[tri_i[idx], tri_j[idx]] = 1.0
        B[tri_j[idx], tri_i[idx]] = 1.0
        deg = np.sum(B, axis=1)
        B3 = np.diag(B @ B @ B)
        denom = deg * (deg - 1.0)
        valid = denom > 0
        c_vals.append(np.mean(B3[valid] / denom[valid]))
    return float(np.mean(c_vals)), float(np.percentile(c_vals, 2.5)), float(np.percentile(c_vals, 97.5))


def compute_disynaptic_motifs(A):
    """Closed disynaptic triangle pathway count M_disyn = 1/2 sum_{i!=j} B_ij (B^2)_ij."""
    B = (A > 0).astype(np.float64)
    return int(np.sum(B * (B @ B)) // 2)


def evaluate_disynaptic_motif_enrichment(A, n_nulls=2000, seed=123):
    """Parallel Maslov-Sneppen degree-preserving null evaluation via Numba."""
    m_obs = compute_disynaptic_motifs(A)
    B_init = (A > 0).astype(np.uint8)
    N = B_init.shape[0]
    tri_i, tri_j = np.triu_indices(N, k=1)
    edge_mask = B_init[tri_i, tri_j] == 1
    u_init = tri_i[edge_mask].astype(np.int32)
    v_init = tri_j[edge_mask].astype(np.int32)

    null_counts = numba_maslov_sneppen_motifs(B_init, u_init, v_init, n_nulls, 5, seed)
    null_mean = float(np.mean(null_counts))
    null_std = float(np.std(null_counts)) if np.std(null_counts) > 0 else 1e-6
    z_score = float((m_obs - null_mean) / null_std)
    p_value = float((1.0 + np.sum(null_counts >= m_obs)) / (n_nulls + 1.0))

    return {
        "observed_motifs": m_obs,
        "null_mean": null_mean,
        "null_std": null_std,
        "z_score": z_score,
        "p_value": p_value,
        "n_nulls": n_nulls,
    }


# =====================================================================
# GENUINE PROGRESSIVE PRUNING & ABLATION SUITE (50 GRAPHS x 500 NULLS)
# =====================================================================
def run_progressive_pruning(N=N_TOTAL, t_steps=100, seed=42, rule="composite", geometry="1d_ring"):
    """
    Strict monotonic edge elimination: E(t_2) subset of E(t_1) for t_2 > t_1.
    Supports ablation rules ('composite', 'phase_corr', 'weight_only', 'dist_only', 'random')
    and alternative initial geometries ('1d_ring', '2d_torus', 'erdos_renyi').
    """
    rng = np.random.default_rng(seed)
    max_undirected = N * (N - 1) // 2
    n_p7 = int(np.round(RHO_P7_8 * max_undirected))
    n_p25 = int(np.round(RHO_P18_25 * max_undirected))
    n_p50 = int(np.round(RHO_P45_50 * max_undirected))

    t_empirical = np.array([0.0, 25.0, 100.0])
    y_empirical = np.array([n_p7, n_p25, n_p50], dtype=float)

    def exp_func(t, a, tau, c):
        return a * np.exp(-t / tau) + c

    popt, _ = curve_fit(exp_func, t_empirical, y_empirical,
                        p0=[n_p7 - n_p50, 25.0, n_p50], maxfev=10000)

    k_init = 1.0 if geometry == "erdos_renyi" else K0_FIXED
    A = build_exact_density_matrix(N, RHO_P7_8, k_init, seed=seed, geometry=geometry)
    if geometry == "2d_torus":
        dist = euclidean_2d_distance_matrix(N, seed=seed)
    else:
        dist = ring_distance_matrix(N)

    tri_i, tri_j = np.triu_indices(N, k=1)
    active_mask = A[tri_i, tri_j] > 0
    current_edge_indices = np.where(active_mask)[0]

    omega_dyn = rng.normal(0.0, 0.35, N)
    th_dyn = rng.uniform(0.0, 2.0 * np.pi, N)

    t_eval = np.linspace(0.0, 100.0, t_steps)
    history_A = []
    density_history = []
    cc_binary_history = []
    cc_weighted_history = []

    for idx, t in enumerate(t_eval):
        target_edges = int(np.round(exp_func(t, *popt)))
        target_edges = max(n_p50, min(n_p7, target_edges))

        if len(current_edge_indices) > target_edges:
            n_to_remove = len(current_edge_indices) - target_edges
            ei = tri_i[current_edge_indices]
            ej = tri_j[current_edge_indices]
            w_current = A[ei, ej]
            d_current = dist[ei, ej]

            if rule == "composite":
                pruning_score = w_current / (d_current + 0.05)
            elif rule == "weight_only":
                pruning_score = w_current
            elif rule == "dist_only":
                pruning_score = 1.0 / (d_current + 0.05)
            elif rule == "random":
                pruning_score = rng.uniform(0.0, 1.0, size=len(current_edge_indices))
            elif rule == "phase_corr":
                B_cur = (A > 0).astype(np.float64) * 0.85
                th_dyn, pruning_score = _numba_phase_corr_scores(
                    B_cur, ei.astype(np.int32), ej.astype(np.int32),
                    th_dyn, omega_dyn, 80, 0.03, 0.05, seed * 1009 + idx + 1
                )
            else:
                raise ValueError(f"Unknown pruning rule: {rule}")

            prune_order = np.argsort(pruning_score)
            drop_subidx = prune_order[:n_to_remove]
            dropped_edges = current_edge_indices[drop_subidx]
            A[tri_i[dropped_edges], tri_j[dropped_edges]] = 0.0
            A[tri_j[dropped_edges], tri_i[dropped_edges]] = 0.0
            current_edge_indices = current_edge_indices[prune_order[n_to_remove:]]

        realized_density = len(current_edge_indices) / max_undirected
        density_history.append(realized_density)
        c_bin, c_wt = compute_clustering_coefficients(A)
        cc_binary_history.append(c_bin)
        cc_weighted_history.append(c_wt)

        if idx == 0 or idx == int(t_steps * 0.25) or idx == (t_steps - 1):
            history_A.append((t, realized_density, A.copy()))

    return (
        t_eval,
        np.array(density_history),
        np.array(cc_binary_history),
        np.array(cc_weighted_history),
        history_A,
    )


def run_pruning_ablation_suite(n_graphs=50, n_nulls=500, seed_base=500):
    """
    Tests 7 pruning rules & alternative graph geometries across 50 independent graph
    realizations x 500 Maslov-Sneppen surrogates each (= 175,000 null evaluations).
    """
    configs = [
        ("Composite (1D Ring)", "composite", "1d_ring"),
        ("Pure Phase-Corr (1D Ring)", "phase_corr", "1d_ring"),
        ("Weight-Only (1D Ring)", "weight_only", "1d_ring"),
        ("Distance-Only (1D Ring)", "dist_only", "1d_ring"),
        ("Random Pruning (1D Null)", "random", "1d_ring"),
        ("2D Torus + Phase-Corr", "phase_corr", "2d_torus"),
        ("Erdos-Renyi + Phase-Corr", "phase_corr", "erdos_renyi"),
    ]
    rows = []
    for label, rule, geom in configs:
        c_bins, c_wts, m_obs_list, m_null_list, z_list, p_list = [], [], [], [], [], []
        cc_trajs = []
        n_steps_rule = 20 if rule == "phase_corr" else 40
        for g in range(n_graphs):
            t_ev, _, c_b, c_w, snaps = run_progressive_pruning(
                N=N_TOTAL, t_steps=n_steps_rule, seed=seed_base + g, rule=rule, geometry=geom
            )
            A_mat = snaps[-1][2]
            c_bins.append(c_b[-1])
            c_wts.append(c_w[-1])
            cc_trajs.append(c_b)
            enr = evaluate_disynaptic_motif_enrichment(A_mat, n_nulls=n_nulls, seed=seed_base * 100 + g)
            m_obs_list.append(enr["observed_motifs"])
            m_null_list.append(enr["null_mean"])
            z_list.append(enr["z_score"])
            p_list.append(enr["p_value"])

        cb_m, cb_lo, cb_hi = bootstrap_mean_ci(c_bins, seed=seed_base)
        cw_m, cw_lo, cw_hi = bootstrap_mean_ci(c_wts, seed=seed_base)
        z_m, z_lo, z_hi = bootstrap_mean_ci(z_list, seed=seed_base)
        m_m, _, _ = bootstrap_mean_ci(m_obs_list, seed=seed_base)
        mn_m, _, _ = bootstrap_mean_ci(m_null_list, seed=seed_base)

        rows.append({
            "condition": label,
            "rule": rule,
            "geometry": geom,
            "n_graphs": n_graphs,
            "n_nulls_per_graph": n_nulls,
            "c_binary_mean": cb_m,
            "c_binary_ci_low": cb_lo,
            "c_binary_ci_high": cb_hi,
            "c_weighted_mean": cw_m,
            "c_weighted_ci_low": cw_lo,
            "c_weighted_ci_high": cw_hi,
            "motifs_obs_mean": m_m,
            "motifs_null_mean": mn_m,
            "z_score_mean": z_m,
            "z_score_ci_low": z_lo,
            "z_score_ci_high": z_hi,
            "p_value_median": float(np.median(p_list)),
            "t_grid": t_ev,
            "c_binary_traj": np.mean(np.array(cc_trajs), axis=0),
        })
    return rows


# =====================================================================
# SINGLE-TRAJECTORY STEP, ORDER PARAMETERS, & CONTROLLED M-SCALING
# =====================================================================
def kuramoto_step_vectorized(theta, omega, A, inv_Npop, dt, sigma=0.0, I_ext=None, rng=None):
    """Single-trajectory vectorized Euler-Maruyama Kuramoto step."""
    Z = np.exp(1j * theta)
    AZ = A @ Z
    coupling = np.imag(AZ * np.conj(Z))
    dtheta = (omega + inv_Npop * coupling) * dt
    if I_ext is not None:
        dtheta += I_ext * dt
    if sigma > 0.0:
        noise = rng.standard_normal(len(theta)) if rng is not None else np.random.randn(len(theta))
        dtheta += sigma * np.sqrt(dt) * noise
    return (theta + dtheta) % (2.0 * np.pi)


def compute_order_parameters(theta, N_pop):
    """Compute r_global, r_within, r1, r2, and wrapped centroid lag Delta_phi."""
    Z = np.exp(1j * theta)
    r_global = float(np.abs(np.mean(Z)))
    z1 = np.mean(Z[:N_pop])
    z2 = np.mean(Z[N_pop:])
    r1 = float(np.abs(z1))
    r2 = float(np.abs(z2))
    r_within = 0.5 * (r1 + r2)
    delta_phi = np.angle(z1) - np.angle(z2)
    delta_phi = (delta_phi + np.pi) % (2.0 * np.pi) - np.pi
    return r_global, r_within, r1, r2, delta_phi


def run_controlled_multipop_scaling(M_values=(2, 3, 4, 5), n_seeds=100, seed_base=42):
    """
    Parallel size-controlled multi-population scaling across M in {2,3,4,5} with n_seeds = 100
    realizations per (M, K_tot) point (= 5,200 full ensemble runs).
    """
    N_pop = N_POP
    dt = 0.015
    k_tot_grid = np.linspace(0.0, 3.0, 13)
    controlled_rows = []
    unnorm_rows = []

    A_intras = [
        sp.csr_matrix(build_exact_density_matrix(N_pop, RHO_P45_50, K0_FIXED, seed=200 + p))
        for p in range(max(M_values))
    ]
    A_intra_block = sp.block_diag(A_intras, format="csr")

    for M in M_values:
        N = M * N_pop
        A_sub_intra = A_intra_block[:N, :N].tocsr()
        indptr = A_sub_intra.indptr.astype(np.int32)
        indices = A_sub_intra.indices.astype(np.int32)
        data = A_sub_intra.data.astype(np.float64)
        centers = np.linspace(-1.0, 1.0, M).astype(np.float64)

        for k_idx, K_tot in enumerate(k_tot_grid):
            rg_seed, rw_seed = numba_controlled_multipop(
                indptr, indices, data, M, N_pop, float(K_tot), centers,
                dt, 1800, 300, n_seeds, seed_base + k_idx * 37
            )
            rg_m, rg_lo, rg_hi = bootstrap_mean_ci(rg_seed, seed=seed_base + k_idx)
            rw_m, rw_lo, rw_hi = bootstrap_mean_ci(rw_seed, seed=seed_base + k_idx)
            controlled_rows.append({
                "M_populations": M,
                "n_seeds": n_seeds,
                "K_tot": float(K_tot),
                "K_pair": float(K_tot / float(M - 1)),
                "r_global_mean": rg_m,
                "r_global_ci_low": rg_lo,
                "r_global_ci_high": rg_hi,
                "r_within_mean": rw_m,
                "r_within_ci_low": rw_lo,
                "r_within_ci_high": rw_hi,
            })

        K_unnorm_tot = (M - 1) * 0.50
        match = min([r for r in controlled_rows if r["M_populations"] == M],
                    key=lambda r: abs(r["K_tot"] - K_unnorm_tot))
        unnorm_rows.append({
            "M_populations": M,
            "n_seeds": n_seeds,
            "K_pair_fixed": 0.50,
            "K_tot_effective": K_unnorm_tot,
            "r_global_mean": match["r_global_mean"],
            "r_global_ci_low": match["r_global_ci_low"],
            "r_global_ci_high": match["r_global_ci_high"],
            "r_within_mean": match["r_within_mean"],
        })

    return controlled_rows, unnorm_rows


# =====================================================================
# POTENTIAL ENERGY LANDSCAPE (EQUATION 16)
# =====================================================================
def compute_potential_energy(A, theta):
    """Exact Kuramoto Lyapunov energy E(theta) = -1/(2N) sum_{i,j} A_ij cos(theta_j - theta_i)."""
    N = A.shape[0]
    Z = np.exp(1j * theta)
    AZ = A @ Z
    return float(-np.real(np.sum(np.conj(Z) * AZ)) / (2.0 * N))


# =====================================================================
# SURVIVAL ANALYSIS: KAPLAN-MEIER, GREENWOOD CI & RMST BOOTSTRAP CI
# =====================================================================
def kaplan_meier_rmst(times, events, t_max=50.0, n_boot=2000, seed=42):
    """
    Non-parametric Kaplan-Meier survival estimator with Greenwood 95% pointwise
    confidence bands and percentile-bootstrap 95% CI for Restricted Mean Survival Time (RMST).
    Returns: rmst, time_pts, s_curve, rmst_ci_low, rmst_ci_high, s_ci_low, s_ci_high
    """
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=bool)
    n = len(times)

    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order]

    unique_times, idx_start = np.unique(t_sorted, return_index=True)
    counts = np.diff(np.append(idx_start, n))

    s_t = 1.0
    greenwood_sum = 0.0
    s_curve = [1.0]
    s_lo = [1.0]
    s_hi = [1.0]
    time_pts = [0.0]

    for ut, start_idx, count in zip(unique_times, idx_start, counts):
        if ut > t_max:
            break
        n_at_risk = float(n - start_idx)
        n_events = float(np.sum(e_sorted[start_idx:start_idx + count]))
        if n_at_risk > 0:
            s_t *= (1.0 - n_events / n_at_risk)
            if (n_at_risk - n_events) > 0:
                greenwood_sum += n_events / (n_at_risk * (n_at_risk - n_events))
        se_s = s_t * np.sqrt(max(0.0, greenwood_sum))
        time_pts.append(float(ut))
        s_curve.append(float(s_t))
        s_lo.append(float(max(0.0, s_t - 1.96 * se_s)))
        s_hi.append(float(min(1.0, s_t + 1.96 * se_s)))

    if time_pts[-1] < t_max:
        time_pts.append(float(t_max))
        s_curve.append(s_curve[-1])
        s_lo.append(s_lo[-1])
        s_hi.append(s_hi[-1])

    time_pts = np.asarray(time_pts)
    s_curve = np.asarray(s_curve)
    s_lo = np.asarray(s_lo)
    s_hi = np.asarray(s_hi)
    # Exact Riemann step integral for right-continuous Kaplan-Meier step function ('post')
    rmst = float(np.sum(s_curve[:-1] * np.diff(time_pts)))

    rng = np.random.default_rng(seed)
    idx_b = rng.integers(0, n, size=(n_boot, n))
    t_b = np.minimum(times[idx_b], t_max)
    boot_rmsts = np.mean(t_b, axis=1)
    rmst_ci_lo, rmst_ci_hi = np.percentile(boot_rmsts, [2.5, 97.5])

    return rmst, time_pts, s_curve, float(rmst_ci_lo), float(rmst_ci_hi), s_lo, s_hi


# =====================================================================
# GLOBAL SENSITIVITY: PARTIAL RANK CORRELATION COEFFICIENTS (PRCC)
# =====================================================================
def compute_prcc(X, y):
    """Partial Rank Correlation Coefficients (PRCC) across Latin-hypercube parameters."""
    n_samples, n_params = X.shape
    X_ranked = np.apply_along_axis(stats.rankdata, 0, X)
    y_ranked = stats.rankdata(y)
    prcc_vals = np.zeros(n_params)
    p_vals = np.zeros(n_params)

    for j in range(n_params):
        other_cols = [k for k in range(n_params) if k != j]
        X_design = np.column_stack([np.ones(n_samples), X_ranked[:, other_cols]])
        beta_x, _, _, _ = np.linalg.lstsq(X_design, X_ranked[:, j], rcond=None)
        res_x = X_ranked[:, j] - X_design @ beta_x
        beta_y, _, _, _ = np.linalg.lstsq(X_design, y_ranked, rcond=None)
        res_y = y_ranked - X_design @ beta_y
        r, p = stats.pearsonr(res_x, res_y)
        prcc_vals[j] = r
        p_vals[j] = p

    return prcc_vals, p_vals
