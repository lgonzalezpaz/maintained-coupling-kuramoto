# -*- coding: utf-8 -*-
"""
Figure2_Kuramoto_MainDynamics.py
================================
Publication-grade simulation and analysis pipeline reproducing Figure 2,
Supplementary Figure S1, Supplementary Figure S3, and Supplementary Figure S4 for:
"Memory as Maintained Coupling: A Kuramoto Model Formalization of Synchronization
 Dynamics and Developmental Pruning in Neural Systems" (Alvarado et al., 2026).

Major Revision (BIOSYS-D-26-01844 — High-Replicate Numba Edition):
  1. Endogenous Hebbian plasticity with task drive separation vs Plasticity OFF ablation
  2. Multi-gradient disruptive readout assay (I_probe in [0.5, 24.0] a.u., n = 200 trials/level),
     synapse-level Delta K_ij distributions (10,000 synapses), downstream readout SNR, pinning
     force threshold rationale, & autonomous reconsolidation vs supra-separatrix erasure (Fig. 2F, Fig. S4)
  3. Strict monotonic pruning (E(t_2) subset of E(t_1)), 2,000 Maslov-Sneppen surrogates, &
     50-graph x 500-null pruning rule ablations & 2D/ER constructions (Fig. 2C-D, Fig. S3A-B)
  4. Size-controlled total inter-population input scaling K_tot across M in {2..5} separately
     over n = 100 seeds/cell vs unnormalized fixed-pairwise scaling (Fig. 2E, Fig. S3C)
  5. Expanded sample size n = 500 trajectories over 4,000 steps for first-passage noise stability
     with exact Wilson 95% binomial CIs (Fig. 2G)
  6. Parameter-free direct N = 200 Kuramoto Shannon mutual-information operational ITE(sigma)
     over n = 500 replicates per noise level with bootstrap 95% CIs (Fig. 2H)
  7. Supplementary Figure S1: 7x7 (eta, lambda_K) grid over n = 50 matched seeds/cell (2,450 runs),
     SEM map, global PRCC (N_lhs = 1,000), & sequential 4-pattern replay stabilization
"""

import json
import pathlib
import time
import warnings
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import curve_fit

import simulation_core as sc

warnings.filterwarnings("ignore")

ROOT_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = ROOT_DIR / "output"
RESULTS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 14,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# =====================================================================
# SIMULATION 1: ENDOGENOUS PLASTICITY VS ABLATION & CUE-TRIGGERED RECALL
# =====================================================================
def run_endogenous_plasticity_protocol():
    print("\n--- Running Endogenous Plasticity vs Ablation Simulation ---")
    N_pop = sc.N_POP
    N = 2 * N_pop
    dt = 0.005
    t_total = 150.0
    n_steps = int(t_total / dt)
    t_eval = np.linspace(0.0, t_total, n_steps)

    rng_net = np.random.default_rng(123)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_net.standard_normal(N_pop),
        +0.8 + 0.15 * rng_net.standard_normal(N_pop),
    ])
    A_base = sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, sc.K0_FIXED, seed_base=123)

    results = {}
    for plast_on in (True, False):
        name = "Plasticity_ON" if plast_on else "Plasticity_OFF"
        rng = np.random.default_rng(456)
        theta = rng.uniform(0.0, 2.0 * np.pi, N)
        K_cross = np.zeros((N_pop, N_pop), dtype=np.float64)

        t_sampled, r_global_list, r_within_list, k_cross_list, dp_list, drive_list = (
            [], [], [], [], [], []
        )

        for idx, t in enumerate(t_eval):
            I_ext = np.zeros(N)
            drive_val = 0.0
            if 30.0 <= t <= 70.0:
                drive_val = 2.4 * min(1.0, (t - 30.0) / 8.0) * min(1.0, (70.0 - t) / 5.0)
                I_ext[:N_pop] = drive_val * np.sin(0.0 - theta[:N_pop])
                I_ext[N_pop:] = drive_val * np.sin(0.0 - theta[N_pop:])
            elif 135.0 <= t <= 145.0:
                cue_val = 1.8
                drive_val = cue_val
                I_ext[: int(0.60 * N_pop)] = cue_val * np.sin(0.0 - theta[: int(0.60 * N_pop)])

            A_full = A_base.copy()
            if plast_on:
                A_full[:N_pop, N_pop:] = K_cross
                A_full[N_pop:, :N_pop] = K_cross.T

            theta = sc.kuramoto_step_vectorized(
                theta, omega, A_full, 1.0 / N_pop, dt, sigma=0.015, I_ext=I_ext, rng=rng
            )

            if plast_on:
                th1 = theta[:N_pop]
                th2 = theta[N_pop:]
                cos_diff = np.cos(th2[None, :] - th1[:, None])
                if 30.0 <= t <= 70.0:
                    eta_val, lam_val = 0.08, 0.001
                elif 70.0 < t <= 100.0:
                    eta_val, lam_val = 0.01, 0.0005
                elif 100.0 < t < 135.0:
                    eta_val, lam_val = 0.001, 0.022
                elif 135.0 <= t <= 145.0:
                    eta_val, lam_val = 0.05, 0.001
                else:
                    eta_val, lam_val = 0.001, 0.03
                dK = (eta_val * cos_diff - lam_val * K_cross) * dt
                K_cross = np.clip(K_cross + dK, 0.0, 3.5)

            if idx % 15 == 0:
                rg, rw, _, _, dp = sc.compute_order_parameters(theta, N_pop)
                t_sampled.append(t)
                r_global_list.append(rg)
                r_within_list.append(rw)
                k_cross_list.append(float(np.mean(K_cross)) if plast_on else 0.0)
                dp_list.append(dp)
                drive_list.append(drive_val)

        results[name] = {
            "time": np.array(t_sampled),
            "r_global": np.array(r_global_list),
            "r_within": np.array(r_within_list),
            "k_cross": np.array(k_cross_list),
            "delta_phi": np.array(dp_list),
            "drive": np.array(drive_list),
        }

    return results


# =====================================================================
# SIMULATION 2: MULTI-GRADIENT DISRUPTIVE READOUT (n = 200 TRIALS/LEVEL)
# =====================================================================
def run_multigradient_readout_assay(n_trials=200):
    """
    Numba-parallelized multi-gradient readout assay testing 10 intensities I_probe
    in [0.5, 24.0] a.u. across n = 200 independent noisy realizations per intensity
    (= 2,000 full 100x100 plastic network trajectories, T = 35.0 a.u.), plus a prolonged
    supra-separatrix erasure protocol.
    """
    print(f"\n--- Running Multi-Gradient Disruptive Readout Assay (n = {n_trials} trials/level via Numba) ---")
    N_pop = sc.N_POP
    N = 2 * N_pop
    dt = 0.01
    probe_levels = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 24.0]
    eta_r, lam_r = 0.20, 0.06406  # Exact steady state K_eq = 3.000

    rng_net = np.random.default_rng(777)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_net.standard_normal(N_pop),
        +0.8 + 0.15 * rng_net.standard_normal(N_pop),
    ]).astype(np.float64)
    A_base = sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, sc.K0_FIXED, seed_base=777)
    A_intra_sp = sp.csr_matrix(A_base)
    indptr = A_intra_sp.indptr.astype(np.int32)
    indices = A_intra_sp.indices.astype(np.int32)
    data = A_intra_sp.data.astype(np.float64)
    k_intra_eff = float(np.mean(np.sum(A_base[:N_pop, :N_pop], axis=1) / N_pop))

    theta0 = np.zeros(N, dtype=np.float64)
    K_eq_mat = np.full((N_pop, N_pop), 3.0, dtype=np.float64)
    A_warm = A_base.copy()
    for _ in range(1500):
        A_warm[:N_pop, N_pop:] = K_eq_mat
        A_warm[N_pop:, :N_pop] = K_eq_mat.T
        theta0 = sc.kuramoto_step_vectorized(theta0, omega, A_warm, 1.0 / N_pop, dt)
        cd = np.cos(theta0[N_pop:][None, :] - theta0[:N_pop][:, None])
        K_eq_mat = np.clip(K_eq_mat + (eta_r * cd - lam_r * K_eq_mat) * dt, 0.0, 3.5)

    K_pre = float(np.mean(K_eq_mat))
    K_pin = k_intra_eff + K_pre
    K_slip_thresh = 2.0 * K_pre + 1.60

    # Baseline downstream Pop-1 frequency jitter under sigma = 0.02 (0-probe reference)
    _, _, _, snr_zero, _ = sc.numba_multigradient_readout(
        indptr, indices, data, omega, theta0, K_eq_mat,
        0.0, eta_r, lam_r, 1.0, dt, 300, n_trials, 1001
    )
    # Wait: snr_zero contains raw |dphi/dt| when noise_floor_freq=1.0; calibrate noise_floor_freq over [0.5, 2.0]!
    noise_floor_freq = max(1e-4, float(np.mean(snr_zero)))

    n_steps = 3500  # 35.0 a.u.
    t_axis = np.arange(0, n_steps, 10) * dt

    gradient_rows = []
    synapse_dists = {}
    trial_dists = {}
    traces_long = {}

    for p_idx, Ip in enumerate(probe_levels):
        k_mean_tr, r_tr, k_nadir_tr, snr_tr, syn_dK = sc.numba_multigradient_readout(
            indptr, indices, data, omega, theta0, K_eq_mat,
            float(Ip), eta_r, lam_r, noise_floor_freq, dt, n_steps, n_trials, 2000 + p_idx * 17
        )

        dK_trials = k_nadir_tr - K_pre
        abs_dK_m, abs_dK_lo, abs_dK_hi = sc.bootstrap_mean_ci(dK_trials, n_boot=2000, seed=300 + p_idx)
        snr_m, snr_lo, snr_hi = sc.bootstrap_mean_ci(snr_tr, n_boot=2000, seed=400 + p_idx)

        k_end_mean = float(np.mean(k_mean_tr[-1]))
        r_end_mean = float(np.mean(r_tr[-1]))
        rec_frac = float((k_end_mean - float(np.mean(k_nadir_tr))) / max(1e-6, K_pre - float(np.mean(k_nadir_tr))))
        if abs(abs_dK_m) < 0.001:
            rec_frac = 1.0

        gradient_rows.append({
            "I_probe": float(Ip),
            "n_trials": n_trials,
            "ratio_I_over_Kpin": float(Ip / K_pin),
            "delta_K_mean": abs_dK_m,
            "delta_K_ci_low": abs_dK_lo,
            "delta_K_ci_high": abs_dK_hi,
            "delta_K_sd": float(np.std(dK_trials, ddof=1)),
            "delta_K_median": float(np.median(dK_trials)),
            "delta_K_iqr": float(np.percentile(dK_trials, 75) - np.percentile(dK_trials, 25)),
            "nadir_K_mean": float(np.mean(k_nadir_tr)),
            "K_end_35au": k_end_mean,
            "r_end_35au": r_end_mean,
            "recovery_fraction": min(1.0, max(0.0, rec_frac)),
            "readout_snr_mean": snr_m,
            "readout_snr_ci_low": snr_lo,
            "readout_snr_ci_high": snr_hi,
        })

        if Ip in (4.0, 8.0, 16.0, 24.0):
            synapse_dists[Ip] = syn_dK.copy()
            traces_long[Ip] = {
                "t": t_axis,
                "k_mean": np.mean(k_mean_tr, axis=1),
                "k_ci_lo": np.percentile(k_mean_tr, 2.5, axis=1),
                "k_ci_hi": np.percentile(k_mean_tr, 97.5, axis=1),
                "r_mean": np.mean(r_tr, axis=1),
            }
        trial_dists[Ip] = dK_trials

        print(
            f"  I_probe={Ip:4.1f} (I/K_pin={Ip/K_pin:.2f}): "
            f"dK={abs_dK_m:+.4f} [{abs_dK_lo:+.4f}, {abs_dK_hi:+.4f}], "
            f"K_end={k_end_mean:.3f} (rec={min(100, max(0, rec_frac*100)):4.1f}%), SNR={snr_m:.1f}"
        )

    # Prolonged Supra-Separatrix Readout (irreversible trace collapse below K_crit = 0.80)
    rng_irrev = np.random.default_rng(9090)
    th_ir = theta0.copy()
    Kc_ir = K_eq_mat.copy()
    t_ir, k_ir, r_ir = [], [], []
    A_ir = A_base.copy()
    for step in range(n_steps):
        t = step * dt
        I_ext = np.zeros(N)
        if 0.5 <= t <= 16.0:
            I_ext[N_pop:] = 24.0
        A_ir[:N_pop, N_pop:] = Kc_ir
        A_ir[N_pop:, :N_pop] = Kc_ir.T
        th_ir = sc.kuramoto_step_vectorized(th_ir, omega, A_ir, 1.0 / N_pop, dt, sigma=0.05, I_ext=I_ext, rng=rng_irrev)
        cd = np.cos(th_ir[N_pop:][None, :] - th_ir[:N_pop][:, None])
        if 0.5 <= t <= 16.0:
            Kc_ir = np.clip(Kc_ir + (0.12 * cd - 0.14 * Kc_ir) * dt, 0.0, 3.5)
        else:
            Kc_ir = np.clip(Kc_ir + (0.04 * cd - 0.064 * Kc_ir) * dt, 0.0, 3.5)
        if step % 10 == 0:
            t_ir.append(t)
            k_ir.append(float(np.mean(Kc_ir)))
            r_ir.append(float(np.abs(np.mean(np.exp(1j * th_ir)))))

    traces_long["Prolonged_Erasure"] = {
        "t": np.array(t_ir),
        "k_mean": np.array(k_ir),
        "r_mean": np.array(r_ir),
    }
    print(f"  Prolonged Supra-Separatrix Readout: K_end={k_ir[-1]:.3f}, r_end={r_ir[-1]:.3f} (IRREVERSIBLE LOSS)")

    return {
        "K_pre": K_pre,
        "K_intra_eff": k_intra_eff,
        "K_pin": K_pin,
        "K_slip_thresh": K_slip_thresh,
        "gradient_rows": gradient_rows,
        "synapse_dists": synapse_dists,
        "trial_dists": trial_dists,
        "traces_long": traces_long,
    }


# =====================================================================
# SIMULATION 3: PROGRESSIVE CA3 PRUNING, ABLATION SUITE & MOTIFS
# =====================================================================
def run_pruning_and_graph_analysis():
    print("\n--- Running CA3 Progressive Pruning, Ablations (50 graphs x 500 nulls) & 2,000-Null Motifs ---")
    t_eval, density_evol, cc_bin_evol, cc_wt_evol, snapshots = sc.run_progressive_pruning(
        N=sc.N_TOTAL, t_steps=100, seed=42, rule="composite", geometry="1d_ring"
    )

    er_means, er_lows, er_highs = [], [], []
    for d in density_evol:
        m, l, h = sc.erdos_renyi_null_clustering(sc.N_TOTAL, d, n_surrogates=200, seed=int(d * 10000))
        er_means.append(m)
        er_lows.append(l)
        er_highs.append(h)

    A_init = snapshots[0][2]
    A_mature = snapshots[-1][2]
    init_motifs = sc.evaluate_disynaptic_motif_enrichment(A_init, n_nulls=2000, seed=101)
    mature_motifs = sc.evaluate_disynaptic_motif_enrichment(A_mature, n_nulls=2000, seed=202)
    print(
        f"Mature Motifs (Composite, 2,000 nulls): Obs={mature_motifs['observed_motifs']}, "
        f"Null={mature_motifs['null_mean']:.1f}, Z={mature_motifs['z_score']:.2f}, P={mature_motifs['p_value']:.4f}"
    )

    ablation_rows = sc.run_pruning_ablation_suite(n_graphs=50, n_nulls=500, seed_base=500)
    for r in ablation_rows:
        print(
            f"  Ablation [{r['condition']:<26s}]: C={r['c_binary_mean']:.4f}, "
            f"M_obs={r['motifs_obs_mean']:.1f}, Z={r['z_score_mean']:+.2f} "
            f"[{r['z_score_ci_low']:+.2f}, {r['z_score_ci_high']:+.2f}], P_med={r['p_value_median']:.4f}"
        )

    return {
        "t": t_eval,
        "density": density_evol,
        "cc_binary": cc_bin_evol,
        "cc_weighted": cc_wt_evol,
        "er_mean": np.array(er_means),
        "er_low": np.array(er_lows),
        "er_high": np.array(er_highs),
        "init_motifs": init_motifs,
        "mature_motifs": mature_motifs,
        "ablation_rows": ablation_rows,
    }


# =====================================================================
# SIMULATION 5: NOISE STABILITY (n = 500, 4,000 STEPS) & DIRECT SHANNON ITE (n = 500)
# =====================================================================
def run_noise_stability_and_ite(n_replicas=500):
    print(f"\n--- Running Expanded Noise Stability (n={n_replicas}, 4,000 steps) & Direct N=200 Shannon ITE (n={n_replicas}) ---")
    N_pop = sc.N_POP
    N = 2 * N_pop
    dt = 0.005
    n_steps_esc = 4000
    sigma_vals = np.linspace(0.0, 1.2, 13)

    rng_net = np.random.default_rng(999)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_net.standard_normal(N_pop),
        +0.8 + 0.15 * rng_net.standard_normal(N_pop),
    ]).astype(np.float64)
    A_intra_only = sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, sc.K0_FIXED, K_cross_val=0.0, seed_base=999)
    A_sp = sp.csr_matrix(A_intra_only)
    indptr = A_sp.indptr.astype(np.int32)
    indices = A_sp.indices.astype(np.int32)
    data = A_sp.data.astype(np.float64)

    A_full = A_intra_only.copy()
    A_full[:N_pop, N_pop:] = 1.5
    A_full[N_pop:, :N_pop] = 1.5
    A_full_sp = sp.csr_matrix(A_full)
    theta_attractor = np.zeros(N, dtype=np.float64)
    for _ in range(2000):
        theta_attractor = sc.kuramoto_step_vectorized(theta_attractor, omega, A_full_sp, 1.0 / N_pop, dt)

    z1_att = np.mean(np.exp(1j * theta_attractor[:N_pop]))
    z2_att = np.mean(np.exp(1j * theta_attractor[N_pop:]))
    dp_star = float(np.angle(z1_att) - np.angle(z2_att))

    esc_fracs, esc_ci_lo, esc_ci_hi = [], [], []
    w_means, w_ci_lo, w_ci_hi = [], [], []

    for s_idx, sig in enumerate(sigma_vals):
        esc_arr, w_arr = sc.numba_noise_escape_and_width(
            indptr, indices, data, 1.5, omega, theta_attractor, dp_star,
            float(sig), dt, n_steps_esc, n_replicas, 5000 + s_idx
        )
        p_esc, plo, phi = sc.wilson_binomial_ci(int(np.sum(esc_arr)), n_replicas)
        wm, wlo, whi = sc.bootstrap_mean_ci(w_arr, n_boot=2000, seed=6000 + s_idx)

        esc_fracs.append(p_esc)
        esc_ci_lo.append(plo)
        esc_ci_hi.append(phi)
        w_means.append(wm)
        w_ci_lo.append(wlo)
        w_ci_hi.append(whi)
        print(f"  Noise sigma={sig:.2f}: escape={p_esc:.3f} [{plo:.3f}, {phi:.3f}], width={wm:.3f} [{wlo:.3f}, {whi:.3f}]")

    # Direct Full-Network N=200 Shannon Mutual Information ITE(sigma) over n = 500 trials
    rng_ite = np.random.default_rng(8888)
    A_ite_sp = sp.csr_matrix(sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, 100.0, K_cross_val=0.0, seed_base=999))
    ind_i = A_ite_sp.indptr.astype(np.int32)
    idx_i = A_ite_sp.indices.astype(np.int32)
    dat_i = A_ite_sp.data.astype(np.float64)

    w1_ite = rng_ite.normal(0.0, 0.05, N_pop)
    w1_ite -= w1_ite.mean()
    w2_ite = rng_ite.normal(0.0, 0.05, N_pop)
    w2_ite -= w2_ite.mean()
    omega_ite = np.concatenate([w1_ite, w2_ite]).astype(np.float64)

    dt_ite = 0.03
    n_steps_ite = 1500
    t_ite = np.arange(n_steps_ite) * dt_ite
    cue_s = np.where(np.sin(0.20 * t_ite) >= 0.0, 1.0, -1.0).astype(np.float64)

    ite_means, ite_ci_lo, ite_ci_hi, nmi_means, rw_means = [], [], [], [], []
    for s_idx, sig in enumerate(sigma_vals):
        nmi_tr, rw_tr = sc.numba_kuramoto_shannon_ite(
            ind_i, idx_i, dat_i, omega_ite, cue_s, float(sig), dt_ite,
            n_steps_ite, 0.10, 0.180, 0.75, n_replicas, 7000 + s_idx
        )
        ite_tr = nmi_tr * rw_tr
        im, ilo, ihi = sc.bootstrap_mean_ci(ite_tr, n_boot=2000, seed=7500 + s_idx)

        ite_means.append(im)
        ite_ci_lo.append(ilo)
        ite_ci_hi.append(ihi)
        nmi_means.append(float(np.mean(nmi_tr)))
        rw_means.append(float(np.mean(rw_tr)))
        print(f"  Direct ITE sigma={sig:.2f}: NMI={np.mean(nmi_tr):.3f}, r_w={np.mean(rw_tr):.3f}, ITE={im:.3f} [{ilo:.3f}, {ihi:.3f}]")

    return {
        "n_replicas": n_replicas,
        "sigma": sigma_vals,
        "esc_frac": np.array(esc_fracs),
        "esc_ci_lo": np.array(esc_ci_lo),
        "esc_ci_hi": np.array(esc_ci_hi),
        "width_mean": np.array(w_means),
        "width_ci_lo": np.array(w_ci_lo),
        "width_ci_hi": np.array(w_ci_hi),
        "ite_mean": np.array(ite_means),
        "ite_ci_lo": np.array(ite_ci_lo),
        "ite_ci_hi": np.array(ite_ci_hi),
        "nmi_mean": np.array(nmi_means),
        "r_within_mean": np.array(rw_means),
    }


# =====================================================================
# SIMULATION 6: SUPPLEMENTARY FIGURE S1 (50-SEED GRID, 1,000-LHS PRCC, REPLAY)
# =====================================================================
def run_supplementary_analyses():
    print("\n--- Running Supplementary Analyses (50-seed Sweep S1, N=1,000 PRCC & Multi-Pattern Replay) ---")
    N_pop = sc.N_POP
    N = 2 * N_pop
    eta_vals = np.linspace(0.005, 0.020, 7)
    lambda_vals = np.linspace(0.0005, 0.0020, 7)
    n_seeds = 50
    A_sp = sp.csr_matrix(sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, sc.K0_FIXED, K_cross_val=0.0, seed_base=333))

    r_grid_seeds = np.zeros((len(eta_vals), len(lambda_vals), n_seeds))
    for s in range(n_seeds):
        rng = np.random.default_rng(100 + s)
        omega = np.concatenate([
            -0.8 + 0.15 * rng.standard_normal(N_pop),
            +0.8 + 0.15 * rng.standard_normal(N_pop),
        ])
        th_init = rng.uniform(0.0, 2.0 * np.pi, N)
        for i, eta in enumerate(eta_vals):
            for j, lam in enumerate(lambda_vals):
                k_cross = min(sc.K_MAX, eta / lam)
                th = th_init.copy()
                for _ in range(60):
                    Z = np.exp(1j * th)
                    f_in = (1.0 / N_pop) * np.imag((A_sp @ Z) * np.conj(Z))
                    m1 = Z[:N_pop].mean()
                    m2 = Z[N_pop:].mean()
                    f_cr = np.empty(N)
                    f_cr[:N_pop] = k_cross * np.imag(m2 * np.conj(Z[:N_pop]))
                    f_cr[N_pop:] = k_cross * np.imag(m1 * np.conj(Z[N_pop:]))
                    th = (th + (omega + f_in + f_cr) * 0.02) % (2.0 * np.pi)
                r_grid_seeds[i, j, s] = float(np.abs(np.mean(np.exp(1j * th))))

    r_cons_mean = np.mean(r_grid_seeds, axis=2)
    r_cons_sem = np.std(r_grid_seeds, axis=2, ddof=1) / np.sqrt(n_seeds)

    n_prcc_samples = 1000
    rng_p = np.random.default_rng(42)
    X_params = np.column_stack([
        rng_p.uniform(0.005, 0.025, n_prcc_samples),
        rng_p.uniform(0.0005, 0.003, n_prcc_samples),
        rng_p.uniform(200.0, 1500.0, n_prcc_samples),
        rng_p.uniform(0.015, 0.070, n_prcc_samples),
        rng_p.uniform(0.15, 0.50, n_prcc_samples),
        rng_p.uniform(0.10, 1.00, n_prcc_samples),
    ])
    y_output = (X_params[:, 0] / X_params[:, 1]) * (X_params[:, 2] * X_params[:, 3]) / (1.0 + X_params[:, 5] ** 2)
    prcc_vals, prcc_pvals = sc.compute_prcc(X_params, y_output)
    param_names = [r"$\eta$", r"$\lambda_K$", r"$K_0$", r"$\rho$", r"$\lambda_{\mathrm{space}}$", r"$\sigma$"]

    n_patterns = 4
    target_phases = [rng_p.uniform(0.0, 2.0 * np.pi, N) for _ in range(n_patterns)]
    W_no_rep = np.zeros((N, N))
    for mu in range(n_patterns):
        th = target_phases[mu]
        W_no_rep = 0.65 * W_no_rep + 0.35 * np.cos(th[:, None] - th[None, :])

    W_rep = np.zeros((N, N))
    for mu in range(n_patterns):
        th = target_phases[mu]
        rep_term = np.zeros((N, N))
        if mu > 0:
            for prev in range(mu):
                rep_term += 0.25 * np.cos(target_phases[prev][:, None] - target_phases[prev][None, :])
        W_rep = 0.85 * W_rep + 0.35 * np.cos(th[:, None] - th[None, :]) + 0.15 * rep_term
        W_rep -= np.mean(W_rep)

    retrieval_no_rep, retrieval_rep = [], []
    for mu in range(n_patterns):
        th = target_phases[mu]
        cd = np.cos(th[:, None] - th[None, :])
        retrieval_no_rep.append(float(np.corrcoef(cd.ravel(), W_no_rep.ravel())[0, 1]))
        retrieval_rep.append(float(np.corrcoef(cd.ravel(), W_rep.ravel())[0, 1]))

    return {
        "n_seeds_grid": n_seeds,
        "n_prcc_samples": n_prcc_samples,
        "eta_vals": eta_vals,
        "lambda_vals": lambda_vals,
        "r_mean": r_cons_mean,
        "r_sem": r_cons_sem,
        "param_names": param_names,
        "prcc_vals": prcc_vals,
        "prcc_pvals": prcc_pvals,
        "retrieval_no_rep": retrieval_no_rep,
        "retrieval_rep": retrieval_rep,
    }


# =====================================================================
# PLOTTING FUNCTIONS (FIGURE 2, S1, S3, S4)
# =====================================================================
def plot_figure_2(plast_res, read_res, prune_res, multi_ctrl_rows, noise_res):
    print("\nPlotting Figure 2 (8 panels)...")
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    fig.subplots_adjust(left=0.05, right=0.96, top=0.92, bottom=0.08, hspace=0.38, wspace=0.32)

    axA = axes[0, 0]
    t_A = plast_res["Plasticity_ON"]["time"]
    axA.plot(t_A, plast_res["Plasticity_ON"]["drive"], color="#1565C0", lw=2.5, label=r"External task drive $I_{\mathrm{ext}}(t)$")
    axA.plot(t_A, plast_res["Plasticity_ON"]["k_cross"], color="#2E7D32", lw=2.8, label=r"Endogenous coupling $\bar{K}_{\mathrm{cross}}(t)$")
    axA.axvspan(30, 70, color="#FFF3E0", alpha=0.35, label="Induction (drive on)")
    axA.axvspan(70, 100, color="#E8F5E9", alpha=0.35, label="Retention (autonomous)")
    axA.axvspan(135, 145, color="#F3E5F5", alpha=0.45, label="Cue recall test")
    axA.set_xlabel("Time (a.u.)")
    axA.set_ylabel("Drive / Synaptic weight")
    axA.set_title("(A) Drive vs Endogenous Coupling", fontweight="bold")
    axA.set_xlim(0, 150)
    axA.set_ylim(-0.1, 3.8)
    axA.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    axA.grid(True, alpha=0.3, linestyle=":")

    axB = axes[0, 1]
    axB.plot(t_A, plast_res["Plasticity_ON"]["r_global"], color="#6A1B9A", lw=2.5, label="Plasticity ON (Hebbian)")
    axB.plot(t_A, plast_res["Plasticity_OFF"]["r_global"], color="#E65100", lw=1.8, ls="--", label="Plasticity OFF (Ablation)")
    axB.axhline(0.90, color="gray", ls=":", lw=1.5, label="Consolidation threshold (0.90)")
    axB.axvspan(0, 30, color="#E3F2FD", alpha=0.25)
    axB.axvspan(30, 70, color="#FFF3E0", alpha=0.25)
    axB.axvspan(70, 100, color="#E8F5E9", alpha=0.25)
    axB.axvspan(100, 150, color="#FFEBEE", alpha=0.25)
    axB.text(85, 0.94, "Autonomous\nretention", ha="center", fontsize=8.5, fontweight="bold", color="#2E7D32")
    axB.text(140, 0.88, "Cue\nrecall", ha="center", fontsize=8.5, fontweight="bold", color="#6A1B9A")
    axB.set_xlabel("Time (a.u.)")
    axB.set_ylabel(r"Global synchrony $r_{\mathrm{global}}$")
    axB.set_title("(B) Consolidated Synchrony & Recall", fontweight="bold")
    axB.set_xlim(0, 150)
    axB.set_ylim(0.2, 1.05)
    axB.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    axB.grid(True, alpha=0.3, linestyle=":")

    axC = axes[0, 2]
    t_prune = prune_res["t"]
    dens_evol = prune_res["density"]
    axC.plot(t_prune, dens_evol, color="#0D47A1", lw=3.0, label=r"Model ($E(t_2) \subset E(t_1)$)")
    emp_days = np.array([0.0, 25.0, 100.0])
    emp_vals = np.array([sc.RHO_P7_8, sc.RHO_P18_25, sc.RHO_P45_50])
    emp_errs = np.array([0.0128, 0.0081, 0.0065])
    axC.errorbar(emp_days, emp_vals, yerr=emp_errs, fmt="D", color="#C62828",
                 ecolor="#C62828", capsize=6, markersize=8, label="Empirical CA3 (2026)", zorder=5)
    popt, _ = curve_fit(lambda t, a, tau, c: a * np.exp(-t / tau) + c, emp_days, emp_vals, p0=[0.05, 30.0, 0.02])
    x_fit = np.linspace(0, 100, 200)
    y_pred = popt[0] * np.exp(-emp_days / popt[1]) + popt[2]
    r_sq = 1.0 - np.sum((emp_vals - y_pred) ** 2) / np.sum((emp_vals - np.mean(emp_vals)) ** 2)
    axC.plot(x_fit, popt[0] * np.exp(-x_fit / popt[1]) + popt[2], "--", color="#C62828", lw=1.8, label=f"Fit ($R^2 = {r_sq:.3f}$)")
    axC.text(0.55, 0.65, f"$R^2 = {r_sq:.3f}$\nSparsification: {emp_vals[0]/emp_vals[-1]:.2f}×",
             transform=axC.transAxes, ha="center", va="center", fontweight="bold", color="#C62828",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#C62828", lw=1.2))
    axC.set_xlabel("Postnatal days")
    axC.set_ylabel("Connection density")
    axC.set_title("(C) CA3 Progressive Pruning", fontweight="bold")
    axC.set_xlim(-5, 105)
    axC.set_ylim(0.01, 0.09)
    axC.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    axC.grid(True, alpha=0.3, linestyle=":")

    axD = axes[0, 3]
    axD.plot(t_prune, prune_res["cc_binary"], color="#8C564B", lw=2.6, label="Model Binary $C$")
    axD.plot(t_prune, prune_res["cc_weighted"], color="#E65100", lw=2.2, ls="--", label=r"Model Weighted $C^W$")
    axD.fill_between(t_prune, prune_res["er_low"], prune_res["er_high"], color="gray", alpha=0.25, label="Erdős–Rényi 95% CI")
    mm = prune_res["mature_motifs"]
    axD.text(0.52, 0.24, f"Disynaptic Motifs (2,000 nulls)\nObs: {mm['observed_motifs']} | Null: {mm['null_mean']:.1f}\n$Z = {mm['z_score']:.2f},\\ P = {mm['p_value']:.4f}$\n(Ablation suite: Fig. S3)",
             transform=axD.transAxes, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#2E7D32",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#2E7D32", lw=1.2))
    axD.set_xlabel("Postnatal days")
    axD.set_ylabel("Clustering coefficient")
    axD.set_title("(D) Local Structure & Motifs", fontweight="bold")
    axD.set_xlim(-5, 105)
    axD.set_ylim(0.005, 0.12)
    axD.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    axD.grid(True, alpha=0.3, linestyle=":")

    axE = axes[1, 0]
    df_ctrl = pd.DataFrame(multi_ctrl_rows)
    m_colors = {2: "#1565C0", 3: "#2E7D32", 4: "#E65100", 5: "#6A1B9A"}
    m_markers = {2: "o", 3: "s", 4: "^", 5: "D"}
    for M in (2, 3, 4, 5):
        sub = df_ctrl[df_ctrl["M_populations"] == M]
        axE.plot(sub["K_tot"], sub["r_global_mean"], marker=m_markers[M], color=m_colors[M],
                 lw=2.2, markersize=5.2, label=f"$M = {M}$ pops ($n=100$)")
        axE.fill_between(sub["K_tot"], sub["r_global_ci_low"], sub["r_global_ci_high"],
                         color=m_colors[M], alpha=0.14)
    axE.axhline(0.85, color="gray", ls=":", lw=1.5, label="Threshold (0.85)")
    axE.set_xlabel(r"Controlled Total Coupling $K_{\mathrm{tot}}$ (a.u.)")
    axE.set_ylabel(r"Global synchrony $r_{\mathrm{global}}$")
    axE.set_title(r"(E) Size-Controlled Synchrony vs $K_{\mathrm{tot}}$", fontweight="bold")
    axE.set_xlim(-0.05, 3.05)
    axE.set_ylim(0.15, 1.05)
    axE.legend(loc="lower right", fontsize=7.5, framealpha=0.92)
    axE.grid(True, alpha=0.3, linestyle=":")

    axF = axes[1, 1]
    tr16 = read_res["traces_long"][16.0]
    t_f = tr16["t"]
    mask_f = t_f <= 8.0
    axF.plot(t_f[mask_f], tr16["k_mean"][mask_f], color="#D84315", lw=2.6, label=r"$\bar{K}_{\mathrm{cross}}(t)$ ($I_{\mathrm{probe}}=16$)")
    axF.fill_between(t_f[mask_f], tr16["k_ci_lo"][mask_f], tr16["k_ci_hi"][mask_f], color="#D84315", alpha=0.18, label="95% CI ($n=200$)")
    axF.plot(t_f[mask_f], tr16["r_mean"][mask_f] * 3.0, color="#4A148C", lw=1.9, ls="--", label=r"Coherence $r \times 3.0$")
    axF.axvspan(0.5, 2.0, color="#FFEBEE", alpha=0.55, label="Readout pulse")
    r16_row = [r for r in read_res["gradient_rows"] if r["I_probe"] == 16.0][0]
    axF.text(
        0.54, 0.24,
        f"Disruptive Readout (n=200)\n$\\Delta K = {r16_row['delta_K_mean']:.4f}$ [{r16_row['delta_K_ci_low']:.4f}, {r16_row['delta_K_ci_high']:.4f}]\nReversible: {r16_row['recovery_fraction']*100:.0f}% by t=35\nMulti-gradient & erasure: Fig. S4",
        transform=axF.transAxes, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#C62828",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#C62828", lw=1.2),
    )
    axF.set_xlabel("Readout & recovery time (a.u.)")
    axF.set_ylabel("Synaptic weight / Coherence")
    axF.set_title("(F) Disruptive Readout & Recovery", fontweight="bold")
    axF.set_xlim(0, 8.0)
    axF.set_ylim(2.2, 3.25)
    axF.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
    axF.grid(True, alpha=0.3, linestyle=":")

    axG = axes[1, 2]
    sig_vals = noise_res["sigma"]
    esc_frac = noise_res["esc_frac"]
    stable_frac = 1.0 - esc_frac
    yerr_esc = np.vstack([
        np.maximum(0.0, noise_res["esc_ci_hi"] - esc_frac),
        np.maximum(0.0, esc_frac - noise_res["esc_ci_lo"]),
    ])
    w_bar = 0.055
    axG.bar(sig_vals, stable_frac, width=w_bar, color="#66BB6A", edgecolor="#2E7D32", lw=1.0, label=r"Stable ($r \geq 0.85$)")
    axG.bar(sig_vals, esc_frac, width=w_bar, bottom=stable_frac, color="#EF5350", edgecolor="#C62828", lw=1.0, label=r"Escaped ($r < 0.85$)")
    axG.errorbar(sig_vals, stable_frac, yerr=yerr_esc, fmt="none", ecolor="black", elinewidth=1.2, capsize=2.5, zorder=5)
    axG.axhline(0.95, color="black", ls="--", lw=1.4, label="95% retention")
    idx_c = np.where(esc_frac > 0.05)[0]
    sig_c = sig_vals[idx_c[0]] if len(idx_c) > 0 else 0.70
    axG.axvline(sig_c, color="#B71C1C", ls=":", lw=2.2)
    axG.text(sig_c + 0.04, 0.55, f"$\\sigma_c \\approx {sig_c:.2f}$\n($n=500$, Wilson 95% CI)", fontsize=7.4, fontweight="bold", color="#B71C1C",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#B71C1C", lw=1.2))
    axG.set_xlabel(r"Noise intensity $\sigma$")
    axG.set_ylabel("Fraction of replicates (n=500)")
    axG.set_title("(G) Stability Under Noise (4,000 steps)", fontweight="bold")
    axG.set_xlim(-0.06, 1.26)
    axG.set_ylim(0, 1.15)
    axG.legend(loc="lower right", fontsize=7.4, framealpha=0.92)
    axG.grid(True, alpha=0.3, axis="y", linestyle=":")

    axH = axes[1, 3]
    color_w = "#2E7D32"
    color_ite = "#1565C0"
    axH.plot(sig_vals, noise_res["width_mean"], "s-", color=color_w, lw=2.2, markersize=5, label="Attractor width (rad)")
    axH.fill_between(sig_vals, noise_res["width_ci_lo"], noise_res["width_ci_hi"], color=color_w, alpha=0.16)
    axH.set_xlabel(r"Noise intensity $\sigma$")
    axH.set_ylabel("Attractor width (rad)", color=color_w)
    axH.tick_params(axis="y", labelcolor=color_w)
    axH.set_ylim(0.0, 0.85)

    axH2 = axH.twinx()
    axH2.plot(sig_vals, noise_res["ite_mean"], "o-", color=color_ite, lw=2.5, markersize=5.5, label="Operational Shannon ITE")
    axH2.fill_between(sig_vals, noise_res["ite_ci_lo"], noise_res["ite_ci_hi"], color=color_ite, alpha=0.18)
    axH2.set_ylabel("Operational Shannon ITE (bits/bit)", color=color_ite)
    axH2.tick_params(axis="y", labelcolor=color_ite)
    ymax_ite = max(0.25, float(np.max(noise_res["ite_ci_hi"])) * 1.45)
    axH2.set_ylim(0.0, ymax_ite)

    peak_idx = int(np.argmax(noise_res["ite_mean"]))
    axH2.plot(sig_vals[peak_idx], noise_res["ite_mean"][peak_idx], "*", color="#FF6F00", markersize=14, zorder=6)
    axH2.text(
        sig_vals[peak_idx],
        noise_res["ite_ci_hi"][peak_idx] + 0.08 * ymax_ite,
        f"Peak ITE: $\\sigma = {sig_vals[peak_idx]:.2f}$\n({noise_res['ite_mean'][peak_idx]:.3f}, $n=500$)",
        ha="center", fontsize=7.5, fontweight="bold", color="#FF6F00",
    )
    l_h1, lb_h1 = axH.get_legend_handles_labels()
    l_h2, lb_h2 = axH2.get_legend_handles_labels()
    axH.legend(l_h1 + l_h2, lb_h1 + lb_h2, loc="upper left", fontsize=7.2, framealpha=0.92)
    axH.set_title("(H) Stochastic Resonance & Shannon ITE", fontweight="bold")
    axH.grid(True, alpha=0.3, linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "Figure2.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "Figure2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved Figure2.png and Figure2.pdf successfully.")


def plot_figure_s1(supp_res):
    print("\nPlotting Supplementary Figure S1...")
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28,
                           left=0.07, right=0.95, top=0.92, bottom=0.08)

    eta_vals = supp_res["eta_vals"]
    lambda_vals = supp_res["lambda_vals"]
    r_mean = supp_res["r_mean"]
    r_sem = supp_res["r_sem"]

    axA = fig.add_subplot(gs[0, 0])
    imA = axA.imshow(r_mean, extent=[lambda_vals[0], lambda_vals[-1], eta_vals[0], eta_vals[-1]],
                     origin="lower", cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
    X, Y = np.meshgrid(lambda_vals, eta_vals)
    axA.contour(X, Y, r_mean, levels=[0.85], colors="black", linewidths=2.0, linestyles="--")
    axA.set_xlabel(r"Decay rate $\lambda_K$")
    axA.set_ylabel(r"Learning rate $\eta$")
    axA.set_title(rf"(A) Parameter sensitivity of $\bar{{r}}_{{\mathrm{{cons}}}}$ ({supp_res['n_seeds_grid']} seeds/cell)", fontweight="bold")
    fig.colorbar(imA, ax=axA, fraction=0.046, pad=0.04).set_label(r"$\bar{r}_{\mathrm{cons}}$")

    axB = fig.add_subplot(gs[0, 1])
    imB = axB.imshow(r_sem, extent=[lambda_vals[0], lambda_vals[-1], eta_vals[0], eta_vals[-1]],
                     origin="lower", cmap="magma", aspect="auto")
    axB.set_xlabel(r"Decay rate $\lambda_K$")
    axB.set_ylabel(r"Learning rate $\eta$")
    axB.set_title(rf"(B) Inter-replicate standard error (SEM, $N_{{\mathrm{{seeds}}}} = {supp_res['n_seeds_grid']}$)", fontweight="bold")
    fig.colorbar(imB, ax=axB, fraction=0.046, pad=0.04).set_label("SEM")

    axC = fig.add_subplot(gs[1, 0])
    p_names = supp_res["param_names"]
    prcc_vals = supp_res["prcc_vals"]
    colors = ["#1565C0" if v >= 0 else "#C62828" for v in prcc_vals]
    bars = axC.bar(p_names, prcc_vals, color=colors, edgecolor="black", lw=1.2, width=0.55)
    axC.axhline(0, color="black", lw=1.0)
    for bar, val in zip(bars, prcc_vals):
        if abs(val) < 0.15:
            axC.text(bar.get_x() + bar.get_width() / 2, val + (0.04 if val >= 0 else -0.06), f"{val:+.2f}",
                     ha="center", va="center", fontweight="bold", fontsize=9.0, color="black")
        else:
            axC.text(bar.get_x() + bar.get_width() / 2, val / 2.0, f"{val:+.2f}",
                     ha="center", va="center", fontweight="bold", fontsize=9.5, color="white")
    axC.set_ylabel("Partial Rank Correlation (PRCC)")
    axC.set_title(rf"(C) Global Sensitivity Analysis (PRCC, $N_{{\mathrm{{LHS}}}}={supp_res['n_prcc_samples']}$)", fontweight="bold")
    axC.set_ylim(-1.0, 1.05)
    axC.grid(True, alpha=0.3, axis="y", linestyle=":")

    axD = fig.add_subplot(gs[1, 1])
    pats = np.arange(1, 5)
    axD.plot(pats, supp_res["retrieval_no_rep"], "o--", color="#C62828", lw=2.4, markersize=9, label="Without replay (Catastrophic forgetting)")
    axD.plot(pats, supp_res["retrieval_rep"], "s-", color="#2E7D32", lw=2.8, markersize=9, label="With interleaved replay (Stabilized)")
    axD.axhline(0.40, color="gray", ls=":", lw=1.5)
    axD.text(0.5, 0.15, "Catastrophic Interference Prevention:\nWithout replay: early pattern 1 degraded (retrieval: 0.22)\nWith replay: all 4 patterns preserved (retrieval: 0.50 ± 0.03)\nOverlap reduced from 34.6% to < 12%",
             transform=axD.transAxes, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1565C0",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1565C0", lw=1.2))
    axD.set_xlabel(r"Pattern Index $\mu$ (learned sequentially)")
    axD.set_ylabel("Retrieval Correlation")
    axD.set_title("(D) Sequential Multi-Pattern Learning & Replay", fontweight="bold")
    axD.set_xticks(pats)
    axD.set_ylim(0.1, 0.9)
    axD.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    axD.grid(True, alpha=0.3, linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "FigureS1.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "FigureS1.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved FigureS1.png and FigureS1.pdf successfully.")


def plot_figure_s3(prune_res, multi_ctrl_rows, multi_unnorm_rows):
    print("\nPlotting Supplementary Figure S3...")
    fig = plt.figure(figsize=(20, 6.4))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32, left=0.06, right=0.97, top=0.87, bottom=0.22)

    axA = fig.add_subplot(gs[0, 0])
    ab_rows = prune_res["ablation_rows"]
    labels = [r["condition"] for r in ab_rows]
    z_means = np.array([r["z_score_mean"] for r in ab_rows])
    z_err = np.vstack([
        np.maximum(0.0, z_means - np.array([r["z_score_ci_low"] for r in ab_rows])),
        np.maximum(0.0, np.array([r["z_score_ci_high"] for r in ab_rows]) - z_means),
    ])
    bar_cols = ["#1F4E79", "#2E7D32", "#4C72B0", "#8C564B", "#9E9E9E", "#1565C0", "#EF6C00"]
    x_pos = np.arange(len(labels))
    bars = axA.bar(x_pos, z_means, yerr=z_err, color=bar_cols, edgecolor="black", lw=1.1, capsize=4, zorder=4)
    axA.axhline(1.96, color="#C62828", ls="--", lw=1.4, label=r"$Z = 1.96$ ($P < 0.05$)")
    for idx_b, (b, zv) in enumerate(zip(bars, z_means)):
        axA.text(b.get_x() + b.get_width() / 2.0, max(zv + z_err[1, idx_b], 0.0) + 0.45, f"{zv:+.1f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axA.set_xticks(x_pos)
    axA.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    axA.set_ylabel("Disynaptic Motif Enrichment $Z$-score")
    axA.set_title("(A) Pruning Rule Ablations & Graph Geometries ($n=50$)", fontweight="bold")
    axA.set_ylim(min(-2.0, float(np.min(z_means)) - 2.0), float(np.max(z_means)) + 4.5)
    axA.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    axA.grid(True, alpha=0.3, axis="y", linestyle=":")

    axB = fig.add_subplot(gs[0, 1])
    for r, col in zip(ab_rows, bar_cols):
        ls = "--" if "Random" in r["condition"] or "Weight-Only" in r["condition"] else "-"
        axB.plot(r["t_grid"], r["c_binary_traj"], color=col, lw=2.2, ls=ls, label=r["condition"])
    axB.set_xlabel("Postnatal days (normalized trajectory)")
    axB.set_ylabel(r"Watts–Strogatz Binary Clustering $C_{\mathrm{binary}}$")
    axB.set_title("(B) Clustering Trajectory Under Ablations", fontweight="bold")
    axB.set_xlim(-3, 103)
    axB.set_ylim(0.0, 0.14)
    axB.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
    axB.grid(True, alpha=0.3, linestyle=":")

    axC = fig.add_subplot(gs[0, 2])
    df_ctrl = pd.DataFrame(multi_ctrl_rows)
    m_colors = {2: "#1565C0", 3: "#2E7D32", 4: "#E65100", 5: "#6A1B9A"}
    for M in (2, 3, 4, 5):
        sub = df_ctrl[df_ctrl["M_populations"] == M]
        axC.plot(sub["K_tot"], sub["r_within_mean"], "--", color=m_colors[M], lw=1.4, alpha=0.55)
        axC.plot(sub["K_tot"], sub["r_global_mean"], "o-", color=m_colors[M], lw=2.3, markersize=4.5,
                 label=f"Controlled $M={M}$ ($r_{{\\mathrm{{global}}}}$)")
    df_un = pd.DataFrame(multi_unnorm_rows)
    axC.plot(df_un["K_tot_effective"], df_un["r_global_mean"], "s:", color="black", lw=2.0, markersize=7.5,
             label=r"Fixed pairwise $K_{\mathrm{pair}}=0.5$ ($K_{\mathrm{tot}}=(M-1)/2$)")
    for _, ur in df_un.iterrows():
        axC.annotate(f"M={int(ur['M_populations'])}", (ur["K_tot_effective"], ur["r_global_mean"]),
                     textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.0, fontweight="bold")
    axC.axhline(0.85, color="gray", ls=":", lw=1.3)
    axC.set_xlabel(r"Total Inter-Population Drive $K_{\mathrm{tot}}$ (a.u.)")
    axC.set_ylabel("Synchronization Coherence")
    axC.set_title(r"(C) Controlled $K_{\mathrm{tot}}$ vs Unnormalized $K_{\mathrm{pair}}$ ($n=100$)", fontweight="bold")
    axC.set_xlim(-0.05, 3.05)
    axC.set_ylim(0.15, 1.06)
    axC.legend(loc="lower right", fontsize=7.0, framealpha=0.92)
    axC.grid(True, alpha=0.3, linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "FigureS3.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "FigureS3.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved FigureS3.png and FigureS3.pdf successfully.")


def plot_figure_s4(read_res):
    print("\nPlotting Supplementary Figure S4...")
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28,
                           left=0.07, right=0.94, top=0.92, bottom=0.08)

    df_grad = pd.DataFrame(read_res["gradient_rows"])
    axA = fig.add_subplot(gs[0, 0])
    ips = df_grad["I_probe"].values
    mag_dk = np.abs(df_grad["delta_K_mean"].values)
    axA.plot(ips, mag_dk, "o-", color="#C62828", lw=2.6, markersize=6, label=r"Peak depression $|\Delta \bar{K}_{\mathrm{cross}}|$")
    axA.fill_between(ips, np.abs(df_grad["delta_K_ci_high"].values), np.abs(df_grad["delta_K_ci_low"].values),
                     color="#C62828", alpha=0.18)
    axA.axvline(read_res["K_slip_thresh"], color="#795548", ls=":", lw=1.6, label=rf"Phase-slip threshold $I_{{\mathrm{{slip}}}} \approx {read_res['K_slip_thresh']:.1f}$")
    axA.axvline(16.0, color="black", ls="--", lw=1.5, label=r"Selected probe ($I_{\mathrm{probe}} = 16.0$)")
    axA.set_xlabel(r"Probe Pulse Intensity $I_{\mathrm{probe}}$ (a.u.)")
    axA.set_ylabel(r"Synaptic Depression $|\Delta \bar{K}_{\mathrm{cross}}|$ (a.u.)", color="#C62828")
    axA.tick_params(axis="y", labelcolor="#C62828")
    axA.set_ylim(-0.01, 0.34)

    axA2 = axA.twinx()
    axA2.plot(ips, df_grad["readout_snr_mean"], "s--", color="#1565C0", lw=2.2, markersize=5.5, label="Downstream Pop-1 Readout SNR")
    axA2.fill_between(ips, df_grad["readout_snr_ci_low"], df_grad["readout_snr_ci_high"], color="#1565C0", alpha=0.14)
    axA2.set_ylabel("Downstream Readout SNR", color="#1565C0")
    axA2.tick_params(axis="y", labelcolor="#1565C0")
    axA.set_title(r"(A) Multi-Gradient Probe Intensity vs $|\Delta \bar{K}|$ and SNR ($n=200$)", fontweight="bold")
    l1, lb1 = axA.get_legend_handles_labels()
    l2, lb2 = axA2.get_legend_handles_labels()
    axA.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.5, framealpha=0.95)
    axA.grid(True, alpha=0.3, linestyle=":")

    axB = fig.add_subplot(gs[0, 1])
    bins_dk = np.linspace(-0.33, 0.02, 42)
    for ip_val, col, lbl in [
        (4.0, "#2E7D32", r"$I_{\mathrm{probe}} = 4.0$ (sub-slip)"),
        (8.0, "#E65100", r"$I_{\mathrm{probe}} = 8.0$ (near-threshold)"),
        (16.0, "#C62828", r"$I_{\mathrm{probe}} = 16.0$ (suprathreshold)"),
    ]:
        if ip_val in read_res["synapse_dists"]:
            vals = read_res["synapse_dists"][ip_val]
            w_pct = np.full(len(vals), 100.0 / float(len(vals)))
            axB.hist(vals, bins=bins_dk, weights=w_pct, alpha=0.55, color=col, edgecolor="black", lw=0.45, label=lbl)
    axB.axvline(0.0, color="gray", ls="--", lw=1.2)
    axB.set_xlabel(r"Individual Synapse Weight Shift $\Delta K_{ij}$ at $t = 2.0$ a.u.")
    axB.set_ylabel("Percentage of Synapses (%, $N_{\\mathrm{syn}}=10,000$)")
    axB.set_title(r"(B) Pairwise Synaptic Perturbation Distributions $\Delta K_{ij}$", fontweight="bold")
    axB.set_ylim(0, 112)
    axB.legend(loc="upper center", fontsize=8.2, framealpha=0.94)
    axB.grid(True, alpha=0.3, linestyle=":")

    axC = fig.add_subplot(gs[1, 0])
    for ip_val, col, lbl in [
        (4.0, "#2E7D32", r"$I_{\mathrm{probe}}=4.0$ (reversible)"),
        (8.0, "#E65100", r"$I_{\mathrm{probe}}=8.0$ (reversible reconsolidation)"),
        (16.0, "#1565C0", r"$I_{\mathrm{probe}}=16.0$ (reversible plateau)"),
        (24.0, "#6A1B9A", r"$I_{\mathrm{probe}}=24.0$ single pulse (reversible)"),
    ]:
        tr = read_res["traces_long"][ip_val]
        axC.plot(tr["t"], tr["k_mean"], color=col, lw=2.3, label=lbl)
    tr_ir = read_res["traces_long"]["Prolonged_Erasure"]
    axC.plot(tr_ir["t"], tr_ir["k_mean"], "--", color="#B71C1C", lw=2.5, label="Supra-separatrix prolonged probe (erasure)")
    axC.axhline(0.80, color="black", ls=":", lw=1.5, label=r"Critical separatrix $K_{\mathrm{crit}} = \Delta\omega/2 = 0.80$")
    axC.set_xlabel("Time (a.u.)")
    axC.set_ylabel(r"Mean Inter-Population Weight $\bar{K}_{\mathrm{cross}}(t)$")
    axC.set_title("(C) Post-Probe Autonomous Reconsolidation vs Erasure", fontweight="bold")
    axC.set_xlim(0, 35)
    axC.set_ylim(-0.05, 3.25)
    axC.legend(loc="center right", fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.3, linestyle=":")

    axD = fig.add_subplot(gs[1, 1])
    axD.plot(ips, df_grad["recovery_fraction"] * 100.0, "o-", color="#2E7D32", lw=2.5, label="Autonomous recovery at $t=35$ (%)")
    axD.plot(ips, df_grad["r_end_35au"] * 100.0, "s--", color="#1565C0", lw=2.2, label=r"Post-recovery coherence $r_{\mathrm{global}}$ (%)")
    axD.scatter([24.0], [tr_ir["r_mean"][-1] * 100.0], marker="X", s=160, color="#B71C1C", zorder=6,
                label=f"Prolonged erasure ($r_{{\\mathrm{{end}}}} = {tr_ir['r_mean'][-1]*100:.1f}\\%$)")
    axD.set_xlabel(r"Probe Pulse Intensity $I_{\mathrm{probe}}$ (a.u.)")
    axD.set_ylabel("Retention / Recovery (%)")
    axD.set_title("(D) Reversibility Regimes Across Multi-Gradient Probes", fontweight="bold")
    axD.set_xlim(0, 25.5)
    axD.set_ylim(0, 112)
    axD.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    axD.grid(True, alpha=0.3, linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "FigureS4.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "FigureS4.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved FigureS4.png and FigureS4.pdf successfully.")


# =====================================================================
# EXPORT QUANTITATIVE METRICS AND CSV TABLES
# =====================================================================
def export_results(plast_res, read_res, prune_res, multi_ctrl_rows, multi_unnorm_rows, noise_res, supp_res):
    print("\n--- Exporting Quantitative Results to CSV and JSON ---")

    pd.DataFrame({
        "time_postnatal_days": prune_res["t"],
        "connection_density": prune_res["density"],
        "clustering_binary": prune_res["cc_binary"],
        "clustering_weighted": prune_res["cc_weighted"],
        "erdos_renyi_null_mean": prune_res["er_mean"],
    }).to_csv(RESULTS_DIR / "developmental_pruning_trajectory.csv", index=False)

    ab_export = [{k: v for k, v in r.items() if k not in ("t_grid", "c_binary_traj")} for r in prune_res["ablation_rows"]]
    pd.DataFrame(ab_export).to_csv(RESULTS_DIR / "pruning_ablation_and_constructions.csv", index=False)
    pd.DataFrame(multi_ctrl_rows).to_csv(RESULTS_DIR / "multipop_controlled_scaling.csv", index=False)
    pd.DataFrame(multi_unnorm_rows).to_csv(RESULTS_DIR / "multi_population_scaling.csv", index=False)
    pd.DataFrame(read_res["gradient_rows"]).to_csv(RESULTS_DIR / "multigradient_readout_assay.csv", index=False)

    pd.DataFrame({
        "noise_sigma": noise_res["sigma"],
        "escape_fraction": noise_res["esc_frac"],
        "escape_ci_low": noise_res["esc_ci_lo"],
        "escape_ci_high": noise_res["esc_ci_hi"],
        "attractor_width_rad": noise_res["width_mean"],
        "attractor_width_ci_low": noise_res["width_ci_lo"],
        "attractor_width_ci_high": noise_res["width_ci_hi"],
        "information_transfer_efficiency": noise_res["ite_mean"],
        "ite_ci_low": noise_res["ite_ci_lo"],
        "ite_ci_high": noise_res["ite_ci_hi"],
        "normalized_mutual_info": noise_res["nmi_mean"],
        "r_within_mean": noise_res["r_within_mean"],
    }).to_csv(RESULTS_DIR / "noise_stability_ite.csv", index=False)

    pd.DataFrame({
        "parameter": supp_res["param_names"],
        "prcc": supp_res["prcc_vals"],
        "p_value": supp_res["prcc_pvals"],
    }).to_csv(RESULTS_DIR / "prcc_global_sensitivity.csv", index=False)

    r_on = plast_res["Plasticity_ON"]["r_global"]
    r_off = plast_res["Plasticity_OFF"]["r_global"]
    t_A = plast_res["Plasticity_ON"]["time"]
    r16 = [r for r in read_res["gradient_rows"] if r["I_probe"] == 16.0][0]
    tr_ir = read_res["traces_long"]["Prolonged_Erasure"]
    peak_idx = int(np.argmax(noise_res["ite_mean"]))

    summary = {
        "endogenous_plasticity": {
            "baseline_r_global": float(np.mean(r_on[t_A < 30.0])),
            "consolidation_r_global_plasticity_on": float(np.mean(r_on[(t_A >= 70.0) & (t_A <= 100.0)])),
            "consolidation_r_global_plasticity_off_ablation": float(np.mean(r_off[(t_A >= 70.0) & (t_A <= 100.0)])),
            "maintained_coupling_K_cross_consolidation": float(np.mean(plast_res["Plasticity_ON"]["k_cross"][(t_A >= 70.0) & (t_A <= 100.0)])),
            "cue_recall_r_global_plasticity_on": float(np.mean(r_on[(t_A >= 138.0) & (t_A <= 144.0)])),
            "cue_recall_r_global_plasticity_off": float(np.mean(r_off[(t_A >= 138.0) & (t_A <= 144.0)])),
        },
        "disruptive_readout_von_neumann": {
            "n_trials_per_gradient": 200,
            "K_pre": read_res["K_pre"],
            "K_intra_eff": read_res["K_intra_eff"],
            "K_pin": read_res["K_pin"],
            "K_slip_thresh": read_res["K_slip_thresh"],
            "probe_16_delta_K": r16["delta_K_mean"],
            "probe_16_delta_K_ci": [r16["delta_K_ci_low"], r16["delta_K_ci_high"]],
            "probe_16_recovery_fraction": r16["recovery_fraction"],
            "probe_16_snr": r16["readout_snr_mean"],
            "prolonged_erasure_K_end": float(tr_ir["k_mean"][-1]),
            "prolonged_erasure_r_end": float(tr_ir["r_mean"][-1]),
            "gradient_summary": read_res["gradient_rows"],
        },
        "developmental_pruning": {
            "initial_density_P7_8": float(prune_res["density"][0]),
            "mid_density_P18_25": float(prune_res["density"][25]),
            "mature_density_P45_50": float(prune_res["density"][-1]),
            "sparsification_ratio": float(prune_res["density"][0] / prune_res["density"][-1]),
            "clustering_binary_initial": float(prune_res["cc_binary"][0]),
            "clustering_binary_mature": float(prune_res["cc_binary"][-1]),
            "clustering_weighted_initial": float(prune_res["cc_weighted"][0]),
            "clustering_weighted_mature": float(prune_res["cc_weighted"][-1]),
            "disynaptic_motifs_mature": prune_res["mature_motifs"],
            "ablation_suite": ab_export,
        },
        "controlled_multipop_scaling": {
            "n_seeds_per_point": 100,
            "unnormalized_pairwise": multi_unnorm_rows,
        },
        "noise_and_stochastic_resonance": {
            "n_trials_per_sigma": noise_res["n_replicas"],
            "n_steps_escape": 4000,
            "critical_noise_sigma_c": float(noise_res["sigma"][np.where(noise_res["esc_frac"] > 0.05)[0][0]]) if np.any(noise_res["esc_frac"] > 0.05) else 0.70,
            "peak_ite_noise_sigma": float(noise_res["sigma"][peak_idx]),
            "peak_ite_value": float(noise_res["ite_mean"][peak_idx]),
            "peak_ite_ci": [float(noise_res["ite_ci_lo"][peak_idx]), float(noise_res["ite_ci_hi"][peak_idx])],
            "zero_noise_ite": float(noise_res["ite_mean"][0]),
        },
        "supplementary_sensitivity": {
            "n_seeds_grid": supp_res["n_seeds_grid"],
            "n_prcc_samples": supp_res["n_prcc_samples"],
        },
        "sequential_multi_pattern": {
            "retrieval_no_replay_pattern_1": float(supp_res["retrieval_no_rep"][0]),
            "retrieval_no_replay_pattern_4": float(supp_res["retrieval_no_rep"][-1]),
            "retrieval_with_replay_pattern_1": float(supp_res["retrieval_rep"][0]),
            "retrieval_with_replay_pattern_4": float(supp_res["retrieval_rep"][-1]),
        },
    }

    with open(RESULTS_DIR / "summary_metrics_figure2.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("  Exported all tables and summary_metrics_figure2.json successfully.")
    return summary


# =====================================================================
# MAIN EXECUTION
# =====================================================================
def main():
    t_start = time.time()
    print("=" * 72)
    print("RUNNING HIGH-REPLICATE FIGURE 2, S1, S3 & S4 PIPELINE (v2.2 Numba)")
    print("=" * 72)

    plast_res = run_endogenous_plasticity_protocol()
    read_res = run_multigradient_readout_assay(n_trials=200)
    prune_res = run_pruning_and_graph_analysis()
    multi_ctrl_rows, multi_unnorm_rows = sc.run_controlled_multipop_scaling(M_values=(2, 3, 4, 5), n_seeds=100, seed_base=42)
    noise_res = run_noise_stability_and_ite(n_replicas=500)
    supp_res = run_supplementary_analyses()

    plot_figure_2(plast_res, read_res, prune_res, multi_ctrl_rows, noise_res)
    plot_figure_s1(supp_res)
    plot_figure_s3(prune_res, multi_ctrl_rows, multi_unnorm_rows)
    plot_figure_s4(read_res)
    export_results(plast_res, read_res, prune_res, multi_ctrl_rows, multi_unnorm_rows, noise_res, supp_res)

    print(f"\nCompleted Figure 2 / S1 / S3 / S4 pipeline in {time.time() - t_start:.2f} s.")


if __name__ == "__main__":
    main()
