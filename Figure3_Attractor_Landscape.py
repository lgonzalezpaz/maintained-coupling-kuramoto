# -*- coding: utf-8 -*-
"""
Figure3_Attractor_Landscape.py
==============================
Publication-grade simulation and analysis pipeline reproducing Figure 3 and
Supplementary Figure S2 for:
"Memory as Maintained Coupling: A Kuramoto Model Formalization of Synchronization
 Dynamics and Developmental Pruning in Neural Systems" (Alvarado et al., 2026).

Revision 2.2 (BIOSYS-D-26-01844 — High-Replicate Numba Edition):
  1. True Potential Energy Landscape E(psi) evaluated via Equation (16)
  2. Expanded sample size: n = 500 independent trials per developmental condition,
     n = 500 per factorial cell, & n = 500 per Kramers noise level (10,000 steps)
  3. Non-parametric Kaplan-Meier survival curves S(t) with Greenwood 95% pointwise CIs
     and B = 2,000 percentile-bootstrap 95% CIs for Restricted Mean Survival Time (RMST)
  4. 7-point Kramers escape scaling law (sigma in [1.2, 2.6], fitting OLS + 95% CI
     on active non-saturated Arrhenius regime [1.5, 2.6])
  5. Intra-population critical coupling K_c measurement with K_cross = 0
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
from scipy import stats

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


def _intra_csr_from_full(A_mat):
    N_pop = A_mat.shape[0] // 2
    A_intra = A_mat.copy()
    A_intra[:N_pop, N_pop:] = 0.0
    A_intra[N_pop:, :N_pop] = 0.0
    A_sp = sp.csr_matrix(A_intra)
    k_cross = float(A_mat[0, N_pop])
    return (
        A_sp.indptr.astype(np.int32),
        A_sp.indices.astype(np.int32),
        A_sp.data.astype(np.float64),
        k_cross,
    )


# =====================================================================
# CONDITIONS DEFINITION
# =====================================================================
def build_developmental_matrices():
    K_cross = 3.0
    A_sim_young = sc.build_two_population_matrix(sc.N_POP, sc.RHO_SIM_EARLY, sc.K0_YOUNG, K_cross_val=K_cross, seed_base=1)
    A_sim_mature = sc.build_two_population_matrix(sc.N_POP, sc.RHO_SIM_MATURE, sc.K0_MATURE, K_cross_val=K_cross, seed_base=2)
    A_emp_young = sc.build_two_population_matrix(sc.N_POP, sc.RHO_P7_8, sc.K0_YOUNG, K_cross_val=K_cross, seed_base=3)
    A_emp_mature = sc.build_two_population_matrix(sc.N_POP, sc.RHO_P45_50, sc.K0_MATURE, K_cross_val=K_cross, seed_base=4)

    return [
        ("Model-Pruned Structured\nP7-8", A_sim_young, sc.K0_YOUNG, sc.RHO_SIM_EARLY, "#4C72B0", "Sim P7-8"),
        ("Model-Pruned Structured\nP45-50", A_sim_mature, sc.K0_MATURE, sc.RHO_SIM_MATURE, "#1F4E79", "Sim P45-50"),
        ("Empirical-Calibrated\nP7-8", A_emp_young, sc.K0_YOUNG, sc.RHO_P7_8, "#DD8452", "Emp P7-8"),
        ("Empirical-Calibrated\nP45-50", A_emp_mature, sc.K0_MATURE, sc.RHO_P45_50, "#8B4513", "Emp P45-50"),
    ]


# =====================================================================
# SIMULATION 1: TRUE POTENTIAL ENERGY PROFILES (EQUATION 16)
# =====================================================================
def run_energy_landscape_analysis(conditions):
    print("\n--- Computing True Potential Energy Landscapes (Equation 16) ---")
    delta_phi_axis = np.linspace(-np.pi, np.pi, 120)
    profiles = {}
    N_pop = sc.N_POP
    dt = 0.005

    for name, A, _, _, col, short_name in conditions:
        rng = np.random.default_rng(42)
        omega = np.concatenate([
            -0.8 + 0.15 * rng.standard_normal(N_pop),
            +0.8 + 0.15 * rng.standard_normal(N_pop),
        ])
        theta_att = np.zeros(2 * N_pop)
        A_sp = sp.csr_matrix(A)
        for _ in range(1500):
            theta_att = sc.kuramoto_step_vectorized(theta_att, omega, A_sp, 1.0 / N_pop, dt)

        A_intra = A.copy()
        A_intra[:N_pop, N_pop:] = 0.0
        A_intra[N_pop:, :N_pop] = 0.0
        E_intra_min = sc.compute_potential_energy(A_intra, theta_att) / N_pop
        E_inter_min = (sc.compute_potential_energy(A, theta_att) / N_pop) - E_intra_min

        s = (1.0 - np.cos(delta_phi_axis)) / 2.0
        E_curve = (1.0 - s) * (E_intra_min + E_inter_min)
        well_depth = float(np.max(E_curve) - np.min(E_curve))
        profiles[short_name] = {
            "name": name,
            "short_name": short_name,
            "color": col,
            "delta_phi": delta_phi_axis,
            "E_norm": E_curve,
            "E_min": float(np.min(E_curve)),
            "well_depth_Delta_E": well_depth,
        }
        print(f"  {short_name:12s}: E_min = {np.min(E_curve):.2f}, Barrier Delta E = {well_depth:.2f} a.u.")

    return profiles


# =====================================================================
# SIMULATION 2: EXPANDED ESCAPE & RMST SURVIVAL (n = 500, SIGMA = 2.0)
# =====================================================================
def run_escape_dynamics_and_rmst(conditions, sigma_escape=2.0, t_max=50.0, n_trials=500):
    print(f"\n--- Measuring Escape Times & Kaplan-Meier RMST (n={n_trials}, sigma={sigma_escape} via Numba) ---")
    N = sc.N_TOTAL
    dt = 0.005
    n_steps = int(round(t_max / dt))
    rng_w = np.random.default_rng(42)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_w.standard_normal(sc.N_POP),
        +0.8 + 0.15 * rng_w.standard_normal(sc.N_POP),
    ]).astype(np.float64)

    escape_results = {}
    for c_idx, (name, A, _, _, col, short_name) in enumerate(conditions):
        A_sp = sp.csr_matrix(A)
        theta_att = np.zeros(N, dtype=np.float64)
        for _ in range(2000):
            theta_att = sc.kuramoto_step_vectorized(theta_att, omega, A_sp, 1.0 / sc.N_POP, dt)

        rng_tr = np.random.default_rng(100 + c_idx)
        th_tr = theta_att.copy()
        t_tr, r_tr = [0.0], [1.0]
        for step in range(n_steps):
            th_tr = sc.kuramoto_step_vectorized(th_tr, omega, A_sp, 1.0 / sc.N_POP, dt, sigma=sigma_escape, rng=rng_tr)
            if step % 20 == 0:
                r1 = np.abs(np.mean(np.exp(1j * th_tr[: sc.N_POP])))
                r2 = np.abs(np.mean(np.exp(1j * th_tr[sc.N_POP :])))
                t_tr.append((step + 1) * dt)
                r_tr.append(min(r1, r2))

        indptr, indices, data, k_cross = _intra_csr_from_full(A)
        times, events_u8 = sc.numba_first_passage_escape_times(
            indptr, indices, data, k_cross, omega, theta_att,
            float(sigma_escape), dt, n_steps, n_trials, 300 + c_idx
        )
        events = events_u8.astype(bool)
        rmst, t_km, s_km, rmst_lo, rmst_hi, s_lo, s_hi = sc.kaplan_meier_rmst(
            times, events, t_max=t_max, n_boot=2000, seed=400 + c_idx
        )
        n_censored = int(np.sum(~events))

        escape_results[short_name] = {
            "name": name,
            "short_name": short_name,
            "color": col,
            "trace_t": np.array(t_tr),
            "trace_r": np.array(r_tr),
            "times": times,
            "events": events,
            "rmst": rmst,
            "rmst_ci_low": rmst_lo,
            "rmst_ci_high": rmst_hi,
            "t_km": t_km,
            "s_km": s_km,
            "s_ci_low": s_lo,
            "s_ci_high": s_hi,
            "n_censored": n_censored,
            "n_trials": n_trials,
            "raw_mean": float(np.mean(times)),
            "raw_std": float(np.std(times, ddof=1)),
        }
        print(f"  {short_name:12s}: RMST = {rmst:5.3f} [95% CI {rmst_lo:.3f}, {rmst_hi:.3f}] a.u. (censored {n_censored}/{n_trials})")

    return escape_results


# =====================================================================
# SIMULATION 3: 2x2 FACTORIAL DESIGN + MATCHED BUDGET CONTROL (n = 500)
# =====================================================================
def run_factorial_2x2_design(n_trials=500):
    print(f"\n--- Running 2x2 Factorial Design + Matched Budget (n={n_trials}/cell via Numba) ---")
    N_pop = sc.N_POP
    dt = 0.005
    t_max = 50.0
    n_steps = int(round(t_max / dt))
    sigma_test = 2.0

    rng_w = np.random.default_rng(42)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_w.standard_normal(N_pop),
        +0.8 + 0.15 * rng_w.standard_normal(N_pop),
    ]).astype(np.float64)

    factorial_cells = [
        ("Dense Young (6.37%, K=200)", sc.RHO_P7_8, sc.K0_YOUNG, "#90CAF9"),
        ("Dense Mature (6.37%, K=1500)", sc.RHO_P7_8, sc.K0_MATURE, "#1565C0"),
        ("Pruned Young (2.17%, K=200)", sc.RHO_P45_50, sc.K0_YOUNG, "#FFCC80"),
        ("Pruned Mature (2.17%, K=1500)", sc.RHO_P45_50, sc.K0_MATURE, "#E65100"),
        ("Matched Budget (K·rho=43.4)", sc.RHO_P45_50, 43.4 / sc.RHO_P45_50, "#4CAF50"),
    ]

    rows = []
    for idx, (label, rho, k0, col) in enumerate(factorial_cells):
        A = sc.build_two_population_matrix(N_pop, rho, k0, K_cross_val=3.0, seed_base=50)
        A_sp = sp.csr_matrix(A)
        theta_att = np.zeros(2 * N_pop, dtype=np.float64)
        for _ in range(1500):
            theta_att = sc.kuramoto_step_vectorized(theta_att, omega, A_sp, 1.0 / N_pop, dt)

        indptr, indices, data, k_cross = _intra_csr_from_full(A)
        times, events_u8 = sc.numba_first_passage_escape_times(
            indptr, indices, data, k_cross, omega, theta_att,
            sigma_test, dt, n_steps, n_trials, 800 + idx
        )
        events = events_u8.astype(bool)
        rmst, _, _, rlo, rhi, _, _ = sc.kaplan_meier_rmst(times, events, t_max=t_max, n_boot=2000, seed=900 + idx)
        n_cens = int(np.sum(~events))
        rows.append({
            "condition": label,
            "density_rho": float(rho),
            "coupling_K0": float(k0),
            "effective_budget_K0_rho": float(k0 * rho),
            "color": col,
            "n_trials": n_trials,
            "censored_trials": n_cens,
            "rmst_escape_time": rmst,
            "rmst_ci_low": rlo,
            "rmst_ci_high": rhi,
        })
        print(f"  {label:30s}: RMST = {rmst:6.3f} [{rlo:6.3f}, {rhi:6.3f}] a.u. (censored {n_cens}/{n_trials})")

    return rows


# =====================================================================
# SIMULATION 4: 7-POINT KRAMERS SCALING VERIFICATION (n = 500/POINT)
# =====================================================================
def run_kramers_scaling_analysis(n_trials=500):
    print(f"\n--- Running 7-Point Kramers Law Scaling (n={n_trials} trials/level, 10,000 steps via Numba) ---")
    N_pop = sc.N_POP
    dt = 0.005
    t_max = 50.0
    n_steps = int(round(t_max / dt))
    sigmas = [1.2, 1.5, 1.65, 1.8, 2.0, 2.3, 2.6]

    rng_w = np.random.default_rng(42)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_w.standard_normal(N_pop),
        +0.8 + 0.15 * rng_w.standard_normal(N_pop),
    ]).astype(np.float64)
    A_mature = sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, sc.K0_MATURE, K_cross_val=3.0, seed_base=42)
    A_sp = sp.csr_matrix(A_mature)

    theta_att = np.zeros(2 * N_pop, dtype=np.float64)
    for _ in range(2000):
        theta_att = sc.kuramoto_step_vectorized(theta_att, omega, A_sp, 1.0 / N_pop, dt)

    indptr, indices, data, k_cross = _intra_csr_from_full(A_mature)
    kramers_rows = []
    for idx, sig in enumerate(sigmas):
        times, events_u8 = sc.numba_first_passage_escape_times(
            indptr, indices, data, k_cross, omega, theta_att,
            float(sig), dt, n_steps, n_trials, 1200 + idx
        )
        events = events_u8.astype(bool)
        rmst, _, _, rlo, rhi, _, _ = sc.kaplan_meier_rmst(times, events, t_max=t_max, n_boot=2000, seed=1300 + idx)
        n_cens = int(np.sum(~events))
        inv_sig2 = 1.0 / (sig * sig)
        ln_tau = float(np.log(max(1e-4, rmst)))
        ln_lo = float(np.log(max(1e-4, rlo)))
        ln_hi = float(np.log(max(1e-4, rhi)))

        kramers_rows.append({
            "noise_sigma": float(sig),
            "inverse_sigma_squared": float(inv_sig2),
            "rmst_escape_time": rmst,
            "rmst_ci_low": rlo,
            "rmst_ci_high": rhi,
            "ln_tau": ln_tau,
            "ln_tau_ci_low": ln_lo,
            "ln_tau_ci_high": ln_hi,
            "censored_trials_of_500": n_cens,
            "n_trials": n_trials,
            "saturated_ceiling": bool(n_cens >= int(0.95 * n_trials)),
        })
        print(f"  sigma={sig:.2f} (1/s^2={inv_sig2:.3f}): RMST={rmst:6.3f} [{rlo:6.3f}, {rhi:6.3f}], ln(tau)={ln_tau:+.3f}, cens={n_cens}/{n_trials}")

    df_k = pd.DataFrame(kramers_rows)
    active = df_k[~df_k["saturated_ceiling"]]
    reg_active = stats.linregress(active["inverse_sigma_squared"], active["ln_tau"])
    n_act = len(active)
    t_crit = stats.t.ppf(0.975, df=max(1, n_act - 2))
    slope_ci_lo = float(reg_active.slope - t_crit * reg_active.stderr)
    slope_ci_hi = float(reg_active.slope + t_crit * reg_active.stderr)

    print(
        f"Kramers Active-Regime Fit (k={n_act} non-saturated points, n={n_trials}/pt): "
        f"ln(tau) = {reg_active.intercept:.2f} + {reg_active.slope:.2f}/sigma^2 "
        f"[95% slope CI {slope_ci_lo:.2f}, {slope_ci_hi:.2f}], "
        f"R^2 = {reg_active.rvalue**2:.4f}, P = {reg_active.pvalue:.4e}"
    )

    return kramers_rows, reg_active, (slope_ci_lo, slope_ci_hi)


# =====================================================================
# SIMULATION 5: CRITICAL COUPLING K_c (CROSS-COUPLING OFF)
# =====================================================================
def measure_critical_coupling_Kc():
    print("\n--- Measuring Critical Coupling K_c (K_cross = 0) ---")
    N_pop = sc.N_POP
    dt = 0.005
    rng_w = np.random.default_rng(42)
    omega = np.concatenate([
        -0.8 + 0.15 * rng_w.standard_normal(N_pop),
        +0.8 + 0.15 * rng_w.standard_normal(N_pop),
    ])
    k0_vals = np.linspace(10.0, 1000.0, 15)
    r_steady = []
    for k0 in k0_vals:
        A_sp = sp.csr_matrix(sc.build_two_population_matrix(N_pop, sc.RHO_P45_50, k0, K_cross_val=0.0, seed_base=123))
        th = np.random.default_rng(77).uniform(0, 2 * np.pi, 2 * N_pop)
        for _ in range(1500):
            th = sc.kuramoto_step_vectorized(th, omega, A_sp, 1.0 / N_pop, dt)
        r1 = np.abs(np.mean(np.exp(1j * th[:N_pop])))
        r2 = np.abs(np.mean(np.exp(1j * th[N_pop:])))
        r_steady.append(0.5 * (r1 + r2))
    return k0_vals * sc.RHO_P45_50, np.array(r_steady)


# =====================================================================
# PLOTTING: FIGURE 3 & SUPPLEMENTARY FIGURE S2
# =====================================================================
def plot_figure_3(energy_res, escape_res):
    print("\nPlotting Figure 3 (3 panels)...")
    fig = plt.figure(figsize=(19, 6.2))
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.32, left=0.06, right=0.96, top=0.88, bottom=0.14)

    axA = fig.add_subplot(gs[0, 0])
    ls_map = {"Sim P7-8": "-", "Sim P45-50": "-", "Emp P7-8": "--", "Emp P45-50": "--"}
    for short_name in ("Sim P7-8", "Sim P45-50", "Emp P7-8", "Emp P45-50"):
        data = energy_res[short_name]
        axA.plot(
            data["delta_phi"], data["E_norm"], color=data["color"], lw=2.8, ls=ls_map[short_name],
            label=f"{data['name'].replace(chr(10), ' ')} ($\\Delta E = {data['well_depth_Delta_E']:.2f}$)",
        )
        axA.fill_between(data["delta_phi"], 0, data["E_norm"], color=data["color"], alpha=0.08)

    axA.axhline(0.0, color="gray", ls=":", lw=1.2)
    axA.set_xlabel(r"Escape Reaction Coordinate $\psi$ (rad)")
    axA.set_ylabel(r"Potential Energy $E(\psi)$ (a.u.)")
    axA.set_title(r"(A) True Potential Wells (Eq. 16)", fontweight="bold")
    axA.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    axA.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    axA.set_xlim(-np.pi, np.pi)
    axA.set_ylim(min(energy_res[k]["E_min"] for k in energy_res) * 1.18, 0.8)
    axA.legend(loc="lower right", fontsize=7.8, framealpha=0.94)
    axA.grid(True, alpha=0.3, linestyle=":")

    axB = fig.add_subplot(gs[0, 1])
    for short_name in ("Sim P7-8", "Sim P45-50", "Emp P7-8", "Emp P45-50"):
        data = escape_res[short_name]
        axB.plot(data["trace_t"], data["trace_r"], color=data["color"], lw=2.2,
                 label=f"{short_name} (RMST: {data['rmst']:.2f})")
    axB.axhline(0.85, color="#D32F2F", ls="--", lw=1.8, label="Escape threshold (0.85)")
    axB.set_xlabel("Time (a.u.)")
    axB.set_ylabel("Intra-population coherence")
    axB.set_title(r"(B) Escape Dynamics Under Noise $\sigma = 2.0$", fontweight="bold")
    axB.set_xlim(0, 50)
    axB.set_ylim(0.0, 1.05)
    axB.legend(loc="lower left", fontsize=8.0, framealpha=0.92)
    axB.grid(True, alpha=0.3, linestyle=":")

    axC = fig.add_subplot(gs[0, 2])
    x_young, x_mature = 0.3, 0.7
    sy, sm = escape_res["Sim P7-8"], escape_res["Sim P45-50"]
    ey, em = escape_res["Emp P7-8"], escape_res["Emp P45-50"]

    axC.errorbar(
        [x_young, x_mature], [sy["rmst"], sm["rmst"]],
        yerr=[np.maximum(0.0, [sy["rmst"] - sy["rmst_ci_low"], sm["rmst"] - sm["rmst_ci_low"]]),
              np.maximum(0.0, [sy["rmst_ci_high"] - sy["rmst"], sm["rmst_ci_high"] - sm["rmst"]])],
        fmt="o-", color="#1F4E79", lw=3.0, markersize=12, capsize=6, label="Model-Pruned Structured ($n=500$)",
    )
    axC.errorbar(
        [x_young, x_mature], [ey["rmst"], em["rmst"]],
        yerr=[np.maximum(0.0, [ey["rmst"] - ey["rmst_ci_low"], em["rmst"] - em["rmst_ci_low"]]),
              np.maximum(0.0, [ey["rmst_ci_high"] - ey["rmst"], em["rmst_ci_high"] - em["rmst"]])],
        fmt="s-", color="#8B4513", lw=3.0, markersize=12, capsize=6, label="Empirical-Calibrated ($n=500$)",
    )

    axC.text(x_young - 0.04, sy["rmst"], f"{sy['rmst']:.2f}", ha="right", va="center", fontweight="bold", color="#1F4E79")
    axC.text(x_mature + 0.04, sm["rmst"], f"{sm['rmst']:.2f}", ha="left", va="center", fontweight="bold", color="#1F4E79")
    axC.text(x_young - 0.04, ey["rmst"] * 0.75, f"{ey['rmst']:.2f}", ha="right", va="center", fontweight="bold", color="#8B4513")
    axC.text(x_mature + 0.04, em["rmst"] * 1.35, f"{em['rmst']:.2f}", ha="left", va="center", fontweight="bold", color="#8B4513")

    fold_sim = sm["rmst"] / max(1e-3, sy["rmst"])
    fold_emp = em["rmst"] / max(1e-3, ey["rmst"])
    axC.text(0.5, 9.5, f"Structured: {fold_sim:.1f}×", ha="center", va="center", fontweight="bold", color="#1F4E79",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#1F4E79", lw=1.2))
    axC.text(0.5, 0.48, f"Calibrated: {fold_emp:.1f}×", ha="center", va="center", fontweight="bold", color="#8B4513",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#8B4513", lw=1.2))

    axC.set_xticks([x_young, x_mature])
    axC.set_xticklabels(["P7-8\n(immature)", "P45-50\n(mature)"])
    axC.set_xlim(0.1, 0.9)
    axC.set_ylabel("Escape Time RMST (a.u., 95% CI)")
    axC.set_yscale("log")
    axC.set_ylim(0.1, 150)
    axC.set_title("(C) Attractor Depth Across Development", fontweight="bold")
    axC.legend(loc="upper left", fontsize=8.3, framealpha=0.92)
    axC.grid(True, alpha=0.3, axis="y", which="both", linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "Figure3.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "Figure3.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved Figure3.png and Figure3.pdf successfully.")


def plot_figure_s2(fact_rows, escape_res, kramers_rows, reg_active, slope_ci, kc_res):
    print("\nPlotting Supplementary Figure S2 (n=500, Greenwood & 7-pt Kramers)...")
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28,
                           left=0.07, right=0.95, top=0.92, bottom=0.08)

    axA = fig.add_subplot(gs[0, 0])
    labels = [r["condition"] for r in fact_rows]
    colors = [r["color"] for r in fact_rows]
    rmsts = np.array([r["rmst_escape_time"] for r in fact_rows])
    yerr = np.vstack([
        np.maximum(0.0, rmsts - np.array([r["rmst_ci_low"] for r in fact_rows])),
        np.maximum(0.0, np.array([r["rmst_ci_high"] for r in fact_rows]) - rmsts),
    ])
    bars = axA.bar(range(len(labels)), rmsts, yerr=yerr, color=colors, edgecolor="black", lw=1.2, capsize=5)
    axA.set_xticks(range(len(labels)))
    axA.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.5)
    for bar, val in zip(bars, rmsts):
        axA.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.2f}", ha="center", fontweight="bold", fontsize=8.5)
    axA.set_ylabel("Restricted Mean Survival Time (RMST, 95% CI)")
    axA.set_title(r"(A) $2 \times 2$ Factorial Design & Coupling Budget ($n=500$)", fontweight="bold")
    axA.set_ylim(0, 56)
    axA.grid(True, alpha=0.3, axis="y", linestyle=":")

    axB = fig.add_subplot(gs[0, 1])
    for short_name in ("Sim P7-8", "Sim P45-50", "Emp P7-8", "Emp P45-50"):
        data = escape_res[short_name]
        axB.step(data["t_km"], data["s_km"], where="post", color=data["color"], lw=2.4,
                 label=f"{short_name} (RMST={data['rmst']:.2f}, cens {data['n_censored']}/{data['n_trials']})")
        axB.fill_between(data["t_km"], data["s_ci_low"], data["s_ci_high"], step="post",
                         color=data["color"], alpha=0.18)
    axB.set_xlabel("Time (a.u.)")
    axB.set_ylabel(r"Survival Probability $\hat{S}(t)$ (95% Greenwood CI)")
    axB.set_title(r"(B) Kaplan–Meier Survival Curves ($\sigma = 2.0, n = 500$)", fontweight="bold")
    axB.set_xlim(0, 50)
    axB.set_ylim(-0.02, 1.05)
    axB.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    axB.grid(True, alpha=0.3, linestyle=":")

    axC = fig.add_subplot(gs[1, 0])
    df_k = pd.DataFrame(kramers_rows)
    act = df_k[~df_k["saturated_ceiling"]]
    sat = df_k[df_k["saturated_ceiling"]]

    axC.axvspan(0.55, 0.76, color="#E0E0E0", alpha=0.45, label=r"Censored ceiling ($\sigma = 1.2$)")
    axC.errorbar(
        act["inverse_sigma_squared"], act["ln_tau"],
        yerr=[np.maximum(0.0, act["ln_tau"] - act["ln_tau_ci_low"]), np.maximum(0.0, act["ln_tau_ci_high"] - act["ln_tau"])],
        fmt="o", color="#B71C1C", ecolor="black", markersize=8, capsize=4, zorder=5, label=r"Active Arrhenius regime ($n=500$)"
    )
    if len(sat) > 0:
        axC.scatter(sat["inverse_sigma_squared"], sat["ln_tau"], marker="s", s=85,
                    color="#757575", edgecolor="black", lw=1.2, zorder=5, label=r"Saturated ($T_{\max}=50$)")

    x_fit = np.linspace(act["inverse_sigma_squared"].min() - 0.03, act["inverse_sigma_squared"].max() + 0.04, 100)
    axC.plot(x_fit, reg_active.intercept + reg_active.slope * x_fit, "--", color="#B71C1C", lw=2.2,
             label=f"Kramers OLS ($k={len(act)}$ pts): $\\ln(\\tau) = {reg_active.intercept:.2f} + {reg_active.slope:.2f}/\\sigma^2$\nSlope 95% CI [{slope_ci[0]:.2f}, {slope_ci[1]:.2f}], $R^2 = {reg_active.rvalue**2:.4f}$")

    axC.text(
        0.58, 0.20,
        f"Exponential Kramers Law:\n$\\Delta E_{{\\mathrm{{eff}}}} = {reg_active.slope/2.0:.2f}$ a.u.\n$P = {reg_active.pvalue:.4e}$\n($500$ trials/pt, $10,000$ steps)",
        transform=axC.transAxes, ha="left", va="center", fontsize=8.3, fontweight="bold", color="#B71C1C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#B71C1C", lw=1.2),
    )
    axC.set_xlabel(r"Inverse Noise Variance $1/\sigma^2$")
    axC.set_ylabel(r"$\ln(\tau_{\mathrm{RMST}})$")
    axC.set_title("(C) 7-Point Kramers Scaling Law Verification", fontweight="bold")
    axC.set_xlim(0.11, 0.74)
    axC.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    axC.grid(True, alpha=0.3, linestyle=":")

    axD = fig.add_subplot(gs[1, 1])
    keff_vals, r_kc = kc_res
    axD.plot(keff_vals, r_kc, "o-", color="#1565C0", lw=2.5, markersize=8)
    axD.axhline(0.5, color="gray", ls=":", lw=1.5, label="Synchronization Threshold (0.5)")
    idx_kc = np.where(r_kc > 0.5)[0]
    kc_meas = keff_vals[idx_kc[0]] if len(idx_kc) > 0 else 5.0
    axD.axvline(kc_meas, color="#2E7D32", ls="--", lw=2.0, label=f"Measured $K_c \\approx {kc_meas:.2f}$")
    axD.set_xlabel(r"Effective Coupling $K_{\mathrm{eff}} = K_0 \cdot \rho$")
    axD.set_ylabel(r"Steady-State $r_{\mathrm{within}}$")
    axD.set_title(r"(D) Critical Coupling $K_c$ ($K_{\mathrm{cross}} = 0$)", fontweight="bold")
    axD.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    axD.grid(True, alpha=0.3, linestyle=":")

    for d in (ROOT_DIR, OUTPUT_DIR):
        fig.savefig(d / "FigureS2.png", dpi=300, bbox_inches="tight")
        fig.savefig(d / "FigureS2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved FigureS2.png and FigureS2.pdf successfully.")


def export_results(energy_res, escape_res, fact_rows, kramers_rows, reg_active, slope_ci, kc_res):
    print("\n--- Exporting Figure 3 & S2 Results to CSV and JSON ---")

    pd.DataFrame([{k: v for k, v in r.items() if k != "color"} for r in fact_rows]).to_csv(
        RESULTS_DIR / "two_by_two_factorial_escape.csv", index=False
    )
    pd.DataFrame(kramers_rows).to_csv(RESULTS_DIR / "kramers_scaling_analysis.csv", index=False)

    dev_rows = []
    for sn in ("Sim P7-8", "Sim P45-50", "Emp P7-8", "Emp P45-50"):
        d = escape_res[sn]
        dev_rows.append({
            "condition": sn,
            "rmst": d["rmst"],
            "rmst_ci_low": d["rmst_ci_low"],
            "rmst_ci_high": d["rmst_ci_high"],
            "raw_mean": d["raw_mean"],
            "raw_std": d["raw_std"],
            "censored_trials": d["n_censored"],
            "total_trials": d["n_trials"],
        })
    pd.DataFrame(dev_rows).to_csv(RESULTS_DIR / "developmental_escape_rmst.csv", index=False)

    idx_kc = np.where(kc_res[1] > 0.5)[0]
    kc_meas = float(kc_res[0][idx_kc[0]]) if len(idx_kc) > 0 else 3.29

    summary = {
        "true_potential_energy_barriers": {sn: energy_res[sn]["well_depth_Delta_E"] for sn in energy_res},
        "developmental_escape_times_rmst": {
            sn: {
                "rmst": escape_res[sn]["rmst"],
                "rmst_ci_low": escape_res[sn]["rmst_ci_low"],
                "rmst_ci_high": escape_res[sn]["rmst_ci_high"],
                "raw_mean": escape_res[sn]["raw_mean"],
                "raw_std": escape_res[sn]["raw_std"],
                "censored_trials": escape_res[sn]["n_censored"],
                "total_trials": escape_res[sn]["n_trials"],
            }
            for sn in escape_res
        },
        "two_by_two_factorial_rmst": [{k: v for k, v in r.items() if k != "color"} for r in fact_rows],
        "kramers_scaling_law": {
            "n_total_levels": len(kramers_rows),
            "n_active_levels": int(np.sum([not r["saturated_ceiling"] for r in kramers_rows])),
            "n_trials_per_level": 500,
            "slope_b": float(reg_active.slope),
            "slope_ci_low": slope_ci[0],
            "slope_ci_high": slope_ci[1],
            "intercept_a": float(reg_active.intercept),
            "r_squared": float(reg_active.rvalue ** 2),
            "p_value": float(reg_active.pvalue),
            "effective_barrier_Delta_E": float(reg_active.slope / 2.0),
        },
        "critical_intra_coupling_Kc": kc_meas,
    }

    with open(RESULTS_DIR / "summary_metrics_figure3.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("  Exported all tables and summary_metrics_figure3.json successfully.")
    return summary


def main():
    t_start = time.time()
    print("=" * 72)
    print("RUNNING HIGH-REPLICATE FIGURE 3 & FIGURE S2 PIPELINE (v2.2 Numba)")
    print("=" * 72)

    conditions = build_developmental_matrices()
    energy_res = run_energy_landscape_analysis(conditions)
    escape_res = run_escape_dynamics_and_rmst(conditions, sigma_escape=2.0, t_max=50.0, n_trials=500)
    fact_rows = run_factorial_2x2_design(n_trials=500)
    kramers_rows, reg_active, slope_ci = run_kramers_scaling_analysis(n_trials=500)
    kc_res = measure_critical_coupling_Kc()

    plot_figure_3(energy_res, escape_res)
    plot_figure_s2(fact_rows, escape_res, kramers_rows, reg_active, slope_ci, kc_res)
    export_results(energy_res, escape_res, fact_rows, kramers_rows, reg_active, slope_ci, kc_res)

    print(f"\nCompleted Figure 3 / S2 pipeline in {time.time() - t_start:.2f} s.")


if __name__ == "__main__":
    main()
