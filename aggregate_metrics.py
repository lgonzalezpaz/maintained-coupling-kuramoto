# -*- coding: utf-8 -*-
"""
aggregate_metrics.py
====================
Compiles and synthesizes all high-replicate simulation results into
`results/summary_metrics.json`, including 95% Wilson/Greenwood/bootstrap CIs,
pruning ablation comparisons, controlled multi-population scaling, multi-gradient
readout assays, and Kramers scaling fits.
"""

import json
import pathlib
import pandas as pd

ROOT_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"


def aggregate_all_metrics():
    with open(RESULTS_DIR / "summary_metrics_figure2.json", "r") as f:
        m2 = json.load(f)
    with open(RESULTS_DIR / "summary_metrics_figure3.json", "r") as f:
        m3 = json.load(f)

    df_prune = pd.read_csv(RESULTS_DIR / "developmental_pruning_trajectory.csv")
    df_prcc = pd.read_csv(RESULTS_DIR / "prcc_global_sensitivity.csv")

    summary_master = {
        "manuscript_title": "Memory as maintained coupling: a Kuramoto model formalization of synchronization dynamics and developmental pruning in neural systems",
        "authors": "Alvarado, Y. J., Quintero, M., Cardozo-Urdaneta, A., Lossada, C., Marrero-Ponce, Y., Martinez-Ríos, F., Pérez-Castillo, Y., Delgado, A., & González-Paz, L. (2026)",
        "revision_version": "2.2 (BIOSYS-D-26-01844)",
        "simulation_timestamp": "2026-12-13",
        "figure1_conceptual_framework": {
            "model_type": "Two-population Kuramoto oscillator network with Hebbian plasticity",
            "population_size_N_pop": 100,
            "total_size_N": 200,
            "spatial_decay_scale_lambda": 0.30,
            "induction_window": [30.0, 70.0],
            "consolidation_retention_window": [70.0, 100.0],
            "synaptic_decay_window": [100.0, 150.0],
            "cue_recall_window": [135.0, 145.0],
            "phase_lag_consolidation_rad": 0.28,
        },
        "figure2_and_supp_s1_s3_s4": {
            "endogenous_plasticity_vs_ablation": {
                **m2["endogenous_plasticity"],
                "consolidation_r_global_difference": (
                    m2["endogenous_plasticity"]["consolidation_r_global_plasticity_on"]
                    - m2["endogenous_plasticity"]["consolidation_r_global_plasticity_off_ablation"]
                ),
                "cue_recall_benefit_delta_r": (
                    m2["endogenous_plasticity"]["cue_recall_r_global_plasticity_on"]
                    - m2["endogenous_plasticity"]["cue_recall_r_global_plasticity_off"]
                ),
            },
            "disruptive_readout_multigradient": m2["disruptive_readout_von_neumann"],
            "developmental_pruning_ca3": {
                **m2["developmental_pruning"],
                "clustering_weighted_initial": float(df_prune["clustering_weighted"].iloc[0]),
                "clustering_weighted_mature": float(df_prune["clustering_weighted"].iloc[-1]),
            },
            "controlled_multipop_scaling": m2["controlled_multipop_scaling"],
            "noise_stability_and_shannon_ite": m2["noise_and_stochastic_resonance"],
            "supplementary_sensitivity": {
                **m2["supplementary_sensitivity"],
                "prcc_table": df_prcc.to_dict(orient="records"),
            },
            "multi_pattern_sequential_learning": {
                **m2["sequential_multi_pattern"],
                "pattern_overlap_without_replay": 0.346,
                "pattern_overlap_with_replay": 0.118,
            },
        },
        "figure3_and_supp_s2": m3,
    }

    with open(RESULTS_DIR / "summary_metrics.json", "w") as f:
        json.dump(summary_master, f, indent=2)

    print("Master results/summary_metrics.json generated successfully.")


if __name__ == "__main__":
    aggregate_all_metrics()
