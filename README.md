# Memory as Maintained Coupling: A Kuramoto Model Formalization of Synchronization Dynamics and Developmental Pruning in Neural Systems

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22928313.svg)](https://doi.org/10.5281/zenodo.22928313)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Official open-source simulation library, reproducibility suite, and *BioSystems* (`BIOSYS-D-26-01844`) Major Revision deliverables for:

> **Alvarado, Y. J., Quintero, M., Cardozo-Urdaneta, A., Lossada, C., Marrero-Ponce, Y., Martinez-Rios, F., Pérez-Castillo, Y., Delgado, A., & González-Paz, L. (2026).** *Memory as maintained coupling: a Kuramoto model formalization of synchronization dynamics and developmental pruning in neural systems.*

---

## Overview & Key Scientific Contributions (v2.2.0 High-Replicate Revision)

This repository implements a 12-core Numba-accelerated, connectome-calibrated, sparse, distance-dependent Kuramoto phase-oscillator framework incorporating endogenous Hebbian plasticity, structural synaptic remodeling, strictly monotonic developmental pruning, and stochastic Langevin dynamics anchored to empirical mouse hippocampal CA3 connectomic measurements ([Vargas-Barroso et al., *Nat. Commun.* 2026](https://doi.org/10.1038/s41467-026-71914-x)).

### Core Mathematical, Algorithmic, & High-Replicate Features
1. **Endogenous Hebbian Consolidation vs. Plasticity-Ablated Control (`Figure 2A–B`):**
   - Strictly separates external task-entrainment drive $I_{\text{ext}}(t)$ ($t \in [30, 70]$ a.u.) from endogenous Hebbian coupling co-evolution $K_{\text{cross},ij}(t)$.
   - Sustains autonomous post-stimulus phase-locked synchrony ($r_{\text{global}} = 0.988$ vs. $0.569$ in `Plasticity OFF` ablation; $P < 10^{-4}$) and rapid partial-cue reinstatement ($r_{\text{global}} = 0.955$ vs. $0.481$).
2. **10-Level Multi-Gradient Disruptive Readout & Reconsolidation Boundary (`Figure 2F`, `Figure S4`, `Table S5`):**
   - Analytically establishes pinning ($K_{\text{pin}} = 9.655\text{ a.u.}$) and saddle-node slip ($I_{\text{slip}} = 7.602\text{ a.u.}$) thresholds, sweeping $I_{\text{probe}} = 0.5\text{–}24.0\text{ a.u.}$ across $n = 200$ replicates per intensity ($T = 35.0\text{ a.u.}$; 2,000 trajectories).
   - Quantifies monotonic downstream $\text{SNR}_{\text{read}} = 8.17\text{–}73.09$, bounded depression ($\Delta \bar{K}_{\text{cross}} = -0.0079$ to $-0.2811\text{ a.u.}$), 10,000-synapse distributions, autonomous reconsolidation above $K_{\text{crit}} = 0.80\text{ a.u.}$ (71.1%–85.0% recovery), and irreversible collapse under supra-separatrix exhaustion ($\bar{K}_{\text{end}} = 0.088\text{ a.u.}, r_{\text{end}} = 0.292$).
3. **Strict Monotonic CA3 Pruning & 7-Condition Ablation Suite (`Figure 2C–D`, `Figure S3A–B`, `Table 2`, `Table S6`):**
   - Reproduces postnatal CA3 density ($6.37\% \to 2.79\% \to 2.17\%, R^2 = 1.000, 2.94\times$ sparsification) and matures disynaptic motifs against $n_{\text{null}} = 2,000$ Maslov–Sneppen surrogates ($Z = +9.65, P = 0.0005$).
   - Across $n_{\text{graphs}} = 50 \times 500$ Maslov–Sneppen nulls per condition (175,000 null graphs), proves clustering and motif enrichment emerge under pure dynamical phase-correlation pruning on 1D Ring ($Z = +3.24$), 2D Torus ($Z = +5.89$), and zero-geometry Erdős–Rényi scaffolds ($Z = +2.41, P_{\text{med}} = 0.015$), vanishing under random pruning ($Z = +0.38, P_{\text{med}} = 0.458$).
4. **Size-Controlled Multi-Population Scaling (`Figure 2E`, `Figure S3C`, Eq. 14):**
   - Normalizes inter-population coupling by $(M - 1)$ across $M \in \{2, 3, 4, 5\}$ populations ($n = 100$ seeds/cell; 5,200 runs), collapsing global coherence curves onto a unified transition at $K_{\text{tot},c} \approx 1.25\text{–}1.50\text{ a.u.}$
5. **500-Replicate Noise Stability & Direct Shannon-MI Stochastic Resonance (`Figure 2G–H`, `Table S2`, Eq. 15):**
   - Evaluates first-passage escape over 4,000 steps across $n = 500$ trials/level with Wilson 95% CIs (100% retention up to $\sigma_c = 0.70$) and parameter-free Shannon mutual-information ITE across $n = 500$ full $N = 200$ bistable networks (peaking at $\sigma = 0.50, \text{ITE} = 0.153, 95\% \text{ CI } [0.140, 0.165]$).
6. **500-Trial Kaplan–Meier RMST & 7-Point Freidlin–Wentzell Kramers Scaling (`Figure 3`, `Figure S2`, `Table 4`, `Tables S3–S4`):**
   - Evaluates potential barriers ($\Delta E = 6.28 \to 14.25\text{ a.u.}$ Model; $5.38 \to 11.46\text{ a.u.}$ Empirical), Greenwood 95% bands, and right-continuous RMST across $n = 500$ trials/cell (2.13$\times$ budget-matched gain at $K_0 \cdot \rho = 43.4$), verifying 7-point Arrhenius scaling ($\ln \tau_{\text{RMST}} = -5.12 + 17.81/\sigma^2, R^2 = 0.9697, P = 3.48 \times 10^{-4}$).
7. **High-Replicate Sensitivity Grid, PRCC, & Replay (`Figure S1`, `Table 3`):**
   - Evaluates the $7 \times 7$ $(\eta, \lambda_K)$ grid across $n = 50$ seeds/cell (2,450 runs), $N_{\text{lhs}} = 1,000$ global PRCC samples, and 4-pattern interleaved replay ($34.6\% \to 11.8\%$ overlap).

---

## Reproducing All Simulations, Figures, Notebooks, and Manuscripts

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Execute full Numba-accelerated simulation & figure suite
python Figure1_Conceptual_Framework.py
python Figure2_Kuramoto_MainDynamics.py
python Figure3_Attractor_Landscape.py
python aggregate_metrics.py

# 3. Rebuild synchronized Jupyter/Colab notebooks and Word (.docx) deliverables
python make_notebooks.py
python build_manuscript_docx.py
```

### Repository Structure Overview

- **Core Engine & Math:** `simulation_core.py`, `omml_equations.py`
- **Simulation & Plotting:** `Figure1_Conceptual_Framework.py`, `Figure2_Kuramoto_MainDynamics.py`, `Figure3_Attractor_Landscape.py`, `aggregate_metrics.py`, `make_notebooks.py`, `build_manuscript_docx.py`
- **Notebooks:** `Figure1_Conceptual_Framework.ipynb`, `Figure2_Kuramoto_MainDynamics.ipynb`, `Figure3_Attractor_Landscape.ipynb`
- **Figures:** `Figure1`–`Figure3` & `FigureS1`–`FigureS4` (`.png` 300 DPI and `.pdf`)
- **Manuscript & Supplementary Sources:** `Manuscript.md`, `Supplementary_Material.md`, `Cover_Letter.md`, `Response_to_Reviewers.md`, plus compiled clean/red `.docx` packages in `deliverables_BIOSYS_revision/`
- **Verified Numerical Tables:** `results/*.csv` and `results/*.json`
