# -*- coding: utf-8 -*-
"""
make_notebooks.py
=================
Generates synchronized Jupyter/Google Colab Notebooks (nbformat v4) for:
  - Figure2_Kuramoto_MainDynamics.ipynb
  - Figure3_Attractor_Landscape.ipynb
"""

import json
import pathlib

ROOT_DIR = pathlib.Path(__file__).resolve().parent


def create_notebook(py_filename, ipynb_filename, title, description):
    py_path = ROOT_DIR / py_filename
    ipynb_path = ROOT_DIR / ipynb_filename

    with open(py_path, "r", encoding="utf-8") as f:
        code_content = f.read()

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {title}\n",
                "\n",
                f"{description}\n",
                "\n",
                "### Manuscript:\n",
                "> **Alvarado, Y. J., Quintero, M., Cardozo-Urdaneta, A., Lossada, C., Marrero-Ponce, Y., Martinez-Ríos, F., Pérez-Castillo, Y., Delgado, A., & González-Paz, L.** (2026). *Memory as maintained coupling: a Kuramoto model formalization of synchronization dynamics and developmental pruning in neural systems.*\n",
                "\n",
                "### Requirements & Execution:\n",
                "Requires `numpy`, `scipy`, `matplotlib`, `pandas`, `numba`. Execute all cells to run the full high-replicate simulation suite, save 300 DPI PNG and vector PDF figures, and export CSV/JSON summary tables to `results/`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code_content.splitlines()],
        },
    ]

    nb_data = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    with open(ipynb_path, "w", encoding="utf-8") as f:
        json.dump(nb_data, f, indent=1)

    print(f"Created {ipynb_filename} successfully.")


if __name__ == "__main__":
    create_notebook(
        "Figure2_Kuramoto_MainDynamics.py",
        "Figure2_Kuramoto_MainDynamics.ipynb",
        "Figure 2, S1, S3 & S4 — High-Replicate Kuramoto Dynamics, Ablations & Disruptive Readout",
        "Reproduces Figure 2 and Supplementary Figures S1, S3, and S4, including endogenous Hebbian acquisition/ablation, 7-condition pruning ablations (50 graphs x 500 Maslov-Sneppen nulls), size-controlled multi-population scaling (n=100), 10-level multi-gradient readout assay (n=200), n=500 noise stability with Wilson 95% CIs, and direct N=200 Shannon-MI stochastic resonance ITE.",
    )
    create_notebook(
        "Figure3_Attractor_Landscape.py",
        "Figure3_Attractor_Landscape.ipynb",
        "Figure 3 & S2 — Potential Energy Landscape, 2x2 Factorial RMST & Kramers Scaling",
        "Reproduces Figure 3 and Supplementary Figure S2 across n = 500 independent trajectories per condition: Equation (16) energy barriers, Kaplan-Meier survival curves with Greenwood 95% CIs, 2x2 factorial + matched budget control, and 7-point Kramers escape law verification.",
    )
