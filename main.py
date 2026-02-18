"""
Main entry point — replicates the top-level execution of Pb.R.

Place this file at the project root (alongside pyproject.toml) and run:

    uv run python main.py

Or, after installing the package (which registers the console script):

    uv run pb-analysis
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pb_lead_analysis.analysis import (
    fit_gamma_bootstrap,
    fit_gamma_global,
    initial_gamma_params,
    load_lead_data,
    plot_best_fit,
    refine_bootstrap,
    _load_best,
)

# ---------------------------------------------------------------------------
# Project-relative paths  (all I/O stays inside the project tree)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DATA_FILE = DATA_DIR / "Data_histórica_de_calidad_de_agua_20260210.csv"


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Loading data …")
    d = load_lead_data(DATA_FILE)
    n = len(d)
    print(f"  n = {n} valid observations")

    # ------------------------------------------------------------------
    # 2. Initial parameter estimates
    # ------------------------------------------------------------------
    shape0, rate0 = initial_gamma_params(d)
    print(f"\nInitial estimates — shape: {shape0:.6f}, rate: {rate0:.6f}")

    best_initial: list[float] = [shape0, rate0, math.pi / 2]

    # ------------------------------------------------------------------
    # 3. Global coarse grid search  (plumbum)
    # ------------------------------------------------------------------
    print("\n--- Global grid search (fit_gamma_global) ---")
    maximo = 100
    best_global = fit_gamma_global(
        d,
        best=best_initial,
        grid_size=maximo,
        output_dir=RESULTS_DIR,
    )
    print(
        f"  best.txt → shape={best_global[0]:.8f}, "
        f"rate={best_global[1]:.8f}, RD={best_global[2]:.2e}"
    )

    # ------------------------------------------------------------------
    # 4. First bootstrap pass  (plumbumsampled — single call)
    # ------------------------------------------------------------------
    print("\n--- First bootstrap pass (fit_gamma_bootstrap) ---")
    best_sampled = _load_best(RESULTS_DIR / "best.txt")
    _, best_sampled = fit_gamma_bootstrap(
        d,
        best_sampled=best_sampled,
        grid_size=maximo,
        output_dir=RESULTS_DIR,
    )
    print(
        f"  bestsampled.txt → shape={best_sampled[0]:.8f}, "
        f"rate={best_sampled[1]:.8f}, RD={best_sampled[2]:.2e}"
    )

    # ------------------------------------------------------------------
    # 5. Iterative refinement loop
    # ------------------------------------------------------------------
    print("\n--- Iterative refinement (refine_bootstrap) ---")
    repetitions = 150
    maximo_refine = 10
    refine_bootstrap(
        d,
        output_dir=RESULTS_DIR,
        repetitions=repetitions,
        grid_size=maximo_refine,
    )

    # ------------------------------------------------------------------
    # 6. Final plot — shown on screen and saved to results/figures/
    # ------------------------------------------------------------------
    print("\n--- Final plot ---")
    best_params = _load_best(RESULTS_DIR / "bestsampled.txt")
    samples = np.loadtxt(RESULTS_DIR / "samples.txt", dtype=int)
    plot_best_fit(d, best_params, samples, figures_dir=FIGURES_DIR)

    print("\nDone.")
    print(f"  shape = {best_params[0]}")
    print(f"  rate  = {best_params[1]}")
    print(f"  RD    = {best_params[2]}")


if __name__ == "__main__":
    main()
