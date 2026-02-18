"""
Lead (Plomo) water quality analysis module.

Translates the R script Pb.R to Python. Fits a Gamma distribution to
bioavailable lead (Pb) concentration data using a shape-distance minimisation
approach based on Procrustes-like shape distance between kernel density
estimates.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Shape distance
# ---------------------------------------------------------------------------

def _helmert_matrix(n: int) -> np.ndarray:
    """Build the (n-1) x n Helmert contrast matrix W used in shape distance.

    Replicates the R loop:
        W[j, i] <- hj  for i in 1..j
        W[j, j+1] <- -j * hj
    where hj = -(j*(j+1))^(-1/2), with j 1-indexed (j = 1 .. n-1).
    """
    W = np.zeros((n - 1, n))
    for j in range(1, n):          # j is 1-indexed as in R
        hj = -((j * (j + 1)) ** (-0.5))
        W[j - 1, :j] = hj
        W[j - 1, j] = -j * hj
    return W


def shape_distance(model: np.ndarray, real: np.ndarray) -> float:
    """Compute shape distance between two (n x 2) coordinate matrices.

    Direct translation of the R ``distancia()`` function.

    Parameters
    ----------
    model:
        Array of shape (n, 2) — fitted density (x, y) pairs.
    real:
        Array of shape (n, 2) — empirical density (x, y) pairs.

    Returns
    -------
    float
        Riemannian shape distance in [0, π/2].
    """
    n_rows = model.shape[0]
    W = _helmert_matrix(n_rows)

    model_w = W @ model
    real_w = W @ real

    # Frobenius-norm standardisation
    z_model = model_w / np.sqrt(np.trace(model_w.T @ model_w))
    z_real = real_w / np.sqrt(np.trace(real_w.T @ real_w))

    # Convert to complex vectors
    z_model_c = z_model[:, 0] + 1j * z_model[:, 1]
    z_real_c = z_real[:, 0] + 1j * z_real[:, 1]

    inner = np.conj(z_model_c) @ z_real_c
    distance = np.arccos(min(1.0, abs(inner)))
    return float(distance)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_lead_data(data_path: Path) -> np.ndarray:
    """Read CSV, filter for bioavailable lead, and return numeric results.

    Parameters
    ----------
    data_path:
        Path to ``Data_histórica_de_calidad_de_agua_20260210.csv``.

    Returns
    -------
    np.ndarray
        1-D array of numeric lead concentration values.
    """
    water = pd.read_csv(data_path)

    # Filter for bioavailable lead property
    pb_mask = water["PROPIEDAD OBSERVADA"] == "PLOMO POTENCIALMENTE BIODISPONIBLE"
    pb = water[pb_mask].copy()

    # Keep only rows whose RESULTADO is a plain number (not "<X.XX")
    def _to_numeric(val: str) -> float | None:
        s = str(val).strip()
        if "<" in s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    pb["_numeric"] = pb["RESULTADO"].apply(_to_numeric)
    plomo = pb.dropna(subset=["_numeric"])
    d = plomo["_numeric"].to_numpy(dtype=float)
    print(f"Summary of lead data (n={len(d)}):")
    print(pd.Series(d).describe())
    return d


# ---------------------------------------------------------------------------
# Kernel density helper
# ---------------------------------------------------------------------------

def _kde_xy(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) arrays from a Gaussian KDE, mirroring R's density()."""
    kde = gaussian_kde(data)
    # R's density() uses 512 equally-spaced points by default
    x_min, x_max = data.min(), data.max()
    padding = (x_max - x_min) * 0.1   # R adds ~10 % padding on each side
    x = np.linspace(x_min - padding, x_max + padding, 512)
    y = kde(x)
    return x, y


# ---------------------------------------------------------------------------
# First fitting function  (plumbum)
# ---------------------------------------------------------------------------

def fit_gamma_global(
    d: np.ndarray,
    best: list[float],
    grid_size: int = 100,
    output_dir: Path = Path("."),
) -> list[float]:
    """Coarse global grid search for Gamma parameters using shape distance.

    Replicates R's ``plumbum()`` function.

    Parameters
    ----------
    d:
        Raw data vector.
    best:
        Initial ``[shape, rate, distance]`` estimate.
    grid_size:
        Number of grid points per parameter axis (``maximo`` in R).
    output_dir:
        Directory where ``best.txt`` is written.

    Returns
    -------
    list[float]
        Updated ``[shape, rate, distance]`` after the grid search.
    """
    t_start = time.time()

    dx, dy = _kde_xy(d)
    dxdy = np.column_stack([dx, dy])

    best_shape, best_rate, best_dist = best[0], best[1], best[2]

    shape_grid = np.linspace(best_shape / 10, best_shape * 10, grid_size)
    rate_grid = np.linspace(best_rate / 10, best_rate * 10, grid_size)

    for shape in shape_grid:
        for rate in rate_grid:
            gy = gamma.pdf(dx, a=shape, scale=1.0 / rate)
            candidate = np.column_stack([dx, gy])
            dist = shape_distance(candidate, dxdy)
            if dist < best_dist:
                best_dist = dist
                best_shape = shape
                best_rate = rate
                _save_best([best_shape, best_rate, best_dist], output_dir / "best.txt")

    # Plot final fit
    gy_best = gamma.pdf(dx, a=best_shape, scale=1.0 / best_rate)
    _plot_fit(dxdy, np.column_stack([dx, gy_best]), best_dist, label="RD (global)")

    elapsed_min = (time.time() - t_start) / 60
    print(f"fit_gamma_global finished in {elapsed_min:.3f} min")
    return [best_shape, best_rate, best_dist]


# ---------------------------------------------------------------------------
# Second fitting function  (plumbumsampled)
# ---------------------------------------------------------------------------

def fit_gamma_bootstrap(
    d: np.ndarray,
    best_sampled: list[float],
    grid_size: int = 100,
    output_dir: Path = Path("."),
) -> tuple[np.ndarray, list[float]]:
    """Bootstrap-sample grid search for Gamma parameters.

    Replicates R's ``plumbumsampled()`` function.

    Parameters
    ----------
    d:
        Raw data vector.
    best_sampled:
        Current best ``[shape, rate, distance]``.
    grid_size:
        Number of grid points per parameter axis.
    output_dir:
        Directory where ``bestsampled.txt`` and ``samples.txt`` are written.

    Returns
    -------
    tuple[np.ndarray, list[float]]
        ``(bootstrap_indices, [shape, rate, distance])``
    """
    t_start = time.time()
    n = len(d)

    # Bootstrap resample (with replacement), 1-indexed as in R
    s = np.random.choice(np.arange(n), size=n, replace=True)
    new_d = d[s]

    dx, dy = _kde_xy(new_d)
    dxdy = np.column_stack([dx, dy])

    best_shape, best_rate, best_dist = best_sampled[0], best_sampled[1], best_sampled[2]
    best_s = s.copy()

    shape_grid = np.linspace(best_shape / 2, best_shape * 2, grid_size)
    rate_grid = np.linspace(best_rate / 2, best_rate * 2, grid_size)

    for shape in shape_grid:
        for rate in rate_grid:
            gy = gamma.pdf(dx, a=shape, scale=1.0 / rate)
            candidate = np.column_stack([dx, gy])
            dist = shape_distance(candidate, dxdy)
            if dist < best_dist:
                best_dist = dist
                best_shape = shape
                best_rate = rate
                best_s = s.copy()
                _save_best(
                    [best_shape, best_rate, best_dist],
                    output_dir / "bestsampled.txt",
                )
                np.savetxt(output_dir / "samples.txt", best_s, fmt="%d")

    # Plot (note: R uses shape/2 here — replicated faithfully)
    gy_plot = gamma.pdf(dx, a=best_shape / 2, scale=1.0 / best_rate)
    _plot_fit(dxdy, np.column_stack([dx, gy_plot]), best_dist, label="RD (bootstrap)")

    elapsed_min = (time.time() - t_start) / 60
    print(f"fit_gamma_bootstrap finished in {elapsed_min:.3f} min")
    return best_s, [best_shape, best_rate, best_dist]


# ---------------------------------------------------------------------------
# Refinement loop
# ---------------------------------------------------------------------------

def refine_bootstrap(
    d: np.ndarray,
    output_dir: Path = Path("."),
    repetitions: int = 150,
    grid_size: int = 10,
) -> None:
    """Iterative refinement loop — replicates the R ``for(k in 1:repeticiones)`` block.

    Reads ``bestsampled.txt`` / ``samples.txt`` from ``output_dir`` at the
    start of every iteration and overwrites them when a better fit is found.

    Parameters
    ----------
    d:
        Raw data vector.
    output_dir:
        Directory containing (and receiving) the checkpoint files.
    repetitions:
        Number of bootstrap iterations (``repeticiones`` in R).
    grid_size:
        Exploration grid size per iteration (``maximo`` in R).
    """
    t_start = time.time()
    for k in range(1, repetitions + 1):
        best_sampled = _load_best(output_dir / "bestsampled.txt")
        fit_gamma_bootstrap(d, best_sampled, grid_size=grid_size, output_dir=output_dir)
        if k % 10 == 0:
            print(f"  Iteration {k}/{repetitions}")

    elapsed_min = (time.time() - t_start) / 60
    print(f"refine_bootstrap finished in {elapsed_min:.3f} min")


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_best_fit(
    d: np.ndarray,
    best_params: list[float],
    samples: np.ndarray,
    figures_dir: Path | None = None,
) -> None:
    """Replicates R's ``grafica()`` function.

    Parameters
    ----------
    d:
        Raw data vector.
    best_params:
        ``[shape, rate, distance]``.
    samples:
        Bootstrap indices identifying the best sample.
    figures_dir:
        If provided, the figure is saved as ``figures_dir/best_fit.png``
        in addition to being displayed on screen.
    """
    new_d = d[samples]
    dx, dy = _kde_xy(new_d)
    dxdy = np.column_stack([dx, dy])

    shape, rate, dist = best_params
    gy = gamma.pdf(dx, a=shape, scale=1.0 / rate)
    gxgy = np.column_stack([dx, gy])

    # Re-compute distance for verification
    rd = shape_distance(gxgy, dxdy)

    save_path = (figures_dir / "best_fit.png") if figures_dir is not None else None
    _plot_fit(dxdy, gxgy, dist, label=f"RD={rd:.9f}", save_path=save_path)


def _plot_fit(
    dxdy: np.ndarray,
    gxgy: np.ndarray,
    dist: float,
    label: str = "",
    save_path: Path | None = None,
) -> None:
    """Internal helper: plot empirical vs fitted density.

    Parameters
    ----------
    save_path:
        If provided, the figure is saved to this path (PNG) before being shown.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(dxdy[:, 0], dxdy[:, 1], color="black", linewidth=2, label="Empirical KDE")
    plt.plot(
        gxgy[:, 0],
        gxgy[:, 1],
        color="red",
        linewidth=2,
        linestyle="--",
        label="Gamma fit",
    )
    plt.title(f"RD={round(dist, 9)}  {label}")
    plt.xlabel("Pb")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"  Figure saved → {save_path}")

    plt.show()


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _save_best(params: list[float], path: Path) -> None:
    """Write [shape, rate, distance] to a plain text file (one value per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, params, fmt="%.18e")


def _load_best(path: Path) -> list[float]:
    """Read [shape, rate, distance] from a plain text file."""
    return list(np.loadtxt(path))


# ---------------------------------------------------------------------------
# Initial parameter estimation  (method-of-moments for Gamma)
# ---------------------------------------------------------------------------

def initial_gamma_params(d: np.ndarray) -> tuple[float, float]:
    """Compute initial Gamma shape and rate estimates (same formula as R).

    R formula:
        shape = n*sum(d) / (n*sum(d*log(d)) - sum(log(d))*sum(d))
        scale = (1/n^2) * (n*sum(d*log(d)) - sum(log(d))*sum(d))

    Note: R calls the second parameter ``ParametroScale`` but passes it as
    ``rate`` to ``dgamma(..., rate=lambda)``, so it is actually a *rate*.
    """
    n = len(d)
    sum_d = d.sum()
    sum_d_log_d = (d * np.log(d)).sum()
    sum_log_d = np.log(d).sum()

    denom = n * sum_d_log_d - sum_log_d * sum_d
    shape = (n * sum_d) / denom
    # R names this "ParametroScale" but uses it as rate= in dgamma
    rate = (1.0 / n**2) * denom
    return float(shape), float(rate)