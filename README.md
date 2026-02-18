# pb-lead-analysis

Python port of the R script `Pb.R` — fits a **Gamma distribution** to
bioavailable lead (*plomo potencialmente biodisponible*) water-quality data
using a shape-distance (Procrustes-like) minimisation approach.

---

## Project structure

```
pb-lead-analysis/
├── data/                          ← place your CSV here
│   └── Data_histórica_de_calidad_de_agua_20260210.csv
├── results/                       ← auto-created; stores best.txt, bestsampled.txt, samples.txt
├── src/
│   └── pb_lead_analysis/
│       ├── __init__.py
│       ├── analysis.py            ← core functions (shape_distance, fit_gamma_global, …)
│       └── main.py                ← top-level pipeline (mirrors the R script execution order)
├── pyproject.toml
└── README.md
```

---

## Quick start

### 1. Install [uv](https://github.com/astral-sh/uv)

```bash
pip install uv
# or
curl -Ls https://astral.sh/uv/install.sh | sh
```

### 2. Clone / download this project and enter the directory

```bash
cd pb-lead-analysis
```

### 3. Place the CSV data file

```
data/Data_histórica_de_calidad_de_agua_20260210.csv
```

### 4. Create the virtual environment and install dependencies

```bash
uv sync
```

### 5. Run the full pipeline

```bash
uv run pb-analysis
# or equivalently
uv run python -m pb_lead_analysis.main
```

---

## R → Python correspondence

| R construct | Python equivalent |
|---|---|
| `distancia(Model, Real)` | `analysis.shape_distance(model, real)` |
| `density(d)` | `scipy.stats.gaussian_kde` + 512-point linspace |
| `dgamma(x, shape=a, rate=λ)` | `scipy.stats.gamma.pdf(x, a=a, scale=1/λ)` |
| `plumbum(m, best)` | `analysis.fit_gamma_global(d, best, grid_size=m)` |
| `plumbumsampled(m, best)` | `analysis.fit_gamma_bootstrap(d, best, grid_size=m)` |
| `for(k in 1:rep) { plumbumsampled(…) }` | `analysis.refine_bootstrap(d, repetitions=rep, grid_size=m)` |
| `grafica(bestparam, muestras)` | `analysis.plot_best_fit(d, best_params, samples)` |
| `write.table(best, "best.txt")` | `numpy.savetxt(path, params)` |
| `read.table("best.txt")` | `numpy.loadtxt(path)` |
| `setwd(…)` | `PROJECT_ROOT / "results"` (project-relative path) |

---

## Notes on the R → Python translation

### Shape-distance function

The `shape_distance` function builds the Helmert contrast matrix **W** (size
`(n-1) × n`) row by row — exactly as the R loop does — then:

1. Multiplies both coordinate matrices by **W**.
2. Standardises each by its Frobenius norm.
3. Converts the rows to complex numbers and computes the arc-cosine of the
   magnitude of their inner product.

This is a Riemannian distance on Kendall's shape space.

### Kernel density

R's `density()` uses a Gaussian kernel with Silverman's rule-of-thumb
bandwidth and returns 512 points. `scipy.stats.gaussian_kde` uses the same
kernel; the bandwidth selector (`scott_factor` vs Silverman) differs slightly,
which may produce very small numerical differences in the final estimates but
does not affect the algorithm's behaviour.

### Bootstrap indexing

R uses 1-based indexing; `numpy.random.choice(np.arange(n))` produces
0-based indices that index into `d` in the same way after the `d[s]` slice.

### Known deviation in `plumbumsampled` plot

In the original R code the plot inside `plumbumsampled` draws
`dgamma(dx, shape=best[1]/2, rate=best[2])` (shape divided by 2), which
appears to be a diagnostic quirk. The `plot_best_fit` / `grafica` function
uses the correct `best[1]` (no division). The `fit_gamma_bootstrap` function
faithfully replicates the `/2` in its internal progress plot, as in R.

---

## Example expected output (from the R script comments)

```
bestsampled.txt
  shape = 3.79039189260818
  rate  = 0.559843698237346
  RD    = 3.55607400022817e-06
```

