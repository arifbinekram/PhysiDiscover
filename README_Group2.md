# PhysiDiscover — Group 2: Baseline Models (ML Lead)

Supervised baselines for PhysiDiscover: **Linear Regression (LR)**, **Decision Tree (DT)** and an
**MLP in PyTorch**, trained on Group 1's datasets and evaluated the same way GP will be. The
tables and figures pick up GP results automatically; Group 3's GP rows are now included (see `README_Group3.md`).

This part reads Group 1's `data/` folder (28 CSV files + `ground_truth.json`). It does not import
Group 1's Python code, so it only depends on their data format.

## Files

| Path | What it is |
|---|---|
| `PhysiDiscover_Group2.ipynb` | Notebook: runs everything top to bottom (Colab or local) and shows the main results. |
| `evaluation/data_io.py` | Reads Group 1's CSVs and `ground_truth.json`, checks the columns, evaluates equation strings, training-size subsets. |
| `models/base.py` | The common model interface (`fit`, `predict`) and the model registry. |
| `models/baselines.py` | LR and DT, the runner for one dataset (`run_dataset`), and its command line. |
| `models/mlp.py` | The PyTorch MLP. |
| `models/gp_plugin_example.py` | Minimal template of the plug-in contract (the real GP plug-in is `models/gp_plugin.py`, Group 3). |
| `evaluation/metrics.py` | MAE, MSE, RMSE. |
| `evaluation/results_io.py` | Reads and upserts `results/results.csv` and `results/gp_equations.csv`. |
| `evaluation/summary.py` | Mean ± std tables (CSV, Markdown, LaTeX) and `FINDINGS.md`. |
| `experiments/update1.py` | Quick demo: every dataset at 5% noise, seed 0 (about 30 s). |
| `experiments/run_grid.py` | The full experiment grid. |
| `viz/plots.py`, `viz/make_plots.py` | Figures (`paper` = white, `dark`) and the final tables. |
| `tests/` | pytest suite (51 tests, including Group 3's `test_gp_plugin.py`). |
| `results/` | The results of the full grid, tables, figures, findings. |
| `docs/ARIF_GUIDE_BN.md` | Study guide in Bangla. |

## Setup

Python 3.10 or newer; everything runs on the CPU.

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
# both (on Windows, if the torch line fails, the last line installs torch's CPU build from PyPI anyway)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

In Google Colab nothing needs installing.

## Commands

Run from the project folder (the one that contains `data/` and `models/`).

| Command | What it does | 2-core cloud CPU | Older laptop |
|---|---|---|---|
| `python -m models.baselines --law law1_gauge1loop_SM --noise 0.05` | Fits LR, DT and MLP on every target of one dataset, prints MAE/MSE/RMSE per split, upserts the rows. Add `--n 50` for a 50-row training subset. | ~10 s | ~30 s |
| `python -m experiments.update1 --style dark` | Quick demo on all 7 datasets (5% noise, full training split, seed 0): `results/update1/table.md` and figures. | ~25 s | ~2 min |
| `python -m experiments.run_grid --quick` | Seed 0, full training split, all datasets and noise levels (28 runs). | ~2 min | ~15 min |
| `python -m experiments.run_grid --laws all` | Full grid (245 runs, see below). Prints progress and the total time. | ~13 min | ~1.5 h |
| `python -m viz.make_plots --style paper` | Tables, figures and `results/FINDINGS.md` from `results/results.csv`. Use `--style dark` for dark figures. | ~25 s | ~3 min |
| `pytest -q` | All tests: `51 passed`, or `50 passed, 1 skipped` without LaTeX (that test only compiles the LaTeX table). | ~30 s | ~3 min |

The results of the full grid are included, so the two `run_grid` commands are only needed to retrain.

Options shared by the experiment commands: `--models LR DT` (only these models),
`--metric-target noisy` (score against the noisy targets; written to `results/results_noisy.csv`),
`--results PATH`, `--data-dir PATH`, `--plugin MODULE`.

## Experiment design

* **Fit on `train`, tune on `val`, report on `test` and `extrap`.** Test and extrapolation rows never reach `fit` (checked by a test).
* Each target is a separate regression problem (18 targets across the 7 datasets).
* Metrics are computed against the noise-free `*_true` columns, on all four splits.
* **Block A (noise robustness, interpolation vs extrapolation):** every dataset × noise 0, 1, 5, 10% × full training split × seeds 0–4.
* **Block B (sample efficiency):** every dataset × noise 5% × n = 25, 50, 100 training rows × seeds 0–4. Validation, test and extrapolation sets stay the same; the training rows are chosen with `evaluation.data_io.subset_positions(n_total, n, seed)` (nested subsets: the 25 rows are inside the 50 rows).
* The seed is the model seed (MLP initialisation, DT `random_state`) and, for n below the full split, it also picks the training rows. Group 1's data itself is fixed.
* LR and DT give the same numbers on every computer. MLP numbers depend slightly on the PyTorch version and the CPU (the order of floating-point additions differs). Checked on a Windows laptop (torch 2.14.1) against the shipped results (Linux, torch 2.15.0): inside the training range MLP's RMSE changed by 0.2% (median); outside it, sometimes by as much as between two seeds (`law2_trajectory_SM`, `alpha_inv2`: 0.053 vs 0.118, while seeds 0–4 range from 0.053 to 0.476). Rerunning `update1` or `run_grid` overwrites the shipped rows with your computer's numbers.
* **error (%)** in the tables and figures = RMSE ÷ (standard deviation of the target's true values on the full training split) × 100. It removes each target's scale (β ≈ 0.01 but 1/α ≈ 50), so targets can be compared. Ratios and rankings are the same as for RMSE.

## Outputs

| Output | Content |
|---|---|
| `results/results.csv` | One row per (dataset, target, noise, n, seed, model, split). |
| `results/tables/summary.csv` | Mean and std over seeds of MAE, MSE, RMSE and error (%) per (dataset, target, model, noise, n, split). |
| `results/tables/summary.md`, `summary.tex` | Headline table (5% noise, full training split) and one RMSE table per dataset; `.tex` needs `booktabs` and `longtable`. |
| `results/figures/{paper,dark}/interp_vs_extrap.png` | Every target: error inside vs outside the training range, one panel per model. |
| `results/figures/{style}/extrap_slice_{dataset}.png` | True law vs the models along one input, training range shaded; GP's equation dashed when available. |
| `results/figures/{style}/rmse_vs_noise_{dataset}.png` | Error vs noise level (full training split), one row per target, `test` and `extrap` panels. |
| `results/figures/{style}/rmse_vs_n_{dataset}.png` | Error vs training size at 5% noise, same layout. |
| `results/FINDINGS.md` | Short findings computed from the results, for the report. |
| `results/update1/` | Output of the quick demo. |

## Team contracts

### Input: Group 1's datasets (read as they are)

`data/{dataset}_noise{NN}.csv`, NN = 00, 01, 05, 10; columns = inputs, then `target, target_true` for
each target, then `split` (`train`, `val`, `test`, `extrap`). `data/ground_truth.json` gives the inputs,
targets, equations and ranges. `evaluation.data_io.load_dataset()` checks the columns against the JSON.

### Output 1: `results/results.csv` (shared with Group 3)

* Columns, in this order: `law, target, noise, n, seed, model, split, mae, mse, rmse, recovered`.
* `law` is the dataset name (e.g. `law1_gauge1loop_SM`), `target` the target column (e.g. `beta1`),
  `noise` a fraction (0.05 = 5%), `n` the number of training rows actually used (700 or 168 for the full split).
* `model` is `LR`, `DT`, `MLP`; Group 3 adds `GP`. `recovered` is empty for baselines; GP fills `True`/`False`.
* Upsert, never duplicate: writing the same (law, target, noise, n, seed, model) again replaces its old rows.

```python
from evaluation.results_io import upsert_results

upsert_results([{"law": "law1_gauge1loop_SM", "target": "beta3", "noise": 0.05, "n": 700, "seed": 0,
                 "model": "GP", "split": "extrap", "mae": 1e-4, "mse": 2e-8, "rmse": 1.4e-4, "recovered": True}])
```

### Output 2: `results/gp_equations.csv` (written by Group 3)

Columns `law, target, noise, n, seed, equation`; `equation` is a SymPy-parsable string using the input
names from `ground_truth.json` (e.g. `-0.0443*g3**3`). The slice figures draw it as a dashed curve.

```python
from evaluation.results_io import upsert_equation

upsert_equation("law1_gauge1loop_SM", "beta3", 0.05, 700, 0, "-0.0443*g3**3")
```

### Model interface and registry

```python
class Regressor(Protocol):
    name: str
    def fit(self, X_train, y_train, X_val, y_val) -> "Regressor": ...
    def predict(self, X) -> np.ndarray: ...
```

Models are created per target through `models.base.register(name, factory)`. The factory is called as
`factory(seed=..., law=..., target=..., input_names=[...], data_dir=...)`. A wrapper may set
`equation_` (written to `gp_equations.csv`) and `recovered_` (written to the `recovered` column).
The real GP plug-in is `models/gp_plugin.py` (Group 3). It is run with

```bash
python -m experiments.run_grid --laws all --plugin models.gp_plugin --models GP
```

## Changes from the Stage 1–2 draft

The draft generated its own data (newton, hooke, gravity, pendulum, projectile). This version uses
Group 1's datasets instead, which changed:

* the dataset reader (`data/generator.py` removed; `evaluation/data_io.py` added);
* split names: `test_interp` → `test`, `test_extrap` → `extrap` (Group 1's names);
* the results CSV: new `target` and `mse` columns; the GP equations CSV: new `target` column;
* training sizes: subsets of Group 1's fixed training split (n = 25, 50, 100, full) instead of separately generated datasets;
* figures are per target and the interpolation-vs-extrapolation figure is a dot plot of all 18 targets.

## Assumptions

* Metrics are computed against `*_true` (Group 1: "use only to evaluate").
* error (%) uses the population standard deviation of `*_true` on the full training split.
* Decision tree ties go to the smaller depth; the MLP loss is MSE on standardized targets.
* Summary std is the sample std over seeds (ddof = 1).
* Error axes are logarithmic; errors below 0.001% (exact fits at 0% noise) are drawn at the bottom edge.

## Changes made during the Group 3 review

* All code comments and docstrings are now in English (what each part does and why). `docs/ARIF_GUIDE_BN.md` stays in Bangla as a study guide.
* Figure colours: the palette no longer uses blue. LR amber, DT brick red, MLP green, GP purple-magenta, checked with a colour-vision-deficiency validator in both styles. The training range is shaded warm beige.
* `models/gp_plugin_example.py`: the numerical recovery check measured its tolerance against the typical size of the true values (RMS). For 1/alpha (about 59) a slope 1% off still passed. It now uses the spread (standard deviation); a regression test covers it.
* The runner also writes `results/gp_recovery.csv` when a model provides `recovery_` (the GP plug-in does).

