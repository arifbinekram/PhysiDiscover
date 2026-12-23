# PhysiDiscover — Group 2: supervised baselines

Part of **PhysiDiscover**, a four-member team project for CSE445 (Machine Learning) at North South
University, Fall 2026. The project asks whether genetic programming (GP) can rediscover known
physical laws from data alone. This repository holds my part as the team's **Machine Learning
Lead**: the supervised baselines that GP is compared against, the experiments, and the results
tables and figures.

*Sk. Arif Bin Ekram — Group 2 (ML Lead)*

## What Group 2 does

- **Three baselines behind one interface** (`models/base.py`): Linear Regression on the raw inputs,
  a Decision Tree whose depth is chosen on the validation split, and an MLP in PyTorch
  (2 hidden layers × 64 units, ReLU, early stopping). Everything runs on a CPU.
- **One runner for every model**, so GP (Group 3) plugs in through the same registry and is trained
  and scored exactly like the baselines: same datasets, splits, seeds and training subsets.
- **The experiment grid**: 7 datasets (18 targets) × noise 0, 1, 5, 10 % on the full training split,
  plus training sizes n = 25, 50, 100 at 5 % noise, each with seeds 0–4: 245 runs. MAE, MSE and RMSE
  are measured against the noise-free values on the train, validation, test and extrapolation splits.
- **Results**: summary tables (CSV, Markdown, LaTeX), 22 figures in two styles, and findings computed
  from the results. GP rows appear in every table and figure automatically when they exist.
- **Quality**: 42 tests, a notebook walkthrough and a study guide in Bangla.

## Main findings

Noise 5 %, full training split, mean over 5 seeds; error = RMSE as a % of the target's spread.

- **Inside the training range the MLP is best**: lowest test RMSE on 13 of 18 targets. Median test
  error: LR 26 %, DT 7 %, MLP 3.7 %.
- **Outside it every model gets worse**: extrapolation RMSE is 2.9× (LR), 7.8× (DT) and 5.8× (MLP)
  the test RMSE, and the error grows in 53 of 54 target–model pairs.
- **A model extrapolates well only where its form matches the law**: on the straight-line law 2 the
  median extrapolation error is LR 5 %, MLP 13 %, DT 48 %; on the nonlinear laws it is LR 93 %,
  DT 85 %, MLP 33 %. That is the gap GP is meant to close, by finding the formula itself.
- **More data from the same range does not fix extrapolation**: going from n = 25 to the full
  training split cuts the MLP's test RMSE 3.0× but its extrapolation RMSE only 2.0×.

All findings: [`results/FINDINGS.md`](results/FINDINGS.md). Full numbers:
[`results/tables/summary.md`](results/tables/summary.md). Both groups write to the same results
file, so these shared files also contain Group 3's GP rows.

## Contents

| Path | What it is |
|---|---|
| `models/` | `base.py` (interface and registry), `baselines.py` (LR, DT, the runner and its command line), `mlp.py`, `gp_plugin_example.py` (template for plugging in GP) |
| `evaluation/` | reading and checking Group 1's data, metrics, the results files, summary tables and findings |
| `experiments/` | `update1.py` (Project Update 1 demo), `run_grid.py` (the full grid) |
| `viz/` | `plots.py` (figure functions), `make_plots.py` (every table, figure and the findings) |
| `tests/` | 42 tests; 5 of them need Group 1's data and are skipped without it |
| `results/` | `results.csv` and the tables, figures and findings made from it |
| `gui/`, `Run_Tests.bat` | the one-click test window (see below) |
| `PhysiDiscover_Group2.ipynb` | notebook walkthrough of this part |
| `README_Group2.md` | detailed documentation, including the team's data and results contracts |
| `docs/ARIF_GUIDE_BN.md` | study guide in Bangla |

## Running it

This part works on Group 1's datasets (`data/`: 28 CSV files and `ground_truth.json`), which are
in the team's combined project rather than here.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # on Linux, first: pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest -q                          # here 5 tests are skipped (they need Group 1's data); 1 more without LaTeX
```

Inside the combined project, with `data/` present:

```bash
python -m experiments.update1 --style dark   # quick demo: all datasets, 5 % noise, seed 0
python -m experiments.run_grid --laws all    # the full grid (245 runs)
python -m viz.make_plots --style paper       # tables, figures and results/FINDINGS.md
```

## Test window

`python -m gui.app` (or double-click `Run_Tests.bat` on Windows) opens a window with one button,
**Run all tests**, that runs every group's automated checks and shows each group's result: Group 1's
physics checks, Group 2's tests and Group 3's GP tests. In this repository on its own, Groups 1 and 3
show SKIPPED, because their files are in the combined project. `python -m gui.runner` runs the same
checks in a terminal. Details: [`gui/README.md`](gui/README.md).

![The test window after a full run of the combined project](gui/screenshot.png)

## Team

| Group | Part |
|---|---|
| Group 1 | physics and datasets: five laws, seven datasets, four noise levels |
| **Group 2 (this repository)** | supervised baselines, experiments, tables and figures |
| Group 3 (Technical Lead) | genetic programming, written from scratch |
| Groups 4–6 | GP results, the GP-versus-baseline comparison and statistical tests |
