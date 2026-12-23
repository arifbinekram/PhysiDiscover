# PhysiDiscover: can genetic programming rediscover physical laws?

A four-member team project for CSE445 (Machine Learning) at North South University, Fall 2026.
The team generates data from five known laws, hides the formulas from the models, and asks whether
genetic programming (GP) can find the formulas again from the data alone. GP is compared with three
supervised baselines: Linear Regression, a Decision Tree and an MLP.

The five laws: the one-loop and two-loop running of the gauge couplings in the Standard Model and
the MSSM, the top-quark Yukawa coupling, and Lotka–Volterra predator–prey as a control outside
physics. They give seven datasets with 18 targets, each at 0, 1, 5 and 10 % noise, with a test
split inside the training range and an extrapolation split outside it.

Repository owner: Sk. Arif Bin Ekram, Group 2 (Machine Learning Lead).

## Results at a glance

Noise 5 %, full training split, mean over 5 seeds; error = RMSE as a % of the target's spread.

- **Inside the training range the MLP is the best baseline**: median test error MLP 3.7 %, DT 7 %, LR 26 %.
- **Outside it every baseline gets worse**: extrapolation RMSE is 2.9× (LR), 7.8× (DT) and 5.8× (MLP)
  the test RMSE.
- **GP extrapolates best**: it has the lowest extrapolation error on 15 of 18 targets. The three
  exceptions are 1/α targets of law 2, a straight line; there Linear Regression (which already has the
  right form) or the MLP is lower.
- **GP finds the true equation** (exactly the true terms) in 74 of 90 searches at 0 % noise, 70 of 90
  at 1 % and 5 %, and 60 of 90 at 10 %. Laws 1 and 5 are found in every search; law 3's small
  two-loop terms are never found (GP returns the one-loop law).
- **The difference is significant**: GP beats each baseline in all 24 paired Wilcoxon tests (Holm
  correction), and GP's law 1 equations reproduce MSSM unification near 2 × 10¹⁶ GeV at every noise level.

All findings: [`results/FINDINGS.md`](../results/FINDINGS.md). Review of the code and the GP results:
[`REVIEW_NOTES.md`](../REVIEW_NOTES.md).

## Who did what

| Group | Part | Main files |
|---|---|---|
| Group 1 | physics and datasets | `rge.py`, `laws.py`, `datasets.py`, `test_rge.py`, `data/`, `figures/`, `README.md`, `PhysiDiscover_Group1.ipynb` |
| Group 2 (Arif, ML Lead) | baselines (LR, DT, MLP), experiments, tables and figures, test window | `models/`, `evaluation/`, `experiments/`, `viz/`, `tests/`, `results/`, `gui/`, `README_Group2.md`, `PhysiDiscover_Group2.ipynb` |
| Group 3 (Technical Lead) | genetic programming, written from scratch, and its analysis | `models/gp_engine.py`, `models/gp_plugin.py`, `evaluation/recovery.py`, `viz/gp_figures.py`, `tests/test_gp_plugin.py`, `README_Group3.md`, `PhysiDiscover_Group3.ipynb` … `PhysiDiscover_Group6.ipynb` |

The whole project in one notebook: `PhysiDiscover_Complete.ipynb` (HTML copies of every notebook are in
`html/`). Also here: `PhysiDiscover_Presentation.pptx` and `PhysiDiscover_Project_Note.docx`.

## How to run

Full guide, for Google Colab or your own computer: [`HOW_TO_RUN.md`](../HOW_TO_RUN.md). In short:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # on Linux, first: pip install torch --index-url https://download.pytorch.org/whl/cpu
python test_rge.py                 # Group 1: 9 physics checks
pytest -q                          # Groups 2 and 3: 51 tests
```

### One-click test window

`python -m gui.app` (or double-click `Run_Tests.bat` on Windows) opens a window with one button that
runs every automated check: Group 1's physics checks, Group 2's tests and Group 3's GP tests, with a
result for each group and the full log. Details: [`gui/README.md`](../gui/README.md).

![The test window after all checks passed](../gui/screenshot.png)
