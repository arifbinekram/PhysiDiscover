# How to run PhysiDiscover (Group 1 + Group 2)

Can genetic programming (GP) rediscover known physical equations from data alone? The team generates
data from known laws, hides the formulas, and compares GP with supervised baselines.

| Part | Who | Files |
|---|---|---|
| Group 1: physics and datasets | Physics/data member | `PhysiDiscover_Group1.ipynb`, `rge.py`, `laws.py`, `datasets.py`, `test_rge.py`, `data/`, `figures/`, `README.md` |
| Group 2: baseline models (LR, DT, MLP) | Arif (ML Lead) | `PhysiDiscover_Group2.ipynb`, `models/`, `evaluation/`, `experiments/`, `viz/`, `tests/`, `results/`, `docs/`, `README_Group2.md` |
| Group 3: genetic programming | Technical Lead | `PhysiDiscover_Group3.ipynb` … `PhysiDiscover_Group6.ipynb`, `PhysiDiscover_Complete.ipynb`, `models/gp_engine.py`, `models/gp_plugin.py`, `evaluation/recovery.py`, `viz/gp_figures.py`, `tests/test_gp_plugin.py`, `README_Group3.md` |

Group 1's code and data are exactly as Group 1 delivered them (same names, same bytes). The only Group 1 change is the colours of its five reference figures (the notebook's plotting cells now use the project palette, which has no blue); regenerating them reproduces the data byte for byte. Groups 2 and 3 add their own files next to Group 1's and never write into `data/`.

The five laws (seven datasets, 18 targets): one-loop gauge β functions (SM, MSSM), one-loop running of
1/α (SM, MSSM), two-loop gauge β functions (SM), the top-quark Yukawa β function (SM), and
Lotka–Volterra predator–prey (a biology control). Each dataset comes at 0%, 1%, 5% and 10% noise with
`train`/`val`/`test` splits inside the training range and an `extrap` split outside it.

## How to run

### Option A: Google Colab (nothing to install)

1. Open <https://colab.research.google.com> → **Upload** → choose `PhysiDiscover_Group2.ipynb` from this folder.
2. Run the first code cell. When it asks, upload `PhysiDiscover_Project.zip` (this whole project zipped).
3. **Runtime → Run all.** The notebook shows the datasets, runs the baselines on one dataset, builds every
   table and figure from the shipped results, and runs the tests. To retrain, set `MODE = "quick"`
   (about 2 minutes) or `MODE = "full"` (about 13 minutes) in Section 3.

Group 1's notebook (`PhysiDiscover_Group1.ipynb`) runs the same way on its own: open it in Colab and run all.

### Option B: your own computer (Windows or Linux)

Needs Python 3.10 or newer. In a terminal, inside this folder:

```bash
# 1. a virtual environment (on Windows this can take 1-2 minutes; do not press Ctrl+C)
#    Windows (PowerShell):
python -m venv .venv
.venv\Scripts\Activate.ps1
#    Linux / macOS:
python3 -m venv .venv
source .venv/bin/activate

# 2. libraries (CPU-only PyTorch first; on Windows, if the torch line fails, the next line installs it anyway)
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Group 1: physics checks (reads only; changes no file)
python test_rge.py

# 4. Group 2: tests, a quick demo, and the final tables and figures
pytest -q
python -m experiments.update1 --style dark
python -m viz.make_plots --style paper
python -m viz.make_plots --style dark

# 5. Group 3: GP (optional; the GP results are already included)
python -m models.baselines --law law4_topyukawa_SM --noise 0.05 --plugin models.gp_plugin --models GP   # one dataset, ~10 s
python -m experiments.run_grid --laws all --plugin models.gp_plugin --models GP                        # full GP grid, ~1 h on 1 core
```

On an older laptop each command in step 4 takes about 2–3 minutes (seconds on a fast CPU).

The results of every experiment are already included, so retraining is optional:
`python -m experiments.run_grid --quick` (28 runs: about 2 minutes on a 2-core cloud CPU, about 15 minutes on an
older laptop) or `python -m experiments.run_grid --laws all` (245 runs: 13 minutes on a 2-core cloud CPU, about
1.5 hours on an older laptop; the total time is printed at the end).

To open the notebooks locally: `pip install notebook`, then `jupyter notebook`.

### What you should see

* `python test_rge.py` ends with `All checks passed.`
* `pytest -q` ends with `51 passed`, or `50 passed, 1 skipped` on a computer without LaTeX (the skipped test only
  compiles the LaTeX table).
* `update1` and `run_grid` retrain and overwrite their rows in `results/results.csv`. LR and DT reproduce the shipped
  numbers exactly; MLP can differ a little because the PyTorch version and the CPU differ (outside the training range
  sometimes by as much as between two seeds). To get the shipped numbers back, extract the zip again.
* `results/FINDINGS.md`: the main findings in a few lines.
* `results/tables/summary.md`: every number (mean ± std over 5 seeds).
* `results/figures/paper/` (white, for the report) and `results/figures/dark/`:
  `interp_vs_extrap.png` is the one-picture summary; `extrap_slice_*.png` shows each law and the models
  outside the training range.

## Folder layout

```
PhysiDiscover/
  HOW_TO_RUN.md              this file (Group 2)
  requirements.txt           libraries for both parts
  PhysiDiscover_Group1.ipynb, rge.py, laws.py, datasets.py, test_rge.py, README.md   (Group 1, unchanged)
  data/                      28 dataset CSVs + ground_truth.json (Group 1)
  figures/                   Group 1's reference figures
  PhysiDiscover_Group2.ipynb, README_Group2.md                                              (Group 2)
  PhysiDiscover_Group3.ipynb … Group6.ipynb, PhysiDiscover_Complete.ipynb, README_Group3.md, REVIEW_NOTES.md                          (Group 3)
  models/ evaluation/ experiments/ viz/ tests/   Group 2 code
  results/                   Group 2 results: results.csv, tables/, figures/, FINDINGS.md, update1/
  docs/ARIF_GUIDE_BN.md      Group 2 study guide (Bangla)
```

## Common problems

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'models'` (or `'evaluation'`) | Run the command from this folder (the one with `data/` and `models/`), e.g. `cd PhysiDiscover` first. |
| `ModuleNotFoundError: No module named 'scipy'` / `'torch'` | Activate the virtual environment and run the `pip install` lines again. |
| `Could not find a version that satisfies the requirement flit_core` (or `inconsistent Name`) while installing torch | pip is too old for the PyTorch index. Run `python -m pip install --upgrade pip` and try again. On Windows you can also skip the torch line: `pip install -r requirements.txt` installs torch from PyPI, which on Windows is already the CPU build. |
| `python -m venv .venv` seems stuck | On Windows it can take 1–2 minutes (antivirus scans the new files). Wait. If you pressed Ctrl+C, delete the `.venv` folder and run the command again. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then activate again. |
| `PermissionError: ... results.csv` | Close `results.csv` in Excel and run the command again. |

## Notebooks (one per group, plus the whole project)

| Notebook | Content |
|---|---|
| `PhysiDiscover_Group1.ipynb` | Physics laws, data generation, splits (runs on its own) |
| `PhysiDiscover_Group2.ipynb` | Baselines: LR, DT, MLP |
| `PhysiDiscover_Group3.ipynb` | GP development: the algorithm, a live run, its tests |
| `PhysiDiscover_Group4.ipynb` | GP in the shared runner, full grid, equation recovery |
| `PhysiDiscover_Group5.ipynb` | GP vs baselines, noise and size, paired tests, unification (`python -m experiments.group5`) |
| `PhysiDiscover_Group6.ipynb` | Final checks, rebuilt tables and figures, headline results, submission list |
| `PhysiDiscover_Complete.ipynb` | All six groups in one notebook |

In Google Colab: upload the notebook, run the first code cell and upload `PhysiDiscover_Project.zip` when asked (Group 1's notebook needs no zip).

The `html/` folder has a read-only copy of every notebook with all outputs; it opens in any browser, no Python needed.

Also included: `PhysiDiscover_Presentation.pptx` (13-slide presentation) and `PhysiDiscover_Project_Note.docx` (4-page project note), both built from the results in `results/`.
