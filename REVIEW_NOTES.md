# Review of Group 2 (baselines) and what was added in Group 3

## 1. Review of the Group 2 work

**Verdict: correct and well built.** Group 2 can be used as delivered; only one small fix was needed.

What was checked, and how:

| Check | Result |
|---|---|
| Group 1 untouched | `rge.py`, `laws.py`, `datasets.py`, `test_rge.py` and all 28 CSV files + `ground_truth.json` are byte-identical to Group 1's delivery. |
| Group 1 physics checks | `python test_rge.py` → `All checks passed.` |
| Group 2 test suite | 42 / 42 passed. |
| Data leakage | Models are fitted on `train` only; DT depth and MLP early stopping use `val` only; `test` and `extrap` never reach `fit()` (a test records exactly what `fit()` receives). The MLP scalers are fitted on train rows only. |
| Metrics | Computed against the noise-free `*_true` columns on all four splits, as Group 1's contract requires. error (%) = RMSE / std(true train targets) × 100. |
| Reproducibility | LR and DT rows were recomputed: identical up to 1e-16. The quick demo (`experiments.update1`, all three baselines including the MLP) reproduced `results/update1/table.md` byte for byte. |
| Training-size subsets | Nested (25 ⊂ 50 ⊂ 100) and seeded; val/test/extrap stay the same for every n. |
| Results file | Upsert (never duplicates), atomic writes, fixed column order; covered by tests. |

**The one issue found (fixed):** the template's numerical recovery check
(`models/gp_plugin_example.py::equation_recovered`) measured its tolerance against the typical
size (RMS) of the true values. For 1/α (about 59, varying by only a few units) an equation whose
slope was 1% wrong still counted as "recovered". It now uses the spread (standard deviation).
A regression test (`tests/test_gp_plugin.py`) covers it. The real GP plug-in does not use this
check anyway: it grades term by term (`evaluation/recovery.py`).

**A design note (not a bug):** LR uses the raw inputs, with no polynomial features. That is a fair
"straight-line" baseline and the findings say so explicitly. It should be described in the
report this way, because a polynomial LR with the right degree would already contain the true
terms of the β functions.

## 2. Changes requested by the team

* **Comments:** every Python file (models, evaluation, experiments, viz, tests) and the Group 2
  notebook now have English comments and docstrings that say what each part does, what it is
  for, and why it is done that way. The Bangla study guide `docs/ARIF_GUIDE_BN.md` is unchanged.
* **Colours, no blue:** LR amber `#d48a00`, DT brick red `#b8332f`, MLP green `#1baf7a`,
  GP purple-magenta `#b13fbf` (paper); dark-style equivalents `#b88b00`, `#c23a35`, `#16a372`,
  `#b85fd0`. Every pair was checked with a colour-vision-deficiency validator (all pairs pass in
  both styles), and models are also told apart by markers and labels. The training range is
  shaded warm beige. Group 1's five reference figures were regenerated with the same palette.
  Its data and code are unchanged.

## 3. What Group 3 added

| File | Purpose |
|---|---|
| `models/gp_engine.py` | GP symbolic regression written from scratch (from our Group 3 work). |
| `models/gp_plugin.py` | Wraps GP in Group 2's `fit`/`predict` interface and registers it as `GP`. |
| `evaluation/recovery.py` | Grades GP's equation against the true law, term by term. |
| `evaluation/results_io.py` | New `results/gp_recovery.csv` (upsert, like the other files). |
| `viz/gp_figures.py` | Recovery map, equation table, GP findings (called by `make_plots`). |
| `tests/test_gp_plugin.py` | 9 tests: engine, grades, plug-in end to end, the template fix. |
| `PhysiDiscover_Group3.ipynb` … `PhysiDiscover_Group6.ipynb`, `PhysiDiscover_Complete.ipynb` | Live GP demo + all GP results + GP vs baselines + honest limits. |
| `README_Group3.md` | How GP works and how to run it. |

GP ran on **exactly** the baselines' grid: 7 datasets × noise {0, 1, 5, 10}% (full training split)
and n ∈ {25, 50, 100} at 5% noise, each with seeds 0–4 (245 runs, 630 GP searches). Every table and
figure now shows four models.

## 4. Headline GP results (from `results/FINDINGS.md`)

* **Outside the training range GP wins:** at 5% noise on the full training split, GP has the lowest
  extrapolation error on 15 of 18 targets. The 3 exceptions are 1/α targets of Law 2, a straight
  line where LR already has the right form (LR or MLP is lower there).
* **Equation recovery** (exactly the true terms, 90 searches per noise level): 74 at 0%, 70 at 1%,
  70 at 5%, 60 at 10% noise. Laws 1 and 5 are recovered in every search at every noise level.
* **Limits:** Law 3's two-loop terms (0.1–3.5% of the signal) are never recovered: GP returns the
  one-loop law (grade `main_terms`). Law 4 is recovered in 8 of 20 searches, because look-alike terms
  fit almost as well inside the narrow training range. With small training sets (n = 25–100), recovery
  drops to 35–49 of 90.

## 5. Groups 4–6 and the notebooks

* `experiments/group5.py` (run: `python -m experiments.group5`): paired Wilcoxon tests of GP vs each
  baseline with Holm correction (`results/group5/paired_tests.csv`; GP is significantly better in all
  24 tests), and the unification test (`results/group5/unification.csv`, `unification_*.png`): GP's
  Law 1 equations, integrated to 10¹⁹ GeV, reproduce MSSM unification near 2 × 10¹⁶ GeV at every
  noise level.
* One notebook per group (`PhysiDiscover_Group1.ipynb` … `Group6.ipynb`) and the whole project in
  `PhysiDiscover_Complete.ipynb`; all execute without errors.
