# PhysiDiscover — Group 3: Genetic Programming (Technical Lead)

Genetic programming (GP) for symbolic regression, written from scratch and plugged into Group 2's
runner, so GP is trained and scored exactly like LR, DT and MLP: same CSV files, same splits, same
seeds, same training subsets, same metrics against the noise-free `*_true` values.

## Files

| Path | What it is |
|---|---|
| `PhysiDiscover_Group3.ipynb` … `PhysiDiscover_Group6.ipynb`, `PhysiDiscover_Complete.ipynb` | Notebook: GP explained, a live GP run, the full GP results, GP vs baselines, limits. |
| `models/gp_engine.py` | The GP itself (`GPRegressor`): expression trees, evolution, coefficients, Pareto front, final choice. |
| `models/gp_plugin.py` | `GPModel`: wraps GP in the `fit`/`predict` interface and registers it as `GP`. |
| `evaluation/recovery.py` | `compare()`: grades GP's equation against the true law term by term. |
| `viz/gp_figures.py` | Recovery map, equation table and GP findings (run automatically by `viz.make_plots`). |
| `tests/test_gp_plugin.py` | 9 tests for the pieces above. |

## How GP works (short version)

1. **Representation.** An equation is a tree of `+ − × ÷`, inputs and constants, stored in prefix
   order (`["mul", "mul", "g3", "g3", "g3"]` = g3³).
2. **Start.** 1000 random trees (ramped half-and-half, depth 2–4).
3. **Fitness** (lower is better): `NMSE + λ·size`, λ = 1e-4. NMSE = MSE / variance of the targets
   (unit-free, so one λ suits every law); the size term prefers simpler equations.
4. **Coefficients by least squares.** The tree is split at its top-level `+`/`−` into terms and
   each term gets its best coefficient (multiple-regression GP). GP searches for the *shape*; the
   numbers such as −0.0443 are computed exactly.
5. **Evolution.** Tournament selection (size 5), crossover 80%, subtree mutation 10%, point mutation
   5%, elitism 2, size limit 31 nodes, depth limit 7, up to 150 generations with early stopping
   after 50 generations without improvement.
6. **Final choice on validation.** From the Pareto front (best equation of each size), take the
   simplest one that is not significantly worse on the validation rows than the best one (a paired,
   row-by-row comparison). Test and extrapolation rows are never used.

## Grading ("did GP find the law?")

Both equations are expanded into terms (coefficient × powers of the inputs) and compared.
Extra terms below 1% of the signal (noise leftovers) are ignored.

| Grade | Meaning |
|---|---|
| exact | exactly the true terms, every coefficient within 5% |
| structure | exactly the true terms, some coefficient more than 5% off |
| main_terms | all true terms with ≥ 5% of the signal, no wrong terms; a small true term is missing |
| fail | a wrong term, a missing big term, or a non-polynomial equation |

`recovered = True` in `results/results.csv` means grade exact or structure.

## Commands

```bash
# one dataset (all its targets), about 10 seconds
python -m models.baselines --law law4_topyukawa_SM --noise 0.05 --plugin models.gp_plugin --models GP
# the full GP grid: 245 runs (630 GP searches); about 30 minutes on two cores if split by dataset:
python -m experiments.run_grid --laws all --plugin models.gp_plugin --models GP
# tables, figures and findings for all four models
python -m viz.make_plots --style paper
pytest -q tests/test_gp_plugin.py
```

## Outputs

| File | Content |
|---|---|
| `results/results.csv` | GP rows (`model = GP`) next to the baselines; `recovered` = True/False. |
| `results/gp_equations.csv` | GP's equation for every run. |
| `results/gp_recovery.csv` | Grade, true equation, missing/extra terms, size, generations, seconds for every run. |
| `results/figures/{paper,dark}/gp_recovery_map.png` | Seeds (out of 5) that recovered each law, per setting. |
| `results/tables/gp_equations.md` | True law vs GP's equation at 5% noise (seed 0). |
| `results/FINDINGS.md` | Findings, including GP recovery and GP vs baselines. |
