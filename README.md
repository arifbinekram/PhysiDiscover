# PhysiDiscover — Group 1: Physics Foundation & Data Generation

## Files
| File | What it is |
|---|---|
| `PhysiDiscover_Group1.ipynb` | Main notebook. Open in Google Colab, run top to bottom. |
| `rge.py` | Physics: gauge-coupling RGEs (1- and 2-loop, SM and MSSM), top Yukawa. |
| `laws.py` | The five laws: inputs, targets, true equations, training/extrapolation ranges. |
| `datasets.py` | Generates all datasets. |
| `test_rge.py` | 9 correctness checks (`python test_rge.py`). |
| `data/` | 28 CSV datasets + `ground_truth.json`. |
| `figures/` | Reference plots. |

Every file is commented line by line in plain language.

## The five laws
1. One-loop gauge beta functions (SM, MSSM): g1,g2,g3 -> beta1..3
2. One-loop running trajectory (SM, MSSM): t -> alpha_inv1..3
3. Two-loop gauge beta functions (SM): g1,g2,g3 -> beta1..3
4. Top-quark Yukawa beta function (SM): yt,g1,g2,g3 -> beta_yt
5. Lotka-Volterra predator-prey (biology control): x,y -> dxdt, dydt

## Dataset format
File: `data/{law}_noise{NN}.csv`, noise NN = 00, 01, 05, 10 (%).
* input columns: exact
* target columns: noisy, use to TRAIN
* `*_true` columns: noise-free, use only to EVALUATE
* `split`: train (70%), val (15%), test (15%) inside the training range; extrap = outside it

For each law, all four noise files share the same inputs and the same split; only the noise differs.

**Rule:** fit on train, tune on val, report on test and extrap. Every model uses the same split.

## Simplifications (state in the report)
Two-loop Yukawa terms ignored; MSSM superpartners at M_Z; no GUT-threshold corrections;
top-Yukawa equation keeps only the top quark.
