"""
test_rge.py — Correctness checks for the physics code and the datasets.

WHY THIS FILE EXISTS
--------------------
If the data is wrong, every result in the project is wrong. So before using
the data we check it against things we already know are true. Each check
prints a result and uses "assert": if a check fails, the program stops with
an error and tells us which check failed.

Run it with:  python test_rge.py      (or  %run test_rge.py  in Colab)
"""
import numpy as np
from rge import (alpha_inv_at_MZ, alpha_inv_one_loop, run_numerically,
                 beta_one_loop, g_to_alpha, crossing_points, mu_to_t, run_yukawa)
from laws import LAWS, LV
from datasets import make_dataset, NOISE_LEVELS

t = np.linspace(0, float(mu_to_t(1e17)), 400)    # 400 energies from M_Z to 1e17 GeV

# ---------------------------------------------------------------------------
# Check 1: starting values at M_Z match the known numbers (~59.0, ~29.6, ~8.5)
# ---------------------------------------------------------------------------
a0 = alpha_inv_at_MZ()
print("1. 1/alpha at M_Z:", np.round(a0, 3))
assert np.allclose(a0, [59.02, 29.58, 8.48], atol=0.05)

# ---------------------------------------------------------------------------
# Check 2: two independent methods agree.
#   (a) exact one-loop formula   (b) step-by-step numerical solution
#   If they agree to ~1e-8, both are almost certainly correct.
# ---------------------------------------------------------------------------
for model in ["SM", "MSSM"]:
    exact = alpha_inv_one_loop(t, model)
    num = 1 / g_to_alpha(run_numerically(t, model, loops=1))
    err = np.max(np.abs(num - exact))
    print(f"2. {model}: max |numerical - exact| in 1/alpha = {err:.2e}")
    assert err < 1e-6

# ---------------------------------------------------------------------------
# Check 3: the beta function really is the rate of change of g.
#   We estimate dg/dt from the solution with finite differences
#   ((g(t+h) - g(t-h)) / 2h) and compare with beta_one_loop.
# ---------------------------------------------------------------------------
g = run_numerically(t, "SM", loops=1)
fd = np.gradient(g, t, axis=0, edge_order=2)
inner = slice(5, -5)                 # skip the edges, where finite differences are less accurate
rel = np.max(np.abs(fd[inner] - beta_one_loop(g[inner])) / np.abs(beta_one_loop(g[inner])))
print(f"3. beta vs numerical derivative: max relative error = {rel:.2e}")
assert rel < 1e-3

# ---------------------------------------------------------------------------
# Check 4: the two-loop effect is a small correction (well below 5 units of 1/alpha)
# ---------------------------------------------------------------------------
g1l = run_numerically(t, "SM", loops=1)
g2l = run_numerically(t, "SM", loops=2)
d = np.max(np.abs(1 / g_to_alpha(g2l) - 1 / g_to_alpha(g1l)))
print(f"4. SM: largest two-loop shift in 1/alpha = {d:.3f}")
assert 0.1 < d < 5

# ---------------------------------------------------------------------------
# Check 5: famous textbook result.
#   MSSM: the three couplings meet near 2e16 GeV with 1/alpha ≈ 24.
#   SM  : the three meeting points are spread out (no unification).
# ---------------------------------------------------------------------------
print("5. Where the couplings meet (one loop):")
for model in ["SM", "MSSM"]:
    for k, v in crossing_points(model).items():
        print(f"   {model:4s} {k}: mu = {v['mu_GeV']:.2e} GeV, 1/alpha = {v['alpha_inv']:.2f}")
mssm = crossing_points("MSSM")["alpha1=alpha2"]
assert 1e16 < mssm["mu_GeV"] < 3e16 and 23 < mssm["alpha_inv"] < 26
sm = [v["mu_GeV"] for v in crossing_points("SM").values()]
assert max(sm) / min(sm) > 100       # SM meeting points differ by more than 100x

# ---------------------------------------------------------------------------
# Check 6: the top Yukawa coupling decreases with energy and stays sensible
#   (known behaviour: ~0.97 at M_Z down to roughly 0.4-0.5 at very high energy)
# ---------------------------------------------------------------------------
yt = run_yukawa(t)[:, 3]
print(f"6. top Yukawa: y_t(M_Z) = {yt[0]:.3f} -> y_t(1e17 GeV) = {yt[-1]:.3f}")
assert np.all(np.diff(yt) < 0) and 0.3 < yt[-1] < 0.7

# ---------------------------------------------------------------------------
# Check 7: Lotka–Volterra has a known equilibrium (x, y) = (gamma/delta, alpha/beta)
#   where both populations stop changing: dx/dt = dy/dt = 0.
# ---------------------------------------------------------------------------
fp = np.array([[LV["gamma"] / LV["delta"], LV["alpha"] / LV["beta"]]])
assert np.allclose(LAWS["law5_lotkavolterra"]["f"](fp), 0)
print("7. Lotka–Volterra equilibrium point: ok")

# ---------------------------------------------------------------------------
# Check 8: every true equation stored as TEXT gives the same numbers as the CODE.
#   This matters because GP's recovered equations will be compared with the text.
# ---------------------------------------------------------------------------
import sympy as sp
rng = np.random.default_rng(1)
for name, law in LAWS.items():
    lo = np.array([b[0] for b in law["full_box"]])
    hi = np.array([b[1] for b in law["full_box"]])
    X = lo + (hi - lo) * rng.uniform(size=(50, len(lo)))
    Y = law["f"](X)
    syms = sp.symbols(law["inputs"])
    for j, tgt in enumerate(law["targets"]):
        fn = sp.lambdify(syms, sp.sympify(law["equations"][tgt]), "numpy")
        y_text = fn(*[X[:, k] for k in range(len(syms))])
        assert np.allclose(y_text, Y[:, j], rtol=1e-6, atol=1e-12), (name, tgt)
print("8. Text equations match the code for all laws: ok")

# ---------------------------------------------------------------------------
# Check 9: the splits are correct.
#   - extrap rows are exactly the rows outside the training range
#   - all four labels exist
#   - every noise level of a law has the SAME inputs and SAME split
#   - noise size is about right (5% noise -> relative error std ≈ 0.05)
# ---------------------------------------------------------------------------
for name, law in LAWS.items():
    dfs = [make_dataset(name, noise=s, seed=3) for s in NOISE_LEVELS]
    df = dfs[0]
    X = df[law["inputs"]].to_numpy()
    lo = np.array([b[0] for b in law["train_box"]])
    hi = np.array([b[1] for b in law["train_box"]])
    out = np.any((X < lo) | (X > hi), axis=1)
    assert np.all(out == (df["split"] == "extrap").to_numpy()), name
    assert set(df["split"]) == {"train", "val", "test", "extrap"}
    for other in dfs[1:]:
        assert np.array_equal(other[law["inputs"]].to_numpy(), X), name
        assert (other["split"] == df["split"]).all(), name
    tgt = law["targets"][0]
    rel_err = dfs[2][tgt] / dfs[2][f"{tgt}_true"] - 1     # dfs[2] is the 5% file
    assert 0.04 < rel_err.std() < 0.06, (name, rel_err.std())
print("9. Splits correct, same inputs/split across noise levels, noise size correct: ok")

print("\nAll checks passed.")
