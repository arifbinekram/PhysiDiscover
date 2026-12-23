"""
laws.py — The five laws studied in PhysiDiscover.

WHAT THIS FILE DOES
-------------------
It lists the five equations ("laws") that our models will try to learn.
For each law it records:
    * inputs     : the columns a model is allowed to see
    * targets    : the columns a model must predict
    * f          : a Python function that computes the true targets from inputs
    * train_box  : the range of each input used for training
    * full_box   : a wider range; the extra part is used to test extrapolation
    * equations  : the true equation written as text (used later to check
                   whether GP recovered the right equation)
    * kind       : "sampled" (random points) or "grid" (evenly spaced points)

| # | Law                                | Inputs          | Targets              |
|---|------------------------------------|-----------------|----------------------|
| 1 | One-loop gauge beta functions      | g1, g2, g3      | beta1..3             |
| 2 | One-loop running (trajectory)      | t               | alpha_inv1..3        |
| 3 | Two-loop gauge beta functions      | g1, g2, g3      | beta1..3             |
| 4 | Top-quark Yukawa beta function     | yt, g1, g2, g3  | beta_yt              |
| 5 | Lotka–Volterra predator–prey       | x, y            | dxdt, dydt           |

Laws 1 and 2 are made for both the SM and the MSSM, because the unification
question (RQ4) compares the two. Laws 3 and 4 use the SM. Law 5 is a biology
equation: a "control experiment" that tests whether our GP method also works
outside particle physics.
"""

import numpy as np
from fractions import Fraction     # turns 4.1 into "41/10" for readable equations

from rge import (MODELS, beta_one_loop, beta_two_loop, beta_top_yukawa,
                 alpha_inv_one_loop, alpha_inv_at_MZ, mu_to_t)

# Largest energy we study: 1e17 GeV, which is t ≈ 34.5
T_MAX = float(mu_to_t(1e17))

# Lotka–Volterra parameters (classic textbook values):
#   alpha: prey birth rate        beta : rate predators eat prey
#   delta: predator growth rate from eating   gamma: predator death rate
LV = {"alpha": 1.1, "beta": 0.4, "delta": 0.1, "gamma": 0.4}


def _frac(x):
    """Write a number as a simple fraction string, e.g. 4.1 -> '41/10'."""
    return str(Fraction(x).limit_denominator(100))


# ---------------------------------------------------------------------------
# 1. True equations written as text
#    The text uses Python/SymPy syntax (** means "to the power of"), so SymPy
#    can turn it back into a real formula. test_rge.py checks that every text
#    equation gives exactly the same numbers as the code.
# ---------------------------------------------------------------------------
def _gauge_1loop_eqs(model):
    """Law 1: beta_i = (b_i)/(16 pi^2) * g_i^3, for i = 1, 2, 3."""
    b = MODELS[model]["b"]
    return {f"beta{i+1}": f"({_frac(b[i])})/(16*pi**2) * g{i+1}**3" for i in range(3)}


def _traj_eqs(model):
    """Law 2: 1/alpha_i(t) = 1/alpha_i(M_Z) - b_i/(2 pi) * t."""
    a0 = alpha_inv_at_MZ()
    b = MODELS[model]["b"]
    return {f"alpha_inv{i+1}": f"{a0[i]:.6f} - ({_frac(b[i])})/(2*pi) * t" for i in range(3)}


def _gauge_2loop_eqs(model):
    """Law 3: beta_i = g_i^3/(16 pi^2) * (b_i + sum_j B_ij g_j^2 / (16 pi^2))."""
    b = MODELS[model]["b"]
    B = MODELS[model]["B"]
    out = {}
    for i in range(3):
        cross = " + ".join(f"({_frac(B[i, j])})*g{j+1}**2" for j in range(3))
        out[f"beta{i+1}"] = (f"g{i+1}**3/(16*pi**2) * (({_frac(b[i])}) + "
                             f"({cross})/(16*pi**2))")
    return out


# Law 4 and Law 5 equations
YUKAWA_EQ = {"beta_yt": "yt/(16*pi**2) * (9/2*yt**2 - 8*g3**2 - 9/4*g2**2 - 17/20*g1**2)"}

LV_EQS = {
    "dxdt": f"{LV['alpha']}*x - {LV['beta']}*x*y",    # prey: grow, minus being eaten
    "dydt": f"{LV['delta']}*x*y - {LV['gamma']}*y",   # predators: grow by eating, minus dying
}


# ---------------------------------------------------------------------------
# 2. Target functions: X (n rows, n_inputs columns) -> Y (n rows, n_targets columns)
# ---------------------------------------------------------------------------
def _lv(X):
    """Law 5: compute (dx/dt, dy/dt) for each row (x, y) of X."""
    x, y = X[:, 0], X[:, 1]
    return np.stack([LV["alpha"] * x - LV["beta"] * x * y,
                     LV["delta"] * x * y - LV["gamma"] * y], axis=1)


def _yukawa(X):
    """Law 4: columns of X are (yt, g1, g2, g3)."""
    return beta_top_yukawa(X[:, 0], X[:, 1:4])[:, None]   # [:, None] -> one column


# ---------------------------------------------------------------------------
# 3. Input ranges
#    The couplings g1, g2, g3 stay between about 0.3 and 1.3 from M_Z up to
#    1e17 GeV. We TRAIN on [0.3, 1.1] and keep (1.1, 1.3] for EXTRAPOLATION.
# ---------------------------------------------------------------------------
G_TRAIN = (0.3, 1.1)
G_FULL = (0.3, 1.3)

# ---------------------------------------------------------------------------
# 4. The registry: one entry per dataset.
#    "lambda X: ..." is a short, unnamed function.
# ---------------------------------------------------------------------------
LAWS = {
    "law1_gauge1loop_SM": dict(
        title="One-loop gauge beta functions (SM)",
        inputs=["g1", "g2", "g3"], targets=["beta1", "beta2", "beta3"],
        f=lambda X: beta_one_loop(X, "SM"),
        train_box=[G_TRAIN] * 3, full_box=[G_FULL] * 3,
        equations=_gauge_1loop_eqs("SM"), kind="sampled"),
    "law1_gauge1loop_MSSM": dict(
        title="One-loop gauge beta functions (MSSM)",
        inputs=["g1", "g2", "g3"], targets=["beta1", "beta2", "beta3"],
        f=lambda X: beta_one_loop(X, "MSSM"),
        train_box=[G_TRAIN] * 3, full_box=[G_FULL] * 3,
        equations=_gauge_1loop_eqs("MSSM"), kind="sampled"),
    # Law 2: train on energies up to 80% of T_MAX (about 1e14 GeV),
    # extrapolate to higher energies (up to 1e17 GeV).
    "law2_trajectory_SM": dict(
        title="One-loop running 1/alpha(t) (SM)",
        inputs=["t"], targets=["alpha_inv1", "alpha_inv2", "alpha_inv3"],
        f=lambda X: alpha_inv_one_loop(X[:, 0], "SM"),
        train_box=[(0.0, 0.8 * T_MAX)], full_box=[(0.0, T_MAX)],
        equations=_traj_eqs("SM"), kind="grid"),
    "law2_trajectory_MSSM": dict(
        title="One-loop running 1/alpha(t) (MSSM)",
        inputs=["t"], targets=["alpha_inv1", "alpha_inv2", "alpha_inv3"],
        f=lambda X: alpha_inv_one_loop(X[:, 0], "MSSM"),
        train_box=[(0.0, 0.8 * T_MAX)], full_box=[(0.0, T_MAX)],
        equations=_traj_eqs("MSSM"), kind="grid"),
    "law3_gauge2loop_SM": dict(
        title="Two-loop gauge beta functions (SM)",
        inputs=["g1", "g2", "g3"], targets=["beta1", "beta2", "beta3"],
        f=lambda X: beta_two_loop(X, "SM"),
        train_box=[G_TRAIN] * 3, full_box=[G_FULL] * 3,
        equations=_gauge_2loop_eqs("SM"), kind="sampled"),
    # Law 4: y_t is about 0.97 at M_Z and ~0.43 at 1e17 GeV.
    "law4_topyukawa_SM": dict(
        title="Top-quark Yukawa beta function (SM)",
        inputs=["yt", "g1", "g2", "g3"], targets=["beta_yt"],
        f=_yukawa,
        train_box=[(0.4, 1.0)] + [G_TRAIN] * 3,
        full_box=[(0.4, 1.2)] + [G_FULL] * 3,
        equations=YUKAWA_EQ, kind="sampled"),
    # Law 5: ranges chosen to cover the real predator–prey cycles
    # (x goes up to ~16 and y up to ~7 for typical starting values).
    "law5_lotkavolterra": dict(
        title="Lotka–Volterra predator–prey (biology control)",
        inputs=["x", "y"], targets=["dxdt", "dydt"],
        f=_lv,
        train_box=[(0.5, 12.0), (0.5, 5.5)], full_box=[(0.5, 17.0), (0.5, 7.5)],
        equations=LV_EQS, kind="sampled"),
}
