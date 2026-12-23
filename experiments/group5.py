"""Group 5: experiments and the final comparison (statistics + the unification test).

WHAT THIS FILE ADDS
-------------------
Groups 2-4 produced the numbers (results/results.csv, results/gp_equations.csv). Group 5 asks
two questions those tables cannot answer by themselves:

E1  IS GP'S ADVANTAGE REAL OR LUCK?  (paired statistical tests)
    For every noise level and split, GP and each baseline are compared on the SAME cases
    (18 targets x 5 seeds = 90 pairs) with the Wilcoxon signed-rank test. It asks whether one
    model's error is *consistently* lower, without assuming the errors are normally distributed.
    Many tests are run at once (2 splits x 4 noise levels x 3 baselines = 24), so the p-values are
    corrected with the Holm method: otherwise some "significant" results would appear by chance.

E2  DO THE RECOVERED EQUATIONS REPRODUCE THE PHYSICS?  (the unification test)
    The Law 1 beta functions GP found are used like a physicist would use them: integrate the
    running of the three couplings from M_Z up to 10^19 GeV and see where the three 1/alpha
    lines cross. Truth: in the MSSM they meet near 2 x 10^16 GeV; in the SM they do not meet at
    one point. The MLP trained on the same data is integrated the same way, for comparison.
    This is a hard EXTRAPOLATION test: g3 starts at 1.22 at M_Z, outside the training range
    [0.3, 1.1], and the integration runs far beyond the data.

Run:  python -m experiments.group5        (about 1-2 minutes; writes results/group5/)
"""

import argparse  # command line
from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # arrays
import pandas as pd  # tables
import sympy as sp  # turns GP's equation strings into functions
from scipy.integrate import solve_ivp  # solves dg/dt = beta(g)
from scipy.stats import wilcoxon  # paired, distribution-free test

from evaluation.data_io import target_scales  # std of each target (to turn RMSE into error %)
from evaluation.results_io import PROJECT_ROOT, read_equations, read_results  # results files
from models.baselines import run_dataset  # to refit the MLP for the unification comparison
from rge import beta_one_loop, g_at_MZ, g_to_alpha, t_to_mu  # Group 1's physics (the truth)

OUT_DIR = PROJECT_ROOT / "results" / "group5"  # everything Group 5 writes goes here
BASELINES = ["LR", "DT", "MLP"]  # GP is compared with each of these
T_END = float(np.log(1e19 / 91.1876))  # t = ln(mu / M_Z) at 10^19 GeV (about 39.2)
ZERO = 1e-6  # errors (%) below this are round-off (e.g. 1e-13): treated as exactly 0, so two perfect models tie


# ---------------------------------------------------------------------------
# E1  Paired statistical tests
# ---------------------------------------------------------------------------
def holm(p_values) -> np.ndarray:
    """Holm-Bonferroni correction: sort the p-values, multiply the smallest by m, the next by
    m - 1, ..., keep the sequence non-decreasing and cap at 1. Controls the chance of even one
    false "significant" result across all m tests."""
    p = np.asarray(p_values, dtype=float)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, index in enumerate(np.argsort(p)):  # smallest p first
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def error_table(results: pd.DataFrame) -> pd.DataFrame:
    """Full-training-split rows with error (%) = 100 x RMSE / std of the target's true training values."""
    scales = target_scales()  # {(law, target): std}
    full = results[results["n"] == results.groupby("law")["n"].transform("max")].copy()  # full split only
    full["error"] = 100 * full["rmse"] / [scales[(law, target)] for law, target in zip(full["law"], full["target"])]
    return full


def paired_tests(results: pd.DataFrame) -> pd.DataFrame:
    """GP vs each baseline, per split (test, extrap) and noise level, on identical cases."""
    errors = error_table(results)
    errors = errors[errors["split"].isin(["test", "extrap"])]
    wide = errors.pivot_table(index=["split", "noise", "law", "target", "seed"], columns="model",
                              values="error").reset_index()  # one row per case, one column per model
    rows = []
    for (split, noise), cases in wide.groupby(["split", "noise"]):
        gp = np.where(cases["GP"] < ZERO, 0.0, cases["GP"])  # GP's errors on these cases
        for baseline in BASELINES:
            other = np.where(cases[baseline] < ZERO, 0.0, cases[baseline])  # baseline's errors, same cases
            diff = other - gp  # > 0 means GP was better on that case
            both = (gp > 0) & (other > 0)  # the ratio is only defined when neither error is exactly 0
            p = 1.0 if np.all(diff == 0) else float(wilcoxon(other, gp, zero_method="zsplit").pvalue)
            rows.append({"split": split, "noise": noise, "baseline": baseline, "pairs": len(cases),
                         "GP_better_share": float(np.mean(diff > 0) + 0.5 * np.mean(diff == 0)),  # ties count half
                         "median_ratio": float(np.median(other[both] / gp[both])) if both.any() else np.nan,
                         "p_value": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_value"])  # corrected for running all these tests together
    table["significant"] = table["p_holm"] < 0.05  # 5% level after correction
    return table


# ---------------------------------------------------------------------------
# E2  Unification from the recovered equations
# ---------------------------------------------------------------------------
def equations_to_beta(equations: list):
    """Three equation strings (beta1, beta2, beta3 in g1, g2, g3) -> one function g -> beta(g)."""
    symbols = sp.symbols("g1 g2 g3")
    names = {str(s): s for s in symbols}
    functions = [sp.lambdify(symbols, sp.sympify(e, locals=names), "numpy") for e in equations]
    return lambda g: np.array([float(f(*g)) for f in functions])  # g = (g1, g2, g3)


def model_to_beta(models: dict):
    """Three fitted models (e.g. the MLP for beta1, beta2, beta3) -> one function g -> beta(g)."""
    return lambda g: np.array([float(models[f"beta{i}"].predict(np.asarray(g, float)[None, :])[0]) for i in (1, 2, 3)])


def run_couplings(beta, t_grid: np.ndarray):
    """Integrate dg/dt = beta(g) from M_Z (t = 0) with the measured couplings as the start.
    Returns 1/alpha for the three forces at every t (rows = t), or None if the solution breaks
    down (a learned model can send a coupling to infinity or below zero)."""
    solution = solve_ivp(lambda t, g: beta(g), (0.0, float(t_grid[-1])), g_at_MZ(), t_eval=t_grid,
                         method="DOP853", rtol=1e-8, atol=1e-10)
    if not solution.success or solution.y.shape[1] != len(t_grid) or not np.all(np.isfinite(solution.y)):
        return None
    g = solution.y.T
    return None if np.any(g <= 0) else 1 / g_to_alpha(g)


def crossings(t_grid: np.ndarray, alpha_inv) -> dict:
    """Energy (GeV) where each pair of 1/alpha curves crosses (None = they do not cross by 10^19 GeV)."""
    out = {}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        d = alpha_inv[:, i] - alpha_inv[:, j]  # gap between curve i and curve j
        k = np.where((d[:-1] == 0) | (np.sign(d[:-1]) * np.sign(d[1:]) < 0))[0]  # sign change = crossing
        if len(k) == 0:
            out[f"mu_{i + 1}{j + 1}"] = np.nan
            continue
        k = k[0]
        w = 0.0 if d[k] == 0 else d[k] / (d[k] - d[k + 1])  # linear interpolation between grid points
        out[f"mu_{i + 1}{j + 1}"] = float(t_to_mu(t_grid[k] + w * (t_grid[k + 1] - t_grid[k])))
    return out


def summarize(t_grid, alpha_inv, truth) -> dict:
    """Crossing energies, how far apart they are (decades of energy), and the error vs the true running."""
    if alpha_inv is None:
        return {"solved": False}
    row = {"solved": True, **crossings(t_grid, alpha_inv)}
    mus = np.array([row["mu_12"], row["mu_13"], row["mu_23"]])
    row["spread_decades"] = float(np.log10(mus.max() / mus.min())) if np.all(np.isfinite(mus)) else np.nan
    row["max_error_alpha_inv"] = float(np.max(np.abs(alpha_inv - truth)))  # worst gap to the true curves
    return row


def unification_experiment(results_dir=PROJECT_ROOT / "results", mlp: bool = True):
    """Integrate the running with the true, GP's (every noise, every seed) and the MLP's (seed 0) beta functions."""
    equations = read_equations(Path(results_dir) / "gp_equations.csv")
    t_grid = np.linspace(0.0, T_END, 800)
    rows, curves = [], {}
    for model in ("SM", "MSSM"):
        law = f"law1_gauge1loop_{model}"
        truth = run_couplings(lambda g: beta_one_loop(np.asarray(g)[None, :], model).ravel(), t_grid)
        curves[(model, "truth", None, None)] = truth
        rows.append({"model": model, "method": "truth", "noise": np.nan, "seed": np.nan, **summarize(t_grid, truth, truth)})
        full = equations[(equations["law"] == law) & (equations["n"] == equations[equations["law"] == law]["n"].max())]
        for (noise, seed), part in full.groupby(["noise", "seed"]):
            eqs = part.set_index("target")["equation"]
            curve = run_couplings(equations_to_beta([eqs[f"beta{i}"] for i in (1, 2, 3)]), t_grid)
            curves[(model, "GP", noise, seed)] = curve
            rows.append({"model": model, "method": "GP", "noise": noise, "seed": seed, **summarize(t_grid, curve, truth)})
        if mlp:  # the MLP on the same data, seed 0, refitted here (nothing is written to results.csv)
            for noise in sorted(full["noise"].unique()):
                run = run_dataset(law, noise, None, 0, model_names=["MLP"], save=False)
                curve = run_couplings(model_to_beta({t: run.models[(t, "MLP")] for t in ("beta1", "beta2", "beta3")}), t_grid)
                curves[(model, "MLP", noise, 0)] = curve
                rows.append({"model": model, "method": "MLP", "noise": noise, "seed": 0, **summarize(t_grid, curve, truth)})
    return pd.DataFrame(rows), t_grid, curves


def plot_unification(path, t_grid, curves, noise: float = 0.05, style: str = "paper"):
    """1/alpha vs energy: truth (solid), GP seed 0 (dashed), MLP (dotted); SM left, MSSM right."""
    import matplotlib.pyplot as plt
    from viz.plots import save_figure, style_context

    colours = ["#d48a00", "#b8332f", "#1baf7a"] if style == "paper" else ["#b88b00", "#c23a35", "#16a372"]  # no blue
    mu = np.log10(t_to_mu(t_grid))  # x-axis: log10 of the energy in GeV
    with style_context(style) as c:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        fig.subplots_adjust(top=0.74, bottom=0.14, left=0.07, right=0.98, wspace=0.06)
        for ax, model in zip(axes, ("SM", "MSSM")):
            for name, ls, lw in (("truth", "-", 2.6), ("GP", "--", 1.6), ("MLP", ":", 1.6)):
                key = (model, name, None, None) if name == "truth" else (model, name, noise, 0)
                curve = curves.get(key)
                if curve is None:
                    continue
                for i in range(3):
                    ax.plot(mu, curve[:, i], ls, lw=lw, color=colours[i], alpha=0.45 if name == "truth" else 1.0)
            ax.set_title(f"{model}", loc="left", fontweight="bold")
            ax.set_xlabel("energy, log10(μ / GeV)")
            ax.set_ylim(0, 70)
        axes[0].set_ylabel("1/α")
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=colours[i], lw=2, label=f"1/α{i + 1}") for i in range(3)]
        handles += [Line2D([], [], color=c["ink2"], lw=2.6, alpha=0.45, label="true law"),
                    Line2D([], [], color=c["ink2"], lw=1.6, ls="--", label="GP's equations"),
                    Line2D([], [], color=c["ink2"], lw=1.6, ls=":", label="MLP")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.88), ncol=6, frameon=False, fontsize=9)
        fig.text(0.07, 0.97, "Running the couplings up to 10¹⁹ GeV with the learned beta functions",
                 fontsize=12, fontweight="bold", color=c["ink"], va="top")
        fig.text(0.07, 0.915, f"Law 1 models trained at {noise:.0%} noise (seed 0); training range of g: 0.3–1.1",
                 fontsize=9, color=c["ink2"], va="top")
        return save_figure(fig, path)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Group 5: paired tests and the unification experiment.")
    parser.add_argument("--no-mlp", action="store_true", help="skip refitting the MLP for the unification test")
    args = parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tests = paired_tests(read_results())  # E1
    tests.to_csv(OUT_DIR / "paired_tests.csv", index=False)
    unification, t_grid, curves = unification_experiment(mlp=not args.no_mlp)  # E2
    unification.to_csv(OUT_DIR / "unification.csv", index=False)
    figures = [plot_unification(OUT_DIR / f"unification_{style}.png", t_grid, curves, style=style)
               for style in ("paper", "dark")]
    print(f"wrote {OUT_DIR / 'paired_tests.csv'}, {OUT_DIR / 'unification.csv'} and {len(figures)} figures")
    return {"tests": tests, "unification": unification, "figures": figures}


if __name__ == "__main__":
    main()
