"""The real GP plug-in (Group 3): connects our genetic-programming engine to Group 2's runner.

WHAT THIS FILE IS FOR
---------------------
Group 2 built one runner (`models.baselines.run_dataset`) that trains every model the same way:
fit on `train`, tune on `val`, score on `train/val/test/extrap` against the noise-free targets.
Any model that has `fit(X_train, y_train, X_val, y_val)` and `predict(X)` can use it.
This file wraps our GP (`models/gp_engine.py`) in exactly that shape and registers it under
the name "GP", so GP goes through the SAME data, splits, seeds and metrics as LR, DT and MLP.
That is what makes the comparison fair.

HOW TO RUN IT
-------------
    python -m experiments.run_grid --plugin models.gp_plugin --models GP          # full grid
    python -m models.baselines --law law1_gauge1loop_SM --plugin models.gp_plugin --models GP

WHAT IT WRITES (in addition to the normal rows in results/results.csv)
----------------------------------------------------------------------
* results/gp_equations.csv : the equation GP found (one row per dataset/target/noise/n/seed)
* results/gp_recovery.csv  : did GP find the TRUE law? (grade + which terms were missing/extra)

WHY THE TRUE LAW IS USED ONLY AFTER FITTING
-------------------------------------------
GP never sees the true equation or the noise-free targets while it searches. Only after the
search is finished do we compare its answer with the answer key (data/ground_truth.json),
exactly as a teacher marks an exam after it is written.
"""

import time  # to measure how long one GP search takes

import numpy as np  # arrays

from evaluation.data_io import DEFAULT_DATA_DIR, evaluate_equation, get_law  # answer key + equation evaluator
from evaluation.recovery import compare  # term-by-term comparison of two equations
from models.base import register  # Group 2's model registry
from models.gp_engine import GPRegressor  # our GP, written from scratch in Group 3

# GP settings. These are the defaults chosen in Group 3 and checked in Group 4
# (population 1000, up to 150 generations, complexity penalty 1e-4, term-wise
# least-squares coefficients, "paired" validation rule for picking the final equation).
GP_SETTINGS = dict(pop_size=1000, generations=150, lam=1e-4, scaling="terms", selection="paired")


def grade(result: dict) -> str:
    """Turn the comparison dict into ONE word, strictest level first.

    exact      -> exactly the true terms AND every coefficient within 5%
    structure  -> exactly the true terms (some coefficient is more than 5% off)
    main_terms -> all big true terms found, no wrong terms, but a small true term is missing
                  (typical for Law 3: the tiny two-loop terms are lost in the noise)
    fail       -> a wrong term, a missing big term, or a non-polynomial equation
    """
    for level in ("exact", "structure", "main_terms"):  # check from strictest to loosest
        if result[level]:  # the first level that is satisfied is the grade
            return level
    return "fail"  # none satisfied


class GPModel:
    """GP wrapped in Group 2's model interface (`fit`, `predict`) plus three extra outputs.

    After `fit`:
      equation_  : the equation found, as a SymPy-readable string (runner saves it)
      recovered_ : True if GP found exactly the true terms (grade exact or structure)
      recovery_  : a dict with the grade and details (runner saves it to gp_recovery.csv)
    """

    name = "GP"  # name used in results.csv

    def __init__(self, seed: int, law: str, target: str, input_names: list, data_dir=DEFAULT_DATA_DIR):
        self.seed = seed  # random seed of the evolution (same seed -> same equation)
        self.law = law  # which dataset, e.g. "law1_gauge1loop_SM"
        self.target = target  # which column we predict, e.g. "beta3"
        self.input_names = list(input_names)  # variable names GP may use, e.g. ["g1", "g2", "g3"]
        self.data_dir = data_dir  # where ground_truth.json lives (for grading only)
        self.equation_ = self.recovered_ = self.recovery_ = None  # filled in by fit()

    def fit(self, X_train, y_train, X_val, y_val) -> "GPModel":
        start = time.perf_counter()  # start the clock
        # 1. SEARCH: evolve equations on the NOISY training targets; the validation rows
        #    are used only to choose the final equation from the Pareto front.
        self.gp = GPRegressor(seed=self.seed, **GP_SETTINGS).fit(
            X_train, y_train, X_val, y_val, names=self.input_names)
        seconds = time.perf_counter() - start  # search time
        # 2. Store the equation with 6 significant digits (enough for the 5% coefficient check).
        self.equation_ = str(self.gp.sympy_expression(digits=6))
        # 3. GRADE it against the answer key. The importance of each term is measured on the
        #    training inputs, with the noise-free law values computed from the true equation.
        info = get_law(self.law, self.data_dir)  # answer key for this dataset
        true_equation = info["equations"][self.target]  # e.g. "(-7)/(16*pi**2) * g3**3"
        y_true_train = evaluate_equation(true_equation, self.input_names, X_train)  # noise-free targets
        result = compare(self.equation_, true_equation, self.input_names, X_train, y_true_train)
        level = grade(result)  # one-word grade
        self.recovered_ = level in ("exact", "structure")  # "found the right law" = right set of terms
        self.recovery_ = {
            "equation": self.equation_, "true_equation": true_equation, "grade": level,
            "size": len(self.gp.best_),  # number of nodes in the chosen tree (complexity)
            "max_coef_error": result["max_coef_error"],  # worst relative coefficient error
            "missing_terms": result["missing_terms"], "extra_terms": result["extra_terms"],
            "generations": len(self.gp.history),  # generations actually run (early stop)
"seconds": round(seconds, 2),
        }
        return self

    def predict(self, X) -> np.ndarray:
        # Predictions use the full-precision fitted coefficients (not the rounded string),
        # so the reported errors are those of the model GP actually found.
        return np.asarray(self.gp.predict(np.asarray(X, dtype=float)), dtype=float)


def make_gp(seed: int, **context) -> GPModel:
    """Factory called by the runner once per (dataset, target, noise, n, seed)."""
    return GPModel(seed, context["law"], context["target"], context["input_names"],
                   context.get("data_dir", DEFAULT_DATA_DIR))


register("GP", make_gp)  # importing this module (via --plugin) adds "GP" to the registry
