"""A minimal TEMPLATE showing how any equation-finding method can plug into Group 2's scripts.

The real GP plug-in is `models/gp_plugin.py` (use that one). This template is kept because
it is the simplest possible example of the plug-in contract, and the tests use it with a
fake data folder to check that the runner handles a GP-like model correctly.

To use the template you would fill in `gp_search()` and run
    python -m experiments.run_grid --quick --plugin models.gp_plugin_example --models GP
Each GP row then goes to results/results.csv (model = GP) and the equation to
results/gp_equations.csv.
"""

import numpy as np  # arrays

from evaluation.data_io import DEFAULT_DATA_DIR, evaluate_equation, get_law  # equation evaluator + answer key
from models.base import register  # the model registry


def gp_search(X_train, y_train, X_val, y_val, input_names, seed) -> str:
    """Placeholder for an equation search.

    Must return a SymPy-readable equation string that uses the input names from
    data/ground_truth.json, e.g. "-0.0443*g3**3". The columns of X are in the order of
    `input_names`. Test and extrapolation rows never reach this function.
    """
    raise NotImplementedError("use models.gp_plugin for the real GP, or make gp_search() return "
                              "an equation string such as '-0.0443*g3**3'")


def equation_recovered(equation: str, law: str, target: str, rtol: float = 0.01, num: int = 2000,
                       data_dir=DEFAULT_DATA_DIR) -> bool:
    """A quick numerical "is this the true law?" check (the real plug-in uses a stricter
    term-by-term comparison, evaluation/recovery.py).

    Both equations are evaluated on `num` random points spread over the WHOLE extrapolation
    box; the answer is True if they agree everywhere to within rtol x (spread of the true law).

    WHY the spread (standard deviation) and not the typical size (RMS): for 1/alpha the values
    are about 59 but only vary by a few units. Measuring tolerance against 59 let an equation
    with a 1% wrong slope pass; against the spread it does not. (Fixed in Group 3.)
    """
    info = get_law(law, data_dir)
    box = np.array(info["extrap_range"], dtype=float)  # [low, high] for every input
    X = box[:, 0] + (box[:, 1] - box[:, 0]) * np.random.default_rng(0).uniform(size=(num, len(box)))
    truth = evaluate_equation(info["equations"][target], info["inputs"], X)  # true law values
    found = evaluate_equation(equation, info["inputs"], X)  # candidate equation values
    scale = np.std(truth) or 1.0  # spread of the true law (fallback 1.0 if it is constant)
    return bool(np.all(np.isfinite(found)) and np.max(np.abs(found - truth)) <= rtol * scale)


class GPWrapper:
    """Wraps gp_search() in the common interface: fit = search for an equation,
    predict = evaluate that equation."""

    name = "GP"

    def __init__(self, seed: int, law: str, target: str, input_names: list, data_dir=DEFAULT_DATA_DIR):
        self.seed = seed  # random seed of the search
        self.law = law  # which dataset
        self.target = target  # which target column
        self.input_names = list(input_names)  # variables the equation may use
        self.data_dir = data_dir  # where ground_truth.json is (for the recovery check)
        self.equation_ = None  # set by fit(); the runner saves it to gp_equations.csv
        self.recovered_ = None  # set by fit(); the runner writes it into the `recovered` column

    def fit(self, X_train, y_train, X_val, y_val) -> "GPWrapper":
        self.equation_ = gp_search(X_train, y_train, X_val, y_val, self.input_names, self.seed)
        # grade AFTER the search; the search itself never sees the true law
        self.recovered_ = equation_recovered(self.equation_, self.law, self.target, data_dir=self.data_dir)
        return self

    def predict(self, X) -> np.ndarray:
        return evaluate_equation(self.equation_, self.input_names, X)


def make_gp(seed: int, **context) -> GPWrapper:
    """Factory: one new wrapper per (dataset, target, noise, n, seed)."""
    return GPWrapper(seed, context["law"], context["target"], context["input_names"],
                     context.get("data_dir", DEFAULT_DATA_DIR))


register("GP", make_gp)  # importing this module registers "GP"
