"""LR and DT baselines, registration of the three baselines, and the ONE runner every model uses.

WHAT IS IN HERE
---------------
* LRBaseline   - Linear Regression on the raw inputs (a straight line / flat plane).
* DTBaseline   - Decision Tree; its depth is chosen on the validation rows.
* run_dataset  - trains every requested model on every target of one dataset and measures
                 MAE/MSE/RMSE on all four splits. GP (Group 3) goes through this same function,
                 which is what makes the comparison fair.
* a small command line, e.g.
      python -m models.baselines --law law1_gauge1loop_SM --noise 0.05
  fits LR, DT and MLP on every target of data/law1_gauge1loop_SM_noise05.csv.

THE GOLDEN RULES THE RUNNER ENFORCES
------------------------------------
1. Models learn from `train` only (noisy targets, like real measurements).
2. Any tuning (DT depth, MLP early stopping, GP's final-equation choice) uses `val` only.
3. `test` (inside the training range) and `extrap` (outside it) are NEVER passed to fit().
4. Errors are measured against the noise-free `*_true` columns: we want to know how close a
   model is to the real law, not how well it reproduces random noise.
"""

import argparse  # command-line options
import time  # to time each model's fit
from dataclasses import dataclass  # a small class that just holds results
from pathlib import Path  # file paths that work on Windows and Linux

import numpy as np  # arrays
from sklearn.linear_model import LinearRegression  # LR baseline
from sklearn.tree import DecisionTreeRegressor  # DT baseline

from evaluation.data_io import (DEFAULT_DATA_DIR, SPLITS, display_path, get_law, load_dataset,
                                split_arrays, subset_positions)  # reading Group 1's data
from evaluation.metrics import mae, mse, rmse  # the three metrics
from evaluation.results_io import (equations_path_for, format_number, recovery_path_for, results_path_for,
                                   upsert_equation, upsert_recovery, upsert_results)  # writing results files
from models.base import MODELS, load_plugins, make_model, register  # the model registry


class LRBaseline:
    """Linear Regression on the raw inputs (no polynomial features).

    WHY so simple: it is the "straight-line" reference. Laws 2 (1/alpha vs t) really are straight
    lines, so LR should be perfect there; the other laws are curved (g^3, x*y, ...), so LR shows
    what happens when the model's shape is wrong.
    """

    name = "LR"

    def __init__(self):
        self.model = LinearRegression()  # y = w . x + b

    def fit(self, X_train, y_train, X_val, y_val) -> "LRBaseline":
        self.model.fit(X_train, y_train)  # closed-form least squares; nothing to tune, so val is unused
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


class DTBaseline:
    """Decision Tree regression; `max_depth` is chosen by the lowest validation RMSE.

    A tree cuts the input space into boxes and predicts the average target in each box.
    So it is a "staircase": it can never predict a value bigger than the largest training
    target, which is why it is flat (and badly wrong) outside the training range.
    """

    name = "DT"
    DEPTHS = (2, 4, 6, 8, 10, None)  # depths tried; None = grow until leaves are pure

    def __init__(self, seed: int = 0):
        self.seed = seed  # random_state of the tree (breaks ties between equally good splits)

    def fit(self, X_train, y_train, X_val, y_val) -> "DTBaseline":
        best_rmse = float("inf")
        for depth in self.DEPTHS:  # simple grid search over depth
            tree = DecisionTreeRegressor(max_depth=depth, random_state=self.seed)
            tree.fit(X_train, y_train)  # learn from train only
            val_rmse = rmse(y_val, tree.predict(X_val))  # judged on the NOISY val targets
            if val_rmse < best_rmse:  # strict "<": on a tie the smaller (simpler) depth stays
                best_rmse, self.model, self.best_depth_ = val_rmse, tree, depth
        self.val_rmse_ = best_rmse  # kept for inspection
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)  # the average of the leaf each row falls into


def _make_mlp(seed: int, **context):
    """MLP factory. torch is imported only here, so LR and DT still work without torch."""
    from models.mlp import MLPBaseline  # "lazy" import

    return MLPBaseline(seed=seed)


# Put the three baselines in the registry (GP is added by its plug-in module).
register("LR", lambda seed, **context: LRBaseline())  # LR is deterministic: the seed does not matter
register("DT", lambda seed, **context: DTBaseline(seed=seed))
register("MLP", _make_mlp)


@dataclass
class DatasetRun:
    """Everything one call of run_dataset produces."""

    law: str  # dataset name, e.g. "law1_gauge1loop_SM"
    noise: float  # noise level, e.g. 0.05
    n: int  # number of training rows actually used
    seed: int  # model seed (and subset seed when n < full)
    rows: list  # result rows (target x model x split), in results.csv format
    models: dict  # (target, model name) -> fitted model (the notebook plots with these)
    seconds: dict  # model name -> total fit time over all targets
    results_path: Path  # the file the rows were written to


def run_dataset(law: str, noise: float, n=None, seed: int = 0, *, targets=None, model_names=None,
                metric_target: str = "true", data_dir=DEFAULT_DATA_DIR, results_path=None,
                equations_path=None, save: bool = True) -> DatasetRun:
    """Fit each model on each target of one dataset, measure all four splits, save the rows.

    n = None  -> use the whole training split.
    n = 50    -> use 50 training rows chosen by subset_positions(); val/test/extrap stay the same,
                 so results for different n are measured on identical evaluation rows.
    """
    info = get_law(law, data_dir)  # inputs, targets, equations, ranges (from ground_truth.json)
    inputs = list(info["inputs"])
    df = load_dataset(law, noise, data_dir)  # Group 1's CSV (columns are checked on loading)
    targets = list(info["targets"]) if targets is None else list(targets)  # default: every target
    unknown = [target for target in targets if target not in info["targets"]]
    if unknown:
        raise KeyError(f"unknown target(s) {unknown} for {law}; choose from {info['targets']}")
    # Which column the metrics compare with: index 2 = y_true (the default and the project rule),
    # index 1 = the noisy y (only for the optional --metric-target noisy check).
    target_index = 2 if metric_target == "true" else 1
    results_path = results_path_for(metric_target) if results_path is None else Path(results_path)
    equations_path = equations_path_for(results_path) if equations_path is None else Path(equations_path)
    names = list(model_names or MODELS)  # default: every registered model
    rows, fitted, seconds = [], {}, {name: 0.0 for name in names}
    n_used = 0
    for target in targets:  # each target is its own regression problem
        arrays = {split: split_arrays(df, inputs, target, split) for split in SPLITS}  # split -> (X, y, y_true)
        positions = subset_positions(len(arrays["train"][0]), n, seed)  # which training rows to use
        arrays["train"] = tuple(array[positions] for array in arrays["train"])
        n_used = len(positions)
        X_train, y_train, _ = arrays["train"]  # models learn from the NOISY targets...
        X_val, y_val, _ = arrays["val"]  # ...and tune on the noisy val targets
        for name in names:
            model = make_model(name, seed=seed, law=law, target=target, input_names=inputs,
                               data_dir=Path(data_dir))  # a fresh, untrained model
            start = time.perf_counter()
            model.fit(X_train, y_train, X_val, y_val)  # test and extrap never reach fit()
            seconds[name] += time.perf_counter() - start
            recovered = getattr(model, "recovered_", None)  # only GP sets this (True/False)
            for split in SPLITS:  # measure every split, including train (to see over-fitting)
                X, y_eval = arrays[split][0], arrays[split][target_index]
                prediction = model.predict(X)
                rows.append({"law": law, "target": target, "noise": noise, "n": n_used, "seed": seed,
                             "model": name, "split": split, "mae": mae(y_eval, prediction),
                             "mse": mse(y_eval, prediction), "rmse": rmse(y_eval, prediction),
                             "recovered": recovered})
            fitted[(target, name)] = model
            equation = getattr(model, "equation_", None)  # GP's equation, if this model is GP
            if save and name == "GP" and equation:
                upsert_equation(law, target, noise, n_used, seed, equation, equations_path)
            details = getattr(model, "recovery_", None)  # GP grading details (only the GP plug-in sets this)
            if save and details:  # written to results/gp_recovery.csv
                upsert_recovery(law, target, noise, n_used, seed, details, recovery_path_for(results_path))
    if save:  # save=False is used by the notebook and tests to avoid touching files
        upsert_results(rows, results_path)  # replace old rows with the same key, never duplicate
    return DatasetRun(law, noise, n_used, seed, rows, fitted, seconds, results_path)


def format_rows(rows: list) -> str:
    """Rows as an aligned text table for the console."""
    lines = [f"{'target':<12}{'model':<6}{'split':<8}{'mae':>12}{'mse':>12}{'rmse':>12}"]
    for row in rows:
        lines.append(f"{row['target']:<12}{row['model']:<6}{row['split']:<8}{format_number(row['mae']):>12}"
                     f"{format_number(row['mse']):>12}{format_number(row['rmse']):>12}")
    return "\n".join(lines)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by every experiment script (kept in one place so they stay identical)."""
    parser.add_argument("--models", nargs="+", default=None, help="model names (default: all registered)")
    parser.add_argument("--metric-target", choices=["true", "noisy"], default="true",
                        help="compute metrics against the *_true columns (default) or the noisy targets")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Group 1's data folder")
    parser.add_argument("--results", type=Path, default=None, help="results CSV (default: results/results.csv)")
    parser.add_argument("--plugin", action="append", default=[],
                        help="module to import first, e.g. models.gp_plugin (adds GP)")


def main(argv=None) -> None:
    """Command line: fit the models on one dataset and save the rows."""
    parser = argparse.ArgumentParser(description="Fit the models on one Group 1 dataset and upsert the results.")
    parser.add_argument("--law", required=True, help="dataset name, e.g. law1_gauge1loop_SM")
    parser.add_argument("--noise", type=float, default=0.05, help="noise level: 0, 0.01, 0.05 or 0.10")
    parser.add_argument("--n", type=int, default=None, help="training rows to use (default: the whole train split)")
    parser.add_argument("--seed", type=int, default=0, help="model seed (also picks the subset when --n is given)")
    parser.add_argument("--targets", nargs="+", default=None, help="only these targets (default: all)")
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    load_plugins(args.plugin)  # e.g. registers GP
    try:
        get_law(args.law, args.data_dir)  # fail early with a clear message on a misspelt name
    except KeyError as error:
        parser.error(str(error))
    run = run_dataset(args.law, args.noise, args.n, args.seed, targets=args.targets, model_names=args.models,
                      metric_target=args.metric_target, data_dir=args.data_dir, results_path=args.results)
    target = "the *_true columns" if args.metric_target == "true" else "the noisy targets"
    print(f"{args.law}: noise={args.noise:g}, n={run.n}, seed={args.seed} (metrics vs {target})")
    print(format_rows(run.rows))
    print(f"upserted {len(run.rows)} rows into {display_path(run.results_path)}")


if __name__ == "__main__":  # only when run as a script, not when imported
    main()
