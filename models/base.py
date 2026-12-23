"""The common model interface (`Regressor`) and the model registry (`MODELS`).

WHY THIS FILE EXISTS
--------------------
We compare four very different models (Linear Regression, Decision Tree, MLP, Genetic
Programming). If each had its own training script, small differences (a different split,
a different metric) could sneak in and make the comparison unfair. So every model obeys
ONE tiny interface, and ONE runner (`models.baselines.run_dataset`) trains them all.

THE INTERFACE
-------------
    model.fit(X_train, y_train, X_val, y_val)   # learn from train; may use val to tune
    model.predict(X)                             # numbers for any input rows

THE REGISTRY
------------
A dictionary  name -> factory.  A factory is a function that builds a NEW, untrained model.
The runner asks the registry for "LR", "DT", "MLP" (and "GP" once the GP plug-in is imported),
so adding a model never requires changing the runner. See README_Group2.md, "Team contracts".
"""

import importlib  # lets us import a module from its name given as text (used for plug-ins)
from typing import Callable, Protocol  # Protocol = "any class with these methods counts"

import numpy as np  # arrays


class Regressor(Protocol):
    """What every model must look like (LR, DT, MLP, GP). Nothing to inherit; just match it."""

    name: str  # short name written into results.csv, e.g. "LR"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray) -> "Regressor": ...  # train (and tune on val)

    def predict(self, X: np.ndarray) -> np.ndarray: ...  # one prediction per row of X


Factory = Callable[..., Regressor]  # factory(seed=..., **context) -> a new untrained model
MODELS: dict[str, Factory] = {}  # the registry itself: model name -> factory


def register(name: str, factory: Factory) -> None:
    """Add a model to the registry (registering the same name again replaces the old one).

    The runner calls  factory(seed=..., law=..., target=..., input_names=[...], data_dir=...).
    Most models only need the seed, so writing  `def factory(seed, **context)`  lets a
    factory silently ignore the extra information it does not need.
    """
    MODELS[name] = factory


def make_model(name: str, seed: int = 0, **context) -> Regressor:
    """Build a fresh (untrained) model by name. A fresh model per target means no state leaks
    from one problem into the next."""
    if name not in MODELS:  # catch typos early, and say which names are valid
        raise KeyError(f"unknown model '{name}'; registered models: {list(MODELS)}")
    return MODELS[name](seed=seed, **context)


def load_plugins(modules) -> None:
    """Import plug-in modules by name, e.g. "models.gp_plugin".

    Importing such a module runs its `register(...)` line, which is how GP joins the registry
    without Group 2's code needing to know GP exists.
    """
    for module in modules or []:  # None or [] -> nothing to do
        importlib.import_module(module)
