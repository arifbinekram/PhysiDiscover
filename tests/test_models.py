"""Tests of the baseline models: LR, DT, MLP, the registry, and the absence of data leakage."""

import numpy as np  # number comparisons
import pytest  # test framework
from sklearn.tree import DecisionTreeRegressor  # to check DT's depth choice independently

from evaluation.data_io import load_dataset, split_arrays, subset_positions  # dataset reading and subsets
from evaluation.metrics import rmse  # RMSE metric
from models.base import MODELS, make_model, register  # registry
from models.baselines import DTBaseline, LRBaseline, run_dataset  # LR, DT and the runner
from models.mlp import MLPBaseline  # MLP


def _cubic(n: int, seed: int = 0, noise: float = 0.05):
    """A cubic law like the beta functions: y = 0.03*g1^3 - 0.01*g1*g2 with multiplicative noise; train/val/test 70/15/15."""
    rng = np.random.default_rng(seed)  # random generator with a fixed seed
    X = rng.uniform(0.3, 1.1, size=(n, 2))  # two inputs
    y_true = 0.03 * X[:, 0] ** 3 - 0.01 * X[:, 0] * X[:, 1]  # true values
    y = y_true * (1 + noise * rng.standard_normal(n))  # multiplicative noise like Group 1
    a, b = int(0.7 * n), int(0.85 * n)  # 70% / 15% / 15%
    return (X[:a], y[:a], y_true[:a]), (X[a:b], y[a:b], y_true[a:b]), (X[b:], y[b:], y_true[b:])  # three splits


def test_lr_recovers_an_exactly_linear_law():
    rng = np.random.default_rng(0)  # random generator with a fixed seed
    X = rng.uniform(-5, 5, size=(100, 1))  # a single input x
    y = 2 * X[:, 0] + 1  # y = 2x + 1, no noise
    model = LRBaseline().fit(X[:80], y[:80], X[80:], y[80:])  # 80 train rows, 20 val rows
    X_new = np.linspace(-20, 20, 50).reshape(-1, 1)  # also points outside the training range
    assert rmse(2 * X_new[:, 0] + 1, model.predict(X_new)) < 1e-9  # RMSE ≈ 0


def test_dt_picks_the_depth_with_lowest_validation_rmse():
    (X_train, y_train, _), (X_val, y_val, _), _ = _cubic(400)  # train and val
    model = DTBaseline(seed=0).fit(X_train, y_train, X_val, y_val)  # DT picks its own depth
    scores = {}  # val RMSE of every depth, computed independently
    for depth in DTBaseline.DEPTHS:
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_train, y_train)  # tree of that depth
        scores[depth] = rmse(y_val, tree.predict(X_val))  # its val RMSE
    assert scores[model.best_depth_] == min(scores.values())  # the depth with the lowest val RMSE was chosen
    assert model.val_rmse_ == pytest.approx(min(scores.values()))  # the stored val RMSE matches too


def test_mlp_scalers_are_fit_on_train_only():
    rng = np.random.default_rng(0)  # random generator with a fixed seed
    X_train = rng.normal(0, 1, size=(80, 2))  # training inputs around 0
    y_train = X_train.sum(axis=1)  # an easy target
    X_val = rng.normal(50, 5, size=(40, 2))  # val deliberately far away from train (any leakage would show up)
    y_val = X_val.sum(axis=1)  # val target
    model = MLPBaseline(seed=0, max_epochs=5).fit(X_train, y_train, X_val, y_val)  # few epochs: only the scalers are checked here
    np.testing.assert_allclose(model.x_scaler.mean_, X_train.mean(axis=0))  # X mean from train only
    np.testing.assert_allclose(model.x_scaler.scale_, X_train.std(axis=0))  # X std from train only
    np.testing.assert_allclose(model.y_scaler.mean_, [y_train.mean()])  # y mean from train only
    np.testing.assert_allclose(model.y_scaler.scale_, [y_train.std()])  # y std from train only
    assert model.x_scaler.n_samples_seen_ == len(X_train)  # the scalers saw exactly the training rows, not val


def test_mlp_beats_the_linear_model_on_a_cubic_law():
    (X_train, y_train, _), (X_val, y_val, _), (X_test, _, y_test_true) = _cubic(600)  # three splits
    mlp = MLPBaseline(seed=0).fit(X_train, y_train, X_val, y_val)  # MLP with its full settings
    lr = LRBaseline().fit(X_train, y_train, X_val, y_val)  # LR for comparison
    assert rmse(y_test_true, mlp.predict(X_test)) < 0.5 * rmse(y_test_true, lr.predict(X_test))  # the MLP captures the curved law better than a straight line


def test_mlp_is_reproducible_with_the_same_seed():
    (X_train, y_train, _), (X_val, y_val, _), (X_test, _, _) = _cubic(120)  # small dataset
    first = MLPBaseline(seed=3, max_epochs=150).fit(X_train, y_train, X_val, y_val).predict(X_test)  # seed 3, first time
    second = MLPBaseline(seed=3, max_epochs=150).fit(X_train, y_train, X_val, y_val).predict(X_test)  # seed 3, second time
    other = MLPBaseline(seed=4, max_epochs=150).fit(X_train, y_train, X_val, y_val).predict(X_test)  # seed 4
    np.testing.assert_allclose(first, second, rtol=1e-6)  # same seed -> same predictions (reproducible)
    assert not np.allclose(first, other)  # different seed -> different starting weights


def test_mlp_early_stopping_restores_the_best_weights():
    (X_train, y_train, _), (X_val, y_val, _), _ = _cubic(100)  # small dataset
    model = MLPBaseline(seed=0, max_epochs=600, patience=20).fit(X_train, y_train, X_val, y_val)  # small patience so early stopping happens
    assert 1 <= model.best_epoch_ <= model.epochs_run_ <= 600  # the best epoch came before the stop
    scaled_error = (model.predict(X_val) - y_val) / model.y_scaler.scale_[0]  # val error in standardized units
    assert np.mean(scaled_error ** 2) == pytest.approx(model.best_val_loss_, rel=1e-3)  # current weights = the weights of the best val loss


def test_registry_has_the_baselines_and_accepts_plugins(clean_registry):
    assert list(MODELS)[:3] == ["LR", "DT", "MLP"]  # the three baselines are registered, in this order

    class Constant:  # a dummy model, only to test the plug-in point
        name = "CONST"

        def fit(self, X_train, y_train, X_val, y_val):
            return self

        def predict(self, X):
            return np.zeros(len(X))  # always predicts 0

    register("CONST", lambda seed, **context: Constant())  # add to the registry
    model = make_model("CONST", seed=1, law="lawB_cubic", target="beta1", input_names=["g1", "g2"])  # call the factory
    assert isinstance(model, Constant)  # the factory works
    with pytest.raises(KeyError):  # expect an error
        make_model("NOT_REGISTERED")  # unknown name -> clear error


def test_fit_only_sees_the_chosen_train_rows_and_val(fake_data, tmp_path, clean_registry):
    seen = []  # what each fit() received

    class Spy:  # a spy model that only records what data fit() received
        name = "SPY"

        def __init__(self, context):
            self.context = context  # information passed to the factory

        def fit(self, X_train, y_train, X_val, y_val):
            seen.append((self.context, X_train.copy(), y_train.copy(), X_val.copy(), y_val.copy()))  # keep a copy of what arrived
            return self

        def predict(self, X):
            return np.zeros(len(X))  # always predicts 0

    register("SPY", lambda seed, **context: Spy(context))  # add to the registry
    run = run_dataset("lawA_line", 0.05, 25, 2, model_names=["SPY"], data_dir=fake_data,
                      results_path=tmp_path / "results.csv")  # n = 25, seed 2
    df = load_dataset("lawA_line", 0.05, fake_data)  # read the same dataset again
    assert run.n == 25 and [c["target"] for c, *_ in seen] == ["u1", "u2"]  # one fit per target
    for context, X_train, y_train, X_val, y_val in seen:
        X_all, y_all, _ = split_arrays(df, ["t"], context["target"], "train")  # full training split
        rows = subset_positions(len(X_all), 25, seed=2)  # the 25 rows that should be chosen
        np.testing.assert_array_equal(X_train, X_all[rows])  # exactly those rows arrived
        np.testing.assert_array_equal(y_train, y_all[rows])  # the noisy y as target
        X_v, y_v, _ = split_arrays(df, ["t"], context["target"], "val")  # val split
        np.testing.assert_array_equal(X_val, X_v)  # val unchanged
        np.testing.assert_array_equal(y_val, y_v)  # val also uses the noisy y; test/extrap appear nowhere (no leakage)
        assert context["law"] == "lawA_line" and context["input_names"] == ["t"]  # the factory got the right information
