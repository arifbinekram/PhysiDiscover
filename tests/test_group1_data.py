"""Tests on Group 1's REAL data: read it the way our code reads it and check what Group 1 promises.

If Group 1's data/ folder is missing (e.g. only the Group 2 zip was unpacked), these tests are skipped.
"""

import numpy as np  # number comparisons
import pytest  # test framework

from evaluation.data_io import (NOISE_LEVELS, SPLITS, evaluate_equation, load_dataset, load_ground_truth,
                                split_arrays)  # functions that read Group 1's data
from evaluation.metrics import rmse  # RMSE metric
from models.baselines import LRBaseline  # linear baseline


def test_every_dataset_loads_with_the_documented_splits(real_data):
    truth = load_ground_truth(real_data)  # the 7 datasets
    assert len(truth) == 7  # law1 (SM, MSSM), law2 (SM, MSSM), law3, law4, law5
    for law in truth:
        for noise in NOISE_LEVELS:  # four noise levels
            counts = load_dataset(law, noise, real_data)["split"].value_counts().to_dict()  # split sizes
            expected = ({"train": 168, "val": 36, "test": 36, "extrap": 60} if law.startswith("law2")
                        else {"train": 700, "val": 150, "test": 150, "extrap": 200})  # numbers from Group 1's notebook
            assert counts == expected, (law, noise)  # split sizes match


def test_true_columns_match_the_ground_truth_equations(real_data):
    for law, info in load_ground_truth(real_data).items():
        df = load_dataset(law, 0.05, real_data)  # 5% noise file
        X = df[info["inputs"]].to_numpy()  # all inputs
        for target in info["targets"]:
            values = evaluate_equation(info["equations"][target], info["inputs"], X)  # evaluate the equation string
            np.testing.assert_allclose(values, df[f"{target}_true"], rtol=1e-6, atol=1e-12,
                                       err_msg=f"{law}/{target}")  # Group 1's own tolerance (law 2's string rounds 1/alpha(M_Z) to 6 digits)


def test_noise_levels_share_inputs_and_split(real_data):
    for law, info in load_ground_truth(real_data).items():
        base = load_dataset(law, 0.0, real_data)  # 0% noise file
        for noise in NOISE_LEVELS[1:]:  # the other three noise levels
            other = load_dataset(law, noise, real_data)  # same law, different noise
            assert np.array_equal(other[info["inputs"]].to_numpy(), base[info["inputs"]].to_numpy()), (law, noise)  # same inputs
            assert (other["split"] == base["split"]).all(), (law, noise)  # same splits
        assert (base[info["targets"]].to_numpy() == base[[f"{t}_true" for t in info["targets"]]].to_numpy()).all()  # at 0% noise y = y_true


def test_extrap_rows_are_outside_and_the_rest_inside_the_training_range(real_data):
    for law, info in load_ground_truth(real_data).items():
        df = load_dataset(law, 0.0, real_data)  # inputs are the same at every noise level
        X = df[info["inputs"]].to_numpy()  # all inputs
        low, high = np.array(info["train_range"]).T  # both ends of the training range
        outside = np.any((X < low) | (X > high), axis=1)  # is any input outside?
        assert np.array_equal(outside, (df["split"] == "extrap").to_numpy()), law  # extrap = exactly the rows outside
        assert set(df["split"]) == set(SPLITS), law  # all four splits exist


def test_lr_is_exact_on_the_linear_law_without_noise(real_data):
    df = load_dataset("law2_trajectory_SM", 0.0, real_data)  # 1/alpha(t) is a straight line in t; no noise
    for target in ("alpha_inv1", "alpha_inv2", "alpha_inv3"):  # three targets
        X_tr, y_tr, _ = split_arrays(df, ["t"], target, "train")  # train split
        model = LRBaseline().fit(X_tr, y_tr, None, None)  # LR does not need val
        for split in ("test", "extrap"):  # both inside and outside the training range
            X, _, y_true = split_arrays(df, ["t"], target, split)  # this split's inputs and true values
            assert rmse(y_true, model.predict(X)) < 1e-9, (target, split)  # the correct model has error ~ 0 (a straight line extrapolates perfectly)
