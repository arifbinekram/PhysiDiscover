"""Tests of the module that reads Group 1's data (run on the fake dataset, so they work without Group 1's files)."""

import numpy as np  # number comparisons
import pandas as pd  # CSV writing
import pytest  # test framework

from evaluation.data_io import (dataset_path, evaluate_equation, law_names, load_dataset, load_ground_truth,
                                noise_tag, slice_grid, slice_input_for, split_arrays, subset_positions,
                                target_scales)  # the functions under test
from helpers import FAKE_SIZES, FAKE_TRUTH  # description of the fake dataset


def test_file_names_follow_group1_contract():
    assert noise_tag(0.0) == "00" and noise_tag(0.01) == "01" and noise_tag(0.05) == "05" and noise_tag(0.10) == "10"  # NN = %
    path = dataset_path("law1_gauge1loop_SM", 0.05, data_dir="data")  # path with a relative folder
    assert path.as_posix() == "data/law1_gauge1loop_SM_noise05.csv"  # same as the example in Group 1's README


def test_load_dataset_reads_and_checks_columns(fake_data):
    assert law_names(fake_data) == list(FAKE_TRUTH)  # datasets in ground_truth.json order
    df = load_dataset("lawA_line", 0.05, fake_data)  # fake dataset
    assert list(df.columns) == ["t", "u1", "u1_true", "u2", "u2_true", "split"]  # input, (target, target_true)…, split
    assert df["split"].value_counts().to_dict() == FAKE_SIZES  # sizes of the four splits
    X, y, y_true = split_arrays(df, ["t"], "u2", "train")  # train split arrays
    assert X.shape == (70, 1) and y.shape == y_true.shape == (70,)  # right shapes
    assert not np.allclose(y, y_true)  # at 5% noise y and y_true differ


def test_load_dataset_rejects_wrong_columns(fake_data, tmp_path):
    for name in ("ground_truth.json", "lawA_line_noise00.csv"):  # copy two files
        (tmp_path / name).write_bytes((fake_data / name).read_bytes())
    bad = pd.read_csv(tmp_path / "lawA_line_noise00.csv").drop(columns=["u2_true"])  # drop one column
    bad.to_csv(tmp_path / "lawA_line_noise00.csv", index=False)  # broken file
    with pytest.raises(ValueError, match="expected"):  # contract violated -> clear error
        load_dataset("lawA_line", 0.0, tmp_path)  # the error should be raised here


def test_missing_data_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Group 1's data"):  # missing data/ -> the message says what to do
        law_names(tmp_path)  # the error should be raised here


def test_subset_positions_are_nested_and_reproducible():
    full = subset_positions(700, None, seed=3)  # n = None means all rows
    assert np.array_equal(full, np.arange(700))  # the whole training split
    assert np.array_equal(subset_positions(700, 900, seed=3), np.arange(700))  # n larger than the split -> all rows
    small, big = subset_positions(700, 25, seed=3), subset_positions(700, 100, seed=3)  # two sizes, same seed
    assert len(small) == 25 and len(big) == 100 and set(small) <= set(big)  # the small subset lies inside the big one (nested)
    assert np.array_equal(small, subset_positions(700, 25, seed=3))  # same seed -> same rows
    assert not np.array_equal(small, subset_positions(700, 25, seed=4))  # different seed -> different rows
    with pytest.raises(ValueError):  # nonsense n
        subset_positions(700, 0, seed=0)  # the error should be raised here


def test_evaluate_equation_handles_pi_constants_and_unknown_names():
    X = np.array([[1.0], [2.0]])  # two rows
    np.testing.assert_allclose(evaluate_equation("2*pi*t", ["t"], X), 2 * np.pi * X[:, 0])  # "pi" = π
    np.testing.assert_allclose(evaluate_equation("41/10", ["t"], X), [4.1, 4.1])  # a constant is broadcast to every row
    with pytest.raises(ValueError, match="unknown names"):  # a name that is not an input
        evaluate_equation("2*x0", ["t"], X)  # the error should be raised here


def test_slice_input_rules():
    assert slice_input_for("law1_gauge1loop_SM", "beta2", ["g1", "g2", "g3"]) == "g2"  # from the table
    assert slice_input_for("law5_lotkavolterra", "dydt", ["x", "y"]) == "y"  # from the table
    assert slice_input_for("new_law", "beta3", ["g1", "g2", "g3"]) == "g3"  # not listed: the input with the same digit
    assert slice_input_for("new_law", "u1", ["t"]) == "t"  # nothing matches: the first input


def test_slice_grid_fixes_other_inputs_at_75_percent(fake_data):
    info = load_ground_truth(fake_data)["lawB_cubic"]  # fake law with two inputs
    name, xs, X, train_range = slice_grid(info, "lawB_cubic", "beta1", num=11)  # 11-point grid
    assert name == "g1" and list(train_range) == [0.3, 1.1]  # g1 varies; its training range
    np.testing.assert_allclose(xs, np.linspace(0.3, 1.3, 11))  # across the whole extrapolation range
    np.testing.assert_allclose(X[:, 1], 0.3 + 0.75 * 0.8)  # g2 = lo + 0.75·(hi − lo) = 0.9


def test_target_scales_are_train_std_of_true_values(fake_data):
    scales = target_scales(fake_data)  # (law, target) → std
    df = load_dataset("lawB_cubic", 0.0, fake_data)  # noise-0 file
    expected = np.std(df.loc[df["split"] == "train", "beta1_true"])  # std of y_true on the training split
    assert scales[("lawB_cubic", "beta1")] == pytest.approx(expected)  # the same number
    assert set(scales) == {("lawA_line", "u1"), ("lawA_line", "u2"), ("lawB_cubic", "beta1")}  # every target
