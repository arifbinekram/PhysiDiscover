"""Tests of the metrics and of the results.csv upsert (contract columns, no duplicates, exact numbers)."""

import numpy as np  # number comparisons
import pandas as pd  # to read the CSV in its raw form
import pytest  # test framework

from evaluation.metrics import mae, mse, rmse  # the three metrics
from evaluation.results_io import (RESULT_COLUMNS, read_equations, read_results, upsert_equation,
                                   upsert_results)  # reading/writing the results files
from models.baselines import run_dataset  # the one-dataset runner

CONTRACT_COLUMNS = ["law", "target", "noise", "n", "seed", "model", "split", "mae", "mse", "rmse", "recovered"]  # results contract


def _row(model, split, rmse_value, recovered=None, seed=0, noise=0.05, target="beta1"):
    """A hand-made results row."""
    return {"law": "law1_gauge1loop_SM", "target": target, "noise": noise, "n": 700, "seed": seed, "model": model,
            "split": split, "mae": rmse_value / 2, "mse": rmse_value ** 2, "rmse": rmse_value, "recovered": recovered}  # every contract column


def test_metrics_on_known_numbers():
    assert mae([1, 2, 3], [1, 2, 6]) == pytest.approx(1.0)  # mean of |0| + |0| + |3| = 1
    assert mse([1, 2, 3], [1, 2, 6]) == pytest.approx(3.0)  # (0 + 0 + 9) / 3
    assert rmse([1, 2, 3], [1, 2, 6]) == pytest.approx(np.sqrt(3.0))  # sqrt(MSE)
    with pytest.raises(ValueError):  # expect an error
        rmse([1, 2], [1, 2, 3])  # different sizes -> error


def test_results_csv_has_contract_columns_and_no_duplicates(fake_data, tmp_path):
    results = tmp_path / "results.csv"  # results file in a temp folder
    for _ in range(2):  # run the same dataset twice
        run_dataset("lawA_line", 0.05, None, 0, model_names=["LR", "DT"], data_dir=fake_data, results_path=results)  # LR and DT on fake data
    raw = pd.read_csv(results, dtype=str, keep_default_na=False)  # exactly what is in the file
    assert RESULT_COLUMNS == CONTRACT_COLUMNS  # the code's column list matches the contract
    assert list(raw.columns) == CONTRACT_COLUMNS  # the file's columns are exactly the contract's, in the same order
    assert len(raw) == 2 * 2 * 4  # 2 targets x 2 models x 4 splits; the second run added no rows
    assert not raw.duplicated(["law", "target", "noise", "n", "seed", "model", "split"]).any()  # no duplicates
    assert (raw["recovered"] == "").all() and set(raw["split"]) == {"train", "val", "test", "extrap"}  # baselines leave `recovered` empty
    numbers = raw[["mse", "rmse"]].astype(float)  # the two metrics are numbers
    np.testing.assert_allclose(numbers["mse"], numbers["rmse"] ** 2, rtol=1e-9)  # MSE = RMSE²
    assert set(raw["n"]) == {"70"}  # n = number of rows in the full training split


def test_upsert_replaces_only_the_same_key(tmp_path):
    path = tmp_path / "results.csv"  # results file in a temp folder
    upsert_results([_row("LR", "train", 1.0), _row("LR", "val", 2.0), _row("LR", "train", 4.0, target="beta2"),
                    _row("GP", "train", 0.1, True)], path)  # three LR rows and one GP row
    upsert_results([_row("LR", "train", 9.0)], path)  # LR re-run on beta1
    df = read_results(path)  # read the file again
    assert list(df.loc[(df["model"] == "LR") & (df["target"] == "beta1"), "rmse"]) == [9.0]  # beta1's old row is gone
    assert list(df.loc[(df["model"] == "LR") & (df["target"] == "beta2"), "rmse"]) == [4.0]  # the other target is untouched
    assert list(df.loc[df["model"] == "GP", "recovered"]) == ["True"]  # the GP row is untouched
    upsert_results([_row("LR", "train", 5.0, seed=1)], path)  # a different seed = a different run
    assert len(read_results(path)) == 4  # a new row was added, nothing deleted


def test_gp_rows_written_by_hand_are_kept(tmp_path):
    path = tmp_path / "results.csv"  # results file in a temp folder
    path.write_text("law,target,noise,n,seed,model,split,mae,mse,rmse,recovered\n"
                    "law1_gauge1loop_SM,beta1,0.10,700,0,GP,test,0.01,0.0004,0.02,true\n", encoding="utf-8")  # written directly by the GP teammate
    upsert_results([_row("LR", "test", 7.0, noise=0.1)], path)  # baseline rows of the same dataset
    df = read_results(path)  # read the file again
    assert sorted(df["model"]) == ["GP", "LR"]  # both rows exist
    gp = df[df["model"] == "GP"].iloc[0]  # the GP row
    assert (gp["noise"], gp["rmse"], gp["recovered"]) == (0.1, 0.02, "True")  # "0.10" and "true" were read correctly
    upsert_results([_row("GP", "test", 0.5, False, noise=0.10)], path)  # GP writes again -> the old row is replaced
    df = read_results(path)  # read the file again
    assert list(df.loc[df["model"] == "GP", "rmse"]) == [0.5]  # 0.10 and 0.1 are the same key


def test_equation_upsert_keys_include_the_target(tmp_path):
    path = tmp_path / "gp_equations.csv"  # temp equation file
    upsert_equation("law1_gauge1loop_SM", "beta1", 0.05, 700, 0, "0.026*g1**3", path)  # beta1's equation
    upsert_equation("law1_gauge1loop_SM", "beta2", 0.05, 700, 0, "-0.02*g2**3", path)  # beta2's equation
    upsert_equation("law1_gauge1loop_SM", "beta1", 0.05, 700, 0, "0.02596*g1**3", path)  # beta1 again: the old one is replaced
    table = read_equations(path)  # read the file again
    assert list(table.columns) == ["law", "target", "noise", "n", "seed", "equation"]  # equation contract
    assert table.set_index("target")["equation"].to_dict() == {"beta1": "0.02596*g1**3", "beta2": "-0.02*g2**3"}  # two targets, no duplicates


def test_upsert_leaves_other_rows_byte_identical(tmp_path):
    path = tmp_path / "results.csv"  # results file in a temp folder
    upsert_results([_row("LR", "train", 0.1 + 0.2), _row("DT", "test", 4.2629393237742534e-08)], path)  # awkward decimal values
    before = path.read_text(encoding="utf-8").splitlines()  # text after the first write
    upsert_results([_row("MLP", "test", 1.0, seed=1)], path)  # add another run
    after = path.read_text(encoding="utf-8").splitlines()  # text after the second write
    assert set(before) <= set(after) and len(after) == len(before) + 1  # old rows are byte-for-byte unchanged; only new rows were added

