"""Tests of the final experiment: the --quick grid end to end, the GP plug-in point, the summary and the findings."""

import shutil  # to copy a results file
import subprocess  # to run pdflatex (if installed)

import numpy as np  # number comparisons
import pandas as pd  # hand-made tables
import pytest  # test framework

import models.gp_plugin_example as gp_plugin  # the GP wrapper template
from evaluation.data_io import SPLITS, load_dataset, split_arrays  # dataset reading
from evaluation.results_io import read_equations, read_results, upsert_equation, upsert_results  # the two results files
from evaluation.summary import (SUMMARY_COLUMNS, compute_findings, format_mean_std, linear_targets,
                                summarize)  # summary and findings
from experiments import run_grid  # grid script
from helpers import FAKE_TRUTH, assert_png  # fake dataset and PNG check
from models.base import register  # registry
from models.baselines import run_dataset  # the one-dataset runner
from viz import make_plots  # final plot script
from viz.make_plots import find_gp_equations  # function that finds GP equations

TARGETS = [(law, t) for law, info in FAKE_TRUTH.items() for t in info["targets"]]  # (law, target) pairs of the fake data


@pytest.fixture(scope="module")
def quick_run(fake_data, tmp_path_factory):
    """Run the --quick grid once; every test in this file uses its output (saves time)."""
    root = tmp_path_factory.mktemp("quick")  # temp folder
    info = run_grid.main(["--quick", "--results", str(root / "results.csv"), "--data-dir", str(fake_data)])  # quick grid
    return root, info  # (folder, run summary)


def _plots(results, out, data, *extra):
    """Small helper to run make_plots."""
    return make_plots.main(["--results", str(results), "--out-dir", str(out), "--data-dir", str(data), *extra])  # make_plots command line


def test_quick_grid_and_make_plots_run_end_to_end(quick_run, fake_data, tmp_path):
    root, info = quick_run  # quick-grid folder and summary
    assert (info["runs"], info["rows"]) == (2 * 4, 3 * 4 * 3 * 4)  # 2 laws x 4 noise levels; 3 targets x 4 noise x 3 models x 4 splits
    results = read_results(root / "results.csv")  # the written results file
    assert set(results["model"]) == {"LR", "DT", "MLP"} and set(results["seed"]) == {0}  # three baselines, one seed
    assert sorted(results["noise"].unique()) == [0.0, 0.01, 0.05, 0.1]  # all four noise levels present
    out = _plots(root / "results.csv", tmp_path / "out", fake_data, "--style", "paper")  # tables + figures + findings (without GP)
    summary = pd.read_csv(out["tables"]["csv"])  # summary.csv
    assert list(summary.columns) == SUMMARY_COLUMNS  # fixed columns
    assert len(summary) == 3 * 3 * 4 * 4  # target × model × noise × split
    for kind in ("md", "tex"):  # Markdown and LaTeX tables
        text = out["tables"][kind].read_text(encoding="utf-8")  # table text
        assert "MLP" in text and "beta1" in text and "u2" in text  # models and targets present
    figures = tmp_path / "out" / "figures" / "paper"  # figure folder of the paper style
    for law in FAKE_TRUTH:  # two figures per law (only one n in quick mode, so no n-plot)
        assert_png(figures / f"rmse_vs_noise_{law}.png")  # noise plot
        assert_png(figures / f"extrap_slice_{law}.png")  # slice plot
        assert not (figures / f"rmse_vs_n_{law}.png").exists()  # no n-plot with a single n
    assert_png(figures / "interp_vs_extrap.png")  # every target's inside vs outside figure
    assert out["figures"][figures / "extrap_slice_lawB_cubic.png"] == ["true law", "LR", "DT", "MLP"]  # no GP
    findings = out["findings"].read_text(encoding="utf-8")  # FINDINGS.md
    assert "Extrapolation gap" in findings and "Noise" in findings  # these findings can be computed even with one seed
    assert "no rows with model = GP yet" in findings  # the absence of GP is stated clearly


def test_full_grid_blocks_make_the_sample_efficiency_plot(fake_data, tmp_path):
    info = run_grid.main(["--noise", "0.05", "--n", "25", "--seeds", "0", "1", "--models", "LR", "DT",
                          "--results", str(tmp_path / "results.csv"), "--data-dir", str(fake_data)])  # small two-block grid
    assert info["runs"] == 2 * 1 * 2 + 2 * 1 * 2  # block A: 2 laws x 1 noise x 2 seeds; block B: 2 laws x 1 n x 2 seeds
    results = read_results(tmp_path / "results.csv")  # the written results
    assert sorted(results["n"].unique()) == [25, 70]  # small n and the full training split
    out = _plots(tmp_path / "results.csv", tmp_path / "out", fake_data, "--style", "dark")  # figure
    assert_png(tmp_path / "out" / "figures" / "dark" / "rmse_vs_n_lawA_line.png")  # the n-plot now exists
    assert "Training size" in out["findings"].read_text(encoding="utf-8")  # sample-efficiency finding
    with pytest.raises(SystemExit):  # an unknown dataset name stops argparse
        run_grid.main(["--laws", "not_a_law", "--data-dir", str(fake_data), "--results", str(tmp_path / "x.csv")])  # SystemExit should be raised here


def test_fake_gp_row_and_equation_show_up_in_tables_and_figures(quick_run, fake_data, tmp_path):
    root, _ = quick_run  # quick-grid folder
    results = tmp_path / "results.csv"  # this test's own copy
    shutil.copy(root / "results.csv", results)  # copy the baseline results
    fake = [{"law": "lawB_cubic", "target": "beta1", "noise": noise, "n": 70, "seed": 0, "model": "GP", "split": split,
             "mae": 1e-5, "mse": 4e-10, "rmse": 2e-5, "recovered": True}
            for noise in (0.0, 0.01, 0.05, 0.10) for split in SPLITS]  # a fake GP row (tests the GP path before the real GP exists)
    upsert_results(fake, results)  # written the way Group 3 writes it
    upsert_equation("lawB_cubic", "beta1", 0.05, 70, 0, "0.03*g1**3 - 0.01*g1*g2", results.with_name("gp_equations.csv"))  # GP's "found" equation
    out = _plots(results, tmp_path / "out", fake_data, "--style", "dark", "--laws", "lawB_cubic")  # lawB only
    gp = out["summary"][out["summary"]["model"] == "GP"]  # GP rows in the summary
    assert len(gp) == 4 * 4 and (gp["recovered_rate"] == 1.0).all()  # 4 noise x 4 splits; all recovered
    assert "| GP |" in out["tables"]["md"].read_text(encoding="utf-8")  # GP in the Markdown table
    assert " & GP & " in out["tables"]["tex"].read_text(encoding="utf-8")  # GP in the LaTeX table
    figures = tmp_path / "out" / "figures" / "dark"  # figure folder of the dark style
    assert out["figures"][figures / "extrap_slice_lawB_cubic.png"] == ["true law", "LR", "DT", "MLP", "GP"]  # GP's curve in the slice figure
    assert "GP" in out["figures"][figures / "rmse_vs_noise_lawB_cubic.png"]  # GP's line in the noise plot
    assert "GP" in out["figures"][figures / "interp_vs_extrap.png"]  # GP in the inside vs outside figure
    for path in out["figures"]:  # every written figure
        assert_png(path)  # all figures written correctly
    findings = out["findings"].read_text(encoding="utf-8")  # FINDINGS.md
    assert "**GP**" in findings and "found exactly the true terms in 1 of 1 runs" in findings  # the GP finding


def test_bad_gp_equation_is_skipped_not_fatal(quick_run, fake_data, tmp_path, capsys):
    root, _ = quick_run  # quick-grid folder
    upsert_equation("lawA_line", "u1", 0.05, 70, 0, "3 - 0.5*time", tmp_path / "eq.csv")  # there is no input called "time"
    out = _plots(root / "results.csv", tmp_path / "out", fake_data, "--equations", str(tmp_path / "eq.csv"),
                 "--laws", "lawA_line")  # lawA only
    figure = tmp_path / "out" / "figures" / "paper" / "extrap_slice_lawA_line.png"  # the figure must still be drawn
    assert out["figures"][figure] == ["true law", "LR", "DT", "MLP"]  # GP dropped, baselines kept
    assert "skipping the GP equation for lawA_line/u1" in capsys.readouterr().out  # a warning was printed


def test_find_gp_equations_prefers_the_exact_dataset(tmp_path):
    path = tmp_path / "gp_equations.csv"  # temp equation file
    upsert_equation("lawA_line", "u1", 0.10, 25, 3, "3 - 0.49*t", path)  # an equation from another setting
    found, notes = find_gp_equations(read_equations(path), "lawA_line", ["u1", "u2"], 0.05, 70, 0)  # no exact match
    assert found == {"u1": "3 - 0.49*t"} and "noise 0.1, n = 25, seed 3" in notes[0]  # takes the closest and says where it came from
    upsert_equation("lawA_line", "u1", 0.05, 70, 0, "3 - 0.5*t", path)  # now add the exact dataset's equation
    assert find_gp_equations(read_equations(path), "lawA_line", ["u1"], 0.05, 70, 0) == ({"u1": "3 - 0.5*t"}, [])  # the exact one is chosen


def test_gp_wrapper_plugs_into_the_runner(fake_data, tmp_path, clean_registry, monkeypatch):
    truth = {t: eq for info in FAKE_TRUTH.values() for t, eq in info["equations"].items()}  # target -> true equation
    calls = []  # how many times gp_search was called

    def fake_search(X_train, y_train, X_val, y_val, input_names, seed):  # fake GP: returns the true law
        calls.append(list(input_names))  # which inputs it was called with
        target = {"t": ["u1", "u2"][len(calls) - 1]}.get(input_names[0], "beta1")  # lawA: first u1, then u2
        return truth[target]  # the true equation of that target

    monkeypatch.setattr(gp_plugin, "gp_search", fake_search)  # replace the template's gp_search
    register("GP", gp_plugin.make_gp)  # what --plugin models.gp_plugin_example does
    run = run_dataset("lawA_line", 0.05, None, 0, model_names=["GP"], data_dir=fake_data,
                      results_path=tmp_path / "results.csv")  # GP only
    assert run.models[("u2", "GP")].equation_ == "1 + 2*t"  # the wrapper kept the equation
    results = read_results(tmp_path / "results.csv")  # the written results
    assert len(results) == 2 * 4 and results["rmse"].max() < 1e-9  # 2 targets x 4 splits; the equation is right, so error ~ 0
    assert set(results["recovered"]) == {"True"}  # recovery check: matched the true law
    equations = read_equations(tmp_path / "gp_equations.csv")  # equation file written next to the results
    assert equations[["target", "equation"]].values.tolist() == [["u1", "3 - 0.5*t"], ["u2", "1 + 2*t"]]  # equations of both targets
    assert gp_plugin.equation_recovered("3 - 0.45*t", "lawA_line", "u1", data_dir=fake_data) is False  # a wrong slope is caught


def test_gp_template_fails_loudly_until_it_is_filled_in(fake_data):
    X, y, _ = split_arrays(load_dataset("lawB_cubic", 0.05, fake_data), ["g1", "g2"], "beta1", "train")  # train set
    model = gp_plugin.make_gp(seed=0, law="lawB_cubic", target="beta1", input_names=["g1", "g2"], data_dir=fake_data)  # template wrapper
    with pytest.raises(NotImplementedError):  # gp_search is still empty
        model.fit(X, y, X, y)  # NotImplementedError should be raised here


def _synthetic_results() -> pd.DataFrame:
    """Hand-made results whose answers are known in advance (to test the findings logic)."""
    rows = []  # results row
    for law, target in (("lawA_line", "u1"), ("lawB_cubic", "beta1")):  # two targets
        for noise, n in ((0.01, 70), (0.1, 70), (0.05, 70), (0.05, 25)):  # settings of block A and block B
            for seed, factor in ((0, 0.9), (1, 1.1)):  # two seeds: values ±10%
                linear = law == "lawA_line"  # lawA's true law is linear
                values = {("LR", "test"): 0.5 if linear else 10.0, ("LR", "extrap"): 1.5 if linear else 40.0,
                          ("MLP", "test"): 20 * noise * (70 / n), ("MLP", "extrap"): 20.0}  # known values
                for (model, split), value in values.items():  # every (model, split)
                    v = value if model == "LR" else factor * value  # LR has no seed-to-seed spread
                    rows.append({"law": law, "target": target, "noise": noise, "n": n, "seed": seed, "model": model,  # one results row
                                 "split": split, "mae": v / 2, "mse": v ** 2, "rmse": v, "recovered": ""})
    return pd.DataFrame(rows)  # a table like results


def test_summarize_gives_mean_sample_std_and_error_percent():
    scales = {("lawA_line", "u1"): 2.0, ("lawB_cubic", "beta1"): 50.0}  # target std (given by hand)
    summary = summarize(_synthetic_results(), scales, FAKE_TRUTH)  # mean ± std over seeds
    row = summary[(summary["law"] == "lawB_cubic") & (summary["model"] == "MLP") & (summary["noise"] == 0.1)
                  & (summary["split"] == "test")].iloc[0]  # one specific group
    assert row["n_seeds"] == 2 and row["rmse_mean"] == pytest.approx(2.0)  # (1.8 + 2.2) / 2
    assert row["rmse_std"] == pytest.approx(np.sqrt(0.08))  # sample std: sqrt((0.2² + 0.2²) / 1)
    assert row["nrmse_mean"] == pytest.approx(100 * 2.0 / 50.0)  # error (%) = 100 × RMSE ÷ std
    assert np.isnan(row["recovered_rate"])  # baselines have no recovered value
    assert format_mean_std(10.0, 1.4) == "10.0 ± 1.4" and format_mean_std(0.5412) == "0.541"  # ordinary size
    assert format_mean_std(3.214e-4, 1.2e-5) == "(3.21 ± 0.12)e-04"  # very small value
    assert format_mean_std(3.214e-4, 1.2e-5, tex=True) == "$(3.21 \\pm 0.12)\\times10^{-4}$"  # LaTeX form


def test_findings_match_hand_computed_numbers():
    scales = {("lawA_line", "u1"): 1.0, ("lawB_cubic", "beta1"): 100.0}  # keep error (%) simple
    summary = summarize(_synthetic_results(), scales, FAKE_TRUTH)  # summary
    bullets, skipped = compute_findings(summary, 0.05, linear_targets(FAKE_TRUTH))  # findings
    text = "\n".join(bullets)  # all bullets as one text
    assert linear_targets(FAKE_TRUTH) == {("lawA_line", "u1"), ("lawA_line", "u2")}  # lawA is linear, lawB is not
    assert "LR has the lowest `test` RMSE on 1 of 2 targets, MLP on 1 of 2" in text  # lawA: LR (0.5 < 1.0), lawB: MLP (1.0 < 10)
    assert "`extrap` RMSE is LR 3.5×, MLP 20× the `test` RMSE" in text  # LR: √(3 × 4) ≈ 3.46; MLP: √(20 × 20) = 20
    assert "in 4 of 4 target-model pairs" in text  # the error grew outside in all four pairs
    assert "median `extrap` error is LR 150%, MLP 2000%; on the 1 nonlinear targets it is LR 40%, MLP 20%" in text  # error (%) = 100 × RMSE ÷ std
    assert "LR extrapolates best only where its straight-line form matches the law; elsewhere MLP is best" in text  # the data support this
    assert "LR has the highest `extrap` RMSE on 1 of 2 targets, MLP on 1 of 2" in text  # worst outside: MLP on lawA, LR on lawB
    assert "from 1% to 10% noise multiplies `test` RMSE by LR 1.0×, MLP 10×" in text  # MLP: 0.2 → 2
    assert "cuts `test` RMSE by LR 1.0×, MLP 2.8×, but `extrap` RMSE by only LR 1.0×, MLP 1.0×" in text  # MLP: 2.8 -> 1.0 (inside), 20 -> 20 (outside)
    assert "LR 0.0%, MLP 14.1%" in text and "LR gave the same result for every seed" in text  # MLP: std ÷ mean = 0.1·√2 ≈ 14.1%
    assert len(bullets) == 7 and any("GP comparison" in item for item in skipped)  # no GP, so 7 findings


def test_summary_tex_compiles_when_latex_is_installed(quick_run, fake_data, tmp_path):
    if shutil.which("pdflatex") is None:  # skipped without LaTeX (most laptops)
        pytest.skip("pdflatex is not installed")  # no LaTeX
    root, _ = quick_run  # quick-grid folder
    out = _plots(root / "results.csv", tmp_path / "out", fake_data)  # build the tables
    main = tmp_path / "main.tex"  # small LaTeX document
    main.write_text("\\documentclass{article}\\usepackage{booktabs}\\usepackage{longtable}\\begin{document}"  # include the table with \input
                    f"\\input{{{out['tables']['tex'].as_posix()}}}\\end{{document}}\n", encoding="utf-8")
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", main.name], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)  # compile
    assert done.returncode == 0, done.stdout[-2000:]  # a PDF was produced without errors
