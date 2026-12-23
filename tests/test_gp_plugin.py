"""Tests of Group 3's pieces inside Group 2's framework: the GP engine, the recovery grading,
the real GP plug-in, and the fix to the template's numerical recovery check.

Each test uses a tiny example whose right answer we know, so a failure points at one component.
"""

import json  # to write a small answer key for the template test

import numpy as np  # arrays
import pytest  # test framework

import models.gp_plugin as gp_plugin  # the real GP plug-in
import models.gp_plugin_example as template  # the template (its recovery check was fixed)
from evaluation.recovery import compare  # term-by-term grading
from evaluation.results_io import read_equations, read_recovery, read_results  # files the plug-in writes
from models.base import register  # registry
from models.baselines import run_dataset  # the one runner used by every model
from models.gp_engine import GPRegressor, evaluate, subtree_end  # GP internals


def test_gp_tree_evaluation_and_structure():
    """A prefix list is evaluated exactly like the formula it stands for."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    tree = ["add", "mul", "x0", "x0", "div", 2.5, "x1"]  # x0*x0 + 2.5/x1
    np.testing.assert_allclose(evaluate(tree, X), X[:, 0] ** 2 + 2.5 / X[:, 1])
    assert subtree_end(tree, 0) == len(tree)  # the list is exactly one complete tree


def test_gp_finds_a_cubic_law_on_clean_data():
    """GP must rediscover y = 0.0443*g^3 (the shape of a one-loop beta function) from data alone."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.3, 1.1, size=(120, 1))
    y = 0.0443 * X[:, 0] ** 3
    gp = GPRegressor(pop_size=300, generations=60, seed=0).fit(X[:90], y[:90], X[90:], y[90:], names=["g"])
    result = compare(str(gp.sympy_expression(digits=6)), "0.0443*g**3", ["g"], X[:90], y[:90])
    assert result["exact"], gp.sympy_expression()


@pytest.mark.parametrize("found, level", [
    ("0.0443*g1**3 - 0.001*g1*g2", "exact"),  # same terms, same coefficients
    ("0.050*g1**3 - 0.001*g1*g2", "structure"),  # same terms, one coefficient 13% off
    ("0.0443*g1**3", "main_terms"),  # the tiny true term is missing, the big one is found
    ("0.0443*g1**3 - 0.001*g1*g2 + 0.02*g2**2", "fail"),  # a wrong extra term
    ("0.0443*g1**3/g2", "fail"),  # not a polynomial -> cannot be the law
])
def test_recovery_grades(found, level):
    """The four grades of the recovery check, strictest first. The true law has one big term and one
    tiny term (well under 5% of the signal), like Law 3's one-loop + two-loop parts."""
    rng = np.random.default_rng(1)
    X = rng.uniform(0.3, 1.1, size=(300, 2))
    true = "0.0443*g1**3 - 0.001*g1*g2"
    y = 0.0443 * X[:, 0] ** 3 - 0.001 * X[:, 0] * X[:, 1]  # noise-free target values
    assert gp_plugin.grade(compare(found, true, ["g1", "g2"], X, y)) == level


def test_gp_plugin_runs_through_group2_runner(fake_data, tmp_path, clean_registry, monkeypatch):
    """GP goes through the SAME runner as the baselines and writes all three files."""
    monkeypatch.setitem(gp_plugin.GP_SETTINGS, "pop_size", 300)  # smaller search, so the test is quick
    monkeypatch.setitem(gp_plugin.GP_SETTINGS, "generations", 60)
    register("GP", gp_plugin.make_gp)  # what --plugin models.gp_plugin does
    results_path = tmp_path / "results.csv"
    run = run_dataset("lawB_cubic", 0.0, None, 0, model_names=["GP"], data_dir=fake_data, results_path=results_path)
    model = run.models[("beta1", "GP")]
    assert model.recovery_["grade"] in ("exact", "structure") and model.recovered_ is True
    results = read_results(results_path)
    assert set(results["model"]) == {"GP"} and set(results["recovered"]) == {"True"}
    extrap = results[results["split"] == "extrap"]["rmse"].iloc[0]
    assert extrap < 1e-6  # the right equation extrapolates (almost) perfectly
    assert len(read_equations(results_path.with_name("gp_equations.csv"))) == 1
    recovery = read_recovery(results_path.with_name("gp_recovery.csv"))
    assert list(recovery["grade"]) == [model.recovery_["grade"]]


def test_template_recovery_check_is_not_fooled_by_a_large_offset(tmp_path):
    """Regression test for the fix: a 1% wrong slope on a law with a big constant (like 1/alpha ~ 60)
    used to pass because the tolerance was measured against the values' size, not their spread."""
    truth = {"lawC": {"title": "line with a big offset", "inputs": ["t"], "targets": ["a"],
                      "equations": {"a": "60 - 0.65*t"}, "train_range": [[0.0, 28.0]],
                      "extrap_range": [[0.0, 35.0]]}}
    (tmp_path / "ground_truth.json").write_text(json.dumps(truth), encoding="utf-8")
    assert template.equation_recovered("60 - 0.65*t", "lawC", "a", data_dir=tmp_path) is True
    assert template.equation_recovered("60 - 0.6565*t", "lawC", "a", data_dir=tmp_path) is False  # slope 1% off
