"""End-to-end tests of the plot styles and the quick demo (experiments.update1)."""

import matplotlib.image as mpimg  # to read PNG pixels
import numpy as np  # number comparisons
import pytest  # test framework
from matplotlib.colors import to_rgb  # hex colour -> (r, g, b)

from evaluation.data_io import SPLITS  # list of splits
from evaluation.results_io import read_results  # reading the results file
from experiments import update1  # demo script
from helpers import FAKE_TRUTH, assert_png  # fake dataset and PNG check
from viz.plots import STYLES, plot_slices  # styles and the slice plot


def _panel(xs):
    """A fake slice panel."""
    return {"title": "demo", "xs": xs, "y_true": xs ** 2, "curves": {"LR": 10 * xs - 15, "GP": xs ** 2},
            "train_range": (2, 8), "xlabel": "x", "ylabel": "y"}  # true law, LR and GP


@pytest.mark.parametrize("style", ["paper", "dark"])
def test_plot_styles_set_the_background(tmp_path, style):
    xs = np.linspace(0, 10, 50)  # x values
    path = plot_slices(tmp_path / f"{style}.png", [_panel(xs), _panel(xs)], title="demo", style=style)  # figure with two panels
    assert_png(path)  # the PNG was written correctly
    corner = mpimg.imread(path)[0, 0, :3]  # colour of the top-left pixel
    np.testing.assert_allclose(corner, to_rgb(STYLES[style]["surface"]), atol=0.01)  # paper = white, dark = dark


def test_plot_rejects_unknown_style(tmp_path):
    with pytest.raises(ValueError):  # expect an error
        plot_slices(tmp_path / "x.png", [_panel(np.linspace(0, 1, 5))], title="t", style="neon")  # unknown style


def test_update1_runs_end_to_end(fake_data, tmp_path):
    out_dir, results = tmp_path / "update1", tmp_path / "results.csv"  # output in a temp folder
    common = ["--out-dir", str(out_dir), "--results", str(results), "--data-dir", str(fake_data)]  # options shared by the two runs
    update1.main(["--style", "dark", *common])  # the whole demo experiment
    table = (out_dir / "table.md").read_text(encoding="utf-8")  # the written table.md
    for law, info in FAKE_TRUTH.items():  # every fake law
        assert_png(out_dir / "figures" / f"extrap_slice_{law}.png")  # each law's extrapolation figure
        for target in info["targets"]:  # every target
            assert f"| {law} | {target} |" in table  # appears in the table
    for name in ("LR", "DT", "MLP", *SPLITS):  # every model and split
        assert name in table  # appears in the table
    assert_png(out_dir / "figures" / "interp_vs_extrap.png")  # inside vs outside figure
    df = read_results(results)  # the written results file
    assert len(df) == 3 * 3 * len(SPLITS)  # 3 targets x 3 models x 4 splits = 36 rows
    assert set(df["model"]) == {"LR", "DT", "MLP"} and set(df["noise"]) == {0.05}  # three baselines, noise 5%
    assert np.isfinite(df[["mae", "mse", "rmse"]].to_numpy()).all()  # no nan/inf
    update1.main(["--style", "paper", "--models", "LR", "DT", *common])  # run again (paper style)
    assert len(read_results(results)) == 3 * 3 * len(SPLITS)  # no duplicated rows
