"""Quick demo experiment (like Project Update 1): Group 1's 7 datasets, noise 5%, full training split, seed 0 (about 30 s).

Run: python -m experiments.update1 --style dark
Output: results/results.csv (upsert), results/update1/table.md, results/update1/figures/*.png
"""

import argparse  # CLI argument
import time
from pathlib import Path

import pandas as pd  # results table

from evaluation.data_io import PROJECT_ROOT, SPLITS, display_path, load_ground_truth, target_scales  # Group 1's data
from evaluation.results_io import format_number, markdown_table  # table helpers
from models.base import load_plugins  # plug-in loading (e.g. GP)
from models.baselines import add_common_arguments, run_dataset  # the one-dataset runner
from viz.plots import order_models, plot_gap_dumbbell, plot_law_slices  # figure

NOISE, SEED = 0.05, 0  # the demo's fixed setting (n = full training split)
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "update1"  # the table and figures go here


def rmse_table(results: pd.DataFrame, bold_best: bool = True):
    """Header and rows of the RMSE table: rows = (dataset, target, model), columns = splits; the best value per target is bold."""
    rmse = {(r.law, r.target, r.model, r.split): r.rmse for r in results.itertuples()}  # lookup dict
    models = order_models(results["model"])  # LR, DT, MLP (GP) order
    rows = []
    for law, target in dict.fromkeys(zip(results["law"], results["target"])):  # every target, in order of appearance
        best = {split: min(rmse[(law, target, m, split)] for m in models) for split in SPLITS}  # best RMSE per split
        for model in models:  # one row per model
            cells = []  # the row's four cells
            for split in SPLITS:  # one column per split
                text = format_number(rmse[(law, target, model, split)])  # RMSE with 4 significant digits
                is_best = bold_best and rmse[(law, target, model, split)] == best[split]  # is this the best in this split?
                cells.append(f"**{text}**" if is_best else text)  # best value in bold
            rows.append([law, target, model, *cells])  # dataset, target, model, then four splits
    return ["dataset", "target", "model", *SPLITS], rows  # (headers, rows)


def main(argv=None) -> dict:
    """Run the models on every dataset, then write the table and figures; return the written paths."""
    parser = argparse.ArgumentParser(description="Quick demo: baselines on all Group 1 datasets (noise 5%, full train, seed 0).")  # CLI parser
    parser.add_argument("--style", choices=["paper", "dark"], default="paper", help="figure style")  # paper = white, dark = dark background
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="folder for table.md and figures/")  # output folder
    add_common_arguments(parser)
    args = parser.parse_args(argv)
    load_plugins(args.plugin)
    start = time.perf_counter()
    truth = load_ground_truth(args.data_dir)  # Group 1's 7 datasets
    suffix = "" if args.metric_target == "true" else "_noisy"  # separate file name when scoring against noisy targets
    target_name = "the *_true columns" if args.metric_target == "true" else "the noisy targets"  # name shown in print and table
    setting = f"noise 5%, full training split, seed {SEED}"  # the demo setting, as text
    figures_dir = args.out_dir / "figures"  # figure folder
    rows, written, results_path = [], [], None  # all rows, written figures, results file
    for law, info in truth.items():  # each dataset once
        run = run_dataset(law, NOISE, None, SEED, model_names=args.models, metric_target=args.metric_target,
                          data_dir=args.data_dir, results_path=args.results)  # fit + upsert
        rows.extend(run.rows)
        results_path = run.results_path
        times = ", ".join(f"{name} {seconds:.1f}s" for name, seconds in run.seconds.items())  # fit time of each model
        print(f"[{law}] n = {run.n}, fitted: {times}")  # progress
        written.append(plot_law_slices(figures_dir / f"extrap_slice_{law}.png", law, info, run.models,
                                       subtitle=f"trained on {setting}", style=args.style))  # extrapolation figure
    results = pd.DataFrame(rows)  # all datasets in one table
    scales = target_scales(args.data_dir)  # std of every target (for error %)
    gap = results[results["split"].isin(["test", "extrap"])].copy()  # the two evaluation splits
    gap["error"] = [100 * r.rmse / scales[(r.law, r.target)] for r in gap.itertuples()]  # error (% of std)
    gap = gap.pivot_table(index=["law", "target", "model"], columns="split", values="error", sort=False).reset_index()  # test and extrap side by side
    written.append(plot_gap_dumbbell(figures_dir / f"interp_vs_extrap{suffix}.png", gap,
                                     title="Interpolation vs extrapolation error, every target",
                                     subtitle=f"{setting}; error = RMSE vs {target_name} as % of the target's std",
                                     style=args.style))  # inside vs outside figure
    headers, table_rows = rmse_table(results)  # Markdown table with bold best values
    table_path = args.out_dir / f"table{suffix}.md"  # table.md (or table_noisy.md)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    text = (f"# Quick demo: baseline RMSE\n\nSetting: {setting}. RMSE is measured against {target_name}. "
            f"Bold = best model for that target and split.\n\n{markdown_table(headers, table_rows)}\n")  # full text of table.md
    table_path.write_text(text, encoding="utf-8", newline="\n")  # utf-8 and "\n": the same file on every OS
    plain_headers, plain_rows = rmse_table(results, bold_best=False)  # plain version for the console
    widths = [max(len(str(row[i])) for row in [plain_headers, *plain_rows]) for i in range(len(plain_headers))]  # width of every column
    print()  # blank line
    for row in [plain_headers, *plain_rows]:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)))  # aligned columns
    print()  # blank line
    print(f"RMSE vs {target_name}; {setting}")
    print(f"results: {display_path(results_path)} ({len(rows)} rows upserted)")  # where the rows went
    print(f"table:   {display_path(table_path)}")
    for path in written:
        print(f"figure:  {display_path(path)}")
    print(f"total time: {time.perf_counter() - start:.1f} s")  # total time
    return {"table": table_path, "figures": written, "results": results_path}  # paths, used by the tests


if __name__ == "__main__":  # only when run as a script
    main()
