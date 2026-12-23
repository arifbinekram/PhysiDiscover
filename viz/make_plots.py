"""Final tables, figures and FINDINGS.md, all built from the results CSV.

Run: python -m viz.make_plots --style paper      (white figures, for the report)
     python -m viz.make_plots --style dark       (dark figures, for screens)
Rows with model = GP appear in every table and plot automatically; GP-only figures (recovery map, equation table) are added by viz/gp_figures.py.
"""

import argparse  # CLI argument
import time  # timing
from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # number comparisons

from evaluation.data_io import (DEFAULT_DATA_DIR, PROJECT_ROOT, display_path, evaluate_equation,
                                load_ground_truth, slice_grid, target_scales)  # Group 1's data
from evaluation.results_io import (DEFAULT_RESULTS, equations_path_for, read_equations, read_results,
                                   recovery_path_for)  # reading the two CSV files
from evaluation.summary import (at_full, full_sizes, linear_targets, percent, pick_reference, stat_text,
                                summarize, write_findings, write_summary_tables)  # summary tables and findings
from models.base import MODELS  # which models can be re-fitted
from models.baselines import run_dataset  # re-fit the baselines for the slice figures
try:
    from viz.gp_figures import write_gp_outputs  # GP-only outputs (recovery map, equation table); Group 3's file
except ImportError:  # a copy without Group 3's GP files (e.g. Group 2's part on its own): skip the GP-only outputs
    write_gp_outputs = None
from viz.plots import order_models, plot_gap_dumbbell, plot_law_slices, plot_metric_grid  # figure

BASELINES = ("LR", "DT", "MLP")  # models re-fitted and drawn in the slice figures
COLUMN_TITLES = {"test": "test (inside training range)", "extrap": "extrap (outside training range)"}  # titles of the two columns


def grid_rows(summary, law: str, x_column: str, x_values) -> dict:
    """Data for the line grid: {target: {split: {model: (x, mean, std)}}}; mean/std = error (%)."""
    part = summary[summary["law"] == law]  # this dataset's summary
    rows = {}  # target -> its columns
    for target in dict.fromkeys(part["target"]):  # one row per target
        cells = {}  # split -> model -> line
        for split in COLUMN_TITLES:  # test, then extrap
            chosen = part[(part["target"] == target) & (part["split"] == split)]  # this target and split
            series = {}  # model → (x, mean, std)
            for model in order_models(chosen["model"]):  # LR, DT, MLP, GP order
                line = chosen[chosen["model"] == model].set_index(x_column).reindex(list(x_values))  # sorted in x order
                keep = line["nrmse_mean"].notna().to_numpy()  # x values that have data
                positions = np.arange(len(x_values)) if x_column == "noise" else np.asarray(x_values, dtype=float)  # x positions (noise levels are spaced evenly)
                series[model] = (positions[keep], line["nrmse_mean"].to_numpy()[keep],
                                 line["nrmse_std"].to_numpy()[keep])  # the line's three arrays
            cells[split] = series  # all lines of this column
        rows[target] = cells  # this row's data
    return rows  # the whole grid


def find_gp_equations(equations, law: str, targets, noise: float, n: int, seed: int):
    """Find GP's equation for the slice figure: the exact same dataset first, otherwise the closest setting for that target.

    Returns ({target: equation}, [notes]); a note says when an equation comes from another setting.
    """
    found, notes = {}, []  # target -> equation, and explanations
    for target in targets:
        rows = equations[(equations["law"] == law) & (equations["target"] == target)]  # every equation of this target
        if rows.empty:  # no GP equation yet
            continue
        rank = ((~np.isclose(rows["noise"].to_numpy(dtype=float), noise)).astype(int)
                + (rows["n"].to_numpy() != n).astype(int) + (rows["seed"].to_numpy() != seed).astype(int))  # how many things differ (0 = exact match)
        row = rows.iloc[int(np.argmin(rank))]  # closest row
        found[target] = row["equation"]
        if rank.min() > 0:  # not the exact dataset
            notes.append(f"GP {target} from noise {row['noise']:g}, n = {row['n']}, seed {row['seed']}")  # say where it came from
    return found, notes  # equations and notes


def main(argv=None) -> dict:
    """Write the tables, figures and FINDINGS.md; return what was written."""
    parser = argparse.ArgumentParser(description="Final tables, figures and findings from the results CSV.")  # CLI parser
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="results CSV")  # which results file
    parser.add_argument("--equations", type=Path, default=None,
                        help="GP equations CSV (default: gp_equations.csv next to the results CSV)")  # GP equation file
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results", help="output folder")  # where to write
    parser.add_argument("--style", choices=["paper", "dark"], default="paper", help="figure style")  # paper or dark
    parser.add_argument("--laws", nargs="+", default=["all"], help="only these datasets (default: all)")  # law filter
    parser.add_argument("--ref-noise", type=float, default=0.05, help="noise level held fixed in the n plots")  # reference noise
    parser.add_argument("--slice-seed", type=int, default=0, help="seed of the baselines drawn in the slice figures")  # seed of the slice figures
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Group 1's data folder")  # Group 1's data folder
    args = parser.parse_args(argv)
    start = time.perf_counter()
    results = read_results(args.results)  # all rows (baselines + GP if present)
    if "all" not in args.laws:  # --laws given
        results = results[results["law"].isin(args.laws)]  # only those datasets
    if results.empty:  # nothing to draw
        parser.error(f"no matching rows in {args.results}; run `python -m experiments.run_grid --quick` first")  # and say what to do
    truth = load_ground_truth(args.data_dir)  # Group 1's answer key
    summary = summarize(results, target_scales(args.data_dir), truth)  # mean ± std over seeds
    ref_noise = pick_reference(at_full(summary)["noise"], args.ref_noise)  # 0.05 if present, otherwise the middle level
    tables = write_summary_tables(summary, args.out_dir / "tables", ref_noise)  # summary.csv / .md / .tex
    equations_path = equations_path_for(args.results) if args.equations is None else args.equations  # default: next to the results file
    equations = read_equations(equations_path)  # GP equations (empty if the file does not exist)
    figures_dir = args.out_dir / "figures" / args.style  # paper and dark in separate folders
    figures = {}  # written figure -> names of the series drawn in it
    sizes = full_sizes(summary)  # dataset -> full training size
    for law in dict.fromkeys(summary["law"]):  # every dataset, in ground-truth order
        part = summary[summary["law"] == law]  # this dataset's summary
        full = part[part["n"] == sizes[law]]  # full-training-split rows
        noises = sorted(full["noise"].unique())  # noise levels for the x-axis
        rows = grid_rows(full, law, "noise", noises)  # data for error vs noise
        path = plot_metric_grid(figures_dir / f"rmse_vs_noise_{law}.png", rows, columns=COLUMN_TITLES,
                                xlabel="noise level (% of each value)", title=f"{law}: error vs noise level",
                                subtitle=f"full training split (n = {sizes[law]}); {stat_text(full['n_seeds'])}",
                                xticks=range(len(noises)), xticklabels=[percent(v) for v in noises], style=args.style)  # noise plot
        figures[path] = order_models(m for cells in rows.values() for s in cells.values() for m in s)  # manifest: which models are drawn
        at_ref = part[np.isclose(part["noise"], ref_noise)]  # rows at the reference noise
        n_values = sorted(at_ref["n"].unique())  # training sizes for the x-axis
        if len(n_values) >= 2:  # needs at least two sizes
            rows = grid_rows(at_ref, law, "n", n_values)  # data for error vs n
            path = plot_metric_grid(figures_dir / f"rmse_vs_n_{law}.png", rows, columns=COLUMN_TITLES,
                                    xlabel="training size n (rows of the train split)", xscale="log",
                                    title=f"{law}: error vs training size",
                                    subtitle=f"noise {percent(ref_noise)}; {stat_text(at_ref['n_seeds'])}",
                                    xticks=n_values, xticklabels=[str(v) for v in n_values], style=args.style)  # n plot
            figures[path] = order_models(m for cells in rows.values() for s in cells.values() for m in s)  # manifest
        if law not in truth:  # no slice without an answer-key entry
            continue
        names = [m for m in BASELINES if m in set(part["model"]) and m in MODELS]  # baselines that have results
        run = run_dataset(law, ref_noise, None, args.slice_seed, model_names=names, data_dir=args.data_dir,
                          save=False)  # re-fit on the reference dataset (nothing is written to the results file)
        found, notes = find_gp_equations(equations, law, truth[law]["targets"], ref_noise, sizes[law], args.slice_seed)  # GP's equations
        for target in list(found):  # check every equation first
            try:
                evaluate_equation(found[target], truth[law]["inputs"], slice_grid(truth[law], law, target, 5)[2])  # can it be evaluated?
            except Exception as error:  # unparsable or unknown names -> draw without GP
                print(f"warning: skipping the GP equation for {law}/{target} ({found[target]!r}): {error}")  # which equation failed
                del found[target]  # drop this GP curve
                notes = [note for note in notes if not note.startswith(f"GP {target} ")]  # and its note
        subtitle = f"baselines trained on noise {percent(ref_noise)}, full training split, seed {args.slice_seed}"  # which dataset
        if found:  # GP curves present
            subtitle += "; dashed = GP equation" + (f" ({'; '.join(notes)})" if notes else "")  # explain the dashed GP curve in the subtitle
        path = plot_law_slices(figures_dir / f"extrap_slice_{law}.png", law, truth[law], run.models,
                               equations=found, subtitle=subtitle, style=args.style)  # true law + baseline + GP
        figures[path] = ["true law", *order_models([*names, *(["GP"] if found else [])])]  # manifest: series names
        print(f"[{law}] figures written (slice: {', '.join(figures[path][1:])})", flush=True)  # progress
    ref = at_full(summary)  # full training split
    ref = ref[np.isclose(ref["noise"], ref_noise) & ref["split"].isin(["test", "extrap"])]  # the reference setting's two splits
    if len(ref):
        gap = ref.pivot_table(index=["law", "target", "model"], columns="split", values="nrmse_mean", sort=False).reset_index()  # test and extrap side by side
        path = plot_gap_dumbbell(figures_dir / "interp_vs_extrap.png", gap,
                                 title="Interpolation vs extrapolation error, every target",
                                 subtitle=f"noise {percent(ref_noise)}, full training split; "
                                          f"{stat_text(ref['n_seeds']).replace(' ± std', '')}; "
                                          "error = RMSE as % of the target's std", style=args.style)  # every target's jump
        figures[path] = order_models(gap["model"])  # manifest: which models
    findings = write_findings(summary, results, args.out_dir / "FINDINGS.md", ref_noise, linear_targets(truth))  # FINDINGS.md
    # GP-only outputs: recovery map + equation table, and extra bullets appended to FINDINGS.md.
    order = [(law, target) for law in truth for target in truth[law]["targets"] if law in set(results["law"])]
    gp = (write_gp_outputs(recovery_path_for(args.results), args.out_dir / "tables", figures_dir, order, args.style)
          if write_gp_outputs else {"figure": None, "table": None, "bullets": []})  # nothing to add without GP
    if gp["figure"] is not None:
        figures[gp["figure"]] = ["GP"]  # manifest
        tables["gp_equations"] = gp["table"]
    if gp["bullets"]:  # insert the GP bullets after the other findings (before "Not computed:", if present)
        text = findings.read_text(encoding="utf-8")
        extra = "".join(f"- {bullet}\n" for bullet in gp["bullets"])
        marker = "\nNot computed:"
        text = text.replace(marker, "\n" + extra + marker, 1) if marker in text else text.rstrip("\n") + "\n" + extra
        findings.write_text(text, encoding="utf-8", newline="\n")
    models = ", ".join(order_models(results["model"]))  # models in the results
    print(f"rows: {len(results)} from {display_path(args.results)} (models: {models})")  # which data were used
    print(f"tables:   {', '.join(display_path(path) for path in tables.values())}")  # the three table files
    print(f"figures:  {len(figures)} PNG files in {display_path(figures_dir)}")  # how many figures and where
    print(f"findings: {display_path(findings)}")  # findings file
    print(f"total time: {time.perf_counter() - start:.1f} s")  # total time
    return {"tables": tables, "figures": figures, "findings": findings, "summary": summary}  # returned for the tests


if __name__ == "__main__":  # only when run as a script
    main()
