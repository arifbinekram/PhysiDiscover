"""Builds the summary tables (mean ± std over seeds) and FINDINGS.md from results.csv.

Whatever models are in results.csv (LR, DT, MLP, GP), they appear in every table and finding automatically.
error (%) = RMSE / (std of y_true on the training split) x 100. This removes each target's scale, so the error on beta (~0.01)
and on 1/alpha (~50) can be compared side by side. Rankings and ratios are the same as for RMSE.
"""

import math  # log10, floor
from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # maths on arrays
import pandas as pd  # table
import sympy as sp  # to check whether a true equation is linear

from evaluation.results_io import SPLIT_ORDER, markdown_table, model_sort_key, split_sort_key  # sort orders and the Markdown helper

METRICS = ("mae", "mse", "rmse", "nrmse")  # metrics whose mean/std the summary holds (nrmse = error %)
SUMMARY_COLUMNS = ["law", "target", "model", "noise", "n", "split",
                   *[f"{m}_{s}" for m in METRICS for s in ("mean", "std")],
                   "n_seeds", "recovered_rate"]  # columns of summary.csv


# ---------------------------------------------------------------------------
# Sort orders and small helpers
# ---------------------------------------------------------------------------

def order_from_truth(truth: dict):
    """Order of datasets and targets from ground_truth.json: law1 ... law5, targets in their declared order."""
    laws = list(truth)
    targets = {law: list(info["targets"]) for law, info in truth.items()}
    return laws, targets


def _rank(value, order) -> int:
    """Position in a list; unknown items go last."""
    return order.index(value) if value in order else len(order)


def law_label(law: str) -> str:
    """Short dataset label: law1_gauge1loop_SM -> "law1 SM", law5_lotkavolterra -> "law5"."""
    parts = law.split("_")
    return f"{parts[0]} {parts[-1]}" if parts[-1] in ("SM", "MSSM") else parts[0]  # keep SM/MSSM when present


def percent(noise: float) -> str:
    """Noise 0.05 -> "5%"."""
    return f"{100 * noise:g}%"


def pct(value: float) -> str:
    """Compact error (%): 0.0123 -> "0.012%", 23.4 -> "23%"."""
    if value is None or not np.isfinite(value):  # no value
        return "n/a"
    if value < 0.001:  # practically zero (e.g. an exact model at 0% noise)
        return "<0.001%"
    return f"{value:.2g}%" if value < 10 else f"{value:.0f}%"  # two significant digits below 10, whole numbers above


def seed_text(counts) -> str:
    """ "5 seeds" or "1-5 seeds", for table titles."""
    low, high = int(min(counts)), int(max(counts))  # fewest and most seeds in any cell
    if low == high:  # same everywhere
        return f"{low} seed" + ("" if low == 1 else "s")  # "1 seed" or "5 seeds"
    return f"{low}-{high} seeds"  # e.g. "1-5 seeds"


def stat_text(counts, pm: str = "±") -> str:
    """What the numbers are: "mean ± std over 5 seeds" for several seeds, "1 seed" for one."""
    if int(max(counts)) == 1:  # one seed: no std exists
        return "1 seed"
    return f"mean {pm} std over {seed_text(counts)}"


def format_mean_std(mean, std=float("nan"), tex: bool = False) -> str:
    """Write "mean ± std" with 3 significant digits; very small/large numbers as (3.21 ± 0.12)e-04."""
    if mean is None or not np.isfinite(mean):  # no value
        return "n/a"
    has_std = std is not None and np.isfinite(std)  # is there a std?
    pm = r" \pm " if tex else " ± "  # \pm in LaTeX
    magnitude = abs(mean) if mean != 0 else (abs(std) if has_std else 0.0)  # how big the number is
    if magnitude == 0:  # both zero (e.g. GP matched exactly)
        return "$0$" if tex else "0"
    if 0.01 <= magnitude < 1e4:  # ordinary size: write as a decimal
        decimals = min(6, max(0, 2 - math.floor(math.log10(magnitude))))  # decimal places that give 3 significant digits
        text = f"{mean:.{decimals}f}" + (f"{pm}{std:.{decimals}f}" if has_std else "")  # std with the same number of decimals
        return f"${text}$" if tex else text  # math mode in LaTeX
    exponent = math.floor(math.log10(magnitude))  # power of ten, e.g. 3.2e-4 -> -4
    m, s = mean / 10 ** exponent, (std / 10 ** exponent if has_std else None)  # mantissa
    if tex:  # LaTeX: (3.21 \pm 0.12)\times10^{-4}
        body = f"({m:.2f}{pm}{s:.2f})" if has_std else f"{m:.2f}"  # mantissa ± std
        return f"${body}\\times10^{{{exponent}}}$"  # LaTeX form
    body = f"({m:.2f}{pm}{s:.2f})" if has_std else f"{m:.2f}"  # plain text: (3.21 ± 0.12)e-04
    return f"{body}e{exponent:+03d}"


def _times(value: float) -> str:
    """Write a ratio as "4.3×" or "21×"."""
    if not np.isfinite(value):  # could not be computed
        return "n/a"
    return f"{value:.1f}×" if value < 10 else f"{value:.0f}×"  # one decimal below 10


def _geo_mean(values) -> float:
    """Geometric mean: the right way to average ratios (2x and 0.5x average to 1x); zeros and nan are skipped."""
    values = [v for v in values if np.isfinite(v) and v > 0]  # positive, finite values only
    return float(np.exp(np.mean(np.log(values)))) if values else float("nan")  # exp(mean(log(x)))


def linear_targets(truth: dict) -> set:
    """The set of (law, target) whose true equation is a linear (affine) function of the inputs."""
    found = set()
    for law, info in truth.items():
        symbols = [sp.Symbol(name) for name in info["inputs"]]
        for target, equation in info["equations"].items():
            expr = sp.sympify(equation, locals={s.name: s for s in symbols})  # string → expression
            second = [sp.simplify(sp.diff(expr, a, b)) for a in symbols for b in symbols]  # every second derivative
            if all(d == 0 for d in second):  # all zero -> a straight line / flat plane
                found.add((law, target))
    return found  # e.g. {("law2_trajectory_SM", "alpha_inv1"), ...}


# ---------------------------------------------------------------------------
# Summary: mean and std over seeds
# ---------------------------------------------------------------------------

def summarize(results: pd.DataFrame, scales: dict, truth: dict | None = None) -> pd.DataFrame:
    """Mean and std over seeds for every (law, target, model, noise, n, split) (sample std, ddof = 1).

    scales = {(law, target): std of y_true on the training split}; error (%) = 100 x RMSE / scale.
    """
    data = results.assign(noise=results["noise"].round(10))  # round away tiny float differences so equal noise levels group together
    scale = [scales.get((law, target), np.nan) for law, target in zip(data["law"], data["target"])]  # the scale of each row's target
    data = data.assign(nrmse=100 * data["rmse"] / np.asarray(scale, dtype=float))  # error (%)
    rows = []
    keys = ["law", "target", "model", "noise", "n", "split"]  # grouping key
    for (law, target, model, noise, n, split), group in data.groupby(keys, sort=False):  # one group = one setting, several seeds
        known = group["recovered"][group["recovered"] != ""]  # only GP's True/False values
        row = {"law": law, "target": target, "model": model, "noise": float(noise), "n": int(n), "split": split}  # the group's identity
        for metric in METRICS:  # mean and std of every metric
            row[f"{metric}_mean"] = group[metric].mean()  # average over seeds
            row[f"{metric}_std"] = group[metric].std(ddof=1)  # sample std (nan with a single seed)
        row["n_seeds"] = int(group["seed"].nunique())  # how many seeds were averaged
        row["recovered_rate"] = float((known == "True").mean()) if len(known) else np.nan  # share of GP runs that recovered the law
        rows.append(row)
    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    laws, targets = order_from_truth(truth or {})  # ground-truth order (empty if not given)
    helper = summary.assign(
        _law=summary["law"].map(lambda name: _rank(name, laws)),  # position of the dataset
        _target=[_rank(t, targets.get(law, [])) for law, t in zip(summary["law"], summary["target"])],  # position of the target
        _model=summary["model"].map(lambda name: model_sort_key(name)[0]),  # position of the model
        _split=summary["split"].map(split_sort_key),  # position of the split
    )
    order = ["_law", "law", "_target", "target", "noise", "n", "_model", "model", "_split", "split"]  # sort order
    return helper.sort_values(order, kind="stable")[SUMMARY_COLUMNS].reset_index(drop=True)  # drop the helper columns


def full_sizes(summary: pd.DataFrame) -> dict:
    """Full training size of each dataset (the largest n in the results): 700 for laws 1/3/4/5, 168 for law 2."""
    return summary.groupby("law")["n"].max().to_dict()  # dataset -> largest n


def at_full(summary: pd.DataFrame) -> pd.DataFrame:
    """Only rows trained on the full training split (each dataset's own largest n)."""
    sizes = full_sizes(summary)  # dataset -> full n
    return summary[summary["n"] == summary["law"].map(sizes)]


def pick_reference(values, preferred: float) -> float:
    """Pick the reference noise level: `preferred` if present, otherwise the middle value."""
    values = sorted(set(values))  # distinct values, small to large
    for value in values:
        if math.isclose(value, preferred):  # safe float comparison
            return value
    return values[len(values) // 2] if values else preferred  # otherwise the middle one


# ---------------------------------------------------------------------------
# Tables: Markdown and LaTeX
# ---------------------------------------------------------------------------

def _tex(text) -> str:
    """Escape LaTeX's special characters."""
    text = str(text)
    for char in ("\\", "_", "%", "&", "#"):  # characters LaTeX cannot print directly
        text = text.replace(char, "\\textbackslash{}" if char == "\\" else "\\" + char)  # put a backslash in front
    return text


def _bold(text: str, best: bool, tex: bool) -> str:
    """Bold for the best value: **...** in Markdown, \\mathbf/\\textbf in LaTeX."""
    if not best:
        return text
    if tex:
        return f"$\\mathbf{{{text[1:-1]}}}$" if text.startswith("$") else f"\\textbf{{{text}}}"
    return f"**{text}**"


def _ratio_text(ratio: float, tex: bool) -> str:
    """Text of the extrap / test ratio."""
    if not np.isfinite(ratio):
        return "n/a"
    text = f"{ratio:.1f}" if ratio < 10 else f"{ratio:.0f}"  # one decimal below 10
    return f"${text}\\times$" if tex else f"{text}×"  # \times in LaTeX


def headline_table(summary: pd.DataFrame, ref_noise: float, tex: bool = False):
    """Headline table for the reference setting (noise 5%, full training split): test and extrap error per target x model."""
    ref = at_full(summary)  # full training split
    ref = ref[np.isclose(ref["noise"], ref_noise) & ref["split"].isin(["test", "extrap"])]  # reference noise, the two evaluation splits
    cell = {(r.law, r.target, r.model, r.split): r for r in ref.itertuples()}  # lookup dict
    show_recovered = ref["recovered_rate"].notna().any()  # extra column when GP's recovered values exist
    rows, previous = [], None  # table rows, and the dataset of the previous row
    for law, target in dict.fromkeys(zip(ref["law"], ref["target"])):  # every target, in summary order
        models = list(dict.fromkeys(ref.loc[(ref["law"] == law) & (ref["target"] == target), "model"]))  # models present for this target
        best = {split: min(cell[(law, target, m, split)].rmse_mean for m in models if (law, target, m, split) in cell)
                for split in ("test", "extrap")}  # lowest RMSE per split
        for i, model in enumerate(models):  # one row per model
            test, extrap = cell.get((law, target, model, "test")), cell.get((law, target, model, "extrap"))  # the two splits
            if test is None or extrap is None:  # a split is missing
                continue
            ratio = extrap.rmse_mean / test.rmse_mean if test.rmse_mean > 0 else np.nan  # how many times worse outside the training range
            name = law if not tex else (law_label(law) if law != previous else "")  # in LaTeX the dataset name is written once
            previous = law
            row = [_tex(name) if tex else name, (_tex(target) if i == 0 else "") if tex else target,
                   _tex(model) if tex else model]  # dataset, target, model
            if not tex:  # Markdown also shows RMSE (mean ± std)
                row += [_bold(format_mean_std(test.rmse_mean, test.rmse_std), test.rmse_mean == best["test"], False),  # test and extrap RMSE
                        _bold(format_mean_std(extrap.rmse_mean, extrap.rmse_std), extrap.rmse_mean == best["extrap"], False)]
            pct_test, pct_extrap = format_mean_std(test.nrmse_mean, tex=tex), format_mean_std(extrap.nrmse_mean, tex=tex)  # error (%)
            row += [_bold(pct_test, test.rmse_mean == best["test"], tex),
                    _bold(pct_extrap, extrap.rmse_mean == best["extrap"], tex), _ratio_text(ratio, tex)]  # error % and ratio
            if not tex:  # Markdown shows the number of seeds
                row.append(test.n_seeds)
            if show_recovered:  # GP information present
                rate = test.recovered_rate  # share of GP runs that recovered the law
                row.append("" if not np.isfinite(rate) else (f"{100 * rate:.0f}\\%" if tex else f"{100 * rate:.0f}%"))  # GP's recovery rate
            rows.append(row)
    headers = ["dataset", "target", "model"]  # first three columns
    if not tex:
        headers += ["test RMSE", "extrap RMSE"]  # RMSE columns (Markdown only)
    headers += ["test error (%)", "extrap error (%)", "extrap / test"]  # error % and ratio
    if not tex:
        headers.append("seeds")  # seeds column (Markdown only)
    if show_recovered:
        headers.append("recovered")  # GP's column
    return headers, rows  # (headers, rows)


def law_table(summary: pd.DataFrame, law: str, metric: str, tex: bool = False):
    """Full table of one dataset: rows = (target, noise, n, model); columns = splits; the best value of each setting is bold."""
    part = summary[summary["law"] == law]  # this dataset only
    cell = {(r.target, r.noise, r.n, r.model, r.split): (getattr(r, f"{metric}_mean"), getattr(r, f"{metric}_std"))
            for r in part.itertuples()}  # (mean, std) lookup dict
    seeds = {(r.target, r.noise, r.n, r.model): r.n_seeds for r in part.itertuples()}  # number of seeds
    splits = ["test", "extrap"] if tex else SPLIT_ORDER  # LaTeX shows only the two evaluation splits to save width
    rows = []
    for target in dict.fromkeys(part["target"]):
        first_of_target = True  # write the target name only on its first row
        settings = dict.fromkeys(zip(part.loc[part["target"] == target, "noise"], part.loc[part["target"] == target, "n"]))  # (noise, n)
        for noise, n in settings:  # every (noise, n) setting
            models = list(dict.fromkeys(part.loc[(part["target"] == target) & (part["noise"] == noise) & (part["n"] == n), "model"]))  # models of this setting
            best = {split: min(cell[(target, noise, n, m, split)][0] for m in models if (target, noise, n, m, split) in cell)
                    for split in splits}  # best mean per split
            for i, model in enumerate(models):  # one row per model
                cells = []
                for split in splits:
                    mean, std = cell.get((target, noise, n, model, split), (np.nan, np.nan))  # n/a when missing
                    cells.append(_bold(format_mean_std(mean, std, tex), mean == best[split], tex))  # bold if best
                name = (_tex(target) if tex else target) if first_of_target else ""  # target name once
                noise_text = ((percent(noise).replace("%", "\\%") if tex else percent(noise)) if i == 0 else "")  # noise on the setting's first row only
                row = [name, noise_text, n if i == 0 else "", _tex(model) if tex else model, *cells]  # the row's cells
                rows.append(row if tex else [*row, seeds[(target, noise, n, model)]])  # Markdown also gets the seed count
                first_of_target = False  # no target name on the following rows
    headers = ["target", "noise", "n", "model", *splits] + ([] if tex else ["seeds"])  # column names
    return headers, rows  # (headers, rows)


def _tex_longtable(headers, rows, caption: str, label: str, columns: str, group_column: int = 2) -> str:
    """booktabs + longtable LaTeX table from headers and rows (longtable can break across pages)."""
    head = " & ".join(_tex(h) for h in headers) + " \\\\"  # header row
    lines = ["\\begingroup\\small", f"\\begin{{longtable}}{{{columns}}}",
             f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
             "\\toprule", head, "\\midrule", "\\endfirsthead",
             "\\toprule", head, "\\midrule", "\\endhead",
             "\\bottomrule", "\\endfoot"]  # headers for the first and later pages, and the bottom rule
    for i, row in enumerate(rows):
        if i > 0 and any(str(cell) != "" for cell in row[:group_column]):  # a new group starts (not before the first row)
            lines.append("\\addlinespace")  # a little space between groups
        lines.append(" & ".join(str(cell) for cell in row) + " \\\\")  # one data row
    lines += ["\\end{longtable}", "\\endgroup"]  # end of the table
    return "\n".join(lines)


def write_summary_tables(summary: pd.DataFrame, out_dir, ref_noise: float) -> dict:
    """Write summary.csv, summary.md and summary.tex; return their paths."""
    out_dir = Path(out_dir)  # e.g. results/tables
    out_dir.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    paths = {"csv": out_dir / "summary.csv", "md": out_dir / "summary.md", "tex": out_dir / "summary.tex"}  # the three files
    summary.to_csv(paths["csv"], index=False, lineterminator="\n")  # full precision, machine-readable
    laws = list(dict.fromkeys(summary["law"]))  # datasets in summary order
    stats = stat_text(summary["n_seeds"])  # e.g. "mean ± std over 5 seeds"
    ref_text = f"noise {percent(ref_noise)}, full training split"  # description of the reference setting
    md = ["# Results summary", "",
          f"Values are {stats} (sample std). Generated by `python -m viz.make_plots` from the results CSV; "
          "re-run it after new rows (for example GP) are added. Bold = lowest value in its group.", "",
          "error (%) = RMSE / (std of the target's true values on the training split) x 100. "
          "It removes the target's scale, so different laws can be compared.", "",
          f"## Headline: {ref_text}", ""]  # start of the Markdown file
    headers, rows = headline_table(summary, ref_noise)  # Markdown headline table
    md += [markdown_table(headers, rows), ""]  # headline table
    stat_tex = stats.replace("±", "$\\pm$")  # for LaTeX captions
    tex = ["% Generated by `python -m viz.make_plots`. Do not edit by hand; re-run to refresh.",
           "% Needs \\usepackage{booktabs} and \\usepackage{longtable}. Use \\input{summary.tex} or copy single tables.",
           ""]  # start of the LaTeX file
    headers, rows = headline_table(summary, ref_noise, tex=True)  # LaTeX headline table
    caption = (f"Baseline error at noise {percent(ref_noise).replace('%', chr(92) + '%')} on the full training split "
               f"({stat_tex}). Error = RMSE as a percentage of the target's standard deviation; "
               "bold marks the best model for each target.")  # headline caption
    tex += [_tex_longtable(headers, rows, caption, "tab:headline", "lll" + "r" * (len(headers) - 3)), ""]  # headline LaTeX table
    for metric in ("rmse", "mae"):  # RMSE first, then MAE
        md += [f"## {metric.upper()} by dataset (all settings)", ""]  # section title
        for law in laws:  # one table per dataset
            headers, rows = law_table(summary, law, metric)  # Markdown version
            md += [f"### {law}: {metric.upper()}", "", markdown_table(headers, rows), ""]  # Markdown table
            if metric == "rmse":  # LaTeX gets RMSE only (MAE and MSE are in summary.csv)
                headers, rows = law_table(summary, law, metric, tex=True)  # LaTeX version
                caption = (f"{_tex(law)}: RMSE ({stat_tex}) on the test and extrapolation splits, by target, "
                           "noise level, training size $n$ and model. Bold marks the best model in each setting.")  # caption
                tex += [_tex_longtable(headers, rows, caption, f"tab:rmse-{law.replace('_', '-')}", "lrrlrr",
                                       group_column=1), ""]  # LaTeX table; space when the target changes
    paths["md"].write_text("\n".join(md), encoding="utf-8", newline="\n")  # utf-8, "\n" line ending
    paths["tex"].write_text("\n".join(tex), encoding="utf-8", newline="\n")  # write the LaTeX file
    return paths  # paths of the three files


# ---------------------------------------------------------------------------
# Findings: short observations computed from the results (for writing the report)
# ---------------------------------------------------------------------------

def _matrix(table: pd.DataFrame, split: str, value: str = "rmse_mean") -> pd.DataFrame:
    """Values of one split as a matrix: rows = (law, target), columns = models."""
    part = table[table["split"] == split]  # rows of the requested split
    matrix = part.pivot_table(index=["law", "target"], columns="model", values=value, sort=False)  # (law, target) × model
    return matrix[sorted(matrix.columns, key=model_sort_key)]  # fixed model order


def _count_text(winners: pd.Series, total: int, what: str) -> str:
    """A phrase like "MLP has the lowest RMSE on 17 of 18 targets, LR on 1 of 18"."""
    counts = winners.value_counts()  # how many targets each model wins
    names = sorted(counts.index, key=lambda name: (-counts[name], model_sort_key(name)))  # most wins first
    text = f"{names[0]} has the {what} on {counts[names[0]]} of {total} targets"  # the model with most wins
    return text + "".join(f", {name} on {counts[name]} of {total}" for name in names[1:])  # the others, briefly


def _per_model(ratios: pd.DataFrame) -> str:
    """Geometric-mean ratio per model: "LR 3.7×, DT 9.2×, MLP 21×"."""
    return ", ".join(f"{model} {_times(_geo_mean(ratios[model]))}" for model in ratios.columns)  # one ratio per model


def compute_findings(summary: pd.DataFrame, ref_noise: float, linear: set = frozenset()):
    """Return the finding bullets and the "could not compute" notes: (bullets, skipped)."""
    bullets, skipped = [], []  # findings, and the ones skipped for lack of data
    full = at_full(summary)  # full-training-split rows
    ref = full[np.isclose(full["noise"], ref_noise)]  # reference noise
    setting = f"noise {percent(ref_noise)}, full training split"  # description of the reference setting
    test, extrap = _matrix(ref, "test"), _matrix(ref, "extrap")  # (law, target) × model
    total = len(test)  # number of targets
    baselines = [m for m in test.columns if m != "GP"]  # models other than GP (for the baseline comparisons)
    if total and len(baselines) >= 2:  # a comparison needs at least two models
        winners = test[baselines].idxmin(axis=1)  # model with the lowest test RMSE per target
        median = ", ".join(f"{m} {pct(_matrix(ref, 'test', 'nrmse_mean')[m].median())}" for m in baselines)  # typical error
        bullets.append(f"**Inside the training range** ({setting}): {_count_text(winners, total, 'lowest `test` RMSE')}. "
                       f"Median `test` error: {median} of the target's spread.")  # finding 1: who is best inside the training range
        ratios = (extrap / test)[baselines]  # per target and model: how many times worse outside
        grew = int((ratios.to_numpy() > 1).sum())  # number of (target, model) pairs whose error grew
        bullets.append(f"**Extrapolation gap** ({setting}): `extrap` RMSE is {_per_model(ratios)} the `test` RMSE "
                       f"(geometric mean over {total} targets); the error grows outside the training range in "
                       f"{grew} of {ratios.size} target-model pairs.")  # finding 2: the extrapolation gap
        errors = _matrix(ref, "extrap", "nrmse_mean")[baselines]  # error outside (% of std), (law, target) x model
        is_linear = np.array([key in linear for key in errors.index])  # which targets have a linear true law
        if is_linear.any() and not is_linear.all():  # only if there are both linear and nonlinear targets
            lin, non = errors[is_linear], errors[~is_linear]  # the two groups
            laws = ", ".join(dict.fromkeys(law for law, _ in lin.index))  # datasets of the linear targets
            median = lambda part: ", ".join(f"{m} {pct(part[m].median())}" for m in baselines)  # median error per model
            text = (f"**Extrapolation depends on the model's form** ({setting}): on the {len(lin)} targets whose true "
                    f"law is linear in the inputs ({laws}), the median `extrap` error is {median(lin)}; on the "
                    f"{len(non)} nonlinear targets it is {median(non)}.")  # finding 3: the model's form matters
            best_lin, best_non = lin.median().idxmin(), non.median().idxmin()  # best extrapolating model in each group
            if best_lin == "LR" and best_non != "LR":  # state the conclusion only if the data really say so
                text += (" LR extrapolates best only where its straight-line form matches the law; elsewhere "  # the conclusion
                         f"{best_non} is best.")
            bullets.append(text)
        worst, best = extrap[baselines].idxmax(axis=1), extrap[baselines].idxmin(axis=1)  # worst and best model outside, per target
        bullets.append(f"**Who extrapolates worst** ({setting}): {_count_text(worst, total, 'highest `extrap` RMSE')}; "
                       f"{_count_text(best, total, 'lowest')}.")  # finding 4: who extrapolates worst / best
    else:
        skipped.append(f"model comparison at {setting} (need at least two baseline models)")  # why it was skipped
    noises = sorted(full["noise"].unique())  # noise levels available on the full training split
    nonzero = [v for v in noises if v > 0]  # non-zero ones
    if len(nonzero) >= 2:  # the effect of noise needs at least two levels
        low = _matrix(full[np.isclose(full["noise"], nonzero[0])], "test")  # inside RMSE at the lowest noise
        high = _matrix(full[np.isclose(full["noise"], nonzero[-1])], "test")  # inside RMSE at the highest noise
        cols = [m for m in high.columns if m in low.columns and m != "GP"]  # baselines present at both levels
        bullets.append(f"**Noise** (full training split): going from {percent(nonzero[0])} to {percent(nonzero[-1])} noise "
                       f"multiplies `test` RMSE by {_per_model((high / low)[cols])} (geometric mean over targets). "
                       "A factor near 1 means the model's error comes from its own form (bias), not from the noise.")  # finding 5: noise
    else:
        skipped.append("effect of noise (need at least two non-zero noise levels)")  # why it was skipped
    sizes = sorted(summary.loc[np.isclose(summary["noise"], ref_noise), "n"].unique())  # training sizes available at the reference noise
    small = summary[np.isclose(summary["noise"], ref_noise) & (summary["n"] == (sizes[0] if sizes else -1))]  # the smallest n
    if len(sizes) >= 2 and len(small) and len(ref):  # the effect of training size needs at least two sizes
        inside = (_matrix(small, "test") / test)  # small n / full n (inside)
        outside = (_matrix(small, "extrap") / extrap)  # small n / full n (outside)
        cols = [m for m in inside.columns if m != "GP"]  # baseline
        bullets.append(f"**Training size** (noise {percent(ref_noise)}): going from n = {sizes[0]} to the full training "
                       f"split cuts `test` RMSE by {_per_model(inside[cols])}, but `extrap` RMSE by only "
                       f"{_per_model(outside[cols])}: more data from the same range does not fix extrapolation.")  # finding 6: training size
    else:
        skipped.append("effect of training size (only one n in the results)")  # why it was skipped
    spread = full[(full["split"] == "test") & (full["n_seeds"] >= 2) & (full["rmse_mean"] > 0) & (full["model"] != "GP")]  # ≥ 2 seed
    if len(spread):  # at least one setting
        relative = (spread["rmse_std"] / spread["rmse_mean"]).groupby(spread["model"]).median()  # median of std / mean
        models = sorted(relative.index, key=model_sort_key)  # fixed model order
        tiny = spread["rmse_std"] <= 1e-9 * spread["rmse_mean"]  # treat floating-point differences of ~1e-19 as zero
        fixed = [m for m in models if tiny[spread["model"] == m].all()]  # models with zero seed-to-seed spread everywhere
        text = ("**Seed-to-seed spread**: the std over seeds is typically "
                + ", ".join(f"{m} {100 * relative[m]:.1f}%" for m in models)
                + " of the mean `test` RMSE (median over all full-split settings).")  # finding 7: seed-to-seed spread
        if fixed:  # also mention models without randomness
            text += (f" {' and '.join(fixed)} gave the same result for every seed on the full training split, "  # LR/DT results do not depend on the seed
                     "so the seed only matters for the MLP's random start (and for which rows the small-n runs use).")
        bullets.append(text)
    else:
        skipped.append("seed-to-seed spread (need at least two seeds per setting)")  # why it was skipped
    if "GP" in test.columns and len(baselines):  # GP results present
        both = extrap.dropna(subset=["GP"])  # targets with GP results
        wins = int((both["GP"] < both[baselines].min(axis=1)).sum())  # targets where GP beats the best baseline
        text = (f"**GP** ({setting}): GP has a lower `extrap` RMSE than the best baseline on {wins} of {len(both)} "
                "targets with GP results.")  # start of the GP finding
        others = both[~(both["GP"] < both[baselines].min(axis=1))]  # targets where some baseline is as good or better
        if len(others):  # name them, with the model that matched or beat GP (usually LR on the straight-line Law 2)
            text += " Exceptions: " + ", ".join(
                f"{law_label(law)} {target} ({both.loc[(law, target), baselines].idxmin()} "
                f"{'ties' if np.isclose(both.loc[(law, target), 'GP'], both.loc[(law, target), baselines].min()) else 'is lower'})"
                for law, target in others.index) + "."
        rates = ref[(ref["model"] == "GP") & (ref["split"] == "test") & ref["recovered_rate"].notna()]  # recovery information
        if len(rates):
            runs = int(rates["n_seeds"].sum())  # total GP runs
            hits = int(round((rates["recovered_rate"] * rates["n_seeds"]).sum()))  # runs that found the right equation
            text += (f" It found exactly the true terms in {hits} of {runs} runs (`recovered = True`, "
                     "grade exact or structure).")  # how many runs found the right equation
        bullets.append(text)  # finding 8: GP
    else:
        skipped.append("GP comparison (no rows with model = GP yet; re-run make_plots after they are added)")  # re-run once GP rows exist
    return bullets, skipped  # (list of findings, list of skipped items)


def write_findings(summary: pd.DataFrame, results: pd.DataFrame, path, ref_noise: float,
                   linear: set = frozenset()) -> Path:
    """Write FINDINGS.md: what data it is based on, then the findings."""
    path = Path(path)  # e.g. results/FINDINGS.md
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    bullets, skipped = compute_findings(summary, ref_noise, linear)  # compute the findings
    targets = len(dict.fromkeys(zip(results["law"], results["target"])))  # number of (law, target) pairs
    models = sorted(results["model"].unique(), key=model_sort_key)  # models in the results
    coverage = (f"{len(results)} rows: {results['law'].nunique()} datasets, {targets} targets; "
                f"models {', '.join(models)}; noise {', '.join(percent(v) for v in sorted(results['noise'].unique()))}; "
                f"n {', '.join(str(v) for v in sorted(results['n'].unique()))}; "
                f"{results['seed'].nunique()} seed{'' if results['seed'].nunique() == 1 else 's'}.")  # what data the findings come from
    lines = ["# Findings", "",
             "Generated by `python -m viz.make_plots` from the results CSV. Do not edit by hand; re-run to refresh.", "",
             f"Data: {coverage}", "",
             f"RMSE values are means over seeds. Reference setting: noise {percent(ref_noise)}, full training split. "
             "Error (%) = RMSE as a percentage of the target's standard deviation. "
             "Full numbers: `results/tables/summary.md`.", ""]  # start of the file
    lines += [f"- {bullet}" for bullet in bullets]  # one bullet per finding
    if skipped:  # also list what was skipped
        lines += ["", "Not computed:", ""] + [f"- {item}" for item in skipped]  # list of skipped computations
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")  # utf-8, "\n" line ending
    return path  # path of the written file
