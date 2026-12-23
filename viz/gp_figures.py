"""GP-only outputs (Group 3): the recovery map, the equation table and the GP findings.

WHY SEPARATE FROM make_plots
----------------------------
The error figures (vs noise, vs n, inside vs outside) treat GP like any other model, and
make_plots already draws them. But GP is the only model that returns an EQUATION, so it gets
extra outputs that answer the project's central question: "did GP rediscover the true law?"

OUTPUTS (written by `write_gp_outputs`, called at the end of `python -m viz.make_plots`)
------------------------------------------------------------------------------------------
* results/figures/{style}/gp_recovery_map.png
      rows = the 18 targets, columns = settings (noise 0/1/5/10% on the full training split,
      then n = 25/50/100 at 5% noise); each cell = how many of the 5 seeds found the right
      set of terms (grade exact or structure), shaded from light (0/5) to dark (5/5).
* results/tables/gp_equations.md
      for the reference setting (5% noise, full split, seed 0): true law, GP's equation, grade.
* returns extra finding bullets for FINDINGS.md.
"""

from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # arrays
import pandas as pd  # tables

from evaluation.results_io import markdown_table, read_recovery  # the recovery log written by the GP plug-in
from evaluation.summary import law_label, percent  # short labels shared with the other tables
from viz.plots import get_style, save_figure, style_context  # common styles (no blue)

FOUND = ("exact", "structure")  # grades that count as "found the true law" (right set of terms)
# Sequential ramp for "share of seeds that recovered the law": one hue (green), light -> dark.
# One hue for one magnitude is the standard rule; green also keeps the project's no-blue rule.
RAMPS = {"paper": ("#eef7f1", "#0f6e4c"), "dark": ("#22302a", "#45d39f")}


def _settings(recovery: pd.DataFrame, full_n: dict) -> list:
    """Ordered columns of the map: (label, noise, 'full' or n). Noise sweep first, then training sizes."""
    columns = []
    for noise in sorted(recovery["noise"].unique()):  # block A: every noise on the full training split
        columns.append((f"noise {percent(noise)}", noise, "full"))
    small = sorted(n for n in recovery["n"].unique() if n not in set(full_n.values()))  # block B sizes
    for n in small:
        columns.append((f"n = {n}", 0.05, n))
    return columns


def recovery_matrix(recovery: pd.DataFrame, order: list) -> tuple:
    """Count, for every (target, setting), how many seeds found the true law and how many ran.

    order = [(law, target), ...] in the order the rows should appear.
    Returns (labels of the columns, found counts, run counts) as numpy arrays (rows x columns).
    """
    full_n = recovery.groupby("law")["n"].max().to_dict()  # each dataset's full training size
    columns = _settings(recovery, full_n)
    found = np.zeros((len(order), len(columns)))
    runs = np.zeros((len(order), len(columns)))
    for i, (law, target) in enumerate(order):
        rows = recovery[(recovery["law"] == law) & (recovery["target"] == target)]
        for j, (_, noise, n) in enumerate(columns):
            n_value = full_n.get(law) if n == "full" else n
            cell = rows[np.isclose(rows["noise"], noise) & (rows["n"] == n_value)]
            runs[i, j] = len(cell)  # seeds run in this setting
            found[i, j] = cell["grade"].isin(FOUND).sum()  # seeds that found the true law
    return [label for label, _, _ in columns], found, runs


def plot_recovery_map(path, recovery: pd.DataFrame, order: list, *, style: str = "paper") -> Path:
    """Draw the recovery map (a heat map with the count written in every cell)."""
    import matplotlib.pyplot as plt  # imported here so the module loads fast
    from matplotlib.colors import LinearSegmentedColormap

    labels, found, runs = recovery_matrix(recovery, order)
    share = np.divide(found, runs, out=np.full_like(found, np.nan), where=runs > 0)  # 0..1, nan = not run
    light, dark = RAMPS[style]
    cmap = LinearSegmentedColormap.from_list("recovery", [light, dark])  # one hue, light -> dark
    with style_context(style) as c:
        height = 1.7 + 0.34 * len(order)
        fig, ax = plt.subplots(figsize=(9.2, height))
        fig.subplots_adjust(left=0.26, right=0.98, top=1 - 1.35 / height, bottom=0.3 / height)
        ax.imshow(np.ma.masked_invalid(share), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(len(order)):  # write "k/5" in every cell so the number never depends on colour alone
            for j in range(len(labels)):
                if runs[i, j] == 0:
                    continue
                ink = "#ffffff" if share[i, j] >= 0.6 else c["ink"]  # white text on dark cells
                ax.text(j, i, f"{int(found[i, j])}/{int(runs[i, j])}", ha="center", va="center",
                        fontsize=8.5, color=ink)
        ax.set_xticks(range(len(labels)), labels, rotation=0, fontsize=8.5)
        ax.xaxis.tick_top()  # setting names on top, like a table header
        ax.set_yticks(range(len(order)), [f"{law_label(law)} · {target}" for law, target in order])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        n_block_a = sum(1 for label in labels if label.startswith("noise"))  # thin line between the two blocks
        if 0 < n_block_a < len(labels):
            ax.axvline(n_block_a - 0.5, color=c["surface"], linewidth=3)
        fig.text(0.26, 1 - 0.16 / height, "GP recovery map: seeds that found the true law",
                 ha="left", va="top", fontsize=12, fontweight="bold", color=c["ink"])
        fig.text(0.26, 1 - 0.43 / height, "found = exactly the true terms (grade exact or structure)\n"
                 "left: full training split at each noise level; right: small training sets at 5% noise",
                 ha="left", va="top", fontsize=8.5, color=c["ink2"], linespacing=1.4)
        return save_figure(fig, path)


def equation_table(recovery: pd.DataFrame, order: list, noise: float = 0.05, seed: int = 0) -> str:
    """Markdown table: true law vs GP's equation at the reference setting (full split)."""
    full_n = recovery.groupby("law")["n"].max().to_dict()
    rows = []
    for law, target in order:
        cell = recovery[(recovery["law"] == law) & (recovery["target"] == target)
                        & np.isclose(recovery["noise"], noise) & (recovery["n"] == full_n.get(law))
                        & (recovery["seed"] == seed)]
        if cell.empty:
            continue
        r = cell.iloc[0]
        note = "; ".join(part for part in (f"missing: {r['missing_terms']}" if r["missing_terms"] else "",
                                           f"extra: {r['extra_terms']}" if r["extra_terms"] else "") if part)
        rows.append([law_label(law), target, f"`{r['true_equation']}`", f"`{r['equation']}`", r["grade"], note])
    return markdown_table(["dataset", "target", "true law", "GP's equation", "grade", "note"], rows)


def gp_findings(recovery: pd.DataFrame) -> list:
    """Extra finding bullets about equation recovery (empty list if GP has not run)."""
    if recovery.empty:
        return []
    full_n = recovery.groupby("law")["n"].max().to_dict()
    full = recovery[recovery["n"] == recovery["law"].map(full_n)]
    by_noise = ", ".join(f"{percent(noise)}: {int(part['grade'].isin(FOUND).sum())}/{len(part)}"
                         for noise, part in full.groupby("noise"))
    exact = ", ".join(f"{percent(noise)}: {int((part['grade'] == 'exact').sum())}/{len(part)}"
                      for noise, part in full.groupby("noise"))
    bullets = [f"**GP equation recovery** (full training split, all seeds): runs that found exactly the true "
               f"terms, by noise level - {by_noise}. Of these, with every coefficient within 5% (grade exact): {exact}."]
    small = recovery[(recovery["n"] != recovery["law"].map(full_n))]
    if len(small):
        by_n = ", ".join(f"n = {n}: {int(part['grade'].isin(FOUND).sum())}/{len(part)}"
                         for n, part in small.groupby("n"))
        bullets.append(f"**GP with little data** (5% noise): true terms found in {by_n} runs.")
    misses = full[~full["grade"].isin(FOUND)]
    if len(misses):
        where = misses.groupby(["law", "target"]).size().sort_values(ascending=False).head(4)
        text = ", ".join(f"{law_label(law)} {target} ({count})" for (law, target), count in where.items())
        grades = misses["grade"].value_counts().to_dict()
        bullets.append(f"**Where GP misses** (full training split): {text}; grades of the misses: "
                       + ", ".join(f"{g} {k}" for g, k in grades.items()) + ". "
                       "`main_terms` means the big terms were found but a small true term (e.g. a two-loop term) was not.")
    return bullets


def write_gp_outputs(recovery_path, tables_dir, figures_dir, order: list, style: str = "paper") -> dict:
    """Write the GP map and table if the recovery log (results/gp_recovery.csv) exists;
    return what was written and the extra finding bullets."""
    recovery = read_recovery(recovery_path)
    if recovery.empty:  # GP has not been run yet
        return {"figure": None, "table": None, "bullets": []}
    order = [key for key in order if key in set(zip(recovery["law"], recovery["target"]))]
    figure = plot_recovery_map(Path(figures_dir) / "gp_recovery_map.png", recovery, order, style=style)
    table_path = Path(tables_dir) / "gp_equations.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    text = ("# GP equations at the reference setting\n\nNoise 5%, full training split, seed 0. "
            "Grades: exact = true terms and every coefficient within 5%; structure = true terms; "
            "main_terms = big true terms only; fail = wrong or missing big terms. "
            "Generated by `python -m viz.make_plots`.\n\n" + equation_table(recovery, order) + "\n")
    table_path.write_text(text, encoding="utf-8", newline="\n")
    return {"figure": figure, "table": table_path, "bullets": gp_findings(recovery)}
