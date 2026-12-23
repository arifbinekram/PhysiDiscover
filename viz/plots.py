"""Reusable plotting functions; style="paper" (white, for the report) or style="dark" (dark background, for screens).

Every figure is a 150-dpi PNG drawn with Matplotlib's Agg backend (no window opens, so it also works on servers and Colab).
"""

from contextlib import contextmanager  # to switch a style on temporarily
from pathlib import Path  # paths that work on Windows and Linux

import matplotlib  # plotting library

matplotlib.use("Agg")  # draw to PNG without a screen (works on Windows and Linux)
import matplotlib.pyplot as plt  # noqa: E402  (must be imported after choosing the backend)
import numpy as np  # noqa: E402
from matplotlib.colors import to_hex, to_rgb  # noqa: E402  (to mix colours)
from matplotlib.lines import Line2D  # noqa: E402  (hand-made legend symbols)
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator  # noqa: E402  (axis ticks)

from evaluation.data_io import evaluate_equation, slice_grid  # noqa: E402  (equation evaluation and the slice grid)
from evaluation.results_io import model_sort_key  # noqa: E402  (model order)

DPI = 150  # resolution of every PNG
STYLES = {  # colours of the two styles. Model colours are the same in every figure. NO BLUE anywhere (project rule): LR amber, DT brick red, MLP green, GP purple-magenta. The set was checked with a colour-vision-deficiency validator (every pair stays distinguishable for red-green colour blindness); markers and labels add a second cue
    "paper": {
        "surface": "#ffffff", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
        "grid": "#e1e0d9", "axis": "#c3c2b7", "shade": "#f6efe1", "true": "#898781", "gp": "#b13fbf",
        "models": {"LR": "#d48a00", "DT": "#b8332f", "MLP": "#1baf7a"},
        "extra": ["#8a6d00", "#e87ba4", "#6f8f00", "#a0522d", "#e34948"],
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835", "shade": "#2a2620", "true": "#898781", "gp": "#b85fd0",
        "models": {"LR": "#b88b00", "DT": "#c23a35", "MLP": "#16a372"},
        "extra": ["#a07c00", "#d55181", "#7a9a10", "#b8693a", "#e66767"],
    },
}
MARKERS = {"LR": "o", "DT": "s", "MLP": "^", "GP": "D"}  # marker per model, so lines differ by shape as well as colour
FLOOR = 1e-3  # errors (%) below this are drawn at the bottom edge of log axes (e.g. LR's ~1e-12 at 0% noise)
INPUT_LABELS = {  # full input names for axis labels
    "g1": "g1 (hypercharge coupling)", "g2": "g2 (weak coupling)", "g3": "g3 (strong coupling)",
    "t": "t = ln(mu / MZ)", "yt": "yt (top Yukawa coupling)", "x": "x (prey)", "y": "y (predator)",
}
TARGET_LABELS = {  # full target names
    "beta1": "beta1 = dg1/dt", "beta2": "beta2 = dg2/dt", "beta3": "beta3 = dg3/dt",
    "alpha_inv1": "1/alpha1", "alpha_inv2": "1/alpha2", "alpha_inv3": "1/alpha3",
    "beta_yt": "beta_yt = dyt/dt", "dxdt": "dx/dt", "dydt": "dy/dt",
}
_EXTRA_SLOTS: dict = {}  # unknown model name -> colour slot (fixed once given)


def get_style(style: str) -> dict:
    """Return the colour dictionary of a style."""
    if style not in STYLES:  # catch a wrong name
        raise ValueError(f"style must be one of {list(STYLES)}")  # say which styles exist
    return STYLES[style]


@contextmanager
def style_context(style: str):
    """Every figure drawn inside `with style_context("dark"):` gets that style."""
    c = get_style(style)
    rc = {
        "figure.facecolor": c["surface"], "axes.facecolor": c["surface"], "savefig.facecolor": c["surface"],  # background
        "text.color": c["ink"], "axes.labelcolor": c["ink2"], "axes.titlecolor": c["ink"],  # text colours
        "axes.edgecolor": c["axis"], "xtick.color": c["axis"], "ytick.color": c["axis"],  # axis lines and tick marks
        "xtick.labelcolor": c["ink2"], "ytick.labelcolor": c["ink2"],  # tick numbers
        "axes.grid": True, "grid.color": c["grid"], "grid.linewidth": 0.8, "grid.linestyle": "-",  # light solid grid
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,  # grid behind the data; no top/right border
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "figure.dpi": 100, "savefig.dpi": DPI,
    }
    with plt.rc_context(rc):  # the previous settings return when the block ends
        yield c  # the colour dict can be used inside the block


def order_models(names) -> list:
    """Model names always in the same order: LR, DT, MLP, GP, then any others."""
    return sorted(dict.fromkeys(names), key=model_sort_key)  # duplicates removed, then sorted


def model_color(name: str, style: str) -> str:
    """Colour of a model; the same model gets the same colour in every figure."""
    c = get_style(style)
    if name == "GP":  # GP has its own rule
        return c["gp"]  # GP: purple-magenta, distinct from the three baselines
    if name in c["models"]:  # a known baseline
        return c["models"][name]  # fixed colours for LR, DT, MLP
    slot = _EXTRA_SLOTS.setdefault(name, len(_EXTRA_SLOTS))  # next free slot for an unknown name
    return c["extra"][slot % len(c["extra"])]  # wrap around when slots run out


def tint(color: str, surface: str, amount: float = 0.5) -> str:
    """Lighten a colour towards the background (amount = share of the original colour)."""
    rgb, base = np.array(to_rgb(color)), np.array(to_rgb(surface))  # both colours as (r, g, b) numbers
    return to_hex(base + amount * (rgb - base))  # mix the two colours


def save_figure(fig, path) -> Path:
    """Write a figure as PNG and free its memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    fig.savefig(path, dpi=DPI)  # 150 dpi PNG
    plt.close(fig)  # free memory (important when drawing many figures)
    return path


def _header(fig, title: str, subtitle: str, c: dict, left: float, top_inches: float = 0.16) -> None:
    """Place a bold title at the top left and a smaller subtitle under it."""
    height = fig.get_figheight()  # figure height in inches
    fig.text(left, 1 - top_inches / height, title, ha="left", va="top", fontsize=12, fontweight="bold", color=c["ink"])  # title: bold, left-aligned
    if subtitle:
        fig.text(left, 1 - (top_inches + 0.27) / height, subtitle, ha="left", va="top", fontsize=9, color=c["ink2"])  # subtitle: smaller, softer colour


def _end_labels(ax, series: list, c: dict) -> None:
    """Write each line's name at its right end; if two names would overlap, the later one is skipped (the legend still names it).

    series = [(name, last x, last y)]. Gaps are measured in screen pixels, so it works on linear and log axes.
    """
    low, high = ax.get_ylim()  # y-axis limits
    min_gap = 12 * ax.figure.dpi / 72  # minimum gap between two labels: 12 points
    placed = []  # heights (pixels) already used by a label
    for name, x_end, y_end in series:
        if not (np.isfinite(y_end) and low <= y_end <= high):  # no label outside the axis
            continue
        pixel = ax.transData.transform((x_end, y_end))[1]  # data value -> screen height
        if all(abs(pixel - other) >= min_gap for other in placed):  # write only if there is room
            ax.annotate(name, xy=(x_end, y_end), xytext=(6, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=9, color=c["ink2"], annotation_clip=False)  # text in a neutral ink colour, not the line colour (easier to read)
            placed.append(pixel)  # this height is now taken




def short_law(law: str) -> str:
    """Short dataset label: law1_gauge1loop_SM -> "law1 SM", law5_lotkavolterra -> "law5"."""
    parts = law.split("_")
    return f"{parts[0]} {parts[-1]}" if parts[-1] in ("SM", "MSSM") else parts[0]  # keep SM/MSSM when present


def input_label(name: str) -> str:
    """Axis label of an input (the name itself if unknown)."""
    return INPUT_LABELS.get(name, name)


def target_label(name: str) -> str:
    """Axis label of a target (the name itself if unknown)."""
    return TARGET_LABELS.get(name, name)


def plot_slices(path, panels: list, *, title: str, subtitle: str = "", style: str = "paper") -> Path:
    """Extrapolation slice: each panel shows the true law (thick grey) against the models' curves; the training range is shaded.

    panels = [{"title", "xs", "y_true", "curves": {model: values}, "train_range", "xlabel", "ylabel"}]
    The curve named "GP" is dashed, so both it and the true law stay visible when GP lies exactly on top of the law.
    """
    names = order_models(name for panel in panels for name in panel["curves"])  # model order across all panels
    with style_context(style) as c:  # style active inside this block
        width, height = max(7.6, 4.3 * len(panels) + 1.0), 5.3  # wider for more panels
        fig, axes = plt.subplots(1, len(panels), figsize=(width, height), squeeze=False)  # panels side by side
        left = 0.85 / width  # left margin (inches -> fraction)
        fig.subplots_adjust(left=left, right=1 - 0.95 / width, top=1 - 1.45 / height, bottom=0.65 / height,
                            wspace=0.32)  # room at the top for title, subtitle, legend and panel titles
        for ax, panel in zip(axes[0], panels):  # one panel per target
            xs = np.asarray(panel["xs"], dtype=float)  # values of the swept input
            y_true = np.asarray(panel["y_true"], dtype=float)  # true law values
            ax.axvspan(*panel["train_range"], color=c["shade"], linewidth=0, zorder=0)  # training range
            ax.plot(xs, y_true, color=c["true"], linewidth=5.5, label="true law", zorder=2)  # true law: thick line underneath
            for name in names:
                if name not in panel["curves"]:  # model missing in this panel
                    continue
                values = np.asarray(panel["curves"][name], dtype=float)  # model curve
                if name == "GP":  # GP is drawn differently
                    ax.plot(xs, values, color=c["gp"], linewidth=1.8, linestyle=(0, (4, 2.5)),
                            dash_capstyle="butt", label=name, zorder=5)  # GP: dashed
                else:
                    ax.plot(xs, values, color=model_color(name, style), label=name, zorder=3)  # baseline: solid
            base = [y_true] + [np.asarray(v, dtype=float) for k, v in panel["curves"].items() if k != "GP"]  # everything except GP
            stacked = np.concatenate(base)  # all values in one array
            low, high = float(np.nanmin(stacked)), float(np.nanmax(stacked))  # y-limits from the law and baselines (an odd GP curve cannot wreck the axis)
            span = (high - low) or 1.0  # avoid dividing by 0 if all values are equal
            ax.set_ylim(low - 0.06 * span, high + 0.15 * span)  # room at the top for the "training range" label
            ax.set_xlim(xs[0], xs[-1])  # x-axis: the whole extrapolation range
            ax.set_xlabel(panel["xlabel"])
            ax.set_ylabel(panel["ylabel"])
            ax.set_title(panel["title"], loc="left", fontsize=9.5)  # panel title
            ax.text(0.5 * sum(panel["train_range"]), 0.975, "training range", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8.5, color=c["ink2"])  # label inside the shaded area
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))  # plain numbers (0.02) instead of a separate x10^-2
        last = axes[0][-1]  # last panel
        ends = [("true law", panels[-1]["xs"][-1], float(np.asarray(panels[-1]["y_true"])[-1]))]  # end point of the true law
        ends += [(name, panels[-1]["xs"][-1], float(np.asarray(panels[-1]["curves"][name])[-1]))
                 for name in names if name in panels[-1]["curves"]]  # end points of the models
        _end_labels(last, ends, c)  # line names in the last panel
        found = {}  # label -> handle over all panels (so GP shows even if only some panels have it)
        for ax in axes[0]:
            for handle, label in zip(*ax.get_legend_handles_labels()):  # this panel's legend entries
                found.setdefault(label, handle)  # keep the first handle seen per label
        labels = ["true law", *[name for name in names if name in found]]  # true law first, then the models in order
        handles = [found[label] for label in labels]  # handles in the same order
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(left - 0.012, 1 - 1.08 / height),
                   ncol=len(labels), columnspacing=1.4, handlelength=1.8)  # legend: under the subtitle, above the panel titles
        _header(fig, title, subtitle, c, left=left)  # title and subtitle at the top
        return save_figure(fig, path)  # write the PNG and return its path


def plot_law_slices(path, law: str, info: dict, models: dict, *, equations: dict | None = None,
                    subtitle: str = "", style: str = "paper", num: int = 400) -> Path:
    """Extrapolation figure of one dataset: one panel per target.

    models = {(target, model name): fitted model}; equations = {target: GP's equation string} (optional).
    """
    inputs = list(info["inputs"])  # input column names
    panels = []  # one panel per target
    for target in info["targets"]:
        name, xs, X, train_range = slice_grid(info, law, target, num)  # one input sweeps, the others stay at 75% of their training range
        curves = {model: fitted.predict(X) for (tgt, model), fitted in models.items() if tgt == target}  # model curves
        if equations and equations.get(target):  # GP's equation is available
            curves["GP"] = evaluate_equation(equations[target], inputs, X)  # curve from the equation string (SymPy lambdify)
        fixed = ", ".join(f"{other} = {X[0, k]:.3g}" for k, other in enumerate(inputs) if other != name)  # inputs held fixed
        panels.append({"title": f"{target} vs {name}" + (f"  ({fixed})" if fixed else ""), "xs": xs,  # this target's panel
                       "y_true": evaluate_equation(info["equations"][target], inputs, X), "curves": curves,
                       "train_range": train_range, "xlabel": input_label(name), "ylabel": target_label(target)})
    title = f"{law}: {info.get('title', '')}".rstrip(": ")  # e.g. "law1_gauge1loop_SM: One-loop gauge ..."
    return plot_slices(path, panels, title=title, subtitle=subtitle, style=style)  # the drawing itself happens in plot_slices


def plot_metric_grid(path, rows: dict, *, columns: dict, xlabel: str, title: str, subtitle: str = "",
                     xticks=None, xticklabels=None, xscale: str = "linear", style: str = "paper") -> Path:
    """Grid of line charts: rows = targets, columns = splits; one line per model per panel, error bars = ± std over seeds.

    rows = {target: {split: {model: (x, mean, std)}}}; columns = {split: column title};
    y = error (RMSE / target std, %), log scale, shared by all panels.
    """
    names = order_models(name for cells in rows.values() for series in cells.values() for name in series)  # model order
    values = [np.asarray(mean, dtype=float) for cells in rows.values() for series in cells.values()
              for (_, mean, _) in series.values()]  # every mean
    clipped = any(np.any(np.isfinite(v) & (v < FLOOR)) for v in values)  # is any value below the floor?
    with style_context(style) as c:  # style active inside this block
        n_rows = len(rows)  # number of targets
        height = 1.5 + 2.45 * n_rows  # taller for more targets
        fig, axes = plt.subplots(n_rows, len(columns), figsize=(9.6, height), sharey=True, sharex=True,
                                 squeeze=False)  # all panels share the y-axis
        top = 1 - 1.2 / height  # panels start below the title and legend
        fig.subplots_adjust(left=0.12, right=0.9, top=top, bottom=0.62 / height + 0.04, wspace=0.08,
                            hspace=0.28 + 0.1 / n_rows)  # spacing around the panels
        for r, (target, cells) in enumerate(rows.items()):  # one row per target
            ends = []  # end points of the last panel's lines
            for k, (split, column_title) in enumerate(columns.items()):  # one column per split
                ax = axes[r][k]  # this panel
                ends = []  # reset per panel; after the loop it holds the last column's
                for name in names:
                    if name not in cells.get(split, {}):  # model missing in this panel
                        continue
                    x, mean, std = (np.asarray(v, dtype=float) for v in cells[split][name])  # three arrays
                    std = np.nan_to_num(std, nan=0.0)  # a single seed has no std -> zero error bar
                    mean = np.maximum(mean, FLOOR)  # very small values sit at the bottom edge of the log axis
                    lower = np.minimum(std, 0.8 * mean)  # keep the lower end of the error bar above 0 (lists in yerr avoid a numpy warning for one-point lines)
                    ax.errorbar(x, mean, yerr=[lower.tolist(), std.tolist()], color=model_color(name, style), label=name, zorder=3,
                                marker=MARKERS.get(name, "o"), markersize=6, markeredgecolor=c["surface"],
                                markeredgewidth=1.3, linestyle=(0, (4, 2.5)) if name == "GP" else "-",
                                capsize=2.5, elinewidth=1.1)  # line + marker + error bar; GP dashed
                    ends.append((name, x[-1], mean[-1]))  # right-end point
                ax.set_xscale(xscale)  # linear or log x-axis
                ax.set_yscale("log")  # y-axis: log
                if xticks is not None:  # tick positions given
                    ax.set_xticks(list(xticks), list(xticklabels if xticklabels is not None else xticks))  # ticks exactly at the data values
                    ax.xaxis.set_minor_locator(NullLocator())  # no minor ticks on x
                    ax.xaxis.set_minor_formatter(NullFormatter())  # and no minor tick labels
                if r == 0:  # column names on the top row only
                    ax.set_title(column_title, loc="left")  # column title
                if r == n_rows - 1:  # x-axis name on the bottom row only
                    ax.set_xlabel(xlabel)
            axes[r][0].set_ylabel(f"{target_label(target)}\nerror (% of std)")  # row name = target
            _end_labels(axes[r][-1], ends, c)  # line names in the row's last panel
        first = axes[0][0]  # first panel
        low, high = first.get_ylim()  # y-axis limits
        first.set_ylim(max(low, FLOOR * 0.8), high)  # never below the floor
        low, high = first.get_ylim()  # new limits
        decades = np.log10(high / low)  # how many powers of ten the axis spans
        first.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if decades < 3 else (1,)))  # 1-2-5 ticks
        first.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))  # 0.1 instead of 10^-1
        first.yaxis.set_minor_locator(NullLocator())  # no minor ticks on y
        handles, labels = first.get_legend_handles_labels()  # legend entries
        handles = [handle[0] if isinstance(handle, tuple) else handle for handle in handles]  # line + marker only, without the error bar
        fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.11, top + 0.18 / height),
                   ncol=max(1, len(labels)), columnspacing=1.4, handlelength=2.2)  # legend: under the title
        note = f"; values below {FLOOR:g}% are drawn at the bottom edge" if clipped else ""  # explain the floor, if used
        _header(fig, title, subtitle + note, c, left=0.12)  # title and subtitle at the top
        return save_figure(fig, path)  # write the PNG and return its path


def plot_gap_dumbbell(path, table, *, title: str, subtitle: str = "", style: str = "paper") -> Path:
    """Interpolation vs extrapolation: one row per target, one panel per model.

    Light dot = test error (inside the training range), dark dot = extrap error (outside), the bar between them = the jump.
    Table columns: law, target, model, test, extrap (error, % of target std).
    """
    models = order_models(table["model"])  # LR, DT, MLP, GP order
    keys = list(dict.fromkeys(zip(table["law"], table["target"])))  # (law, target) in table order
    values = {(r.law, r.target, r.model): (float(r.test), float(r.extrap)) for r in table.itertuples()}  # lookup dict
    positive = [v for pair in values.values() for v in pair if np.isfinite(v) and v > 0]  # positive values only
    with style_context(style) as c:  # style active inside this block
        height = 1.9 + 0.3 * len(keys)  # taller for more rows
        width = 2.2 + 2.55 * len(models)  # wider for more models
        fig, axes = plt.subplots(1, len(models), figsize=(width, height), sharey=True, sharex=True, squeeze=False)  # panels side by side
        top = 1 - 1.35 / height  # panels start below the title and legend
        fig.subplots_adjust(left=1.95 / width, right=1 - 0.2 / width, top=top, bottom=0.62 / height, wspace=0.06)  # margin
        ys = -np.arange(len(keys))  # first target at the top
        for ax, model in zip(axes[0], models):  # one panel per model
            color = model_color(model, style)  # model colour
            light = tint(color, c["surface"], 0.45)  # light version (test)
            for y, (law, target) in zip(ys, keys):  # one row per target
                test, extrap = values.get((law, target, model), (np.nan, np.nan))  # the two errors
                if not (np.isfinite(test) and np.isfinite(extrap)):  # no result for this model and target
                    continue
                test, extrap = max(test, FLOOR), max(extrap, FLOOR)  # very small values sit at the bottom edge of the log axis
                ax.plot([test, extrap], [y, y], color=light, linewidth=2.2, zorder=2, solid_capstyle="butt")  # the jump
                ax.plot(test, y, "o", color=light, markersize=6.5, markeredgecolor=c["surface"],
                        markeredgewidth=1.2, zorder=3)  # test: light dot
                ax.plot(extrap, y, "o", color=color, markersize=7, markeredgecolor=c["surface"],
                        markeredgewidth=1.2, zorder=4)  # extrap: dark dot
            previous = None  # dataset of the previous row
            for y, (law, _) in zip(ys, keys):  # thin divider where the dataset changes
                if previous is not None and law != previous:
                    ax.axhline(y + 0.5, color=c["axis"], linewidth=0.8, zorder=1)  # dataset boundary
                previous = law
            ax.set_xscale("log")  # errors span many powers of ten -> log scale
            ax.grid(axis="y", visible=False)  # vertical grid lines only
            ax.set_title(model, loc="left", color=c["ink"])  # panel name = model
            ax.set_xlabel("error (% of target std)")
        first = axes[0][0]  # first panel
        first.set_yticks(ys, [f"{short_law(law)} · {target}" for law, target in keys])  # row names
        first.tick_params(axis="y", length=0)  # no tick marks on y
        first.set_ylim(ys[-1] - 0.7, 0.7)  # a little room above and below
        if positive:  # x-limits from the data
            low, high = max(min(positive), FLOOR), max(positive)  # smallest and largest value
            first.set_xlim(low / 2, high * 2)  # a little room on both sides
        first.xaxis.set_major_locator(LogLocator(base=10, subs=(1,)))  # 0.01, 0.1, 1, 10 ...
        first.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))  # 0.1 instead of 10^-1
        first.xaxis.set_minor_locator(NullLocator())  # no minor ticks
        handles = [Line2D([], [], marker="o", linestyle="", color=tint(c["muted"], c["surface"], 0.45), markersize=6.5,
                          label="test: inside the training range"),
                   Line2D([], [], marker="o", linestyle="", color=c["muted"], markersize=7,
                          label="extrap: outside the training range")]  # the legend's two grey dots
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(1.95 / width - 0.01, top + 0.12 / height),
                   ncol=2, columnspacing=1.6, handletextpad=0.4)  # legend: under the title
        _header(fig, title, subtitle, c, left=1.95 / width - 0.005)  # title and subtitle at the top
        return save_figure(fig, path)  # write the PNG and return its path
