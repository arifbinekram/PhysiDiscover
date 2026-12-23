"""Reading and writing results/results.csv and results/gp_equations.csv.

Every write is an "upsert" (update or insert): re-running an experiment REPLACES its old rows instead of adding duplicates, so the files never double-count. Contract: README_Group2.md, "Team contracts".
"""

from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # number checks
import pandas as pd  # tables and CSV files

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # the project folder
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "results.csv"  # the results file shared by every model (LR, DT, MLP, GP)
DEFAULT_EQUATIONS = PROJECT_ROOT / "results" / "gp_equations.csv"  # GP's equations go here
RESULT_COLUMNS = ["law", "target", "noise", "n", "seed", "model", "split",
                  "mae", "mse", "rmse", "recovered"]  # the contract's columns, in this order
KEY_COLUMNS = ("law", "target", "noise", "n", "seed", "model")  # if these six match, the old rows are replaced
EQUATION_COLUMNS = ["law", "target", "noise", "n", "seed", "equation"]  # columns of gp_equations.csv
EQUATION_KEY = ("law", "target", "noise", "n", "seed")  # key of the equation file (one equation per run)
SPLIT_ORDER = ["train", "val", "test", "extrap"]  # order in which splits are shown (Group 1's names)
MODEL_ORDER = ["LR", "DT", "MLP", "GP"]  # order in which models are shown; unknown names come after


def results_path_for(metric_target: str) -> Path:
    """Metrics against y_true go to the shared file; metrics against the noisy y go to a separate file so the two never mix."""
    return DEFAULT_RESULTS if metric_target == "true" else DEFAULT_RESULTS.with_name("results_noisy.csv")  # results.csv or results_noisy.csv


def equations_path_for(results_path) -> Path:
    """The GP equation file always sits next to the results file: results/results.csv -> results/gp_equations.csv."""
    return Path(results_path).with_name(DEFAULT_EQUATIONS.name)  # same folder, named gp_equations.csv


def format_number(value, digits: int = 4) -> str:
    """Write a number with `digits` significant digits for a table."""
    if value is None or not np.isfinite(value):  # None, nan or inf
        return "nan"  # no value
    if value != 0 and abs(value) >= 10 ** digits:  # e.g. 12345.6 -> "12346"
        return f"{value:.0f}"  # big numbers without scientific notation
    return f"{value:.{digits}g}"  # normal case (very small values become e.g. 3.21e-05 by themselves)


def markdown_table(headers: list, rows: list) -> str:
    """Build the text of a Markdown table from a header list and a list of rows."""
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]  # header line
    lines.append("|" + "|".join("---" for _ in headers) + "|")  # the line under the header
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")  # one row
    return "\n".join(lines)


def model_sort_key(name: str):
    """Sort key for models: LR, DT, MLP, GP first, any other names after them alphabetically."""
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)  # (position, name)


def split_sort_key(name: str) -> int:
    """Sort key for splits: train, val, test, extrap."""
    return SPLIT_ORDER.index(name) if name in SPLIT_ORDER else len(SPLIT_ORDER)  # unknown splits last


def _clean_recovered(value) -> str:
    """Normalize the recovered column to one of "True" / "False" / "" (empty)."""
    text = "" if value is None else str(value).strip().lower()  # any value -> lower-case text
    if text in ("true", "1", "1.0", "yes", "y", "t"):  # all the ways of writing "yes"
        return "True"  # GP found the true law
    if text in ("false", "0", "0.0", "no", "n", "f"):  # all the ways of writing "no"
        return "False"  # it did not
    return ""  # baselines leave it empty


def _to_float(series: pd.Series) -> pd.Series:
    """Text -> float with Python's float() (exact round-trip); empty or invalid text becomes nan."""
    def convert(value):  # one cell
        try:
            return float(value)  # "0.000206" -> 0.000206, identical to the last digit
        except (TypeError, ValueError):  # empty cell or invalid text
            return float("nan")
    return series.map(convert).astype(float)  # the whole column


def _to_int(series: pd.Series) -> pd.Series:
    """ "700" or "700.0" -> int 700."""
    return _to_float(series).round().astype(int)  # text -> float -> whole number


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Put the columns in the contract's order and give every column the contract's type."""
    out = pd.DataFrame(index=df.index)  # new table with the same number of rows
    out["law"] = df["law"].astype(str).str.strip()  # dataset name
    out["target"] = df["target"].astype(str).str.strip()  # target column, e.g. beta1
    out["noise"] = _to_float(df["noise"])  # noise level (0.05 = 5%)
    out["n"] = _to_int(df["n"])  # number of training rows used
    out["seed"] = _to_int(df["seed"])  # seed
    out["model"] = df["model"].astype(str).str.strip()  # model name
    out["split"] = df["split"].astype(str).str.strip()  # split name
    for metric in ("mae", "mse", "rmse"):  # the three metrics
        out[metric] = _to_float(df[metric])  # text -> number (exact)
    recovered = df["recovered"] if "recovered" in df.columns else [None] * len(df)  # missing column -> treat as empty
    out["recovered"] = [_clean_recovered(value) for value in recovered]  # True/False/empty
    return out.reset_index(drop=True)  # renumber rows from 0


def _keys(df: pd.DataFrame, columns=KEY_COLUMNS) -> pd.Series:
    """Build a text key for every row. Writing noise as {noise:g} makes 0.1 and 0.10 the same key."""
    parts = []  # pieces of the key
    for column in columns:
        if column == "noise":  # floats need a safe text form
            parts.append(df[column].map(lambda value: f"{value:g}"))
        else:
            parts.append(df[column].astype(str))  # the rest as plain text
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part  # join the pieces with "|"
    return key  # e.g. "law1_gauge1loop_SM|beta1|0.05|700|0|LR"


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the file in one fixed order: law, target, noise, n, seed, model, split (makes diffs readable)."""
    helper = df.assign(
        _model=df["model"].map(lambda name: model_sort_key(name)[0]),  # position of the model
        _split=df["split"].map(split_sort_key),  # position of the split
    )
    helper = helper.sort_values(["law", "target", "noise", "n", "seed", "_model", "model", "_split", "split"],
                                kind="stable")  # stable sort: ties keep their previous order
    return helper.drop(columns=["_model", "_split"]).reset_index(drop=True)  # drop the helper columns


def _write_csv(df: pd.DataFrame, path) -> None:
    """Write to a temporary file first, then rename it: if the program crashes half-way, the real file is not damaged."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    temp = path.with_name(path.name + ".tmp")  # temporary file
    df.to_csv(temp, index=False, lineterminator="\n")  # same line endings on every OS
    temp.replace(path)  # temp -> real file (replaces the old one in one step)


def read_results(path=DEFAULT_RESULTS) -> pd.DataFrame:
    """Read a results CSV; if it does not exist yet, return an empty table with the right columns."""
    path = Path(path)
    if not path.exists():  # no file on the very first run
        return _normalize(pd.DataFrame(columns=RESULT_COLUMNS))  # empty but with the right columns
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)  # read everything as text; empty cells stay ""
    missing = [column for column in RESULT_COLUMNS if column not in raw.columns and column != "recovered"]  # every column except `recovered` is required
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")  # say which columns are missing
    return _normalize(raw)  # back to the contract's types


def upsert_results(rows, path=DEFAULT_RESULTS) -> pd.DataFrame:
    """Add new rows; rows of the same (law, target, noise, n, seed, model) are deleted first, so re-running never duplicates."""
    rows = list(rows)  # list of dicts
    old = read_results(path)  # what the file holds now
    if not rows:  # nothing new -> do not touch the file
        return old
    new = _normalize(pd.DataFrame(rows))  # new rows in the contract's types
    keep = old[~_keys(old).isin(set(_keys(new)))]  # old rows whose key is NOT among the new keys
    merged = pd.concat([frame for frame in (keep, new) if len(frame)], ignore_index=True)  # kept old rows + new rows (empty tables skipped)
    full_key = _keys(merged) + "|" + merged["split"]  # full key including the split
    merged = merged[~full_key.duplicated(keep="last")]  # if a key appears twice, keep the last one
    merged = _sorted(merged)[RESULT_COLUMNS]  # fixed order and columns
    _write_csv(merged, path)
    return merged  # the whole new table


def read_equations(path=DEFAULT_EQUATIONS) -> pd.DataFrame:
    """Read gp_equations.csv; an empty table if it does not exist yet."""
    path = Path(path)
    if not path.exists():  # GP has not written anything yet
        return pd.DataFrame({column: [] for column in EQUATION_COLUMNS})  # empty table
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)  # read everything as text
    missing = [column for column in EQUATION_COLUMNS if column not in raw.columns]  # missing columns
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")  # say which columns are missing
    out = pd.DataFrame()  # cleaned table
    out["law"] = raw["law"].astype(str).str.strip()
    out["target"] = raw["target"].astype(str).str.strip()
    out["noise"] = _to_float(raw["noise"])  # noise level
    out["n"] = _to_int(raw["n"])  # training size
    out["seed"] = _to_int(raw["seed"])  # seed
    out["equation"] = raw["equation"].astype(str).str.strip()  # SymPy-parsable equation
    return out  # table with the right types


def upsert_equation(law: str, target: str, noise: float, n: int, seed: int, equation: str,
                    path=DEFAULT_EQUATIONS) -> pd.DataFrame:
    """Add one GP equation; an older one with the same (law, target, noise, n, seed) is replaced."""
    old = read_equations(path)  # existing equations
    new = pd.DataFrame([{"law": law, "target": target, "noise": float(noise), "n": int(n),
                         "seed": int(seed), "equation": str(equation)}])  # one-row table with the new equation
    keep = old[~_keys(old, EQUATION_KEY).isin(set(_keys(new, EQUATION_KEY)))] if len(old) else old  # rows of other runs
    merged = pd.concat([frame for frame in (keep, new) if len(frame)], ignore_index=True)  # join, skipping empty tables
    merged = merged.sort_values(list(EQUATION_KEY), kind="stable").reset_index(drop=True)[EQUATION_COLUMNS]  # fixed order and columns
    _write_csv(merged, path)
    return merged  # the whole new table


# ---------------------------------------------------------------------------
# GP recovery log (added in Group 3): did GP find the TRUE equation?
# ---------------------------------------------------------------------------
DEFAULT_RECOVERY = PROJECT_ROOT / "results" / "gp_recovery.csv"  # one row per GP search
RECOVERY_COLUMNS = ["law", "target", "noise", "n", "seed", "grade", "equation", "true_equation", "size",
                    "max_coef_error", "missing_terms", "extra_terms", "generations", "seconds"]


def recovery_path_for(results_path) -> Path:
    """The recovery log always sits next to the results file (same idea as gp_equations.csv)."""
    return Path(results_path).with_name(DEFAULT_RECOVERY.name)


def read_recovery(path=DEFAULT_RECOVERY) -> pd.DataFrame:
    """Read gp_recovery.csv; an empty table with the right columns if it does not exist yet."""
    path = Path(path)
    if not path.exists():  # GP has not been run yet
        return pd.DataFrame({column: [] for column in RECOVERY_COLUMNS})
    df = pd.read_csv(path, keep_default_na=False)  # keep empty text cells as "" (not NaN)
    df["noise"] = _to_float(df["noise"])  # same number types as results.csv, so keys match
    df["n"], df["seed"] = _to_int(df["n"]), _to_int(df["seed"])
    return df


def upsert_recovery(law: str, target: str, noise: float, n: int, seed: int, details: dict,
                    path=DEFAULT_RECOVERY) -> pd.DataFrame:
    """Add one GP grading row; an older row with the same (law, target, noise, n, seed) is replaced.

    Same "upsert" rule as results.csv, so re-running an experiment never creates duplicates.
    """
    old = read_recovery(path)
    row = {"law": law, "target": target, "noise": float(noise), "n": int(n), "seed": int(seed)}
    row.update({column: details.get(column, "") for column in RECOVERY_COLUMNS[5:]})  # grade, equation, ...
    new = pd.DataFrame([row])[RECOVERY_COLUMNS]
    keep = old[~_keys(old, EQUATION_KEY).isin(set(_keys(new, EQUATION_KEY)))] if len(old) else old
    merged = pd.concat([frame for frame in (keep, new) if len(frame)], ignore_index=True)
    merged = merged.sort_values(list(EQUATION_KEY), kind="stable").reset_index(drop=True)[RECOVERY_COLUMNS]
    _write_csv(merged, path)
    return merged
