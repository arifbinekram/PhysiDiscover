"""Reads Group 1's datasets, following the "Dataset format" contract in Group 1's README.

What Group 1 delivers (in the data/ folder):
    data/{law}_noise{NN}.csv   NN = 00, 01, 05, 10 (%)
    data/ground_truth.json     the answer key: inputs, targets, true equation, train_range, extrap_range per law
CSV columns: the inputs (exact), the NOISY value of every target (what models learn from),
{target}_true (noise-free, used ONLY to measure errors), and split (train / val / test / extrap).
This module does not import Group 1's Python code; it only reads the CSV and JSON files, so Group 2 depends on the data format alone.
"""

import json  # reads the answer key
from functools import lru_cache  # cache: parse/read each thing once instead of again and again
from pathlib import Path  # paths that work on both Windows and Linux

import numpy as np  # array
import pandas as pd  # tables and CSV files
import sympy as sp  # turns an equation written as text into a function we can evaluate

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # the project folder (the parent of evaluation/)
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"  # Group 1's data folder
GROUND_TRUTH = "ground_truth.json"  # file name of Group 1's answer key
NOISE_LEVELS = (0.0, 0.01, 0.05, 0.10)  # Group 1's four noise levels (0%, 1%, 5%, 10%)
SPLITS = ("train", "val", "test", "extrap")  # Group 1's split names, in the order we show them

SLICE_INPUTS = {  # extrapolation figures: which input to vary for each target
    "law1_gauge1loop_SM": {"beta1": "g1", "beta2": "g2", "beta3": "g3"},  # beta_i depends mostly on its own coupling g_i
    "law1_gauge1loop_MSSM": {"beta1": "g1", "beta2": "g2", "beta3": "g3"},
    "law3_gauge2loop_SM": {"beta1": "g1", "beta2": "g2", "beta3": "g3"},
    "law4_topyukawa_SM": {"beta_yt": "yt"},  # the top Yukawa coupling itself
    "law5_lotkavolterra": {"dxdt": "x", "dydt": "y"},  # prey growth vs prey x, predator growth vs predator y
}  # law2 has a single input (t), so it needs no entry


def display_path(path) -> str:
    """Shorten a path to be relative to the project folder (for printing)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()  # inside the project -> short relative path
    except ValueError:  # path is outside the project
        return str(path)  # -> keep the full path


def _missing_data_message(data_dir) -> str:
    """Explain what to do when Group 1's data/ folder is missing."""
    return (f"Group 1's data was not found in {data_dir}. Put Group 1's data/ folder "
            "(28 CSV files + ground_truth.json) there, or run `python datasets.py` in the project folder.")


@lru_cache(maxsize=None)
def _read_json(path: str) -> dict:
    """Read a JSON file once and keep it in memory (cache)."""
    with open(path, encoding="utf-8") as f:  # utf-8 so Windows reads it exactly like Linux
        return json.load(f)  # JSON → Python dict


def load_ground_truth(data_dir=DEFAULT_DATA_DIR) -> dict:
    """Read ground_truth.json and return a dict keyed by dataset name."""
    path = Path(data_dir) / GROUND_TRUTH
    if not path.exists():  # Group 1's data is missing
        raise FileNotFoundError(_missing_data_message(Path(data_dir)))  # stop with a clear, helpful error
    return _read_json(str(path.resolve()))  # cached dict


def law_names(data_dir=DEFAULT_DATA_DIR) -> list:
    """All dataset names, in the order of ground_truth.json (law1 ... law5)."""
    return list(load_ground_truth(data_dir))  # e.g. ["law1_gauge1loop_SM", ...]


def get_law(law: str, data_dir=DEFAULT_DATA_DIR) -> dict:
    """The answer-key entry of one dataset (inputs, targets, equations, train_range, extrap_range)."""
    truth = load_ground_truth(data_dir)
    if law not in truth:  # catch a misspelt name
        raise KeyError(f"unknown law '{law}'; choose from {list(truth)}")  # and say which names are valid
    return truth[law]


def noise_tag(noise: float) -> str:
    """Noise level -> the part of the file name: 0.05 -> "05", 0.1 -> "10"."""
    return f"{int(round(noise * 100)):02d}"  # Group 1's naming rule


def dataset_path(law: str, noise: float, data_dir=DEFAULT_DATA_DIR) -> Path:
    """Path of a dataset CSV following Group 1's naming, e.g. data/law1_gauge1loop_SM_noise05.csv."""
    return Path(data_dir) / f"{law}_noise{noise_tag(noise)}.csv"  # noise 0.05 → noise05


@lru_cache(maxsize=64)
def _read_csv(path: str) -> pd.DataFrame:
    """Read a CSV once and keep it in memory (the same file is needed many times)."""
    return pd.read_csv(path, float_precision="round_trip")  # round_trip: numbers come back exactly as written


def load_dataset(law: str, noise: float, data_dir=DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Read one dataset and check that its columns match ground_truth.json (catches format drift early)."""
    info = get_law(law, data_dir)
    path = dataset_path(law, noise, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. " + _missing_data_message(Path(data_dir)))  # say which file is missing and what to do
    df = _read_csv(str(path.resolve())).copy()  # a copy, so callers cannot change the cached table
    expected = list(info["inputs"]) + [name for target in info["targets"] for name in (target, f"{target}_true")] + ["split"]  # inputs, then (target, target_true) for each target, then split
    if list(df.columns) != expected:  # columns differ from the contract
        raise ValueError(f"{display_path(path)} has columns {list(df.columns)}, expected {expected}")  # say exactly what was expected
    unknown = set(df["split"]) - set(SPLITS)  # split labels we do not know
    if unknown:
        raise ValueError(f"{display_path(path)} has unknown split labels {sorted(unknown)}")
    return df  # a checked dataset


def split_arrays(df: pd.DataFrame, inputs, target: str, split: str):
    """Return (X, noisy y, y_true) of one split as numpy arrays."""
    part = df[df["split"] == split]  # only this split's rows
    X = part[list(inputs)].to_numpy(dtype=float)  # input matrix
    return X, part[target].to_numpy(dtype=float), part[f"{target}_true"].to_numpy(dtype=float)  # (X, y, y_true)


def subset_positions(n_total: int, n, seed: int) -> np.ndarray:
    """Which n rows of the training split to use (the training-size / sample-efficiency experiment).

    n = None or n >= n_total -> all rows. Otherwise shuffle the row positions with `seed` and take the first n.
    Because the shuffle depends only on the seed, the 25 rows sit inside the 50 rows, which sit inside the 100 (nested subsets), so bigger n only ADDS data. GP uses the same function.
    """
    if n is None or n >= n_total:  # the whole training split
        return np.arange(n_total)
    if n < 1:  # nonsense value
        raise ValueError("n must be at least 1")
    order = np.random.default_rng(seed).permutation(n_total)  # shuffle that depends only on the seed
    return np.sort(order[:n])  # first n, back in their original order


def train_size(law: str, data_dir=DEFAULT_DATA_DIR) -> int:
    """Number of rows in the full training split (700 for laws 1/3/4/5, 168 for law 2)."""
    df = load_dataset(law, 0.0, data_dir)  # noise 0 file (inputs and splits are identical at every noise level)
    return int((df["split"] == "train").sum())


@lru_cache(maxsize=None)
def _compile(equation: str, names: tuple):
    """Parse an equation string once and turn it into a fast numpy function (cached)."""
    symbols = [sp.Symbol(name) for name in names]  # one SymPy symbol per input name
    expr = sp.sympify(equation, locals=dict(zip(names, symbols)))  # string → SymPy expression ("pi" = π)
    unknown = expr.free_symbols - set(symbols)  # names that are not inputs (e.g. a typo)
    if unknown:  # cannot evaluate an unknown name
        raise ValueError(f"equation uses unknown names {sorted(map(str, unknown))}; allowed: {list(names)}")  # and say which names are allowed
    return sp.lambdify(symbols, expr, modules="numpy")  # expression -> fast numpy function


def evaluate_equation(equation: str, names, X) -> np.ndarray:
    """Evaluate a SymPy-readable equation on every row of X (used for the true laws and for GP's equations)."""
    X = np.asarray(X, dtype=float)  # shape (rows, number of inputs)
    func = _compile(equation, tuple(names))  # compiled function
    with np.errstate(all="ignore"):  # silence warnings such as sqrt(negative); such values become nan
        values = func(*[X[:, j] for j in range(X.shape[1])])  # one argument per input column
    values = np.asarray(values, dtype=float)  # a constant equation returns a single number...
    return np.broadcast_to(values, (X.shape[0],)).copy()  # ...so always broadcast to shape (rows,)


def slice_input_for(law: str, target: str, inputs) -> str:
    """Which input to vary along the x-axis of the extrapolation figure for this target."""
    chosen = SLICE_INPUTS.get(law, {}).get(target)  # from the table above, if listed
    if chosen in inputs:
        return chosen
    digits = "".join(ch for ch in target if ch.isdigit())  # the target's digits (beta2 -> "2")
    for name in inputs:  # otherwise find the input with the same digit
        if digits and name.endswith(digits):  # e.g. beta2 -> g2
            return name
    return inputs[0]  # fallback: the first input


def slice_grid(info: dict, law: str, target: str, num: int = 400):
    """Grid for an extrapolation figure: one input sweeps the whole extrapolation range; the others are held at 75% of their training range.

    Returns (name of the swept input, its values, the full X matrix, its training range).
    """
    inputs = list(info["inputs"])
    train = np.array(info["train_range"], dtype=float)  # training range of every input
    extrap = np.array(info["extrap_range"], dtype=float)  # full range (training + extrapolation) of every input
    name = slice_input_for(law, target, inputs)  # the input that will vary
    j = inputs.index(name)  # its column number
    xs = np.linspace(extrap[j, 0], extrap[j, 1], num)  # values across training + extrapolation range
    fixed = train[:, 0] + 0.75 * (train[:, 1] - train[:, 0])  # lo + 0.75·(hi − lo)
    X = np.tile(fixed, (num, 1))  # every row starts at the fixed values
    X[:, j] = xs  # only the swept column changes
    return name, xs, X, train[j]  # name, x values, input matrix, range to shade


def target_scales(data_dir=DEFAULT_DATA_DIR) -> dict:
    """Scale of every (law, target): std of y_true on the training split (the denominator of error %)."""
    scales = {}  # (law, target) → std
    for law, info in load_ground_truth(data_dir).items():
        df = load_dataset(law, 0.0, data_dir)  # same inputs at every noise level, so the noise-0 file is enough
        train = df[df["split"] == "train"]  # the full training split only
        for target in info["targets"]:
            scales[(law, target)] = float(np.std(train[f"{target}_true"]))  # population std
    return scales  # e.g. {("law1_gauge1loop_SM", "beta1"): 0.0101, ...}
