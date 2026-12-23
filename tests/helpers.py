"""Small test helpers: a PNG check, and a tiny fake dataset in exactly Group 1's format (fast, independent of Group 1's files, and with known true laws)."""

import json  # to write the fake ground_truth.json
from pathlib import Path  # paths that work on Windows and Linux

import numpy as np  # fake data
import pandas as pd  # CSV writing

from evaluation.data_io import NOISE_LEVELS, dataset_path, evaluate_equation  # Group 1's file naming and the equation evaluator

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"  # every valid PNG file starts with these 8 bytes

FAKE_TRUTH = {  # like Group 1's ground_truth.json, but two small, simple laws
    "lawA_line": {"title": "Fake linear law", "inputs": ["t"], "targets": ["u1", "u2"],
                  "equations": {"u1": "3 - 0.5*t", "u2": "1 + 2*t"},
                  "train_range": [[0.0, 8.0]], "extrap_range": [[0.0, 10.0]]},
    "lawB_cubic": {"title": "Fake cubic law", "inputs": ["g1", "g2"], "targets": ["beta1"],
                   "equations": {"beta1": "0.03*g1**3 - 0.01*g1*g2"},
                   "train_range": [[0.3, 1.1], [0.3, 1.1]], "extrap_range": [[0.3, 1.3], [0.3, 1.3]]},
}
FAKE_SIZES = {"train": 70, "val": 15, "test": 15, "extrap": 30}  # rows per split


def assert_png(path, min_bytes: int = 10_000) -> None:
    """Check that a file really is a (non-empty) PNG."""
    path = Path(path)
    assert path.exists(), f"missing figure: {path}"  # the file exists
    assert path.read_bytes()[:8] == PNG_SIGNATURE  # correct PNG signature
    assert path.stat().st_size > min_bytes  # not an empty/broken image


def write_fake_group1_data(folder) -> Path:
    """Write a small dataset following Group 1's format exactly: {law}_noise{NN}.csv x 4 noise levels + ground_truth.json."""
    folder = Path(folder)  # target folder
    folder.mkdir(parents=True, exist_ok=True)  # create it if needed
    for index, (law, info) in enumerate(FAKE_TRUTH.items()):  # every fake law
        rng = np.random.default_rng(100 + index)  # random generator for inputs and splits
        train, full = np.array(info["train_range"]), np.array(info["extrap_range"])  # the two ranges
        inside = FAKE_SIZES["train"] + FAKE_SIZES["val"] + FAKE_SIZES["test"]  # rows inside the training range
        X_in = train[:, 0] + (train[:, 1] - train[:, 0]) * rng.uniform(size=(inside, len(train)))  # points inside
        chunks = []  # points outside will be collected here
        while sum(len(c) for c in chunks) < FAKE_SIZES["extrap"]:  # rejection sampling
            X = full[:, 0] + (full[:, 1] - full[:, 0]) * rng.uniform(size=(200, len(full)))  # draw from the big box...
            chunks.append(X[np.any((X < train[:, 0]) | (X > train[:, 1]), axis=1)])  # ...keep only points outside the training box (rejection sampling)
        X_out = np.concatenate(chunks)[:FAKE_SIZES["extrap"]]  # exactly as many as needed
        X = np.vstack([X_in, X_out])  # all inputs
        split = np.array(["train"] * FAKE_SIZES["train"] + ["val"] * FAKE_SIZES["val"]
                         + ["test"] * FAKE_SIZES["test"] + ["extrap"] * FAKE_SIZES["extrap"], dtype=object)  # split label
        Y = np.stack([evaluate_equation(info["equations"][t], info["inputs"], X) for t in info["targets"]], axis=1)  # true values
        for noise in NOISE_LEVELS:  # four noise levels with the same inputs and splits (like Group 1)
            noise_rng = np.random.default_rng([index, int(round(noise * 1000))])  # separate random generator for the noise
            Y_obs = Y * (1 + noise * noise_rng.standard_normal(Y.shape))  # multiplicative noise, like Group 1
            df = pd.DataFrame(X, columns=info["inputs"])  # input column
            for j, target in enumerate(info["targets"]):  # two columns per target
                df[target] = Y_obs[:, j]  # noisy (to learn from)
                df[f"{target}_true"] = Y[:, j]  # noise-free (to evaluate)
            df["split"] = split  # split column
            df.to_csv(dataset_path(law, noise, folder), index=False)  # CSV with Group 1's file name
    with open(folder / "ground_truth.json", "w", encoding="utf-8") as f:  # answer key
        json.dump(FAKE_TRUTH, f, indent=2)
    return folder  # folder of the fake data
