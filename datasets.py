"""
datasets.py — Makes the synthetic datasets for PhysiDiscover.

WHAT THIS FILE DOES
-------------------
For every law in laws.py and every noise level (0%, 1%, 5%, 10%) it writes one
CSV file:

    data/{law_name}_noise{NN}.csv        e.g. data/law1_gauge1loop_SM_noise05.csv

plus data/ground_truth.json, which stores the true equation of every target.

COLUMNS IN EACH CSV
-------------------
* input columns            (e.g. g1, g2, g3)  — exact values, no noise
* target columns           (e.g. beta1)       — WITH noise: use these to TRAIN
* target columns + "_true" (e.g. beta1_true)  — WITHOUT noise: use only to EVALUATE
* split                    — one of: train, val, test, extrap

WHAT THE SPLITS MEAN
--------------------
* train (70%) : the model learns from these rows
* val   (15%) : used to choose settings (e.g. MLP size, GP's lambda)
* test  (15%) : used ONCE at the end to report the final score
* extrap      : rows OUTSIDE the training range. They test whether a model
                learned the law itself, or only memorised the region it saw.
                A correct equation keeps working here; a decision tree or
                neural network usually does not.
train/val/test are all inside the training range ("interpolation").

IMPORTANT DESIGN CHOICE: only the noise changes between noise levels
--------------------------------------------------------------------
For a given law, the 0%, 1%, 5% and 10% files contain the SAME input points
and the SAME split. Only the noise added to the targets differs. This way, if
a model does worse at 10% noise, we know the noise caused it (a fair
experiment for RQ3).

NOISE
-----
Multiplicative Gaussian noise:  y_observed = y_true * (1 + sigma * N(0, 1))
sigma = 0.01 means about 1% error on each value. Fixed random seeds make every
file exactly reproducible.
"""

import json
import os
import numpy as np
import pandas as pd

from laws import LAWS

NOISE_LEVELS = [0.0, 0.01, 0.05, 0.10]   # 0%, 1%, 5%, 10%
N_IN = 1000        # rows inside the training range (for "sampled" laws)
N_EXTRAP = 200     # rows in the extrapolation region (for "sampled" laws)
N_GRID = 300       # rows for "grid" laws (Law 2)
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _sample_box(box, n, rng):
    """Draw n random points uniformly inside a box.

    box = [(low_1, high_1), (low_2, high_2), ...], one pair per input.
    Returns an array of shape (n, number_of_inputs).
    """
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    return lo + (hi - lo) * rng.uniform(size=(n, len(box)))


def _outside(X, box):
    """True for each row of X that has at least one input outside the box."""
    lo = np.array([b[0] for b in box])
    hi = np.array([b[1] for b in box])
    return np.any((X < lo) | (X > hi), axis=1)


def _sample_shell(train_box, full_box, n, rng):
    """Draw n random points inside full_box but OUTSIDE train_box.

    Method ("rejection sampling"): draw many points in the big box, throw
    away the ones inside the training box, repeat until we have n.
    """
    out = []
    while sum(len(o) for o in out) < n:
        X = _sample_box(full_box, 4 * n, rng)
        out.append(X[_outside(X, train_box)])
    return np.concatenate(out)[:n]


def _interp_split(n, rng):
    """Randomly label n rows as train (70%), val (15%) or test (15%)."""
    labels = np.empty(n, dtype=object)
    idx = rng.permutation(n)                     # shuffle row numbers
    n_tr = int(round(FRACTIONS["train"] * n))
    n_va = int(round(FRACTIONS["val"] * n))
    labels[idx[:n_tr]] = "train"
    labels[idx[n_tr:n_tr + n_va]] = "val"
    labels[idx[n_tr + n_va:]] = "test"
    return labels


# ---------------------------------------------------------------------------
# Main functions
# ---------------------------------------------------------------------------
def make_dataset(law_name, noise=0.0, seed=0):
    """Build one dataset as a pandas DataFrame.

    law_name : a key of LAWS, e.g. "law1_gauge1loop_SM"
    noise    : noise level, e.g. 0.05 for 5%
    seed     : controls the input points and the split. Use the SAME seed for
               all noise levels of a law, so only the noise differs.
    """
    law = LAWS[law_name]
    rng = np.random.default_rng(seed)            # for inputs and splits

    # --- Step 1: choose input points and their split labels -------------
    if law["kind"] == "sampled":
        # random points inside the training range ...
        X_in = _sample_box(law["train_box"], N_IN, rng)
        # ... plus random points outside it (extrapolation)
        X_ex = _sample_shell(law["train_box"], law["full_box"], N_EXTRAP, rng)
        X = np.vstack([X_in, X_ex])
        split = np.concatenate([_interp_split(N_IN, rng),
                                np.array(["extrap"] * N_EXTRAP, dtype=object)])
    else:
        # "grid" (Law 2): evenly spaced energies; the highest 20% are extrapolation
        lo, hi = law["full_box"][0]
        X = np.linspace(lo, hi, N_GRID)[:, None]
        is_ex = X[:, 0] > law["train_box"][0][1]
        split = np.empty(N_GRID, dtype=object)
        split[is_ex] = "extrap"
        split[~is_ex] = _interp_split(int((~is_ex).sum()), rng)

    # --- Step 2: compute the true targets with the law's equation ------
    Y_true = law["f"](X)

    # --- Step 3: add noise (separate random generator, so the inputs above
    #             do not change when the noise level changes) ------------
    noise_rng = np.random.default_rng([seed, int(round(noise * 1000))])
    if noise == 0:
        Y_obs = Y_true.copy()
    else:
        Y_obs = Y_true * (1 + noise * noise_rng.standard_normal(Y_true.shape))

    # --- Step 4: put everything into a table -----------------------------
    df = pd.DataFrame(X, columns=law["inputs"])
    for j, name in enumerate(law["targets"]):
        df[name] = Y_obs[:, j]               # noisy target  (for training)
        df[f"{name}_true"] = Y_true[:, j]    # clean target  (for evaluation)
    df["split"] = split
    return df


def generate_all(outdir="data", seed=0):
    """Write every law x noise level to CSV, plus ground_truth.json.

    Returns the list of file paths written.
    """
    os.makedirs(outdir, exist_ok=True)
    written = []
    for li, law_name in enumerate(LAWS):
        law_seed = seed + 1000 * li              # one seed per law, shared by all noise levels
        for noise in NOISE_LEVELS:
            df = make_dataset(law_name, noise, seed=law_seed)
            path = os.path.join(outdir, f"{law_name}_noise{int(round(noise*100)):02d}.csv")
            df.to_csv(path, index=False)
            written.append(path)

    # Save the true equations, so GP results can be checked automatically later
    truth = {name: {"title": law["title"], "inputs": law["inputs"],
                    "targets": law["targets"], "equations": law["equations"],
                    "train_range": law["train_box"], "extrap_range": law["full_box"]}
             for name, law in LAWS.items()}
    gt_path = os.path.join(outdir, "ground_truth.json")
    with open(gt_path, "w") as f:
        json.dump(truth, f, indent=2)
    written.append(gt_path)
    return written


# Runs only when you type "python datasets.py" (not when imported)
if __name__ == "__main__":
    files = generate_all()
    print(f"Wrote {len(files)} files")
