"""MLP baseline (multi-layer perceptron, a small neural network) in PyTorch, on the CPU.

WHAT IT IS
----------
input -> 64 neurons (ReLU) -> 64 neurons (ReLU) -> 1 output.
A neural network can bend to fit almost any smooth curve INSIDE the region it was trained on.
That is exactly why it is an interesting baseline here: it usually wins inside the training
range, but it has no idea of the formula, so outside the range (extrapolation) it guesses.

KEY DESIGN CHOICES (and why)
----------------------------
* Standardize inputs and targets (mean 0, std 1). Our targets range from about 0.01 (beta
  functions) to about 60 (1/alpha). Without scaling, one learning rate cannot suit all of them.
  The scalers are fitted on the TRAINING rows only, so no information leaks from val/test.
* Full-batch Adam: the whole training set in every step (at most 700 rows, so this is cheap
  and gives smooth, repeatable training).
* Early stopping on the validation loss: train up to 3000 epochs, but stop when the val loss
  has not improved for 200 epochs, then restore the best weights. This is how the MLP is
  "tuned" without ever touching the test or extrapolation rows.
"""

import copy  # to keep a separate copy of the best weights

import numpy as np  # arrays
import torch  # PyTorch
from sklearn.preprocessing import StandardScaler  # rescales to mean 0, std 1
from torch import nn  # neural-network layers

# One CPU thread: the network is tiny, so more threads would not help, and a single thread
# makes the floating-point order (and therefore the results) repeatable.
torch.set_num_threads(1)


class MLPBaseline:
    """An MLP that follows the common interface (`fit`, `predict`)."""

    name = "MLP"  # name used in results.csv

    def __init__(self, seed: int = 0, hidden: int = 64, lr: float = 1e-3,
                 max_epochs: int = 3000, patience: int = 200):
        self.seed = seed  # controls the random starting weights
        self.hidden = hidden  # neurons per hidden layer
        self.lr = lr  # Adam learning rate (step size)
        self.max_epochs = max_epochs  # hard upper limit on training length
        self.patience = patience  # stop after this many epochs without val improvement
        self.device = torch.device("cpu")  # always CPU, so it runs on any laptop or Colab

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        """numpy array -> float32 tensor (float32 is PyTorch's normal precision)."""
        return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=self.device)

    def fit(self, X_train, y_train, X_val, y_val) -> "MLPBaseline":
        torch.manual_seed(self.seed)  # same seed -> same starting weights -> same result
        y_train = np.asarray(y_train, dtype=float).reshape(-1, 1)  # scalers want a column
        y_val = np.asarray(y_val, dtype=float).reshape(-1, 1)
        # Fit both scalers on TRAIN only (using val/test here would be data leakage).
        self.x_scaler = StandardScaler().fit(X_train)
        self.y_scaler = StandardScaler().fit(y_train)
        X_tr = self._tensor(self.x_scaler.transform(X_train))
        y_tr = self._tensor(self.y_scaler.transform(y_train))
        X_va = self._tensor(self.x_scaler.transform(X_val))  # val uses the TRAIN scaler
        y_va = self._tensor(self.y_scaler.transform(y_val))
        self.net = nn.Sequential(  # input -> 64 -> 64 -> 1
            nn.Linear(X_tr.shape[1], self.hidden), nn.ReLU(),  # hidden layer 1
            nn.Linear(self.hidden, self.hidden), nn.ReLU(),  # hidden layer 2
            nn.Linear(self.hidden, 1),  # output: one number
        ).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()  # mean squared error (in standardized units)
        best_loss, best_state, wait = float("inf"), None, 0  # best val loss so far, its weights, stall counter
        self.best_epoch_, self.epochs_run_ = 0, 0  # kept for inspection / the notebook
        for epoch in range(1, self.max_epochs + 1):
            # --- one training step on the whole training set ---
            self.net.train()
            optimizer.zero_grad()  # forget the previous step's gradients
            loss = loss_fn(self.net(X_tr), y_tr)
            loss.backward()  # compute gradients
            optimizer.step()  # update the weights
            # --- check the validation loss (no gradients needed) ---
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(X_va), y_va).item()  # against the NOISY val targets
            self.epochs_run_ = epoch
            if val_loss < best_loss:  # improvement: remember these weights
                best_loss, wait = val_loss, 0
                best_state = copy.deepcopy(self.net.state_dict())
                self.best_epoch_ = epoch
            else:  # no improvement
                wait += 1
                if wait >= self.patience:  # patience used up -> early stopping
                    break
        if best_state is not None:  # (could be None only if the loss was NaN from the start)
            self.net.load_state_dict(best_state)  # go back to the best epoch's weights
        self.best_val_loss_ = best_loss  # best val MSE, standardized units
        return self

    def predict(self, X) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            scaled = self.net(self._tensor(self.x_scaler.transform(X)))  # prediction in standardized units
        return self.y_scaler.inverse_transform(scaled.cpu().numpy().astype(float)).ravel()  # back to real units
