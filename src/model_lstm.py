"""
model_lstm.py
=============

LSTM E-TRENDS adapté à l'intraday.

Architecture (Buchanan & Benhamou, 2025, section 6.3.1)
-------------------------------------------------------
    Input  : x_{t-T+1:t} ∈ R^{T x m}   (T = lookback length, m = #features)
    LSTM-1 : 64 units, return_sequences=True
    Dropout: rate=0.2
    LSTM-2 : 64 units, return_sequences=False
    Dense  : linear -> Δ̂_t   (scalar prediction of next-bar trend diff)

Loss
----
    MSE     : standard regression loss (default)
    Sharpe  : differentiable surrogate of the Sharpe ratio,
              -E[w_i r_i] / sqrt(Var[w_i r_i])
              with w_i = tanh(gamma * Δ̂_i) the implied position.

Training
--------
    Optimizer       : Adam, lr=1e-3
    Batch size      : 64
    Max epochs      : 100
    Early stopping  : patience=10 on validation loss, restore best weights
    LR scheduler    : ReduceLROnPlateau, factor=0.5, patience=5

The interface mirrors `models_classical.py` to keep the
MLPredictionStrategy backtest path identical:

    >>> from src.model_lstm import LSTMTrainer, build_sequences
    >>> trainer = LSTMTrainer(input_dim=11, lookback=100)
    >>> trainer.fit(X_train, y_train, X_val, y_val)
    >>> preds = trainer.predict(X_oos, original_index=oos_index)
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Literal

# Avoid OpenMP runtime conflict when both torch's bundled libomp and a
# system libomp (e.g. brew install libomp for lightgbm) are loaded in the
# same process — manifests as a SIGSEGV on macOS Intel.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# =============================================================================
# Sequence preparation
# =============================================================================
def build_sequences(
    X: np.ndarray, y: np.ndarray, lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform feature matrix (N, m) into sliding sequences (N-T+1, T, m).

    Returns
    -------
    X_seq : np.ndarray of shape (N - lookback + 1, lookback, m)
    y_seq : np.ndarray of shape (N - lookback + 1,)
        Aligned with the LAST timestep of each sequence.
    """
    N, m = X.shape
    if N < lookback:
        raise ValueError(f"Need at least {lookback} samples, got {N}")
    n_seq = N - lookback + 1
    X_seq = np.empty((n_seq, lookback, m), dtype=np.float32)
    for i in range(n_seq):
        X_seq[i] = X[i : i + lookback]
    y_seq = y[lookback - 1 :].astype(np.float32)
    return X_seq, y_seq


# =============================================================================
# Architecture
# =============================================================================
class ETrendsLSTM(nn.Module):
    """E-TRENDS LSTM : 2 layers, dropout, dense linear output."""

    def __init__(self, input_dim: int, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim,
            num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, m)
        out, _ = self.lstm(x)
        # take last timestep
        last = out[:, -1, :]   # (B, hidden)
        return self.head(last).squeeze(-1)   # (B,)


# =============================================================================
# Loss functions
# =============================================================================
def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


def sharpe_loss(pred: torch.Tensor, target: torch.Tensor,
                gamma: float = 2.0, eps: float = 1e-6) -> torch.Tensor:
    """Negative Sharpe surrogate. Position w = tanh(gamma * pred), payoff
    proxy = w * sign(target). We use target itself instead of returns (the
    target IS Δ_{t+1} which is itself a return-like signal).
    """
    w = torch.tanh(gamma * pred)
    payoff = w * target
    mu = payoff.mean()
    sigma = payoff.std(unbiased=True) + eps
    return -mu / sigma


# =============================================================================
# Trainer
# =============================================================================
@dataclass
class LSTMTrainer:
    """High-level wrapper combining model, optimizer, training loop."""
    input_dim: int
    lookback: int = 100
    hidden_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    loss_type: Literal["mse", "sharpe"] = "mse"
    gamma: float = 2.0
    seed: int = 42
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # Internal state (set during fit)
    model: ETrendsLSTM = field(init=False, default=None)
    history: dict = field(init=False, default_factory=lambda: {"train": [], "val": []})
    _best_state: dict = field(init=False, default=None)

    def _init_model(self) -> None:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.model = ETrendsLSTM(
            input_dim=self.input_dim, hidden_dim=self.hidden_dim,
            num_layers=self.num_layers, dropout=self.dropout,
        ).to(self.device)

    def _loss(self, pred, target):
        if self.loss_type == "mse":
            return mse_loss(pred, target)
        return sharpe_loss(pred, target, gamma=self.gamma)

    # ------------------------------------------------------------------
    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
        verbose: bool = False,
    ) -> "LSTMTrainer":
        """X_*, y_* are NumPy arrays (shape (N, m) and (N,)).
        We build sequences internally from these aligned arrays."""
        self._init_model()

        Xs_tr, ys_tr = build_sequences(X_train, y_train, self.lookback)
        Xs_va, ys_va = build_sequences(X_val, y_val, self.lookback)

        ds_tr = TensorDataset(torch.from_numpy(Xs_tr), torch.from_numpy(ys_tr))
        ds_va = TensorDataset(torch.from_numpy(Xs_va), torch.from_numpy(ys_va))
        loader_tr = DataLoader(ds_tr, batch_size=self.batch_size, shuffle=True)
        loader_va = DataLoader(ds_va, batch_size=self.batch_size, shuffle=False)

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=5,
        )

        best_val = float("inf")
        bad_epochs = 0

        for epoch in range(self.max_epochs):
            # ---- Train ----
            self.model.train()
            tot_loss, n = 0.0, 0
            for xb, yb in loader_tr:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                pred = self.model(xb)
                loss = self._loss(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                tot_loss += loss.item() * xb.size(0)
                n += xb.size(0)
            train_loss = tot_loss / max(n, 1)

            # ---- Val ----
            self.model.eval()
            tot_loss, n = 0.0, 0
            with torch.no_grad():
                for xb, yb in loader_va:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    pred = self.model(xb)
                    loss = self._loss(pred, yb)
                    tot_loss += loss.item() * xb.size(0)
                    n += xb.size(0)
            val_loss = tot_loss / max(n, 1)

            self.history["train"].append(train_loss)
            self.history["val"].append(val_loss)
            scheduler.step(val_loss)

            if val_loss < best_val - 1e-7:
                best_val = val_loss
                bad_epochs = 0
                self._best_state = {k: v.detach().clone()
                                     for k, v in self.model.state_dict().items()}
            else:
                bad_epochs += 1

            if verbose and (epoch + 1) % 10 == 0:
                logger.info("  epoch %3d  train=%.5f  val=%.5f  bad=%d",
                            epoch + 1, train_loss, val_loss, bad_epochs)

            if bad_epochs >= self.patience:
                if verbose:
                    logger.info("  early stop at epoch %d (best val=%.5f)",
                                epoch + 1, best_val)
                break

        if self._best_state is not None:
            self.model.load_state_dict(self._best_state)
        self.model.eval()
        return self

    # ------------------------------------------------------------------
    def predict(
        self, X: np.ndarray, original_index: pd.DatetimeIndex,
    ) -> pd.Series:
        """Predict on a feature matrix (N, m). Returns a Series of length
        N-lookback+1 indexed on the corresponding tail of `original_index`.
        Earlier timestamps are filled with 0 by the caller via reindex."""
        Xs, _ = build_sequences(X, np.zeros(len(X), dtype=np.float32),
                                 self.lookback)
        self.model.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(Xs), 256):
                batch = torch.from_numpy(Xs[i : i + 256]).to(self.device)
                preds.append(self.model(batch).cpu().numpy())
        flat = np.concatenate(preds)
        # Indexes : the last timestep of each sequence
        idx = original_index[self.lookback - 1 :]
        return pd.Series(flat, index=idx, name="pred_LSTM")
