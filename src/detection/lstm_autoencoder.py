"""
LSTM Autoencoder for satellite telemetry anomaly detection.

Architecture
------------
Encoder: LSTM(input_size → hidden) → take final hidden state
Decoder: repeat hidden state × seq_len → LSTM → linear projection back to input_size

Anomaly score = per-channel mean squared reconstruction error over a
sliding window. High reconstruction error → the sequence is unusual
relative to patterns learned during normal (training) operation.

Design choices relevant to satellite telemetry
-----------------------------------------------
- Trained exclusively on the NOMINAL training split so the model learns
  what healthy telemetry looks like. Anomalies show up as high reconstruction
  error at test time.
- Per-channel scores allow the model to integrate cleanly with the existing
  evaluation framework (same interface as statistical detectors).
- Threshold is calibrated as: mean_train_error + k * std_train_error,
  where k is a tunable sensitivity parameter.
- Sequence length (seq_len) should span at least one characteristic
  orbital feature period — at 10 s cadence, seq_len=64 covers ~11 minutes,
  which captures sub-orbital dynamics well.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional
import os


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

class _LSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        seq_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.seq_len     = seq_len
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.encoder = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            hidden_size, hidden_size, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        _, (hidden, cell) = self.encoder(x)

        # Repeat the last hidden state as decoder input at every timestep
        # hidden: (num_layers, batch, hidden_size) → use last layer
        dec_input = hidden[-1].unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_out, _ = self.decoder(dec_input, (hidden, cell))
        reconstruction = self.output_layer(dec_out)
        return reconstruction  # (batch, seq_len, input_size)


# ---------------------------------------------------------------------------
# Sliding window helper
# ---------------------------------------------------------------------------

def _make_sequences(X: np.ndarray, seq_len: int, step: int = 1) -> np.ndarray:
    """
    Convert a (n_samples, n_features) array into overlapping windows
    of shape (n_windows, seq_len, n_features).
    step=1 gives maximum overlap (every timestep gets a window).
    """
    n = len(X)
    indices = range(0, n - seq_len + 1, step)
    return np.stack([X[i: i + seq_len] for i in indices], axis=0)


# ---------------------------------------------------------------------------
# Public detector class
# ---------------------------------------------------------------------------

class LSTMAutoencoderDetector:
    """
    LSTM Autoencoder anomaly detector.

    Fit on nominal (clean) training data only.
    Score = per-channel mean squared reconstruction error.

    Parameters
    ----------
    seq_len : int
        Sliding window length in samples. Default 64 (≈11 min at 10 s cadence).
    hidden_size : int
        LSTM hidden dimension.
    num_layers : int
        Number of stacked LSTM layers in encoder and decoder.
    dropout : float
        Dropout probability (applied between LSTM layers if num_layers > 1).
    epochs : int
        Training epochs.
    batch_size : int
    lr : float
        Adam learning rate.
    threshold_k : float
        Threshold = train_mean_error + k * train_std_error per channel.
        Increase k to reduce false positives (higher precision, lower recall).
    device : str or None
        'cpu', 'cuda', or None (auto-detect).
    verbose : bool
        Print training progress.
    """

    def __init__(
        self,
        seq_len: int = 64,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 30,
        batch_size: int = 128,
        lr: float = 1e-3,
        threshold_k: float = 3.0,
        device: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        self.seq_len      = seq_len
        self.hidden_size  = hidden_size
        self.num_layers   = num_layers
        self.dropout      = dropout
        self.epochs       = epochs
        self.batch_size   = batch_size
        self.lr           = lr
        self.threshold_k  = threshold_k
        self.verbose      = verbose

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model: Optional[_LSTMAutoencoder]  = None
        self._mu:    Optional[np.ndarray]         = None   # per-channel mean of train errors
        self._sigma: Optional[np.ndarray]         = None   # per-channel std of train errors
        self._thresholds: Optional[np.ndarray]    = None
        self._columns: list[str] = []
        self._n_features: int = 0

    # ------------------------------------------------------------------
    # Normalisation (fitted on training data, applied to all splits)
    # ------------------------------------------------------------------

    def _fit_normalizer(self, df: pd.DataFrame) -> None:
        self._norm_mu    = df.mean().to_numpy().astype(np.float32)
        self._norm_sigma = df.std().replace(0, 1).to_numpy().astype(np.float32)

    def _normalize(self, df: pd.DataFrame) -> np.ndarray:
        return ((df.to_numpy().astype(np.float32) - self._norm_mu)
                / self._norm_sigma)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "LSTMAutoencoderDetector":
        self._columns   = list(df.columns)
        self._n_features = len(self._columns)

        # Normalize
        self._fit_normalizer(df)
        X = self._normalize(df)

        # Build sequences
        sequences = _make_sequences(X, self.seq_len, step=1)
        tensor    = torch.tensor(sequences, dtype=torch.float32)
        loader    = DataLoader(
            TensorDataset(tensor), batch_size=self.batch_size, shuffle=True
        )

        # Build model
        self._model = _LSTMAutoencoder(
            input_size  = self._n_features,
            hidden_size = self.hidden_size,
            num_layers  = self.num_layers,
            seq_len     = self.seq_len,
            dropout     = self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        # Train
        self._model.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self._model(batch)
                loss  = criterion(recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)
            epoch_loss /= len(tensor)
            if self.verbose and (epoch % 5 == 0 or epoch == 1):
                print(f"  [LSTM-AE] Epoch {epoch:3d}/{self.epochs}  loss={epoch_loss:.6f}")

        # Calibrate thresholds on training reconstruction error
        train_errors = self._reconstruction_errors(df)   # (n_samples, n_features)
        self._mu     = train_errors.mean(axis=0)
        self._sigma  = train_errors.std(axis=0) + 1e-9
        self._thresholds = self._mu + self.threshold_k * self._sigma
        return self

    # ------------------------------------------------------------------
    # Reconstruction error (internal)
    # ------------------------------------------------------------------

    def _reconstruction_errors(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return per-sample, per-channel squared reconstruction error,
        shape (n_samples, n_features).

        For each timestep t, the error is the mean squared error of the
        window [t-seq_len+1 … t] reconstruction, assigned back to t.
        Windows that don't exist at the start of the series are handled
        by assigning the first available window's error.
        """
        if self._model is None:
            raise RuntimeError("Not fitted.")
        self._model.eval()

        X         = self._normalize(df)
        sequences = _make_sequences(X, self.seq_len, step=1)
        tensor    = torch.tensor(sequences, dtype=torch.float32)
        loader    = DataLoader(
            TensorDataset(tensor), batch_size=256, shuffle=False
        )

        all_errors = []
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(self.device)
                recon = self._model(batch)
                # MSE per timestep per feature: (batch, seq_len, features)
                mse = (batch - recon) ** 2
                # Use only the LAST timestep of each window → assigns error to t
                last_step_mse = mse[:, -1, :].cpu().numpy()  # (batch, features)
                all_errors.append(last_step_mse)

        # Shape: (n_windows, n_features) where n_windows = n_samples - seq_len + 1
        errors = np.concatenate(all_errors, axis=0)

        # Pad the first (seq_len - 1) timesteps with the first window's error
        pad    = np.tile(errors[0:1, :], (self.seq_len - 1, 1))
        errors = np.concatenate([pad, errors], axis=0)   # (n_samples, n_features)
        return errors

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return anomaly scores ∈ [0, ∞).
        Score = (reconstruction_error - train_mu) / train_sigma per channel.
        Values > threshold_k indicate anomalies.
        """
        errors      = self._reconstruction_errors(df)
        norm_errors = (errors - self._mu) / self._sigma
        norm_errors = np.clip(norm_errors, 0, None)   # negative means below train average
        return pd.DataFrame(norm_errors, index=df.index, columns=self._columns)

    def predict(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Binary predictions. If threshold is None, uses the calibrated
        per-channel thresholds (= threshold_k) from training.
        Pass a custom threshold (same units as score()) to override.
        """
        t = threshold if threshold is not None else self.threshold_k
        return (self.score(df) > t).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "state_dict":  self._model.state_dict(),
            "config": {
                "input_size":  self._n_features,
                "hidden_size": self.hidden_size,
                "num_layers":  self.num_layers,
                "seq_len":     self.seq_len,
                "dropout":     self.dropout,
            },
            "norm_mu":    self._norm_mu,
            "norm_sigma": self._norm_sigma,
            "train_mu":   self._mu,
            "train_sigma":self._sigma,
            "thresholds": self._thresholds,
            "columns":    self._columns,
            "threshold_k":self.threshold_k,
        }, path)
        print(f"[LSTM-AE] Model saved to {path}")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LSTMAutoencoderDetector":
        data = torch.load(path, map_location="cpu", weights_only=False)
        cfg  = data["config"]
        obj  = cls(
            seq_len     = cfg["seq_len"],
            hidden_size = cfg["hidden_size"],
            num_layers  = cfg["num_layers"],
            dropout     = cfg["dropout"],
            threshold_k = data["threshold_k"],
            device      = device or "cpu",
        )
        obj._model = _LSTMAutoencoder(**cfg).to(obj.device)
        obj._model.load_state_dict(data["state_dict"])
        obj._model.eval()
        obj._norm_mu     = data["norm_mu"]
        obj._norm_sigma  = data["norm_sigma"]
        obj._mu          = data["train_mu"]
        obj._sigma       = data["train_sigma"]
        obj._thresholds  = data["thresholds"]
        obj._columns     = data["columns"]
        obj._n_features  = cfg["input_size"]
        return obj
