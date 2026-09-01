"""
Isolation Forest anomaly detectors for satellite telemetry.

Two variants:

  1. PerChannelIsolationForest
     Fits one independent Isolation Forest per telemetry channel.
     Score = average_path_length anomaly score ∈ (0, 1); higher = more anomalous.
     Advantages: interpretable per-channel scores, fast to fit, works well
     for point anomalies and mild drifts.

  2. MultivariateIsolationForest
     Fits a single Isolation Forest over all channels simultaneously,
     using optional rolling features (mean + std) as additional input dimensions.
     Captures inter-channel correlation anomalies that per-channel methods miss
     (e.g., bus voltage drops while CPU load spikes together).
     Returns a single anomaly score per timestep, broadcast to all channels.

Both follow the same fit / score / predict interface as the Week 2 detectors.
"""

import numpy as np
import pandas as pd
from typing import Optional
import joblib
import os

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class PerChannelIsolationForest:
    """
    One Isolation Forest per channel, fitted on the training window.

    Parameters
    ----------
    n_estimators : int
        Number of trees in each forest.
    contamination : float or 'auto'
        Expected fraction of anomalies. 'auto' uses the original paper's
        threshold (score = 0.5). For telemetry, 'auto' is recommended
        since true contamination rate in training data is unknown.
    random_state : int
        Reproducibility seed.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float | str = "auto",
        random_state: int = 42,
    ) -> None:
        self.n_estimators  = n_estimators
        self.contamination = contamination
        self.random_state  = random_state
        self._models: dict[str, IsolationForest] = {}
        self._scalers: dict[str, StandardScaler] = {}
        # BUGFIX (v1 -> v2): calibration bounds fixed at fit() time on the
        # training distribution (see note in score(), below).
        self._lo: dict[str, float] = {}
        self._hi: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "PerChannelIsolationForest":
        self._columns = list(df.columns)
        for ch in self._columns:
            scaler = StandardScaler()
            X = scaler.fit_transform(df[[ch]])
            model = IsolationForest(
                n_estimators=self.n_estimators,
                contamination=self.contamination,
                random_state=self.random_state,
                n_jobs=-1,
            )
            model.fit(X)
            self._models[ch]  = model
            self._scalers[ch] = scaler
            # Calibrate the [0, 1] mapping on the TRAINING distribution once,
            # not on whatever window happens to be passed to score() later.
            train_inverted = -model.score_samples(X)
            self._lo[ch] = float(train_inverted.min())
            self._hi[ch] = float(train_inverted.max())
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return anomaly scores in [0, 1]. Higher = more anomalous.
        IsolationForest.score_samples returns negative average path lengths
        (more negative = more anomalous). We invert and rescale to [0, 1].

        BUGFIX (v1 -> v2): v1 recomputed min/max on *whichever DataFrame was
        passed to score()*, independently for validation and test calls.
        That means "0.6" on the validation set and "0.6" on the test set
        did not correspond to the same anomalousness — so a threshold tuned
        on validation scores did not transfer to the test set at all. We now
        calibrate lo/hi once on the training distribution (in fit()) and
        reuse those fixed bounds for every future score() call, clipping to
        [0, 1] so out-of-range (more anomalous than anything seen in
        training) samples saturate at 1.0 instead of blowing up the scale.
        """
        if not self._models:
            raise RuntimeError("Not fitted. Call fit() first.")
        result = pd.DataFrame(index=df.index, columns=self._columns, dtype=float)
        for ch in self._columns:
            X   = self._scalers[ch].transform(df[[ch]])
            raw = self._models[ch].score_samples(X)   # negative, lower = worse
            inverted = -raw
            lo, hi = self._lo[ch], self._hi[ch]
            scaled  = np.clip((inverted - lo) / (hi - lo + 1e-9), 0.0, 1.0)
            result[ch] = scaled
        return result.astype(float)

    def predict(self, df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
        return (self.score(df) > threshold).astype(int)

    def save(self, path: str) -> None:
        joblib.dump({"models": self._models, "scalers": self._scalers,
                     "columns": self._columns,
                     "lo": self._lo, "hi": self._hi}, path)

    @classmethod
    def load(cls, path: str) -> "PerChannelIsolationForest":
        obj = cls()
        d = joblib.load(path)
        obj._models   = d["models"]
        obj._scalers  = d["scalers"]
        obj._columns  = d["columns"]
        obj._lo       = d.get("lo", {})
        obj._hi       = d.get("hi", {})
        return obj


class MultivariateIsolationForest:
    """
    Single Isolation Forest over all channels + rolling features.

    Captures anomalies that manifest as unusual *combinations* of channel
    values, even when individual channels look normal in isolation.

    The score is a single scalar per timestep, broadcast across all channels
    in the output DataFrame (so it integrates with the existing evaluation
    framework).

    Parameters
    ----------
    n_estimators : int
    contamination : float or 'auto'
    rolling_windows : list[int]
        If non-empty, rolling mean and std over these windows are appended
        as additional features before fitting.
    random_state : int
    """

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float | str = "auto",
        rolling_windows: list[int] | None = None,
        random_state: int = 42,
    ) -> None:
        self.n_estimators   = n_estimators
        self.contamination  = contamination
        self.rolling_windows = rolling_windows or [6, 30]
        self.random_state   = random_state
        self._model:  Optional[IsolationForest] = None
        self._scaler: Optional[StandardScaler]  = None
        self._columns: list[str] = []
        # BUGFIX (v1 -> v2): see PerChannelIsolationForest.score() docstring —
        # calibration bounds are fixed at fit() time, not recomputed per call.
        self._lo: float = 0.0
        self._hi: float = 1.0

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        frames = [df]
        for w in self.rolling_windows:
            frames.append(df.rolling(w, min_periods=1).mean().add_suffix(f"_rm{w}"))
            frames.append(
                df.rolling(w, min_periods=1).std().fillna(0).add_suffix(f"_rs{w}")
            )
        feat = pd.concat(frames, axis=1).fillna(0)
        return feat.to_numpy()

    def fit(self, df: pd.DataFrame) -> "MultivariateIsolationForest":
        self._columns = list(df.columns)
        X = self._build_features(df)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(X_scaled)
        train_inverted = -self._model.score_samples(X_scaled)
        self._lo = float(train_inverted.min())
        self._hi = float(train_inverted.max())
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._model is None:
            raise RuntimeError("Not fitted. Call fit() first.")
        X        = self._build_features(df)
        X_scaled = self._scaler.transform(X)
        raw      = self._model.score_samples(X_scaled)
        inverted = -raw
        scaled   = np.clip((inverted - self._lo) / (self._hi - self._lo + 1e-9), 0.0, 1.0)
        # Broadcast single score to all channels
        score_matrix = np.tile(scaled[:, None], (1, len(self._columns)))
        return pd.DataFrame(score_matrix, index=df.index, columns=self._columns)

    def predict(self, df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
        return (self.score(df) > threshold).astype(int)

    def save(self, path: str) -> None:
        joblib.dump({"model": self._model, "scaler": self._scaler,
                     "columns": self._columns,
                     "rolling_windows": self.rolling_windows,
                     "lo": self._lo, "hi": self._hi}, path)

    @classmethod
    def load(cls, path: str) -> "MultivariateIsolationForest":
        obj = cls()
        d = joblib.load(path)
        obj._model          = d["model"]
        obj._scaler         = d["scaler"]
        obj._columns        = d["columns"]
        obj.rolling_windows = d["rolling_windows"]
        obj._lo             = d.get("lo", 0.0)
        obj._hi             = d.get("hi", 1.0)
        return obj
