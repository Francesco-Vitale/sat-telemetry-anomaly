"""
Statistical baseline anomaly detectors.

Three lightweight, interpretable methods that serve as baselines
before any ML model is applied:

  1. ZScoreDetector    — flags samples where |z| > threshold
  2. CUSUMDetector     — cumulative sum control chart (both directions)
  3. RollingIQRDetector — flags samples outside rolling [Q1 - k*IQR, Q3 + k*IQR]

Each detector follows a consistent sklearn-style interface:
  fit(df)  → self
  score(df) → DataFrame of anomaly scores (higher = more anomalous)
  predict(df, threshold) → binary DataFrame (1 = anomaly)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseDetector:
    """Minimal interface all detectors implement."""

    def fit(self, df: pd.DataFrame) -> "BaseDetector":
        raise NotImplementedError

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError

    def predict(
        self,
        df: pd.DataFrame,
        threshold: float = 3.0,
    ) -> pd.DataFrame:
        scores = self.score(df)
        return (scores > threshold).astype(int)


# ---------------------------------------------------------------------------
# 1. Z-Score Detector
# ---------------------------------------------------------------------------

class ZScoreDetector(BaseDetector):
    """
    Per-channel z-score anomaly detector.

    Fit computes mean and std from the training window.
    Score returns |z| for each sample/channel.
    Threshold of 3.0 corresponds to ~0.3% false-positive rate under Gaussian.
    """

    def __init__(self) -> None:
        self.mu_: Optional[pd.Series] = None
        self.sigma_: Optional[pd.Series] = None

    def fit(self, df: pd.DataFrame) -> "ZScoreDetector":
        self.mu_    = df.mean()
        self.sigma_ = df.std().replace(0, 1e-9)
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mu_ is None:
            raise RuntimeError("Detector not fitted. Call fit() first.")
        z = (df - self.mu_) / self.sigma_
        return z.abs()

    def predict(self, df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
        return (self.score(df) > threshold).astype(int)


# ---------------------------------------------------------------------------
# 2. CUSUM Detector
# ---------------------------------------------------------------------------

class CUSUMDetector(BaseDetector):
    """
    Cumulative Sum (CUSUM) control chart, per channel.

    Detects sustained shifts in mean. Implemented as the two-sided
    tabular CUSUM (Page, 1954):

        S+[t] = max(0, S+[t-1] + (x[t] - mu) / sigma - k)
        S-[t] = max(0, S-[t-1] - (x[t] - mu) / sigma - k)

    where k (slack) = 0.5 is the standard choice for detecting 1-sigma shifts.
    Score = max(S+, S-), alarm when score > h (decision threshold).

    Parameters
    ----------
    k : float
        Slack parameter (allowance). Default 0.5.
    reset_on_alarm : bool
        If True, reset accumulators to 0 after an alarm (standard CUSUM).
        If False, keep accumulating (more sensitive to sustained drift).
    """

    def __init__(self, k: float = 0.5, reset_on_alarm: bool = True) -> None:
        self.k = k
        self.reset_on_alarm = reset_on_alarm
        self.mu_: Optional[pd.Series] = None
        self.sigma_: Optional[pd.Series] = None

    def fit(self, df: pd.DataFrame) -> "CUSUMDetector":
        self.mu_    = df.mean()
        self.sigma_ = df.std().replace(0, 1e-9)
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mu_ is None:
            raise RuntimeError("Detector not fitted. Call fit() first.")

        normalized = (df - self.mu_) / self.sigma_
        n, m = normalized.shape
        cols = df.columns

        s_pos = np.zeros((n, m))
        s_neg = np.zeros((n, m))

        vals = normalized.to_numpy()
        for t in range(1, n):
            s_pos[t] = np.maximum(0, s_pos[t-1] + vals[t] - self.k)
            s_neg[t] = np.maximum(0, s_neg[t-1] - vals[t] - self.k)

        score_arr = np.maximum(s_pos, s_neg)
        return pd.DataFrame(score_arr, index=df.index, columns=cols)

    def predict(self, df: pd.DataFrame, threshold: float = 5.0) -> pd.DataFrame:
        return (self.score(df) > threshold).astype(int)


# ---------------------------------------------------------------------------
# 3. Rolling IQR Detector
# ---------------------------------------------------------------------------

class RollingIQRDetector(BaseDetector):
    """
    Rolling interquartile range (IQR) fence detector.

    At each timestep, uses a look-back window to compute Q1 and Q3.
    Flags a sample as anomalous if it falls outside:
        [Q1 - k * IQR, Q3 + k * IQR]

    More robust to non-Gaussian distributions than z-score.
    Score = how many IQR-widths the sample lies outside the fence (0 if inside).

    Parameters
    ----------
    window : int
        Look-back window in samples.
    k : float
        Fence multiplier. k=1.5 is standard (Tukey fences); k=3.0 for
        extreme outliers only.
    """

    def __init__(self, window: int = 60, k: float = 1.5) -> None:
        self.window = window
        self.k = k

    def fit(self, df: pd.DataFrame) -> "RollingIQRDetector":
        # Stateless: fitting is a no-op (rolling uses local window)
        self._columns = df.columns
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        q1 = df.rolling(self.window, min_periods=5).quantile(0.25)
        q3 = df.rolling(self.window, min_periods=5).quantile(0.75)
        iqr = (q3 - q1).replace(0, 1e-9)

        lower = q1 - self.k * iqr
        upper = q3 + self.k * iqr

        below = (lower - df).clip(lower=0) / iqr
        above = (df - upper).clip(lower=0) / iqr
        return (below + above).fillna(0)

    def predict(self, df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
        # threshold=0: any sample outside the fence is flagged
        return (self.score(df) > threshold).astype(int)


# ---------------------------------------------------------------------------
# Ensemble: majority vote across detectors
# ---------------------------------------------------------------------------

def ensemble_predict(
    predictions: list[pd.DataFrame],
    min_votes: int = 2,
) -> pd.DataFrame:
    """
    Combine binary prediction DataFrames by majority vote.
    A sample/channel is flagged if at least min_votes detectors agree.
    All DataFrames must share the same index and columns.
    """
    stacked = sum(p.to_numpy() for p in predictions)
    result  = (stacked >= min_votes).astype(int)
    return pd.DataFrame(result, index=predictions[0].index, columns=predictions[0].columns)
