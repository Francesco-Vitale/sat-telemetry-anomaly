"""
Telemetry data loading and preprocessing.

Handles loading raw CSVs, basic validation, and feature engineering
(rolling statistics, z-score normalization per channel).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_telemetry(path: str | Path) -> pd.DataFrame:
    """Load a telemetry CSV with a timestamp index."""
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    df = df.sort_index()
    return df


def load_labels(path: str | Path) -> pd.DataFrame:
    """Load ground-truth anomaly label CSV."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df


def labels_to_binary_matrix(
    labels_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert long-format labels to a binary matrix aligned to telemetry_df.
    Shape: (n_samples, n_channels), values 0/1.
    """
    binary = pd.DataFrame(
        0,
        index=telemetry_df.index,
        columns=telemetry_df.columns,
    )
    for _, row in labels_df.iterrows():
        ts  = row["timestamp"]
        ch  = row["channel"]
        if ts in binary.index and ch in binary.columns:
            binary.at[ts, ch] = 1
    return binary


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def compute_rolling_features(
    df: pd.DataFrame,
    windows: list[int] = [6, 30, 120],   # in samples; 6=1min, 30=5min, 120=20min at 10s cadence
) -> pd.DataFrame:
    """
    Append rolling mean and rolling std features for each channel and window.
    Original columns are kept; new columns named <channel>_rmean_<w> / _rstd_<w>.
    """
    frames = [df]
    for w in windows:
        rolled_mean = df.rolling(w, min_periods=1).mean().add_suffix(f"_rmean_{w}")
        rolled_std  = df.rolling(w, min_periods=1).std().fillna(0).add_suffix(f"_rstd_{w}")
        frames.extend([rolled_mean, rolled_std])
    return pd.concat(frames, axis=1)


def zscore_normalize(
    df: pd.DataFrame,
    ref_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Z-score normalize df column-wise.
    If ref_df is provided (e.g., training set), use its mean/std for scaling.
    Returns (normalized_df, mean_series, std_series).
    """
    source = ref_df if ref_df is not None else df
    mu  = source.mean()
    sigma = source.std().replace(0, 1)   # avoid division by zero on constant cols
    normalized = (df - mu) / sigma
    return normalized, mu, sigma


def split_train_test(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological train/test split (no shuffling for time-series)."""
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx], df.iloc[split_idx:]


# ---------------------------------------------------------------------------
# Quick summary / validation
# ---------------------------------------------------------------------------

def telemetry_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary DataFrame with basic stats per channel."""
    summary = df.describe().T
    summary["missing_pct"] = df.isna().mean() * 100
    summary["flatline_pct"] = (df.diff().abs() < 1e-9).mean() * 100
    return summary.round(4)
