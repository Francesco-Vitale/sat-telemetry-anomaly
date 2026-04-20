"""
Evaluation utilities for anomaly detection.

Supports:
  - Per-channel and aggregate precision / recall / F1
  - Point-adjust evaluation (standard in time-series anomaly detection:
    if any predicted point overlaps a true anomaly segment, the whole
    segment is credited as detected)
  - PR-curve AUC using anomaly scores
  - Confusion matrix summary
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

@dataclass
class ChannelMetrics:
    channel: str
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    @property
    def anomaly_rate_true(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.fn) / total if total > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "channel":           self.channel,
            "precision":         round(self.precision, 4),
            "recall":            round(self.recall, 4),
            "f1":                round(self.f1, 4),
            "tp":                self.tp,
            "fp":                self.fp,
            "fn":                self.fn,
            "tn":                self.tn,
            "anomaly_rate_true": round(self.anomaly_rate_true, 4),
        }


def evaluate_per_channel(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute precision/recall/F1 per channel.

    Parameters
    ----------
    y_true : pd.DataFrame
        Binary ground-truth matrix (1 = anomaly), shape (n, channels).
    y_pred : pd.DataFrame
        Binary prediction matrix, same shape.

    Returns
    -------
    pd.DataFrame with one row per channel.
    """
    records = []
    for ch in y_true.columns:
        t = y_true[ch].to_numpy().astype(int)
        p = y_pred[ch].reindex(y_true.index).fillna(0).to_numpy().astype(int)
        tp = int(np.sum((t == 1) & (p == 1)))
        fp = int(np.sum((t == 0) & (p == 1)))
        fn = int(np.sum((t == 1) & (p == 0)))
        tn = int(np.sum((t == 0) & (p == 0)))
        records.append(ChannelMetrics(ch, tp, fp, fn, tn).to_dict())
    return pd.DataFrame(records).set_index("channel")


def aggregate_metrics(per_channel: pd.DataFrame) -> dict:
    """
    Macro-average and micro-average metrics across channels.
    Only channels that have at least one true anomaly are included
    in the macro average (prevents denominator inflation).
    """
    active = per_channel[per_channel["anomaly_rate_true"] > 0]

    macro_p  = active["precision"].mean() if len(active) else 0.0
    macro_r  = active["recall"].mean()    if len(active) else 0.0
    macro_f1 = active["f1"].mean()        if len(active) else 0.0

    micro_tp = per_channel["tp"].sum()
    micro_fp = per_channel["fp"].sum()
    micro_fn = per_channel["fn"].sum()
    micro_p  = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
    micro_r  = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else 0.0
    denom    = micro_p + micro_r
    micro_f1 = 2 * micro_p * micro_r / denom if denom > 0 else 0.0

    return {
        "macro_precision": round(macro_p,  4),
        "macro_recall":    round(macro_r,  4),
        "macro_f1":        round(macro_f1, 4),
        "micro_precision": round(micro_p,  4),
        "micro_recall":    round(micro_r,  4),
        "micro_f1":        round(micro_f1, 4),
        "channels_with_anomalies": len(active),
    }


# ---------------------------------------------------------------------------
# Point-adjust evaluation
# ---------------------------------------------------------------------------

def point_adjust(
    y_true_series: pd.Series,
    y_pred_series: pd.Series,
) -> pd.Series:
    """
    Apply point-adjust: if any predicted 1 overlaps a contiguous anomaly
    segment in y_true, mark the entire segment as detected.

    This is the standard evaluation protocol for time-series anomaly
    detection (Xu et al., 2018; Kim et al., 2022).
    """
    t = y_true_series.to_numpy().astype(int)
    p = y_pred_series.reindex(y_true_series.index).fillna(0).to_numpy().astype(int)
    p_adjusted = p.copy()

    in_anomaly = False
    seg_start  = 0
    for i in range(len(t)):
        if t[i] == 1 and not in_anomaly:
            in_anomaly = True
            seg_start  = i
        elif t[i] == 0 and in_anomaly:
            # Segment ended; check if any prediction hit it
            if p[seg_start:i].any():
                p_adjusted[seg_start:i] = 1
            in_anomaly = False
    # Handle segment at end
    if in_anomaly and p[seg_start:].any():
        p_adjusted[seg_start:] = 1

    return pd.Series(p_adjusted, index=y_true_series.index)


def evaluate_point_adjusted(
    y_true: pd.DataFrame,
    y_pred: pd.DataFrame,
) -> pd.DataFrame:
    """
    Point-adjusted evaluation per channel.
    Returns same format as evaluate_per_channel.
    """
    y_pred_adj = pd.DataFrame(index=y_true.index, columns=y_true.columns)
    for ch in y_true.columns:
        y_pred_adj[ch] = point_adjust(y_true[ch], y_pred[ch])
    return evaluate_per_channel(y_true, y_pred_adj.astype(int))


# ---------------------------------------------------------------------------
# Score-based (threshold-free) evaluation
# ---------------------------------------------------------------------------

def pr_auc_per_channel(
    y_true: pd.DataFrame,
    scores: pd.DataFrame,
) -> pd.Series:
    """
    Compute area under the precision-recall curve per channel.
    Uses trapezoidal integration over thresholds.
    Channels with no true anomalies return NaN.
    """
    from sklearn.metrics import average_precision_score

    results = {}
    for ch in y_true.columns:
        t = y_true[ch].to_numpy().astype(int)
        s = scores[ch].reindex(y_true.index).fillna(0).to_numpy()
        if t.sum() == 0:
            results[ch] = float("nan")
        else:
            results[ch] = round(float(average_precision_score(t, s)), 4)
    return pd.Series(results, name="pr_auc")


# ---------------------------------------------------------------------------
# Pretty summary printer
# ---------------------------------------------------------------------------

def print_summary(
    detector_name: str,
    per_channel: pd.DataFrame,
    agg: dict,
) -> None:
    print(f"\n{'='*60}")
    print(f"  Detector: {detector_name}")
    print(f"{'='*60}")
    active = per_channel[per_channel["anomaly_rate_true"] > 0]
    if len(active):
        print(active[["precision", "recall", "f1", "tp", "fp", "fn"]].to_string())
    else:
        print("  (no channels with ground-truth anomalies in test window)")
    print(f"\n  Macro  — P: {agg['macro_precision']:.3f}  "
          f"R: {agg['macro_recall']:.3f}  F1: {agg['macro_f1']:.3f}")
    print(f"  Micro  — P: {agg['micro_precision']:.3f}  "
          f"R: {agg['micro_recall']:.3f}  F1: {agg['micro_f1']:.3f}")
    print(f"{'='*60}")
