"""
MLOps utilities for the satellite telemetry anomaly detection pipeline.

Covers:
  - ModelRegistry: save / load / list trained model artifacts
  - ExperimentTracker: lightweight JSON-based experiment logging
    (no external dependency — production systems would use MLflow or W&B)
  - ThresholdTuner: sweep thresholds on a validation set and pick the
    operating point that maximises F1 (or precision at target recall)
  - PipelineConfig: dataclass capturing all hyperparameters for
    reproducible experiment definition
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Pipeline config (single source of truth for a run)
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    # Data
    n_samples:         int   = 8640
    sample_interval_s: int   = 10
    seed:              int   = 42
    anomaly_fraction:  float = 0.02
    train_ratio:       float = 0.70

    # Isolation Forest
    if_n_estimators:   int   = 100
    if_contamination:  str   = "auto"

    # LSTM Autoencoder
    lstm_seq_len:      int   = 64
    lstm_hidden_size:  int   = 64
    lstm_num_layers:   int   = 2
    lstm_dropout:      float = 0.1
    lstm_epochs:       int   = 30
    lstm_batch_size:   int   = 128
    lstm_lr:           float = 1e-3
    lstm_threshold_k:  float = 3.0

    # Paths
    data_dir:          str   = "data/raw"
    model_dir:         str   = "models"
    reports_dir:       str   = "reports"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "PipelineConfig":
        with open(path) as f:
            d = json.load(f)
        return cls(**d)


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """
    Lightweight model registry backed by a directory + JSON manifest.

    Each registered model gets a unique name and version tag.
    The manifest (registry.json) tracks metadata for each entry.
    """

    MANIFEST_FILE = "registry.json"

    def __init__(self, registry_dir: str = "models") -> None:
        self.registry_dir = registry_dir
        os.makedirs(registry_dir, exist_ok=True)
        self._manifest_path = os.path.join(registry_dir, self.MANIFEST_FILE)
        self._manifest: dict[str, Any] = self._load_manifest()

    def _load_manifest(self) -> dict:
        if os.path.exists(self._manifest_path):
            with open(self._manifest_path) as f:
                return json.load(f)
        return {}

    def _save_manifest(self) -> None:
        with open(self._manifest_path, "w") as f:
            json.dump(self._manifest, f, indent=2)

    def register(
        self,
        name: str,
        artifact_path: str,
        metrics: dict,
        config: dict,
        tags: Optional[list[str]] = None,
    ) -> str:
        """Register a model artifact. Returns the version string."""
        existing = [k for k in self._manifest if k.startswith(f"{name}/")]
        version  = f"v{len(existing) + 1}"
        key      = f"{name}/{version}"

        self._manifest[key] = {
            "name":           name,
            "version":        version,
            "artifact_path":  artifact_path,
            "metrics":        metrics,
            "config":         config,
            "tags":           tags or [],
            "registered_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._save_manifest()
        print(f"[Registry] Registered {key}  metrics={metrics}")
        return version

    def get_best(self, name: str, metric: str = "micro_f1") -> Optional[dict]:
        """Return the entry with the highest value of `metric` for a given model name."""
        candidates = {k: v for k, v in self._manifest.items()
                      if k.startswith(f"{name}/")}
        if not candidates:
            return None
        return max(candidates.values(),
                   key=lambda x: x["metrics"].get(metric, -1))

    def list_models(self) -> pd.DataFrame:
        if not self._manifest:
            return pd.DataFrame()
        rows = []
        for key, entry in self._manifest.items():
            row = {"key": key, **entry["metrics"],
                   "registered_at": entry["registered_at"],
                   "artifact_path": entry["artifact_path"]}
            rows.append(row)
        return pd.DataFrame(rows).set_index("key")


# ---------------------------------------------------------------------------
# Experiment tracker
# ---------------------------------------------------------------------------

class ExperimentTracker:
    """
    Append-only experiment log stored as JSON lines.

    Each run() context logs:
      - run_id, start/end time, duration
      - arbitrary metrics and parameters passed via log_metrics / log_params
    """

    LOG_FILE = "experiments.jsonl"

    def __init__(self, log_dir: str = "reports") -> None:
        self.log_dir  = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._log_path = os.path.join(log_dir, self.LOG_FILE)
        self._current: dict = {}

    def start_run(self, name: str, params: Optional[dict] = None) -> "ExperimentTracker":
        self._current = {
            "run_id":   f"{name}_{int(time.time())}",
            "name":     name,
            "params":   params or {},
            "metrics":  {},
            "start":    time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        return self

    def log_metrics(self, metrics: dict) -> None:
        self._current["metrics"].update(
            {k: round(float(v), 6) for k, v in metrics.items()}
        )

    def log_params(self, params: dict) -> None:
        self._current["params"].update(params)

    def end_run(self) -> dict:
        self._current["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self._log_path, "a") as f:
            f.write(json.dumps(self._current) + "\n")
        completed = dict(self._current)
        self._current = {}
        return completed

    def load_history(self) -> pd.DataFrame:
        if not os.path.exists(self._log_path):
            return pd.DataFrame()
        rows = []
        with open(self._log_path) as f:
            for line in f:
                entry = json.loads(line.strip())
                flat  = {"run_id": entry["run_id"], "name": entry["name"],
                         "start": entry["start"]}
                flat.update(entry.get("metrics", {}))
                rows.append(flat)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Threshold tuner
# ---------------------------------------------------------------------------

class ThresholdTuner:
    """
    Sweep anomaly score thresholds on a validation set and select the
    operating point that maximises a target metric.

    Supports:
      - 'f1'              maximise micro F1
      - 'precision_at_r'  maximise precision subject to recall >= min_recall
    """

    def __init__(
        self,
        n_thresholds: int = 50,
        strategy: str = "f1",
        min_recall: float = 0.5,
        no_anomaly_percentile: float = 99.5,
    ) -> None:
        self.n_thresholds = n_thresholds
        self.strategy     = strategy
        self.min_recall   = min_recall
        # BUGFIX (v1 -> v2): channels with zero anomalies in the validation
        # split used to fall back to `median(scores)` as their threshold.
        # That flags ~50% of *all* test-set samples for that channel as
        # anomalous, and because `aggregate_metrics` micro-sums tp/fp/fn
        # across every channel (not just channels with true anomalies),
        # a handful of sparsely-labeled channels were enough to crater the
        # fleet-wide micro F1 even when the underlying detector was
        # discriminative (see README "Diagnosing v1" section). A validation
        # split with no positive examples tells us nothing about where the
        # decision boundary should sit, so we fall back to a conservative,
        # high percentile of the observed scores instead of the median —
        # this trades a bit of recall on an untuned channel for not
        # flooding the fleet-wide metric with false positives.
        self.no_anomaly_percentile = no_anomaly_percentile

    def tune(
        self,
        y_true: pd.DataFrame,
        scores: pd.DataFrame,
    ) -> dict[str, float]:
        """
        Sweep thresholds and return best per-channel thresholds.

        Returns
        -------
        dict mapping channel_name → best_threshold
        """
        from evaluation.metrics import evaluate_per_channel, aggregate_metrics

        best_thresholds = {}

        for ch in y_true.columns:
            t = y_true[ch].to_numpy().astype(int)
            s = scores[ch].to_numpy()

            if t.sum() == 0:
                # No anomalies in val set for this channel: median() used to
                # be the fallback here, which flags ~half of all samples as
                # anomalous on the test set. Use a conservative high
                # percentile instead so an unlabeled channel stays quiet
                # rather than dominating the fleet-wide false-positive count.
                best_thresholds[ch] = float(np.percentile(s, self.no_anomaly_percentile))
                continue

            lo, hi    = s.min(), s.max()
            candidates = np.linspace(lo, hi, self.n_thresholds)
            best_score = -1.0
            best_thr   = float(np.median(s))

            for thr in candidates:
                pred = (s > thr).astype(int)
                tp   = int(np.sum((t == 1) & (pred == 1)))
                fp   = int(np.sum((t == 0) & (pred == 1)))
                fn   = int(np.sum((t == 1) & (pred == 0)))

                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

                if self.strategy == "f1":
                    metric = f1
                elif self.strategy == "precision_at_r":
                    metric = prec if rec >= self.min_recall else -1.0
                else:
                    raise ValueError(f"Unknown strategy: {self.strategy}")

                if metric > best_score:
                    best_score = metric
                    best_thr   = float(thr)

            best_thresholds[ch] = best_thr

        return best_thresholds

    def predict_with_tuned_thresholds(
        self,
        scores: pd.DataFrame,
        thresholds: dict[str, float],
    ) -> pd.DataFrame:
        result = pd.DataFrame(0, index=scores.index, columns=scores.columns)
        for ch, thr in thresholds.items():
            if ch in scores.columns:
                result[ch] = (scores[ch] > thr).astype(int)
        return result
