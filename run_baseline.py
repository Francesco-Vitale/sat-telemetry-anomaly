"""
Satellite Telemetry Anomaly Detection — Baseline Pipeline
Week 2: Data ingestion + statistical detectors

Usage:
    python run_baseline.py [--regenerate] [--plot]

This script:
  1. Generates (or loads) synthetic telemetry
  2. Splits into train / test
  3. Fits and evaluates three statistical detectors
  4. Computes ensemble prediction
  5. Prints a results summary table
  6. Optionally saves plots to reports/
"""

import argparse
import os
import sys

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd

from ingestion.generate_telemetry import generate_dataset
from ingestion.loader import (
    load_telemetry, load_labels,
    labels_to_binary_matrix, split_train_test,
)
from detection.statistical import (
    ZScoreDetector, CUSUMDetector, RollingIQRDetector, ensemble_predict,
)
from evaluation.metrics import (
    evaluate_per_channel, aggregate_metrics,
    evaluate_point_adjusted, pr_auc_per_channel, print_summary,
)


DATA_DIR    = "data/raw"
REPORTS_DIR = "reports"


def run(regenerate: bool = False, plot: bool = False) -> None:

    # ------------------------------------------------------------------
    # 1. Data
    # ------------------------------------------------------------------
    nominal_path   = os.path.join(DATA_DIR, "telemetry_nominal.csv")
    anomalous_path = os.path.join(DATA_DIR, "telemetry_anomalous.csv")
    labels_path    = os.path.join(DATA_DIR, "anomaly_labels.csv")

    if regenerate or not os.path.exists(anomalous_path):
        print("[pipeline] Generating synthetic telemetry...")
        generate_dataset(output_dir=DATA_DIR)

    print("[pipeline] Loading data...")
    nominal_df   = load_telemetry(nominal_path)
    anomalous_df = load_telemetry(anomalous_path)
    labels_df    = load_labels(labels_path)

    # Use only the numeric (original) channel columns
    from ingestion.generate_telemetry import CHANNELS
    channel_names = [c.name for c in CHANNELS]
    nominal_df   = nominal_df[channel_names]
    anomalous_df = anomalous_df[channel_names]

    # Ground-truth binary matrix aligned to full anomalous_df
    y_true_full = labels_to_binary_matrix(labels_df, anomalous_df)

    # Chronological split: train on first 70%, test on last 30%
    train_df, test_df       = split_train_test(anomalous_df, train_ratio=0.70)
    _, y_true_test          = split_train_test(y_true_full,  train_ratio=0.70)

    # Also provide a clean train reference (nominal) for z-score fitting
    train_nominal, _        = split_train_test(nominal_df,   train_ratio=0.70)

    print(f"[pipeline] Train: {len(train_df)} samples | "
          f"Test: {len(test_df)} samples | "
          f"True anomalies in test: {y_true_test.values.sum()}")

    # ------------------------------------------------------------------
    # 2. Detectors
    # ------------------------------------------------------------------
    detectors = {
        "ZScore (σ=3)":       (ZScoreDetector(),            3.0),
        "ZScore (σ=2.5)":     (ZScoreDetector(),            2.5),
        "CUSUM (h=4)":        (CUSUMDetector(k=0.5),        4.0),
        "CUSUM (h=6)":        (CUSUMDetector(k=0.5),        6.0),
        "RollingIQR (k=1.5)": (RollingIQRDetector(window=60, k=1.5), 0.0),
        "RollingIQR (k=3.0)": (RollingIQRDetector(window=60, k=3.0), 0.0),
    }

    predictions = {}
    scores_map  = {}

    for name, (det, threshold) in detectors.items():
        # Fit on clean nominal train window
        det.fit(train_nominal)
        sc  = det.score(test_df)
        pred = det.predict(test_df, threshold=threshold)
        predictions[name] = pred
        scores_map[name]   = sc

    # Ensemble: majority vote across the three main detectors
    main_preds = [
        predictions["ZScore (σ=3)"],
        predictions["CUSUM (h=4)"],
        predictions["RollingIQR (k=1.5)"],
    ]
    predictions["Ensemble (2/3 vote)"] = ensemble_predict(main_preds, min_votes=2)

    # ------------------------------------------------------------------
    # 3. Evaluation
    # ------------------------------------------------------------------
    summary_rows = []
    for name, pred in predictions.items():
        per_ch = evaluate_per_channel(y_true_test, pred)
        agg    = aggregate_metrics(per_ch)
        pa_ch  = evaluate_point_adjusted(y_true_test, pred)
        pa_agg = aggregate_metrics(pa_ch)

        summary_rows.append({
            "detector":       name,
            "micro_f1":       agg["micro_f1"],
            "micro_precision":agg["micro_precision"],
            "micro_recall":   agg["micro_recall"],
            "macro_f1":       agg["macro_f1"],
            "pa_micro_f1":    pa_agg["micro_f1"],   # point-adjusted
        })

    summary_df = pd.DataFrame(summary_rows).set_index("detector")
    print("\n[pipeline] ===== RESULTS SUMMARY =====")
    print(summary_df.to_string(float_format=lambda x: f"{x:.3f}"))

    # PR-AUC for score-based detectors
    print("\n[pipeline] ===== PR-AUC (score-based) =====")
    pr_rows = {}
    for name, sc in scores_map.items():
        pr_auc = pr_auc_per_channel(y_true_test, sc)
        pr_rows[name] = pr_auc.dropna().mean()
    pr_series = pd.Series(pr_rows, name="mean_PR_AUC").sort_values(ascending=False)
    print(pr_series.to_string(float_format=lambda x: f"{x:.4f}"))

    # Detailed printout for best micro-F1 detector
    best_name = summary_df["micro_f1"].idxmax()
    best_pred = predictions[best_name]
    best_per_ch = evaluate_per_channel(y_true_test, best_pred)
    print_summary(
        f"Best detector: {best_name}",
        best_per_ch,
        aggregate_metrics(best_per_ch),
    )

    # ------------------------------------------------------------------
    # 4. Save results
    # ------------------------------------------------------------------
    os.makedirs(REPORTS_DIR, exist_ok=True)
    summary_df.to_csv(os.path.join(REPORTS_DIR, "baseline_results.csv"))
    pr_series.to_csv(os.path.join(REPORTS_DIR, "pr_auc_results.csv"), header=True)
    print(f"\n[pipeline] Results saved to {REPORTS_DIR}/")

    # ------------------------------------------------------------------
    # 5. Optional plots
    # ------------------------------------------------------------------
    if plot:
        _make_plots(test_df, y_true_test, predictions, scores_map, channel_names)


def _make_plots(test_df, y_true_test, predictions, scores_map, channel_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # --- Plot 1: raw telemetry for a selection of channels with anomaly overlay ---
    show_channels = channel_names[:4]
    fig, axes = plt.subplots(len(show_channels), 1, figsize=(16, 3 * len(show_channels)),
                             sharex=True)
    for ax, ch in zip(axes, show_channels):
        ax.plot(test_df.index, test_df[ch], lw=0.7, color="steelblue", label=ch)
        # shade true anomalies
        anom_mask = y_true_test[ch].to_numpy().astype(bool)
        ax.fill_between(test_df.index, test_df[ch].min(), test_df[ch].max(),
                        where=anom_mask, alpha=0.25, color="red", label="True anomaly")
        ax.set_ylabel(ch, fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Time")
    fig.suptitle("Satellite Telemetry — Test Window (true anomalies shaded)", fontsize=11)
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "telemetry_overview.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[plot] Saved {out}")

    # --- Plot 2: detector predictions vs truth for one channel ---
    ch = channel_names[0]   # bus_voltage_V
    fig, axes = plt.subplots(len(predictions) + 1, 1,
                             figsize=(16, 2 * (len(predictions) + 1)), sharex=True)

    axes[0].plot(test_df.index, test_df[ch], lw=0.7, color="steelblue")
    axes[0].set_title(f"Channel: {ch}", fontsize=9)
    axes[0].set_ylabel("Value", fontsize=8)

    truth_mask = y_true_test[ch].to_numpy().astype(bool)
    for ax, (name, pred) in zip(axes[1:], predictions.items()):
        pred_mask = pred[ch].reindex(test_df.index).fillna(0).to_numpy().astype(bool)
        ax.fill_between(test_df.index, 0, 1, where=truth_mask,
                        color="red", alpha=0.4, label="True")
        ax.fill_between(test_df.index, 0, 1, where=pred_mask,
                        color="orange", alpha=0.4, label="Predicted")
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_ylabel(name, fontsize=7, rotation=0, ha="right", va="center")
        ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("Time")
    fig.suptitle("Detector Predictions vs Ground Truth", fontsize=11)
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "detector_comparison.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[plot] Saved {out}")

    # --- Plot 3: F1 bar chart ---
    summary_df = pd.read_csv(os.path.join(REPORTS_DIR, "baseline_results.csv"),
                             index_col="detector")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(summary_df))
    width = 0.28
    ax.bar([i - width for i in x], summary_df["micro_f1"],      width, label="Micro F1",      color="steelblue")
    ax.bar([i          for i in x], summary_df["macro_f1"],      width, label="Macro F1",      color="seagreen")
    ax.bar([i + width  for i in x], summary_df["pa_micro_f1"],   width, label="PA Micro F1",   color="darkorange")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary_df.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Baseline Detector Comparison (test set)")
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "f1_comparison.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print(f"[plot] Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true",
                        help="Re-generate synthetic data even if files exist")
    parser.add_argument("--plot", action="store_true",
                        help="Save diagnostic plots to reports/")
    args = parser.parse_args()
    run(regenerate=args.regenerate, plot=args.plot)
