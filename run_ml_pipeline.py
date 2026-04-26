"""
Satellite Telemetry Anomaly Detection — ML Pipeline
Week 3: Isolation Forest + LSTM Autoencoder + MLOps


Usage:
    python run_ml_pipeline.py [--regenerate] [--plot] [--epochs N] [--threshold-k K]


This script:
  1. Loads (or regenerates) synthetic telemetry
  2. Trains PerChannelIsolationForest and MultivariateIsolationForest
  3. Trains LSTMAutoencoderDetector
  4. Tunes thresholds on a validation split
  5. Evaluates all ML detectors + baselines on the held-out test set
  6. Logs experiments, registers best models
  7. Produces a combined comparison report and plots
"""


import argparse
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))


import numpy as np
import pandas as pd


from ingestion.generate_telemetry import generate_dataset, CHANNELS
from ingestion.loader import (
    load_telemetry, load_labels, labels_to_binary_matrix, split_train_test,
)
from detection.statistical import ZScoreDetector, CUSUMDetector, RollingIQRDetector
from detection.isolation_forest import PerChannelIsolationForest, MultivariateIsolationForest
from detection.lstm_autoencoder import LSTMAutoencoderDetector
from evaluation.metrics import (
    evaluate_per_channel, aggregate_metrics,
    evaluate_point_adjusted, pr_auc_per_channel, print_summary,
)
from utils.mlops import PipelineConfig, ModelRegistry, ExperimentTracker, ThresholdTuner



DATA_DIR    = "data/raw"
MODEL_DIR   = "models"
REPORTS_DIR = "reports"


def _to_native(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def _metrics_to_native(metrics):
    return {k: _to_native(v) for k, v in metrics.items()}


def run(
    regenerate:  bool  = False,
    plot:        bool  = False,
    epochs:      int   = 30,
    threshold_k: float = 3.0,
) -> None:


    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    cfg = PipelineConfig(lstm_epochs=epochs, lstm_threshold_k=threshold_k)
    cfg.save(os.path.join(REPORTS_DIR, "pipeline_config.json"))


    registry = ModelRegistry(MODEL_DIR)
    tracker  = ExperimentTracker(REPORTS_DIR)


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


    channel_names = [c.name for c in CHANNELS]
    nominal_df    = nominal_df[channel_names]
    anomalous_df  = anomalous_df[channel_names]


    y_true_full = labels_to_binary_matrix(labels_df, anomalous_df)


    # Three-way split: train (60%) | val (15%) | test (25%)
    n         = len(anomalous_df)
    train_end = int(n * 0.60)
    val_end   = int(n * 0.75)


    train_df     = anomalous_df.iloc[:train_end]
    val_df       = anomalous_df.iloc[train_end:val_end]
    test_df      = anomalous_df.iloc[val_end:]


    train_nominal = nominal_df.iloc[:train_end]


    y_true_val   = y_true_full.iloc[train_end:val_end]
    y_true_test  = y_true_full.iloc[val_end:]


    print(f"[pipeline] Train: {len(train_df)} | Val: {len(val_df)} | "
          f"Test: {len(test_df)} | Test anomalies: {y_true_test.values.sum()}")


    # ------------------------------------------------------------------
    # 2. Baselines (retrained for fair comparison on same splits)
    # ------------------------------------------------------------------
    print("\n[pipeline] Fitting statistical baselines...")
    baselines = {
        "ZScore":     ZScoreDetector(),
        "CUSUM":      CUSUMDetector(k=0.5),
        "RollingIQR": RollingIQRDetector(window=60, k=1.5),
    }
    baseline_thresholds = {"ZScore": 3.0, "CUSUM": 4.0, "RollingIQR": 0.0}
    for name, det in baselines.items():
        det.fit(train_nominal)


    # ------------------------------------------------------------------
    # 3. Isolation Forest
    # ------------------------------------------------------------------
    print("\n[pipeline] Training Isolation Forest models...")


    tracker.start_run("PerChannelIF", params=cfg.to_dict())
    pcif = PerChannelIsolationForest(
        n_estimators=cfg.if_n_estimators,
        contamination=cfg.if_contamination,
    ).fit(train_nominal)
    pcif.save(os.path.join(MODEL_DIR, "per_channel_if.joblib"))


    # Tune thresholds on val set
    tuner           = ThresholdTuner(n_thresholds=100, strategy="f1")
    pcif_scores_val = pcif.score(val_df)
    pcif_thresholds = tuner.tune(y_true_val, pcif_scores_val)


    pcif_scores_test = pcif.score(test_df)
    pcif_pred_test   = tuner.predict_with_tuned_thresholds(pcif_scores_test, pcif_thresholds)
    pcif_per_ch      = evaluate_per_channel(y_true_test, pcif_pred_test)
    pcif_metrics     = _metrics_to_native(aggregate_metrics(pcif_per_ch))
    pcif_pa_metrics  = _metrics_to_native(aggregate_metrics(evaluate_point_adjusted(y_true_test, pcif_pred_test)))
    pcif_metrics["pa_micro_f1"] = pcif_pa_metrics["micro_f1"]
    tracker.log_metrics(pcif_metrics)
    tracker.end_run()
    registry.register("PerChannelIF",
                       os.path.join(MODEL_DIR, "per_channel_if.joblib"),
                       pcif_metrics, cfg.to_dict())


    tracker.start_run("MultivariateIF", params=cfg.to_dict())
    mvif = MultivariateIsolationForest(
        n_estimators=cfg.if_n_estimators * 2,
        rolling_windows=[6, 30],
    ).fit(train_nominal)
    mvif.save(os.path.join(MODEL_DIR, "multivariate_if.joblib"))


    mvif_scores_val  = mvif.score(val_df)
    mvif_thresholds  = tuner.tune(y_true_val, mvif_scores_val)
    mvif_scores_test = mvif.score(test_df)
    mvif_pred_test   = tuner.predict_with_tuned_thresholds(mvif_scores_test, mvif_thresholds)
    mvif_per_ch      = evaluate_per_channel(y_true_test, mvif_pred_test)
    mvif_metrics     = _metrics_to_native(aggregate_metrics(mvif_per_ch))
    mvif_pa_metrics  = _metrics_to_native(aggregate_metrics(evaluate_point_adjusted(y_true_test, mvif_pred_test)))
    mvif_metrics["pa_micro_f1"] = mvif_pa_metrics["micro_f1"]
    tracker.log_metrics(mvif_metrics)
    tracker.end_run()
    registry.register("MultivariateIF",
                       os.path.join(MODEL_DIR, "multivariate_if.joblib"),
                       mvif_metrics, cfg.to_dict())


    # ------------------------------------------------------------------
    # 4. LSTM Autoencoder
    # ------------------------------------------------------------------
    print("\n[pipeline] Training LSTM Autoencoder...")
    tracker.start_run("LSTMAutoencoder", params=cfg.to_dict())


    lstm = LSTMAutoencoderDetector(
        seq_len     = cfg.lstm_seq_len,
        hidden_size = cfg.lstm_hidden_size,
        num_layers  = cfg.lstm_num_layers,
        dropout     = cfg.lstm_dropout,
        epochs      = cfg.lstm_epochs,
        batch_size  = cfg.lstm_batch_size,
        lr          = cfg.lstm_lr,
        threshold_k = cfg.lstm_threshold_k,
        verbose     = True,
    ).fit(train_nominal)


    lstm.save(os.path.join(MODEL_DIR, "lstm_autoencoder.pt"))


    # Tune thresholds on val set
    lstm_scores_val = lstm.score(val_df)
    lstm_thresholds = tuner.tune(y_true_val, lstm_scores_val)
    lstm_scores_test = lstm.score(test_df)
    lstm_pred_test   = tuner.predict_with_tuned_thresholds(lstm_scores_test, lstm_thresholds)
    lstm_per_ch      = evaluate_per_channel(y_true_test, lstm_pred_test)
    lstm_metrics     = _metrics_to_native(aggregate_metrics(lstm_per_ch))
    lstm_pa_metrics  = _metrics_to_native(aggregate_metrics(evaluate_point_adjusted(y_true_test, lstm_pred_test)))
    lstm_metrics["pa_micro_f1"] = lstm_pa_metrics["micro_f1"]
    tracker.log_metrics(lstm_metrics)
    tracker.end_run()
    registry.register("LSTMAutoencoder",
                       os.path.join(MODEL_DIR, "lstm_autoencoder.pt"),
                       lstm_metrics, cfg.to_dict())


    # ------------------------------------------------------------------
    # 5. Full comparison table
    # ------------------------------------------------------------------
    print("\n[pipeline] Evaluating all detectors on test set...")


    all_detectors: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []


    # Baselines
    for name, det in baselines.items():
        thr  = baseline_thresholds[name]
        pred = det.predict(test_df, threshold=thr)
        sc   = det.score(test_df)
        all_detectors.append((name, pred, sc))


    # ML models
    all_detectors.append(("PerChannel-IF (tuned)",   pcif_pred_test, pcif_scores_test))
    all_detectors.append(("Multivariate-IF (tuned)", mvif_pred_test, mvif_scores_test))
    all_detectors.append(("LSTM-AE (tuned)",         lstm_pred_test, lstm_scores_test))


    rows = []
    for name, pred, sc in all_detectors:
        per_ch    = evaluate_per_channel(y_true_test, pred)
        agg       = _metrics_to_native(aggregate_metrics(per_ch))
        pa_per_ch = evaluate_point_adjusted(y_true_test, pred)
        pa_agg    = _metrics_to_native(aggregate_metrics(pa_per_ch))
        pr_auc    = pr_auc_per_channel(y_true_test, sc).dropna().mean()
        rows.append({
            "detector":        name,
            "micro_f1":        agg["micro_f1"],
            "micro_precision": agg["micro_precision"],
            "micro_recall":    agg["micro_recall"],
            "macro_f1":        agg["macro_f1"],
            "pa_micro_f1":     pa_agg["micro_f1"],
            "mean_pr_auc":     round(float(pr_auc), 4),
        })


    summary_df = pd.DataFrame(rows).set_index("detector")
    print("\n[pipeline] ===== FULL RESULTS SUMMARY =====")
    print(summary_df.to_string(float_format=lambda x: f"{x:.3f}"))


    summary_df.to_csv(os.path.join(REPORTS_DIR, "ml_results.csv"))


    # Detailed view for best ML model
    best_ml = max(
        [("PerChannel-IF (tuned)", pcif_pred_test),
         ("Multivariate-IF (tuned)", mvif_pred_test),
         ("LSTM-AE (tuned)", lstm_pred_test)],
        key=lambda x: aggregate_metrics(evaluate_per_channel(y_true_test, x[1]))["micro_f1"]
    )
    print_summary(
        f"Best ML model: {best_ml[0]}",
        evaluate_per_channel(y_true_test, best_ml[1]),
        aggregate_metrics(evaluate_per_channel(y_true_test, best_ml[1])),
    )


    # Print experiment history
    history = tracker.load_history()
    if not history.empty:
        print("\n[pipeline] ===== EXPERIMENT LOG =====")
        cols = [c for c in ["name", "micro_f1", "macro_f1", "pa_micro_f1"] if c in history.columns]
        print(history[cols].to_string())


    # Print registry
    reg_df = registry.list_models()
    if not reg_df.empty:
        print("\n[pipeline] ===== MODEL REGISTRY =====")
        cols = [c for c in ["micro_f1", "macro_f1", "pa_micro_f1", "registered_at"]
                if c in reg_df.columns]
        print(reg_df[cols].to_string())


    # ------------------------------------------------------------------
    # 6. Plots
    # ------------------------------------------------------------------
    if plot:
        _make_plots(
            test_df, y_true_test, summary_df,
            {
                "PerChannel-IF": (pcif_scores_test, pcif_pred_test),
                "LSTM-AE":       (lstm_scores_test, lstm_pred_test),
            },
            channel_names,
        )


    print(f"\n[pipeline] Done. Artifacts saved to {MODEL_DIR}/ and {REPORTS_DIR}/")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _make_plots(test_df, y_true_test, summary_df, ml_models, channel_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


    os.makedirs(REPORTS_DIR, exist_ok=True)


    # --- 1. Full comparison bar chart ---
    fig, ax = plt.subplots(figsize=(13, 5))
    x     = np.arange(len(summary_df))
    width = 0.22
    ax.bar(x - width,     summary_df["micro_f1"],    width, label="Micro F1",    color="steelblue")
    ax.bar(x,             summary_df["macro_f1"],    width, label="Macro F1",    color="seagreen")
    ax.bar(x + width,     summary_df["pa_micro_f1"], width, label="PA Micro F1", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Anomaly Detector Comparison — Statistical Baselines vs ML Models (test set)")
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "ml_comparison.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"[plot] Saved {out}")


    # --- 2. PR-AUC bar chart ---
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.barh(summary_df.index, summary_df["mean_pr_auc"], color="mediumpurple")
    ax.set_xlabel("Mean PR-AUC")
    ax.set_xlim(0, 1)
    ax.set_title("Mean PR-AUC across anomalous channels (higher = better, threshold-free)")
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "pr_auc_comparison.png")
    plt.savefig(out, dpi=130)
    plt.close()
    print(f"[plot] Saved {out}")


    # --- 3. Per-channel reconstruction error heatmap (LSTM-AE) ---
    if "LSTM-AE" in ml_models:
        scores, _ = ml_models["LSTM-AE"]
        # Downsample for readability
        step = max(1, len(scores) // 500)
        s_ds = scores.iloc[::step]
        fig, ax = plt.subplots(figsize=(16, 5))
        im = ax.imshow(
            s_ds.T.to_numpy(),
            aspect="auto", interpolation="nearest",
            cmap="hot", vmin=0, vmax=scores.quantile(0.99).max()
        )
        ax.set_yticks(range(len(scores.columns)))
        ax.set_yticklabels(scores.columns, fontsize=8)
        ax.set_xlabel("Time (downsampled)")
        ax.set_title("LSTM-AE Reconstruction Error Heatmap (test set)")
        plt.colorbar(im, ax=ax, label="Normalised error")
        plt.tight_layout()
        out = os.path.join(REPORTS_DIR, "lstm_ae_heatmap.png")
        plt.savefig(out, dpi=130)
        plt.close()
        print(f"[plot] Saved {out}")


    # --- 4. Score time series for one anomalous channel ---
    # Find the first channel with test-set anomalies
    anomalous_ch = None
    for ch in channel_names:
        if y_true_test[ch].sum() > 0:
            anomalous_ch = ch
            break


    if anomalous_ch:
        fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)


        axes[0].plot(test_df.index, test_df[anomalous_ch],
                     lw=0.7, color="steelblue")
        anom = y_true_test[anomalous_ch].to_numpy().astype(bool)
        axes[0].fill_between(test_df.index,
                              test_df[anomalous_ch].min(),
                              test_df[anomalous_ch].max(),
                              where=anom, alpha=0.3, color="red", label="True anomaly")
        axes[0].set_title(f"Channel: {anomalous_ch}")
        axes[0].legend(fontsize=8)


        for ax, (model_name, (scores, pred)) in zip(axes[1:], ml_models.items()):
            sc = scores[anomalous_ch]
            ax.plot(test_df.index, sc, lw=0.7, color="darkorange", label="Score")
            pred_mask = pred[anomalous_ch].reindex(test_df.index).fillna(0).astype(bool)
            ax.fill_between(test_df.index, sc.min(), sc.max(),
                            where=anom, alpha=0.25, color="red", label="True")
            ax.fill_between(test_df.index, sc.min(), sc.max(),
                            where=pred_mask, alpha=0.2, color="green", label="Predicted")
            ax.set_ylabel(model_name, fontsize=8)
            ax.legend(fontsize=7)


        axes[-1].set_xlabel("Time")
        fig.suptitle("ML Model Scores vs Ground Truth", fontsize=11)
        plt.tight_layout()
        out = os.path.join(REPORTS_DIR, "ml_scores_vs_truth.png")
        plt.savefig(out, dpi=130)
        plt.close()
        print(f"[plot] Saved {out}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate",  action="store_true")
    parser.add_argument("--plot",        action="store_true")
    parser.add_argument("--epochs",      type=int,   default=30)
    parser.add_argument("--threshold-k", type=float, default=3.0,
                        dest="threshold_k")
    args = parser.parse_args()
    run(
        regenerate  = args.regenerate,
        plot        = args.plot,
        epochs      = args.epochs,
        threshold_k = args.threshold_k,
    )