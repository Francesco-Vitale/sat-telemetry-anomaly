"""
Satellite Telemetry Anomaly Detection — Week 4: Hybrid Fleet Extension
Hybrid Structured + Learned Fleet Anomaly Detector under Distribution Shift

Usage:
    python run_fleet_pipeline.py [--regenerate] [--plot] [--epochs N]

This script:
  1. Simulates a small heterogeneous fleet (3 machine profiles x 2 units)
  2. For each machine, trains and evaluates:
       - PhysicalBaselineModel + learned residual detector (HYBRID)
       - LSTMAutoencoderDetector directly on raw signal (LEARNED-ONLY)
     and pools results into a fleet-wide comparison table
  3. Runs the distribution-shift experiment: a mid-run operating-point
     change on one machine, comparing how the hybrid (static and
     adaptive) and learned-only detectors respond before/after
  4. Runs the LOCAL vs FLEET_WIDE fleet coordination layer over all
     six machines
  5. Produces the comparison plots described in the README
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
import torch

from ingestion.fleet_profiles import (
    FLEET_PROFILES, build_fleet, build_shift_scenario,
)
from ingestion.loader import labels_to_binary_matrix
from detection.lstm_autoencoder import LSTMAutoencoderDetector
from detection.hybrid_detector import HybridPhysicalLearnedDetector
from evaluation.metrics import (
    evaluate_per_channel, aggregate_metrics, evaluate_point_adjusted, pr_auc_per_channel,
)
from utils.mlops import ThresholdTuner
from fleet.coordination import classify_fleet_alerts, summarize_fleet_alerts

REPORTS_DIR = "reports/fleet"

LSTM_KWARGS = dict(
    seq_len=32, hidden_size=32, num_layers=1, dropout=0.0,
    epochs=8, batch_size=64, lr=1e-3, threshold_k=3.0, verbose=False,
)


def _split(df: pd.DataFrame, train=0.60, val=0.15):
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


# ---------------------------------------------------------------------------
# 1-2. Fleet-wide hybrid vs learned-only comparison
# ---------------------------------------------------------------------------

def run_fleet_comparison(fleet: dict, epochs: int) -> tuple[pd.DataFrame, dict]:
    print("\n[fleet] ===== Training hybrid vs learned-only detectors per machine =====")
    lstm_kwargs = dict(LSTM_KWARGS, epochs=epochs)
    tuner = ThresholdTuner(n_thresholds=60, strategy="f1")

    pooled_true, pooled_hybrid_pred, pooled_learned_pred = {}, {}, {}
    pooled_hybrid_score, pooled_learned_score = {}, {}
    per_machine_test_pred = {}   # for fleet coordination, machine_id -> binary pred (hybrid)
    profile_of = {}

    for machine_id, data in fleet.items():
        profile_name = data["profile"]
        profile = FLEET_PROFILES[profile_name]
        profile_of[machine_id] = profile_name

        nominal_df, anomalous_df, labels_df = data["nominal"], data["anomalous"], data["labels"]
        y_true_full = labels_to_binary_matrix(labels_df, anomalous_df)

        train_nom, val_nom, _        = _split(nominal_df)
        train_anom, val_anom, test_anom = _split(anomalous_df)
        _, y_true_val, y_true_test      = _split(y_true_full)

        print(f"  {machine_id:16s} train={len(train_nom)} val={len(val_nom)} "
              f"test={len(test_anom)} test_anomalies={int(y_true_test.values.sum())}")

        # --- Hybrid: structured baseline + learned residual detector ---
        hybrid = HybridPhysicalLearnedDetector(
            physical_periods_s=profile.physical_periods_s, lstm_kwargs=lstm_kwargs,
        ).fit(train_nom)
        hyb_scores_val  = hybrid.score(val_anom)
        hyb_thresholds  = tuner.tune(y_true_val, hyb_scores_val)
        hyb_scores_test = hybrid.score(test_anom)
        hyb_pred_test   = tuner.predict_with_tuned_thresholds(hyb_scores_test, hyb_thresholds)

        # --- Learned-only: same LSTM-AE architecture, raw signal ---
        learned = LSTMAutoencoderDetector(**lstm_kwargs).fit(train_nom)
        ln_scores_val  = learned.score(val_anom)
        ln_thresholds  = tuner.tune(y_true_val, ln_scores_val)
        ln_scores_test = learned.score(test_anom)
        ln_pred_test   = tuner.predict_with_tuned_thresholds(ln_scores_test, ln_thresholds)

        # Prefix channel names with machine_id so we can pool fleet-wide.
        prefix = lambda d: d.add_prefix(f"{machine_id}::")
        pooled_true[machine_id]           = prefix(y_true_test)
        pooled_hybrid_pred[machine_id]    = prefix(hyb_pred_test)
        pooled_learned_pred[machine_id]   = prefix(ln_pred_test)
        pooled_hybrid_score[machine_id]   = prefix(hyb_scores_test)
        pooled_learned_score[machine_id]  = prefix(ln_scores_test)
        per_machine_test_pred[machine_id] = hyb_pred_test

    def _pool(d: dict) -> pd.DataFrame:
        frames = [df.reset_index(drop=True) for df in d.values()]
        return pd.concat(frames, axis=1)

    y_true_pool   = _pool(pooled_true)
    hyb_pred_pool = _pool(pooled_hybrid_pred)
    ln_pred_pool  = _pool(pooled_learned_pred)
    hyb_score_pool = _pool(pooled_hybrid_score)
    ln_score_pool  = _pool(pooled_learned_score)

    rows = []
    for name, pred_pool, score_pool in [
        ("Learned-only (LSTM-AE, raw signal)", ln_pred_pool, ln_score_pool),
        ("Hybrid (Structured + LSTM-AE residual)", hyb_pred_pool, hyb_score_pool),
    ]:
        per_ch  = evaluate_per_channel(y_true_pool, pred_pool)
        agg     = aggregate_metrics(per_ch)
        pa_agg  = aggregate_metrics(evaluate_point_adjusted(y_true_pool, pred_pool))
        pr_auc  = pr_auc_per_channel(y_true_pool, score_pool).dropna().mean()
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
    return summary_df, {"per_machine_test_pred": per_machine_test_pred, "profile_of": profile_of}


# ---------------------------------------------------------------------------
# 3. Distribution shift experiment
# ---------------------------------------------------------------------------

def run_shift_experiment(epochs: int) -> dict:
    print("\n[shift] ===== Distribution-shift experiment =====")
    scenario = build_shift_scenario()
    profile = scenario["profile"]
    anomalous_df = scenario["anomalous_df"]
    shift_idx = scenario["shift_idx"]
    shift_channel = scenario["shift_channel"]

    y_true_full = labels_to_binary_matrix(scenario["labels_df"], anomalous_df)

    # Train/validate/freeze entirely within the PRE-SHIFT portion, then
    # evaluate across the whole run — the same train -> tune-on-validation
    # -> freeze -> evaluate discipline used by the fleet-wide comparison
    # in `run_fleet_comparison`, so the shift experiment's threshold isn't
    # a different, less-calibrated methodology from the rest of the
    # pipeline. Both `train_end` and `val_end` are <= shift_idx, so no
    # validation sample ever sees post-shift data.
    train_end = int(shift_idx * 0.7)
    val_end = shift_idx
    train_df = anomalous_df.iloc[:train_end]   # small amount of pre-shift noise/anomalies is fine;
                                                # the model is unsupervised and robust to a low rate
    val_df   = anomalous_df.iloc[train_end:val_end]
    y_true_val = y_true_full.iloc[train_end:val_end]

    lstm_kwargs = dict(LSTM_KWARGS, epochs=epochs)
    tuner = ThresholdTuner(n_thresholds=60, strategy="f1")

    learned_only = LSTMAutoencoderDetector(**lstm_kwargs).fit(train_df)
    hybrid = HybridPhysicalLearnedDetector(
        physical_periods_s=profile.physical_periods_s, lstm_kwargs=lstm_kwargs,
    ).fit(train_df)

    # Freeze thresholds on pre-shift validation data only. Static and
    # adaptive hybrid scoring share one learned model and one calibration
    # (see hybrid_detector.py) — adaptive scoring on pre-shift val_df is
    # equivalent to static scoring anyway, since there's no shift yet for
    # the offset to react to — so one hybrid threshold covers both panels.
    learned_thresholds = tuner.tune(y_true_val, learned_only.score(val_df))
    hybrid_thresholds  = tuner.tune(y_true_val, hybrid.score(val_df, adaptive=False))
    learned_threshold = learned_thresholds[shift_channel]
    hybrid_threshold  = hybrid_thresholds[shift_channel]
    print(f"[shift] Frozen thresholds ({shift_channel}, tuned on pre-shift validation): "
          f"learned-only={learned_threshold:.2f}  hybrid={hybrid_threshold:.2f}")

    learned_score = learned_only.score(anomalous_df)
    hybrid_static_score = hybrid.score(anomalous_df, adaptive=False)
    hybrid_adaptive_score = hybrid.score(
        anomalous_df, adaptive=True, recalibrate_every=180, max_step_frac=0.5
    )

    return {
        "scenario": scenario,
        "anomalous_df": anomalous_df,
        "learned_score": learned_score,
        "hybrid_static_score": hybrid_static_score,
        "hybrid_adaptive_score": hybrid_adaptive_score,
        "train_end": train_end,
        "val_end": val_end,
        "learned_threshold": learned_threshold,
        "hybrid_threshold": hybrid_threshold,
    }


# ---------------------------------------------------------------------------
# 4. Fleet coordination
# ---------------------------------------------------------------------------

def run_fleet_coordination(fleet_ctx: dict, min_duration_samples: int = 3) -> pd.DataFrame:
    print("\n[fleet] ===== LOCAL vs FLEET_WIDE coordination =====")
    segments = classify_fleet_alerts(
        fleet_ctx["per_machine_test_pred"], fleet_ctx["profile_of"],
        window_samples=6, fleet_wide_min_machines=2,
    )
    summary = summarize_fleet_alerts(segments)

    if len(summary):
        # Full detail goes to CSV; the console gets a readable digest —
        # per-detector thresholds tuned for micro-F1 flag plenty of short
        # single-sample blips, which is correct but unreadable as a
        # scrolling table of hundreds of rows.
        counts = summary.groupby(["profile", "classification"]).size().unstack(fill_value=0)
        print("Alert segment counts by profile:")
        print(counts.to_string())

        durations = (summary["end"] - summary["start"]).dt.total_seconds()
        long_enough = summary[durations >= min_duration_samples * 10]  # 10s cadence
        fleet_wide = long_enough[long_enough["classification"] == "FLEET_WIDE"] \
            .sort_values("start")
        if len(fleet_wide):
            print(f"\nFLEET_WIDE segments of >= {min_duration_samples} samples "
                  f"(likely common-cause events, not independent coincidences):")
            print(fleet_wide.head(10).to_string(index=False))
    else:
        print("  (no alert segments in the pooled test window)")
    return summary


# ---------------------------------------------------------------------------
# 5. Plots
# ---------------------------------------------------------------------------

def make_plots(comparison_df: pd.DataFrame, shift_result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # --- Fleet-wide hybrid vs learned-only comparison ---
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(comparison_df))
    width = 0.2
    ax.bar(x - 1.5 * width, comparison_df["micro_f1"], width, label="Micro F1", color="steelblue")
    ax.bar(x - 0.5 * width, comparison_df["macro_f1"], width, label="Macro F1", color="seagreen")
    ax.bar(x + 0.5 * width, comparison_df["pa_micro_f1"], width, label="PA Micro F1", color="darkorange")
    ax.bar(x + 1.5 * width, comparison_df["mean_pr_auc"], width, label="Mean PR-AUC", color="mediumpurple")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df.index, rotation=8, ha="center", fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Fleet-wide: Hybrid Structured+Learned vs Learned-only (test set, pooled across 6 machines)")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "hybrid_vs_learned_only.png")
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"[plot] Saved {out}")

    # --- Distribution shift "wow" plot ---
    scenario = shift_result["scenario"]
    df = shift_result["anomalous_df"]
    ch = scenario["shift_channel"]
    shift_idx = scenario["shift_idx"]
    shift_time = df.index[shift_idx]

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)

    axes[0].plot(df.index, df[ch], lw=0.6, color="steelblue")
    axes[0].axvline(shift_time, color="black", ls="--", lw=1, label="Regime shift")
    axes[0].set_title(f"Raw signal — {ch} ({scenario['profile'].display_name})")
    axes[0].legend(fontsize=8, loc="upper left")

    panels = [
        ("Learned-only (LSTM-AE on raw signal)", shift_result["learned_score"][ch],
         "crimson", shift_result["learned_threshold"]),
        ("Hybrid — static structured baseline", shift_result["hybrid_static_score"][ch],
         "darkorange", shift_result["hybrid_threshold"]),
        ("Hybrid — adaptive structured baseline", shift_result["hybrid_adaptive_score"][ch],
         "seagreen", shift_result["hybrid_threshold"]),
    ]
    for ax, (title, series, color, threshold) in zip(axes[1:], panels):
        ax.plot(df.index, series, lw=0.6, color=color)
        ax.axhline(threshold, color="gray", ls=":", lw=1,
                   label=f"threshold={threshold:.2f} (tuned on pre-shift validation)")
        ax.axvline(shift_time, color="black", ls="--", lw=1)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper left")

    axes[-1].set_xlabel("Time")
    fig.suptitle(
        "Distribution shift: hybrid detector recovers after re-centering, "
        "learned-only and static-hybrid alarm indefinitely",
        fontsize=11,
    )
    plt.tight_layout()
    out = os.path.join(REPORTS_DIR, "distribution_shift_response.png")
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"[plot] Saved {out}")


# ---------------------------------------------------------------------------
# Multi-seed robustness check
# ---------------------------------------------------------------------------

def run_multiseed_comparison(seeds: list[int], epochs: int) -> pd.DataFrame:
    """
    A single seed's fleet-wide comparison is noisy: with only ~1-2 test
    anomalies on some channels (e.g. sat_sar-1), macro F1 in particular
    swings a lot between runs. Repeat the comparison across several seeds
    and report mean +/- std per metric, which is the more defensible
    number for a README claim than a single cherry-picked run.
    """
    print(f"\n[fleet] ===== Multi-seed robustness check ({len(seeds)} seeds) =====")
    frames = []
    for s in seeds:
        np.random.seed(s)
        torch.manual_seed(s)
        fleet = build_fleet(n_units_per_profile=2, n_samples=4320, output_dir="data/fleet")
        df, _ctx = run_fleet_comparison(fleet, epochs=epochs)
        df = df.copy()
        df["seed"] = s
        frames.append(df)

    all_df = pd.concat(frames)
    stats = all_df.groupby(all_df.index)[
        ["micro_f1", "macro_f1", "pa_micro_f1", "mean_pr_auc"]
    ].agg(["mean", "std"])
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]
    os.makedirs(REPORTS_DIR, exist_ok=True)
    all_df.to_csv(os.path.join(REPORTS_DIR, "multiseed_raw.csv"))
    stats.to_csv(os.path.join(REPORTS_DIR, "multiseed_summary.csv"))
    print(stats.round(4).to_string())
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(regenerate: bool = False, plot: bool = False, epochs: int = 8, seed: int = 1234,
        multiseed: Optional[list[int]] = None) -> None:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    # LSTM training order/shuffling is otherwise nondeterministic run-to-run;
    # fix it so the reported numbers are reproducible.
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("[fleet] Generating heterogeneous fleet telemetry (3 profiles x 2 units)...")
    fleet = build_fleet(n_units_per_profile=2, n_samples=4320, output_dir="data/fleet")

    comparison_df, fleet_ctx = run_fleet_comparison(fleet, epochs=epochs)
    print("\n[fleet] ===== FLEET-WIDE RESULTS: HYBRID vs LEARNED-ONLY =====")
    print(comparison_df.to_string(float_format=lambda x: f"{x:.3f}"))
    comparison_df.to_csv(os.path.join(REPORTS_DIR, "hybrid_vs_learned_only.csv"))

    coordination_summary = run_fleet_coordination(fleet_ctx)
    coordination_summary.to_csv(os.path.join(REPORTS_DIR, "fleet_alerts.csv"), index=False)

    if multiseed:
        run_multiseed_comparison(multiseed, epochs=epochs)

    shift_result = run_shift_experiment(epochs=epochs)

    if plot:
        make_plots(comparison_df, shift_result)

    print(f"\n[fleet] Done. Artifacts saved to {REPORTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true",
                         help="kept for CLI consistency with run_ml_pipeline.py; "
                              "fleet data is always regenerated (cheap, deterministic per seed)")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--multiseed", type=int, nargs="*", default=None,
                         help="e.g. --multiseed 1234 1 42 777 2024 — repeats the fleet-wide "
                              "comparison across these seeds and reports mean +/- std "
                              "(see README 'Robustness across seeds')")
    args = parser.parse_args()
    run(regenerate=args.regenerate, plot=args.plot, epochs=args.epochs, seed=args.seed,
        multiseed=args.multiseed)
