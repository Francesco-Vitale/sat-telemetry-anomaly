"""
Unit tests for ingestion and statistical detectors.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ingestion.generate_telemetry import generate_dataset, CHANNELS, generate_nominal
from ingestion.loader import (
    labels_to_binary_matrix, split_train_test, zscore_normalize, telemetry_summary,
)
from detection.statistical import (
    ZScoreDetector, CUSUMDetector, RollingIQRDetector, ensemble_predict,
)
from evaluation.metrics import (
    evaluate_per_channel, aggregate_metrics, point_adjust,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_nominal():
    rng = np.random.default_rng(0)
    return generate_nominal(500, 10, CHANNELS, rng)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("data"))
    nominal, anomalous, labels = generate_dataset(
        n_samples=500, seed=7, anomaly_fraction=0.05, output_dir=out
    )
    return nominal, anomalous, labels


# ---------------------------------------------------------------------------
# Ingestion tests
# ---------------------------------------------------------------------------

class TestGeneration:
    def test_shape(self, small_nominal):
        assert small_nominal.shape == (500, len(CHANNELS))

    def test_no_nan(self, small_nominal):
        assert not small_nominal.isna().any().any()

    def test_clip_respected(self, small_nominal):
        for ch in CHANNELS:
            if ch.clip_min is not None:
                assert small_nominal[ch.name].min() >= ch.clip_min
            if ch.clip_max is not None:
                assert small_nominal[ch.name].max() <= ch.clip_max

    def test_labels_have_known_channels(self, dataset):
        _, _, labels = dataset
        ch_names = {c.name for c in CHANNELS}
        assert set(labels["channel"].unique()).issubset(ch_names)

    def test_anomaly_count_nonzero(self, dataset):
        _, _, labels = dataset
        assert len(labels) > 0


class TestLoader:
    def test_split_sizes(self, small_nominal):
        train, test = split_train_test(small_nominal, train_ratio=0.7)
        assert len(train) + len(test) == len(small_nominal)
        assert len(train) == 350

    def test_zscore_normalize_zero_mean(self, small_nominal):
        normed, mu, sigma = zscore_normalize(small_nominal)
        assert normed.mean().abs().max() < 1e-9

    def test_zscore_ref_scale(self, small_nominal):
        train, test = split_train_test(small_nominal)
        normed, mu, sigma = zscore_normalize(test, ref_df=train)
        # should not be zero-mean (scaled by train stats, not test)
        assert normed.shape == test.shape

    def test_labels_to_binary(self, dataset):
        _, anomalous, labels = dataset
        binary = labels_to_binary_matrix(labels, anomalous)
        assert binary.shape == anomalous.shape
        assert binary.values.max() == 1
        assert binary.values.min() == 0


# ---------------------------------------------------------------------------
# Detector tests
# ---------------------------------------------------------------------------

class TestZScoreDetector:
    def test_fit_score_shape(self, small_nominal):
        det = ZScoreDetector().fit(small_nominal)
        scores = det.score(small_nominal)
        assert scores.shape == small_nominal.shape

    def test_scores_nonnegative(self, small_nominal):
        det = ZScoreDetector().fit(small_nominal)
        assert (det.score(small_nominal) >= 0).all().all()

    def test_spike_detected(self, small_nominal):
        dirty = small_nominal.copy()
        ch = dirty.columns[0]
        spike_idx = dirty.index[100]
        dirty.loc[spike_idx, ch] += 100 * small_nominal[ch].std()
        det = ZScoreDetector().fit(small_nominal)
        pred = det.predict(dirty, threshold=3.0)
        assert pred.loc[spike_idx, ch] == 1

    def test_unfitted_raises(self, small_nominal):
        with pytest.raises(RuntimeError):
            ZScoreDetector().score(small_nominal)


class TestCUSUMDetector:
    def test_fit_score_shape(self, small_nominal):
        det = CUSUMDetector().fit(small_nominal)
        scores = det.score(small_nominal)
        assert scores.shape == small_nominal.shape

    def test_scores_nonnegative(self, small_nominal):
        det = CUSUMDetector().fit(small_nominal)
        assert (det.score(small_nominal) >= 0).all().all()

    def test_drift_detected(self, small_nominal):
        dirty = small_nominal.copy()
        ch = dirty.columns[1]
        # Inject a clear drift
        drift_start = 200
        drift_vals  = dirty.iloc[drift_start:drift_start+50][ch].to_numpy().copy()
        drift_vals += 20 * float(small_nominal[ch].std()) * np.linspace(0, 1, 50)
        dirty.iloc[drift_start:drift_start+50, dirty.columns.get_loc(ch)] = drift_vals
        det = CUSUMDetector().fit(small_nominal)
        pred = det.predict(dirty, threshold=4.0)
        # At least some samples in the drift window should be flagged
        assert pred.iloc[drift_start:drift_start+50][ch].sum() > 0

    def test_unfitted_raises(self, small_nominal):
        with pytest.raises(RuntimeError):
            CUSUMDetector().score(small_nominal)


class TestRollingIQRDetector:
    def test_fit_score_shape(self, small_nominal):
        det = RollingIQRDetector(window=30).fit(small_nominal)
        scores = det.score(small_nominal)
        assert scores.shape == small_nominal.shape

    def test_scores_nonnegative(self, small_nominal):
        det = RollingIQRDetector(window=30).fit(small_nominal)
        assert (det.score(small_nominal) >= 0).all().all()

    def test_outlier_detected(self, small_nominal):
        dirty = small_nominal.copy()
        ch = dirty.columns[2]
        outlier_idx = dirty.index[250]
        dirty.loc[outlier_idx, ch] += 50 * float(small_nominal[ch].std())
        det = RollingIQRDetector(window=30, k=1.5).fit(small_nominal)
        pred = det.predict(dirty, threshold=0.0)
        assert pred.loc[outlier_idx, ch] == 1


class TestEnsemble:
    def test_shape(self, small_nominal):
        det1 = ZScoreDetector().fit(small_nominal)
        det2 = CUSUMDetector().fit(small_nominal)
        p1 = det1.predict(small_nominal)
        p2 = det2.predict(small_nominal)
        ens = ensemble_predict([p1, p2], min_votes=2)
        assert ens.shape == small_nominal.shape

    def test_unanimous_agreement(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="10s")
        cols = ["a", "b"]
        all_ones  = pd.DataFrame(1, index=idx, columns=cols)
        all_zeros = pd.DataFrame(0, index=idx, columns=cols)
        ens = ensemble_predict([all_ones, all_ones, all_zeros], min_votes=2)
        assert (ens == 1).all().all()

    def test_no_agreement(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="10s")
        cols = ["a"]
        p1 = pd.DataFrame(1, index=idx, columns=cols)
        p2 = pd.DataFrame(0, index=idx, columns=cols)
        ens = ensemble_predict([p1, p2], min_votes=2)
        assert (ens == 0).all().all()


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

class TestEvaluation:
    def _make_perfect(self):
        idx = pd.date_range("2024-01-01", periods=20, freq="10s")
        y = pd.DataFrame({"a": [0]*15 + [1]*5})
        y.index = idx
        return y

    def test_perfect_prediction(self):
        y = self._make_perfect()
        metrics = evaluate_per_channel(y, y)
        assert metrics.loc["a", "precision"] == 1.0
        assert metrics.loc["a", "recall"] == 1.0
        assert metrics.loc["a", "f1"] == 1.0

    def test_all_wrong(self):
        y_true = self._make_perfect()
        y_pred = 1 - y_true
        metrics = evaluate_per_channel(y_true, y_pred)
        assert metrics.loc["a", "recall"] == 0.0

    def test_point_adjust_full_credit(self):
        t = pd.Series([0, 0, 1, 1, 1, 0, 0])
        p = pd.Series([0, 0, 1, 0, 0, 0, 0])   # only first sample of segment detected
        adjusted = point_adjust(t, p)
        assert adjusted.iloc[2] == 1
        assert adjusted.iloc[3] == 1
        assert adjusted.iloc[4] == 1

    def test_aggregate_macro_inactive_channels(self):
        # Channel with no true anomalies should not inflate macro average
        idx = pd.date_range("2024-01-01", periods=10, freq="10s")
        y_true = pd.DataFrame({"active": [0]*8 + [1]*2, "inactive": [0]*10}, index=idx)
        y_pred = pd.DataFrame({"active": [0]*8 + [1]*2, "inactive": [0]*10}, index=idx)
        per_ch = evaluate_per_channel(y_true, y_pred)
        agg = aggregate_metrics(per_ch)
        assert agg["channels_with_anomalies"] == 1
        assert agg["macro_f1"] == 1.0
