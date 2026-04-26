"""
Week 3 tests: Isolation Forest, LSTM Autoencoder, MLOps utilities.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ingestion.generate_telemetry import generate_nominal, CHANNELS
from ingestion.loader import split_train_test
from detection.isolation_forest import PerChannelIsolationForest, MultivariateIsolationForest
from detection.lstm_autoencoder import LSTMAutoencoderDetector, _make_sequences
from utils.mlops import (
    PipelineConfig, ModelRegistry, ExperimentTracker, ThresholdTuner,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def small_nominal():
    rng = np.random.default_rng(99)
    return generate_nominal(300, 10, CHANNELS, rng)


@pytest.fixture(scope="module")
def train_test(small_nominal):
    return split_train_test(small_nominal, train_ratio=0.7)


# ---------------------------------------------------------------------------
# Isolation Forest tests
# ---------------------------------------------------------------------------

class TestPerChannelIsolationForest:
    def test_fit_predict_shape(self, train_test):
        train, test = train_test
        det = PerChannelIsolationForest(n_estimators=10).fit(train)
        pred = det.predict(test)
        assert pred.shape == test.shape

    def test_scores_in_range(self, train_test):
        train, test = train_test
        det = PerChannelIsolationForest(n_estimators=10).fit(train)
        sc  = det.score(test)
        assert (sc >= 0).all().all()
        assert (sc <= 1).all().all()

    def test_spike_gets_high_score(self, train_test):
        train, test = train_test
        dirty = test.copy()
        ch    = dirty.columns[0]
        dirty.iloc[50, 0] += 100 * float(train[ch].std())
        det = PerChannelIsolationForest(n_estimators=50).fit(train)
        sc  = det.score(dirty)
        # The spike row should have a higher score than the median
        assert float(sc[ch].iloc[50]) > float(sc[ch].median())

    def test_save_load(self, train_test, tmp_path):
        train, test = train_test
        det  = PerChannelIsolationForest(n_estimators=10).fit(train)
        path = str(tmp_path / "pcif.joblib")
        det.save(path)
        loaded = PerChannelIsolationForest.load(path)
        # Scores should be identical after reload
        sc1 = det.score(test)
        sc2 = loaded.score(test)
        pd.testing.assert_frame_equal(sc1, sc2)

    def test_unfitted_raises(self, small_nominal):
        with pytest.raises(RuntimeError):
            PerChannelIsolationForest().score(small_nominal)


class TestMultivariateIsolationForest:
    def test_fit_predict_shape(self, train_test):
        train, test = train_test
        det  = MultivariateIsolationForest(n_estimators=10, rolling_windows=[6]).fit(train)
        pred = det.predict(test)
        assert pred.shape == test.shape

    def test_scores_broadcast_uniform_per_row(self, train_test):
        """Multivariate IF gives same score to all channels in a row."""
        train, test = train_test
        det = MultivariateIsolationForest(n_estimators=10, rolling_windows=[6]).fit(train)
        sc  = det.score(test)
        # All columns in a row should have the same value
        row_max = sc.max(axis=1)
        row_min = sc.min(axis=1)
        assert (row_max - row_min).abs().max() < 1e-9

    def test_save_load(self, train_test, tmp_path):
        train, test = train_test
        det  = MultivariateIsolationForest(n_estimators=10).fit(train)
        path = str(tmp_path / "mvif.joblib")
        det.save(path)
        loaded = MultivariateIsolationForest.load(path)
        sc1 = det.score(test)
        sc2 = loaded.score(test)
        pd.testing.assert_frame_equal(sc1, sc2)


# ---------------------------------------------------------------------------
# LSTM Autoencoder tests
# ---------------------------------------------------------------------------

class TestMakeSequences:
    def test_shape(self):
        X   = np.random.randn(100, 5)
        seq = _make_sequences(X, seq_len=10, step=1)
        assert seq.shape == (91, 10, 5)

    def test_step(self):
        X   = np.random.randn(100, 5)
        seq = _make_sequences(X, seq_len=10, step=5)
        assert seq.shape[1] == 10
        assert seq.shape[2] == 5

    def test_content(self):
        X   = np.arange(20).reshape(20, 1).astype(float)
        seq = _make_sequences(X, seq_len=3, step=1)
        np.testing.assert_array_equal(seq[0, :, 0], [0, 1, 2])
        np.testing.assert_array_equal(seq[1, :, 0], [1, 2, 3])


class TestLSTMAutoencoderDetector:
    """Use tiny hyperparameters so tests run fast."""

    @pytest.fixture(scope="class")
    def fitted_detector(self, train_test):
        train, _ = train_test
        det = LSTMAutoencoderDetector(
            seq_len=16, hidden_size=8, num_layers=1,
            epochs=3, batch_size=32, verbose=False,
        )
        det.fit(train)
        return det

    def test_score_shape(self, fitted_detector, train_test):
        _, test = train_test
        sc = fitted_detector.score(test)
        assert sc.shape == test.shape

    def test_scores_nonnegative(self, fitted_detector, train_test):
        _, test = train_test
        sc = fitted_detector.score(test)
        assert (sc >= 0).all().all()

    def test_predict_binary(self, fitted_detector, train_test):
        _, test = train_test
        pred = fitted_detector.predict(test)
        assert set(pred.values.flatten().tolist()).issubset({0, 1})

    def test_predict_shape(self, fitted_detector, train_test):
        _, test = train_test
        pred = fitted_detector.predict(test)
        assert pred.shape == test.shape

    def test_spike_higher_score(self, fitted_detector, train_test):
        train, test = train_test
        dirty = test.copy()
        ch    = dirty.columns[0]
        # Inject a very large spike well past the warm-up window
        idx   = 80
        dirty.iloc[idx, 0] += 200 * float(train[ch].std())
        sc_clean = fitted_detector.score(test)
        sc_dirty = fitted_detector.score(dirty)
        assert float(sc_dirty[ch].iloc[idx]) > float(sc_clean[ch].iloc[idx])

    def test_save_load(self, fitted_detector, train_test, tmp_path):
        _, test = train_test
        path   = str(tmp_path / "lstm_ae.pt")
        fitted_detector.save(path)
        loaded = LSTMAutoencoderDetector.load(path)
        sc1    = fitted_detector.score(test)
        sc2    = loaded.score(test)
        # Scores should match closely (floating-point identical after reload)
        np.testing.assert_allclose(
            sc1.values, sc2.values, rtol=1e-4, atol=1e-4
        )

    def test_unfitted_raises(self, small_nominal):
        with pytest.raises(RuntimeError):
            LSTMAutoencoderDetector().score(small_nominal)


# ---------------------------------------------------------------------------
# MLOps tests
# ---------------------------------------------------------------------------

class TestPipelineConfig:
    def test_roundtrip(self, tmp_path):
        cfg  = PipelineConfig(lstm_epochs=15, seed=7)
        path = str(tmp_path / "config.json")
        cfg.save(path)
        loaded = PipelineConfig.load(path)
        assert loaded.lstm_epochs == 15
        assert loaded.seed == 7

    def test_to_dict_complete(self):
        cfg = PipelineConfig()
        d   = cfg.to_dict()
        assert "lstm_epochs" in d
        assert "anomaly_fraction" in d


class TestModelRegistry:
    def test_register_and_get_best(self, tmp_path):
        reg = ModelRegistry(str(tmp_path / "registry"))
        reg.register("TestModel", "path/v1.pt",
                     {"micro_f1": 0.4, "macro_f1": 0.3}, {})
        reg.register("TestModel", "path/v2.pt",
                     {"micro_f1": 0.7, "macro_f1": 0.6}, {})
        best = reg.get_best("TestModel", metric="micro_f1")
        assert best["metrics"]["micro_f1"] == 0.7

    def test_list_models_not_empty(self, tmp_path):
        reg = ModelRegistry(str(tmp_path / "registry2"))
        reg.register("M1", "p1", {"micro_f1": 0.5}, {})
        df  = reg.list_models()
        assert len(df) == 1

    def test_unknown_model_returns_none(self, tmp_path):
        reg = ModelRegistry(str(tmp_path / "registry3"))
        assert reg.get_best("NonExistent") is None


class TestExperimentTracker:
    def test_log_and_load(self, tmp_path):
        tracker = ExperimentTracker(str(tmp_path))
        tracker.start_run("run1", params={"lr": 0.001})
        tracker.log_metrics({"micro_f1": 0.55, "macro_f1": 0.40})
        tracker.end_run()

        history = tracker.load_history()
        assert len(history) == 1
        assert abs(history["micro_f1"].iloc[0] - 0.55) < 1e-5

    def test_multiple_runs(self, tmp_path):
        tracker = ExperimentTracker(str(tmp_path / "multi"))
        for i in range(3):
            tracker.start_run(f"run{i}")
            tracker.log_metrics({"micro_f1": i * 0.1})
            tracker.end_run()
        history = tracker.load_history()
        assert len(history) == 3


class TestThresholdTuner:
    def _make_data(self, seed=0):
        rng  = np.random.default_rng(seed)
        idx  = pd.date_range("2024-01-01", periods=200, freq="10s")
        y    = pd.DataFrame({"a": [0]*170 + [1]*30}, index=idx)
        # Scores: anomalous period has higher scores
        s_vals = np.concatenate([rng.uniform(0, 0.4, 170),
                                  rng.uniform(0.6, 1.0, 30)])
        scores = pd.DataFrame({"a": s_vals}, index=idx)
        return y, scores

    def test_tune_returns_dict(self):
        y, sc = self._make_data()
        tuner = ThresholdTuner(n_thresholds=20, strategy="f1")
        thr   = tuner.tune(y, sc)
        assert "a" in thr
        assert isinstance(thr["a"], float)

    def test_tuned_threshold_sensible(self):
        y, sc = self._make_data()
        tuner = ThresholdTuner(n_thresholds=50, strategy="f1")
        thr   = tuner.tune(y, sc)
        # Threshold should be between the two score distributions
        assert 0.3 < thr["a"] < 0.7

    def test_predict_with_tuned(self):
        y, sc = self._make_data()
        tuner = ThresholdTuner(n_thresholds=50)
        thr   = tuner.tune(y, sc)
        pred  = tuner.predict_with_tuned_thresholds(sc, thr)
        assert pred.shape == y.shape
        assert set(pred["a"].unique()).issubset({0, 1})

    def test_channel_without_anomalies(self):
        idx  = pd.date_range("2024-01-01", periods=50, freq="10s")
        y    = pd.DataFrame({"b": [0]*50}, index=idx)
        sc   = pd.DataFrame({"b": np.random.rand(50)}, index=idx)
        tuner = ThresholdTuner(n_thresholds=20)
        thr   = tuner.tune(y, sc)
        assert "b" in thr
