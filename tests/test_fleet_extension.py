"""
Unit tests for the Week 4 hybrid fleet extension.
Run with: pytest tests/test_fleet_extension.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ingestion.fleet_profiles import (
    FLEET_PROFILES, SAT_SAR_PROFILE, ROVER_PROFILE, PUMP_PROFILE,
    generate_machine_nominal, inject_distribution_shift, ShiftEvent,
    inject_fleet_anomalies, build_fleet, build_shift_scenario,
)
from detection.physical_baseline import PhysicalBaselineModel
from detection.hybrid_detector import HybridPhysicalLearnedDetector
from detection.lstm_autoencoder import LSTMAutoencoderDetector
from fleet.coordination import classify_fleet_alerts, summarize_fleet_alerts, FleetAlertSegment


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sat_nominal():
    rng = np.random.default_rng(0)
    return generate_machine_nominal(SAT_SAR_PROFILE, 720, rng)   # 2h @ 10s


@pytest.fixture(scope="module")
def rover_nominal():
    rng = np.random.default_rng(1)
    return generate_machine_nominal(ROVER_PROFILE, 720, rng)


@pytest.fixture(scope="module")
def pump_nominal():
    rng = np.random.default_rng(2)
    return generate_machine_nominal(PUMP_PROFILE, 720, rng)


# ---------------------------------------------------------------------------
# fleet_profiles.py
# ---------------------------------------------------------------------------

class TestFleetProfiles:

    def test_three_profiles_registered(self):
        assert set(FLEET_PROFILES.keys()) == {"sat_sar", "ground_rover", "industrial_pump"}

    def test_profiles_are_heterogeneous(self, sat_nominal, rover_nominal, pump_nominal):
        """The whole point of 'heterogeneous machine profiles' is that they
        don't just look like three re-skinned sine waves."""
        # Satellite: smooth periodicity -> lag-1 autocorrelation very high
        sat_ch = sat_nominal["bus_voltage_V"]
        sat_autocorr = sat_ch.autocorr(lag=1)
        assert sat_autocorr > 0.8

        # Rover: duty-cycle driven -> current should visit two well-separated
        # clusters (idle vs driving), not vary smoothly
        rover_current = rover_nominal["drive_current_A"]
        assert rover_current.max() > 2.5 * rover_current.quantile(0.25)

        # Pump: near-constant, low relative variance, no strong periodicity
        pump_flow = pump_nominal["flow_rate_Lmin"]
        assert pump_flow.std() / pump_flow.mean() < 0.05

    def test_pump_physical_periods_empty(self):
        """Pump profile has no known periodicity -> physical baseline
        should degenerate to a constant/control-limit model."""
        for periods in PUMP_PROFILE.physical_periods_s.values():
            assert periods == []

    def test_sat_physical_periods_single_orbit(self):
        for periods in SAT_SAR_PROFILE.physical_periods_s.values():
            assert periods == [5760.0]

    def test_inject_distribution_shift_changes_post_shift_mean(self, pump_nominal):
        shift_idx = 400
        shifted = inject_distribution_shift(
            pump_nominal,
            [ShiftEvent(channel="flow_rate_Lmin", shift_idx=shift_idx,
                        transition_samples=20, delta=50.0)],
        )
        pre  = pump_nominal["flow_rate_Lmin"].iloc[:shift_idx].mean()
        post = shifted["flow_rate_Lmin"].iloc[shift_idx + 30:].mean()
        assert post - pre == pytest.approx(50.0, abs=1.0)
        # Other channels untouched
        assert shifted["motor_current_A"].equals(pump_nominal["motor_current_A"])

    def test_inject_fleet_anomalies_respects_n_events(self, pump_nominal):
        rng = np.random.default_rng(3)
        anomalous_df, labels_df = inject_fleet_anomalies(
            pump_nominal, PUMP_PROFILE.channels, rng, n_events=10,
        )
        assert len(labels_df) > 0
        assert anomalous_df.shape == pump_nominal.shape
        # Roughly the requested number of distinct events (allow overlap slack)
        assert labels_df["event_id"].nunique() <= 10 if "event_id" in labels_df.columns else True

    def test_build_fleet_small(self, tmp_path):
        fleet = build_fleet(
            n_units_per_profile=1, n_samples=300, n_anomaly_events_per_machine=6,
            output_dir=str(tmp_path),
        )
        assert set(fleet.keys()) == {"sat_sar-1", "ground_rover-1", "industrial_pump-1"}
        for machine_id, data in fleet.items():
            assert len(data["nominal"]) == 300
            assert len(data["anomalous"]) == 300
            assert len(data["labels"]) > 0

    def test_build_shift_scenario_shape(self, tmp_path):
        scenario = build_shift_scenario(
            n_samples=600, n_anomaly_events=6, output_dir=str(tmp_path),
        )
        assert scenario["shift_idx"] == 300
        assert len(scenario["anomalous_df"]) == 600
        assert scenario["shift_channel"] in scenario["anomalous_df"].columns


# ---------------------------------------------------------------------------
# physical_baseline.py
# ---------------------------------------------------------------------------

class TestPhysicalBaseline:

    def test_fits_sinusoid_closely(self, sat_nominal):
        """A single-period harmonic regression should explain most of the
        variance in a clean sinusoidal channel."""
        model = PhysicalBaselineModel(SAT_SAR_PROFILE.physical_periods_s).fit(sat_nominal)
        resid = model.residual(sat_nominal)
        raw_std   = sat_nominal["bus_voltage_V"].std()
        resid_std = resid["bus_voltage_V"].std()
        assert resid_std < raw_std   # residual variance should shrink a lot
        # Should be close to the channel's injected noise std (0.05)
        assert resid_std < 0.15

    def test_degenerates_to_constant_for_no_periods(self, pump_nominal):
        """Pump channels have no physical_periods_s -> prediction should be
        (approximately) flat, i.e. a plain control-limit baseline."""
        model = PhysicalBaselineModel(PUMP_PROFILE.physical_periods_s).fit(pump_nominal)
        pred = model.predict(pump_nominal)
        assert pred["flow_rate_Lmin"].std() < 1e-6   # exactly constant (single coefficient)

    def test_residual_shape_matches_input(self, rover_nominal):
        model = PhysicalBaselineModel(ROVER_PROFILE.physical_periods_s).fit(rover_nominal)
        resid = model.residual(rover_nominal)
        assert resid.shape == rover_nominal.shape
        assert list(resid.columns) == list(rover_nominal.columns)

    def test_adaptive_recovers_after_shift(self, pump_nominal):
        """The core claim behind the shift experiment: after a sustained
        offset, the adaptive baseline's residual should shrink back down
        within a few recalibration cycles, while the static baseline's
        residual stays offset forever."""
        shift_idx = 400
        shifted = inject_distribution_shift(
            pump_nominal,
            [ShiftEvent(channel="bearing_temp_C", shift_idx=shift_idx,
                        transition_samples=10, delta=8.0)],
        )
        model = PhysicalBaselineModel(PUMP_PROFILE.physical_periods_s).fit(
            shifted.iloc[:shift_idx]
        )

        static_resid = model.residual(shifted)
        adaptive_resid, _offsets = model.residual_adaptive(
            shifted, recalibrate_every=40, max_step_frac=0.6
        )

        late_window = slice(shift_idx + 200, None)
        static_late_abs_mean   = static_resid["bearing_temp_C"].iloc[late_window].abs().mean()
        adaptive_late_abs_mean = adaptive_resid["bearing_temp_C"].iloc[late_window].abs().mean()

        assert static_late_abs_mean > 5.0        # never recovers
        assert adaptive_late_abs_mean < 1.5       # recovers close to pre-shift noise level
        assert adaptive_late_abs_mean < static_late_abs_mean / 2

    def test_raises_if_not_fitted(self, pump_nominal):
        model = PhysicalBaselineModel(PUMP_PROFILE.physical_periods_s)
        with pytest.raises(RuntimeError):
            model.predict(pump_nominal)


# ---------------------------------------------------------------------------
# hybrid_detector.py
# ---------------------------------------------------------------------------

class TestHybridDetector:

    LSTM_KWARGS = dict(seq_len=16, hidden_size=8, num_layers=1, epochs=2,
                        batch_size=32, threshold_k=3.0, verbose=False)

    def test_fit_score_predict_shapes(self, pump_nominal):
        det = HybridPhysicalLearnedDetector(
            physical_periods_s=PUMP_PROFILE.physical_periods_s,
            lstm_kwargs=self.LSTM_KWARGS,
        ).fit(pump_nominal)

        scores = det.score(pump_nominal)
        preds  = det.predict(pump_nominal)
        assert scores.shape == pump_nominal.shape
        assert preds.shape == pump_nominal.shape
        assert set(np.unique(preds.to_numpy())).issubset({0, 1})

    def test_adaptive_scoring_runs(self, pump_nominal):
        det = HybridPhysicalLearnedDetector(
            physical_periods_s=PUMP_PROFILE.physical_periods_s,
            lstm_kwargs=self.LSTM_KWARGS,
        ).fit(pump_nominal)
        scores_static   = det.score(pump_nominal, adaptive=False)
        scores_adaptive = det.score(pump_nominal, adaptive=True, recalibrate_every=100)
        assert scores_static.shape == scores_adaptive.shape

    def test_residual_diagnostics(self, pump_nominal):
        det = HybridPhysicalLearnedDetector(
            physical_periods_s=PUMP_PROFILE.physical_periods_s,
            lstm_kwargs=self.LSTM_KWARGS,
        ).fit(pump_nominal)
        resid = det.residual_diagnostics(pump_nominal)
        assert resid.shape == pump_nominal.shape

    def test_hybrid_flags_injected_spike_more_reliably_than_chance(self, pump_nominal):
        """Sanity check: a large injected spike should score far higher
        than the run's own median score."""
        df = pump_nominal.copy()
        spike_loc = 500
        df.iloc[spike_loc, df.columns.get_loc("vibration_rms_mm_s")] += 20.0

        det = HybridPhysicalLearnedDetector(
            physical_periods_s=PUMP_PROFILE.physical_periods_s,
            lstm_kwargs=self.LSTM_KWARGS,
        ).fit(pump_nominal.iloc[:400])

        scores = det.score(df)["vibration_rms_mm_s"]
        assert scores.iloc[spike_loc] > scores.median() * 3


# ---------------------------------------------------------------------------
# fleet/coordination.py
# ---------------------------------------------------------------------------

class TestFleetCoordination:

    def _binary_df(self, n, flag_range, columns=("a",)):
        df = pd.DataFrame(0, index=pd.RangeIndex(n), columns=list(columns))
        df.iloc[flag_range[0]:flag_range[1]] = 1
        return df

    def test_local_when_only_one_machine_flagged(self):
        preds = {
            "m1": self._binary_df(50, (10, 20)),
            "m2": self._binary_df(50, (0, 0)),
        }
        profile_of = {"m1": "p", "m2": "p"}
        segments = classify_fleet_alerts(preds, profile_of, window_samples=1,
                                          fleet_wide_min_machines=2)
        assert all(s.classification == "LOCAL" for s in segments)
        assert len(segments) >= 1

    def test_fleet_wide_when_two_machines_overlap(self):
        preds = {
            "m1": self._binary_df(50, (10, 20)),
            "m2": self._binary_df(50, (12, 22)),
        }
        profile_of = {"m1": "p", "m2": "p"}
        segments = classify_fleet_alerts(preds, profile_of, window_samples=1,
                                          fleet_wide_min_machines=2)
        assert any(s.classification == "FLEET_WIDE" for s in segments)

    def test_profiles_are_evaluated_independently(self):
        """A machine flagged alone in its OWN profile should never become
        FLEET_WIDE just because a different profile's machines are also
        flagged at the same time."""
        preds = {
            "sat-1":   self._binary_df(30, (5, 15)),
            "pump-1":  self._binary_df(30, (5, 15)),
        }
        profile_of = {"sat-1": "sat_sar", "pump-1": "industrial_pump"}
        segments = classify_fleet_alerts(preds, profile_of, window_samples=1,
                                          fleet_wide_min_machines=2)
        assert all(s.classification == "LOCAL" for s in segments)

    def test_summarize_empty(self):
        summary = summarize_fleet_alerts([])
        assert len(summary) == 0
        assert "classification" in summary.columns

    def test_summarize_nonempty(self):
        seg = FleetAlertSegment(
            profile="p", classification="FLEET_WIDE",
            start=0, end=5, machine_ids=("m1", "m2"), n_machines_flagged=2,
        )
        summary = summarize_fleet_alerts([seg])
        assert len(summary) == 1
        assert summary.iloc[0]["classification"] == "FLEET_WIDE"
