"""
Heterogeneous fleet telemetry simulation.

Generalizes the original single-satellite generator in
`generate_telemetry.py` (kept intact and still used by the Week 2/3
pipeline) to a small fleet of DIFFERENT machine types, each with its own
nominal operating signature. This is the data backbone for the "fault
prediction and reliable autonomy" extension:

  - distribution shift across machines  -> heterogeneous MachineProfiles
    below produce genuinely different nominal signal shapes, and
    `inject_distribution_shift` simulates one machine's operating regime
    changing mid-run.
  - combining structured knowledge with learned components -> each profile
    carries a `physical_periods_s` prior (see `physical_baseline.py`,
    which explains why "structured" rather than uniformly "physical" is
    the accurate term here) describing what is *known* about the
    channel's nominal structure, versus what has to be learned residually.

Three profiles, chosen to be visibly heterogeneous rather than three
re-skins of the same sine wave:

  1. sat_sar          Smooth ~96 min orbital sinusoid (reuses the
                       channel set from the original repo almost as-is).
                       The orbital period is a genuine physical quantity.
  2. ground_rover      Square-wave-like move/idle duty cycle, approximated
                       via a short Fourier series of odd harmonics — the
                       textbook square-wave expansion. The duty cycle is
                       an operational/scheduling fact, not physics.
  3. industrial_pump   No periodicity at all: a near-constant operating
                       point. This is the profile used for the
                       distribution-shift demo, because "no known
                       periodicity" is exactly the case where the
                       structured baseline degenerates into a plain
                       statistical control-limit / moving-baseline model
                       — no physical content at all.

Anomaly injection reuses the point/drift/flatline/pattern_break event
types from `generate_telemetry.py`, but takes an explicit `n_events`
count rather than the original's `n * anomaly_fraction / 20` heuristic.
That heuristic produced ~8 anomaly events for an entire 8640-sample,
12-channel run — after a 60/15/25 train/val/test split, most channels
ended up with zero anomalies in validation, which (combined with the
ThresholdTuner bug fixed in `utils/mlops.py`) is the main reason v1's
F1 scores were unusable. See README "Diagnosing v1" for the full story.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ingestion.generate_telemetry import ChannelSpec, inject_anomalies


# ---------------------------------------------------------------------------
# Machine profile definition
# ---------------------------------------------------------------------------

@dataclass
class MachineProfile:
    name: str                              # short id, e.g. "sat_sar"
    display_name: str                      # human-readable, e.g. "SAR Satellite"
    channels: list[ChannelSpec]
    # Known periods (seconds) per channel, used by the structured baseline
    # model (see physical_baseline.py — genuinely physical for the
    # satellite's orbit, operational/statistical for the other two). An
    # empty list means "no known periodicity" -> the baseline falls back
    # to a constant / control-limit model.
    physical_periods_s: dict[str, list[float]] = field(default_factory=dict)
    sample_interval_s: int = 10
    # Duty-cycle machines (e.g. the rover) alternate between named
    # operating states on a fixed cycle; static machines have none.
    duty_cycle_s: Optional[float] = None


# ---------------------------------------------------------------------------
# Profile 1 — SAR satellite (smooth orbital sinusoid)
# ---------------------------------------------------------------------------

_ORBIT_S = 5760.0  # ~96 minutes

SAT_SAR_CHANNELS = [
    ChannelSpec("bus_voltage_V",      "V",   28.0,  0.05, sine_amplitude=0.3,  sine_period_s=_ORBIT_S),
    ChannelSpec("solar_current_A",    "A",   4.2,   0.08, sine_amplitude=1.8,  sine_period_s=_ORBIT_S, sine_phase_rad=0.3),
    ChannelSpec("battery_soc_pct",    "%",   78.0,  0.4,  sine_amplitude=5.0,  sine_period_s=_ORBIT_S, sine_phase_rad=1.0,
                clip_min=0.0, clip_max=100.0),
    ChannelSpec("obc_temp_C",         "°C",  32.0,  0.6,  sine_amplitude=4.0,  sine_period_s=_ORBIT_S, sine_phase_rad=0.8),
    ChannelSpec("reaction_wheel_rpm", "rpm", 1500.0, 15.0, sine_amplitude=50.0, sine_period_s=_ORBIT_S),
    ChannelSpec("downlink_snr_dB",    "dB",  12.5,  0.8,  sine_amplitude=3.0,  sine_period_s=_ORBIT_S, sine_phase_rad=2.1),
]

SAT_SAR_PROFILE = MachineProfile(
    name="sat_sar",
    display_name="SAR Satellite",
    channels=SAT_SAR_CHANNELS,
    physical_periods_s={ch.name: [_ORBIT_S] for ch in SAT_SAR_CHANNELS},
    sample_interval_s=10,
)


# ---------------------------------------------------------------------------
# Profile 2 — ground rover (square-wave move/idle duty cycle)
# ---------------------------------------------------------------------------

_ROVER_DUTY_S = 600.0  # 10 min move/idle cycle

ROVER_CHANNELS = [
    ChannelSpec("drive_current_A",   "A",   2.0,  0.15),   # duty-cycle driven, see generator
    ChannelSpec("battery_voltage_V", "V",  24.5,  0.10),   # sags while driving
    ChannelSpec("wheel_rpm",         "rpm", 90.0, 3.0),    # duty-cycle driven
    ChannelSpec("cpu_temp_C",        "°C", 38.0,  0.8),    # lags the duty cycle (thermal inertia)
    ChannelSpec("imu_gyro_z_dps",    "°/s", 0.0,  0.05),   # near-zero, spikes are anomalies only
]

ROVER_PROFILE = MachineProfile(
    name="ground_rover",
    display_name="Ground Rover",
    channels=ROVER_CHANNELS,
    # Operational, not physical, prior: a duty cycle at period T is a
    # square wave, whose Fourier series is the fundamental plus odd
    # harmonics (T/3, T/5, ...) with decaying amplitude. Giving the
    # structured baseline those three harmonics lets a least-squares fit
    # recover a reasonable approximation of the square wave without ever
    # telling it "this is a square wave" — it only gets the periods, same
    # mechanism as the satellite's single (genuinely physical) sinusoid.
    physical_periods_s={
        "drive_current_A":   [_ROVER_DUTY_S, _ROVER_DUTY_S / 3, _ROVER_DUTY_S / 5],
        "battery_voltage_V": [_ROVER_DUTY_S, _ROVER_DUTY_S / 3],
        "wheel_rpm":         [_ROVER_DUTY_S, _ROVER_DUTY_S / 3, _ROVER_DUTY_S / 5],
        "cpu_temp_C":        [_ROVER_DUTY_S],
        "imu_gyro_z_dps":    [],
    },
    sample_interval_s=10,
    duty_cycle_s=_ROVER_DUTY_S,
)


# ---------------------------------------------------------------------------
# Profile 3 — industrial pump (near-static, control-limit machine)
# ---------------------------------------------------------------------------

PUMP_CHANNELS = [
    ChannelSpec("vibration_rms_mm_s", "mm/s", 1.8,  0.05),
    ChannelSpec("motor_current_A",    "A",   12.0,  0.20),
    ChannelSpec("bearing_temp_C",     "°C",  46.0,  0.30),
    ChannelSpec("flow_rate_Lmin",     "L/min", 240.0, 3.0),
]

PUMP_PROFILE = MachineProfile(
    name="industrial_pump",
    display_name="Industrial Pump",
    channels=PUMP_CHANNELS,
    # No known periodicity: this is deliberately the profile where the
    # structured baseline has nothing to work with beyond "hold the
    # current operating point". It degenerates into a plain statistical
    # control-limit / moving-baseline model — no physical content at all —
    # which is exactly the fallback the project brief calls for when a
    # physics simulation would be a rabbit hole.
    physical_periods_s={ch.name: [] for ch in PUMP_CHANNELS},
    sample_interval_s=10,
)


FLEET_PROFILES: dict[str, MachineProfile] = {
    p.name: p for p in [SAT_SAR_PROFILE, ROVER_PROFILE, PUMP_PROFILE]
}


# ---------------------------------------------------------------------------
# Nominal signal generation
# ---------------------------------------------------------------------------

def _generate_smooth_channel(spec: ChannelSpec, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    signal = spec.nominal_mean + rng.normal(0, spec.nominal_std, len(t))
    if spec.sine_amplitude > 0:
        signal += spec.sine_amplitude * np.sin(
            2 * np.pi * t / spec.sine_period_s + spec.sine_phase_rad
        )
    return signal


def _generate_rover_nominal(
    profile: MachineProfile, n_samples: int, sample_interval_s: int, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Rover channels alternate between IDLE and DRIVE states on
    `duty_cycle_s`, rather than following a smooth sinusoid. This is the
    "heterogeneous nominal signature" the brief asks for: a square-wave
    duty cycle looks nothing like the satellite's orbital sine wave or the
    pump's flat baseline, even though all three are simulated with the
    same ChannelSpec machinery.
    """
    t = np.arange(n_samples) * sample_interval_s
    cycle_pos = (t % profile.duty_cycle_s) / profile.duty_cycle_s
    driving = cycle_pos < 0.5   # first half of each cycle = driving

    data = {}
    for spec in profile.channels:
        base = spec.nominal_mean + rng.normal(0, spec.nominal_std, n_samples)
        if spec.name == "drive_current_A":
            base = np.where(driving, spec.nominal_mean * 1.9, spec.nominal_mean * 0.25) \
                   + rng.normal(0, spec.nominal_std, n_samples)
        elif spec.name == "wheel_rpm":
            base = np.where(driving, spec.nominal_mean * 1.8, 0.0) \
                   + rng.normal(0, spec.nominal_std, n_samples)
        elif spec.name == "battery_voltage_V":
            base = spec.nominal_mean - np.where(driving, 0.6, 0.0) \
                   + rng.normal(0, spec.nominal_std, n_samples)
        elif spec.name == "cpu_temp_C":
            # Thermal inertia: exponential smoothing of the duty cycle
            # rather than an instant step (a real CPU doesn't jump temp).
            target = spec.nominal_mean + np.where(driving, 6.0, 0.0)
            base = np.empty(n_samples)
            base[0] = target[0]
            alpha = 1 - np.exp(-sample_interval_s / 120.0)  # ~2 min thermal tau
            for i in range(1, n_samples):
                base[i] = base[i - 1] + alpha * (target[i] - base[i - 1])
            base += rng.normal(0, spec.nominal_std, n_samples)
        elif spec.name == "imu_gyro_z_dps":
            base = rng.normal(0, spec.nominal_std, n_samples)
        data[spec.name] = base

    return t, data


def _generate_pump_nominal(
    profile: MachineProfile, n_samples: int, sample_interval_s: int, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    """Flat operating point + noise, no periodicity."""
    t = np.arange(n_samples) * sample_interval_s
    data = {}
    for spec in profile.channels:
        data[spec.name] = spec.nominal_mean + rng.normal(0, spec.nominal_std, n_samples)
    return t, data


def generate_machine_nominal(
    profile: MachineProfile,
    n_samples: int,
    rng: np.random.Generator,
    start_time: str = "2024-01-01 00:00:00",
) -> pd.DataFrame:
    """Generate nominal (anomaly-free) telemetry for one machine of a given profile."""
    timestamps = pd.date_range(start=start_time, periods=n_samples, freq=f"{profile.sample_interval_s}s")

    if profile.name == "sat_sar":
        t = np.arange(n_samples) * profile.sample_interval_s
        data = {spec.name: _generate_smooth_channel(spec, t, rng) for spec in profile.channels}
    elif profile.name == "ground_rover":
        t, data = _generate_rover_nominal(profile, n_samples, profile.sample_interval_s, rng)
    elif profile.name == "industrial_pump":
        t, data = _generate_pump_nominal(profile, n_samples, profile.sample_interval_s, rng)
    else:
        raise ValueError(f"Unknown profile: {profile.name}")

    df = pd.DataFrame(data, index=timestamps)
    for spec in profile.channels:
        if spec.clip_min is not None:
            df[spec.name] = df[spec.name].clip(lower=spec.clip_min)
        if spec.clip_max is not None:
            df[spec.name] = df[spec.name].clip(upper=spec.clip_max)
    return df


# ---------------------------------------------------------------------------
# Distribution shift injection
# ---------------------------------------------------------------------------

@dataclass
class ShiftEvent:
    channel: str
    shift_idx: int
    transition_samples: int
    delta: float           # additive change to the operating point


def inject_distribution_shift(
    df: pd.DataFrame,
    events: list[ShiftEvent],
) -> pd.DataFrame:
    """
    Simulate one or more machine channels' nominal operating point
    changing mid-run (e.g. a maintenance event, a load-profile change).
    This is NOT an anomaly injection: after the transition, the new level
    is the machine's new (still healthy) normal — the whole point of the
    demo is to see whether a detector treats the *transition* as a fault
    and then correctly stops alarming once things settle, rather than
    alarming forever because its notion of "normal" is now stale.
    """
    df_out = df.copy()
    n = len(df_out)
    for ev in events:
        end = min(ev.shift_idx + ev.transition_samples, n)
        ramp = np.linspace(0, ev.delta, max(end - ev.shift_idx, 1))
        df_out.iloc[ev.shift_idx:end, df_out.columns.get_loc(ev.channel)] += ramp
        if end < n:
            df_out.iloc[end:, df_out.columns.get_loc(ev.channel)] += ev.delta
    return df_out


# ---------------------------------------------------------------------------
# Anomaly injection (explicit event count — fixes the v1 density bug)
# ---------------------------------------------------------------------------

def inject_fleet_anomalies(
    df: pd.DataFrame,
    specs: list[ChannelSpec],
    rng: np.random.Generator,
    n_events: int,
    min_gap_from_edges: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Thin wrapper around `generate_telemetry.inject_anomalies` that takes an
    explicit event COUNT instead of the original's fragile
    `n * anomaly_fraction / 20` density heuristic. Callers pick `n_events`
    directly so every channel is virtually guaranteed at least one
    anomaly in each of the train/val/test splits — see README for why
    that matters.
    """
    # `inject_anomalies` derives its own event count from
    # `anomaly_fraction`; we back-solve an anomaly_fraction that reproduces
    # the requested n_events through that same formula, keeping this a
    # thin wrapper rather than a fork of the injection logic itself.
    n = len(df)
    equivalent_fraction = max(n_events, 1) * 20 / max(n, 1)
    return inject_anomalies(df, specs, rng, anomaly_fraction=equivalent_fraction)


# ---------------------------------------------------------------------------
# Fleet builder
# ---------------------------------------------------------------------------

def build_fleet(
    profiles: Optional[list[str]] = None,
    n_units_per_profile: int = 2,
    n_samples: int = 4320,          # 12 h at 10 s cadence
    seed: int = 42,
    n_anomaly_events_per_machine: int = 18,
    output_dir: str = "data/fleet",
) -> dict[str, dict]:
    """
    Generate telemetry for a small heterogeneous fleet.

    Returns a dict keyed by machine_id -> {
        "profile": profile name,
        "nominal": DataFrame,      # clean, for fitting detectors
        "anomalous": DataFrame,    # with injected anomalies
        "labels": DataFrame,       # long-format ground truth
    }
    """
    profiles = profiles or list(FLEET_PROFILES.keys())
    os.makedirs(output_dir, exist_ok=True)
    fleet = {}

    for p_idx, profile_name in enumerate(profiles):
        profile = FLEET_PROFILES[profile_name]
        for unit in range(1, n_units_per_profile + 1):
            machine_id = f"{profile_name}-{unit}"
            # Distinct but reproducible seed per machine.
            machine_seed = seed + p_idx * 1000 + unit
            rng = np.random.default_rng(machine_seed)

            nominal_df = generate_machine_nominal(profile, n_samples, rng)
            anomalous_df, labels_df = inject_fleet_anomalies(
                nominal_df, profile.channels, rng, n_events=n_anomaly_events_per_machine,
            )

            nominal_path   = os.path.join(output_dir, f"{machine_id}_nominal.csv")
            anomalous_path = os.path.join(output_dir, f"{machine_id}_anomalous.csv")
            labels_path    = os.path.join(output_dir, f"{machine_id}_labels.csv")
            nominal_df.index.name   = "timestamp"
            anomalous_df.index.name = "timestamp"
            nominal_df.to_csv(nominal_path)
            anomalous_df.to_csv(anomalous_path)
            labels_df.to_csv(labels_path, index=False)

            fleet[machine_id] = {
                "profile":   profile_name,
                "nominal":   nominal_df,
                "anomalous": anomalous_df,
                "labels":    labels_df,
            }
            print(f"[fleet] {machine_id:20s} ({profile.display_name}) "
                  f"{n_samples} samples x {len(profile.channels)} channels, "
                  f"{len(labels_df)} anomalous samples")

    return fleet


def build_shift_scenario(
    profile_name: str = "industrial_pump",
    channel: str = "flow_rate_Lmin",
    n_samples: int = 6000,
    shift_fraction: float = 0.5,
    transition_minutes: float = 15.0,
    delta_sigma: float = 12.0,
    seed: int = 7,
    n_anomaly_events: int = 14,
    output_dir: str = "data/shift",
) -> dict:
    """
    Build the single-machine, single-channel distribution-shift demo
    dataset: a machine running nominally, then undergoing a mid-run
    operating-point change (e.g. the pump ramped up to serve higher
    demand), followed by more nominal operation with occasional faults
    injected both before and after the shift.

    Returns a dict with the anomalous/labeled DataFrame plus shift metadata.
    """
    profile = FLEET_PROFILES[profile_name]
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    nominal_df = generate_machine_nominal(profile, n_samples, rng)

    shift_idx = int(n_samples * shift_fraction)
    transition_samples = int(transition_minutes * 60 / profile.sample_interval_s)
    ch_spec = next(s for s in profile.channels if s.name == channel)
    delta = delta_sigma * ch_spec.nominal_std

    shifted_df = inject_distribution_shift(
        nominal_df,
        [ShiftEvent(channel=channel, shift_idx=shift_idx,
                     transition_samples=transition_samples, delta=delta)],
    )

    anomalous_df, labels_df = inject_fleet_anomalies(
        shifted_df, profile.channels, rng, n_events=n_anomaly_events,
    )

    anomalous_df.index.name = "timestamp"
    anomalous_df.to_csv(os.path.join(output_dir, "shift_demo_anomalous.csv"))
    labels_df.to_csv(os.path.join(output_dir, "shift_demo_labels.csv"), index=False)

    print(f"[shift] {profile.display_name} — shift at sample {shift_idx} "
          f"({channel} += {delta:.2f} over {transition_samples} samples), "
          f"{len(labels_df)} anomalous samples total")

    return {
        "profile": profile,
        "clean_shifted_df": shifted_df,   # shift only, no anomalies (for a clean before/after view)
        "anomalous_df": anomalous_df,
        "labels_df": labels_df,
        "shift_idx": shift_idx,
        "shift_channel": channel,
        "transition_samples": transition_samples,
    }
