"""
Synthetic satellite telemetry data generator.

Simulates realistic multi-channel telemetry for a small SAR satellite,
including nominal operating patterns and injected anomalies of known types.
Channels are loosely inspired by real satellite subsystem monitoring
(power, thermal, attitude, onboard computer).

Anomaly types injected:
  - point:    single-sample spike
  - drift:    gradual deviation from nominal
  - flatline: sensor freeze (constant output)
  - pattern:  periodic oscillation breakdown
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
import argparse
import os


# ---------------------------------------------------------------------------
# Channel definitions
# ---------------------------------------------------------------------------

@dataclass
class ChannelSpec:
    name: str
    unit: str
    nominal_mean: float
    nominal_std: float
    # Optional sinusoidal component (orbital period ~96 min → use seconds)
    sine_amplitude: float = 0.0
    sine_period_s: float = 5760.0   # 96 min in seconds
    sine_phase_rad: float = 0.0
    clip_min: Optional[float] = None
    clip_max: Optional[float] = None


CHANNELS: list[ChannelSpec] = [
    # Power subsystem
    ChannelSpec("bus_voltage_V",      "V",   28.0,  0.05, sine_amplitude=0.3,  sine_period_s=5760),
    ChannelSpec("solar_current_A",    "A",   4.2,   0.08, sine_amplitude=1.8,  sine_period_s=5760, sine_phase_rad=0.3),
    ChannelSpec("battery_soc_pct",    "%",   78.0,  0.4,  sine_amplitude=5.0,  sine_period_s=5760, sine_phase_rad=1.0,
                clip_min=0.0, clip_max=100.0),
    # Thermal subsystem
    ChannelSpec("obc_temp_C",         "°C",  32.0,  0.6,  sine_amplitude=4.0,  sine_period_s=5760, sine_phase_rad=0.8),
    ChannelSpec("battery_temp_C",     "°C",  18.0,  0.3,  sine_amplitude=2.5,  sine_period_s=5760, sine_phase_rad=1.2),
    ChannelSpec("sar_antenna_temp_C", "°C",  45.0,  1.2,  sine_amplitude=8.0,  sine_period_s=5760, sine_phase_rad=0.5),
    # ADCS / attitude
    ChannelSpec("gyro_x_dps",         "°/s", 0.0,   0.002),
    ChannelSpec("gyro_y_dps",         "°/s", 0.0,   0.002),
    ChannelSpec("gyro_z_dps",         "°/s", 0.0,   0.002),
    ChannelSpec("reaction_wheel_rpm", "rpm", 1500.0, 15.0, sine_amplitude=50.0, sine_period_s=5760),
    # OBC / comms
    ChannelSpec("cpu_load_pct",       "%",   42.0,  3.0,  clip_min=0.0, clip_max=100.0),
    ChannelSpec("downlink_snr_dB",    "dB",  12.5,  0.8,  sine_amplitude=3.0,  sine_period_s=5760, sine_phase_rad=2.1),
]


# ---------------------------------------------------------------------------
# Anomaly injection helpers
# ---------------------------------------------------------------------------

@dataclass
class AnomalyEvent:
    channel: str
    kind: str          # point | drift | flatline | pattern_break
    start_idx: int
    duration: int      # samples
    magnitude: float   # interpretation depends on kind


def inject_anomalies(
    df: pd.DataFrame,
    specs: list[ChannelSpec],
    rng: np.random.Generator,
    anomaly_fraction: float = 0.02,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inject anomalies into a copy of df.
    Returns (df_anomalous, labels_df) where labels_df has one row per
    anomalous sample with columns [timestamp, channel, anomaly_type].
    """
    n = len(df)
    df_out = df.copy()
    label_records = []

    spec_map = {s.name: s for s in specs}
    n_events = max(1, int(n * anomaly_fraction / 20))  # rough event count

    for _ in range(n_events):
        ch_spec = rng.choice(specs)
        ch = ch_spec.name
        kind = rng.choice(["point", "drift", "flatline", "pattern_break"],
                          p=[0.35, 0.30, 0.20, 0.15])

        start = int(rng.integers(50, n - 100))

        if kind == "point":
            duration = 1
            mag = rng.choice([-1, 1]) * rng.uniform(5, 10) * ch_spec.nominal_std
            df_out.at[df_out.index[start], ch] += mag
            label_records.append({
                "timestamp": df_out.index[start],
                "channel": ch, "anomaly_type": "point"
            })

        elif kind == "drift":
            duration = int(rng.integers(20, 80))
            end = min(start + duration, n)
            mag = rng.choice([-1, 1]) * rng.uniform(3, 8) * ch_spec.nominal_std
            ramp = np.linspace(0, mag, end - start)
            df_out.iloc[start:end, df_out.columns.get_loc(ch)] += ramp
            for i in range(start, end):
                label_records.append({
                    "timestamp": df_out.index[i],
                    "channel": ch, "anomaly_type": "drift"
                })

        elif kind == "flatline":
            duration = int(rng.integers(10, 40))
            end = min(start + duration, n)
            frozen_val = float(df_out.iloc[start][ch])
            df_out.iloc[start:end, df_out.columns.get_loc(ch)] = frozen_val
            for i in range(start, end):
                label_records.append({
                    "timestamp": df_out.index[i],
                    "channel": ch, "anomaly_type": "flatline"
                })

        elif kind == "pattern_break":
            duration = int(rng.integers(15, 50))
            end = min(start + duration, n)
            noise_boost = rng.uniform(8, 15) * ch_spec.nominal_std
            df_out.iloc[start:end, df_out.columns.get_loc(ch)] += \
                rng.normal(0, noise_boost, end - start)
            for i in range(start, end):
                label_records.append({
                    "timestamp": df_out.index[i],
                    "channel": ch, "anomaly_type": "pattern_break"
                })

        # Clip if needed
        if ch_spec.clip_min is not None:
            df_out[ch] = df_out[ch].clip(lower=ch_spec.clip_min)
        if ch_spec.clip_max is not None:
            df_out[ch] = df_out[ch].clip(upper=ch_spec.clip_max)

    labels_df = pd.DataFrame(label_records).drop_duplicates(
        subset=["timestamp", "channel"]
    ) if label_records else pd.DataFrame(
        columns=["timestamp", "channel", "anomaly_type"]
    )
    return df_out, labels_df


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_nominal(
    n_samples: int,
    sample_interval_s: int,
    specs: list[ChannelSpec],
    rng: np.random.Generator,
    start_time: str = "2024-01-01 00:00:00",
) -> pd.DataFrame:
    """Generate nominal (anomaly-free) telemetry DataFrame."""
    timestamps = pd.date_range(
        start=start_time,
        periods=n_samples,
        freq=f"{sample_interval_s}s",
    )
    t = np.arange(n_samples) * sample_interval_s  # seconds from epoch

    data = {}
    for spec in specs:
        signal = spec.nominal_mean + rng.normal(0, spec.nominal_std, n_samples)
        if spec.sine_amplitude > 0:
            signal += spec.sine_amplitude * np.sin(
                2 * np.pi * t / spec.sine_period_s + spec.sine_phase_rad
            )
        if spec.clip_min is not None:
            signal = np.clip(signal, spec.clip_min, None)
        if spec.clip_max is not None:
            signal = np.clip(signal, None, spec.clip_max)
        data[spec.name] = signal

    return pd.DataFrame(data, index=timestamps)


def generate_dataset(
    n_samples: int = 8640,       # 1 day at 10 s cadence
    sample_interval_s: int = 10,
    seed: int = 42,
    anomaly_fraction: float = 0.02,
    output_dir: str = "data/raw",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate nominal + anomalous telemetry and ground-truth labels.
    Saves three CSV files to output_dir and returns the DataFrames.
    """
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    nominal_df = generate_nominal(n_samples, sample_interval_s, CHANNELS, rng)
    anomalous_df, labels_df = inject_anomalies(
        nominal_df, CHANNELS, rng, anomaly_fraction
    )

    nominal_path   = os.path.join(output_dir, "telemetry_nominal.csv")
    anomalous_path = os.path.join(output_dir, "telemetry_anomalous.csv")
    labels_path    = os.path.join(output_dir, "anomaly_labels.csv")

    nominal_df.index.name   = "timestamp"
    anomalous_df.index.name = "timestamp"

    nominal_df.to_csv(nominal_path)
    anomalous_df.to_csv(anomalous_path)
    labels_df.to_csv(labels_path, index=False)

    print(f"[generate] {n_samples} samples × {len(CHANNELS)} channels")
    print(f"[generate] Anomalous samples: {len(labels_df)} "
          f"across {labels_df['channel'].nunique() if len(labels_df) else 0} channels")
    print(f"[generate] Saved to {output_dir}/")

    return nominal_df, anomalous_df, labels_df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic satellite telemetry")
    parser.add_argument("--n_samples",     type=int,   default=8640)
    parser.add_argument("--interval_s",    type=int,   default=10)
    parser.add_argument("--seed",          type=int,   default=42)
    parser.add_argument("--anomaly_frac",  type=float, default=0.02)
    parser.add_argument("--output_dir",    type=str,   default="data/raw")
    args = parser.parse_args()

    generate_dataset(
        n_samples=args.n_samples,
        sample_interval_s=args.interval_s,
        seed=args.seed,
        anomaly_fraction=args.anomaly_frac,
        output_dir=args.output_dir,
    )
