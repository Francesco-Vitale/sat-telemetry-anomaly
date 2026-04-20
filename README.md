# Satellite Telemetry Anomaly Detection

[![CI](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end anomaly detection pipeline for satellite telemetry data.
Built as a research and learning project exploring time-series anomaly
detection techniques in the context of Earth Observation satellite operations.

---

## Motivation

Modern SAR satellite constellations like ICEYE's generate continuous streams
of telemetry across dozens of subsystem channels — power, thermal, ADCS,
onboard computer, communications — at cadences of seconds to minutes.
Detecting anomalies in these streams early enables faster root-cause analysis,
reduces operator workload, and ultimately protects mission continuity.

This project explores the full anomaly detection pipeline from realistic data
simulation through statistical baselines to ML-based detection (Week 3+),
with a focus on production-relevant practices: containerization, reproducible
evaluation, and clean software engineering.

---

## Project Structure

```
sat-telemetry-anomaly/
│
├── src/
│   ├── ingestion/
│   │   ├── generate_telemetry.py   # Synthetic SAR satellite telemetry generator
│   │   └── loader.py               # Data loading, preprocessing, feature engineering
│   ├── detection/
│   │   └── statistical.py          # Z-Score, CUSUM, Rolling IQR detectors + ensemble
│   ├── evaluation/
│   │   └── metrics.py              # Per-channel P/R/F1, point-adjust, PR-AUC
│   └── utils/
│
├── tests/
│   └── test_baseline.py            # 27 unit tests (pytest)
│
├── data/
│   ├── raw/                        # Generated CSVs (gitignored)
│   └── processed/
│
├── reports/                        # Output plots and result tables
├── notebooks/                      # Exploratory analysis (coming Week 3)
│
├── run_baseline.py                 # Main pipeline entry point (Week 2)
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

---

## Telemetry Simulation

The generator (`src/ingestion/generate_telemetry.py`) produces realistic
multi-channel telemetry for a small SAR satellite with 12 channels across
four subsystems:

| Subsystem | Channels |
|---|---|
| Power | Bus voltage, solar current, battery SoC |
| Thermal | OBC temperature, battery temperature, SAR antenna temperature |
| ADCS | Gyroscope X/Y/Z (°/s), reaction wheel RPM |
| OBC / Comms | CPU load, downlink SNR |

Each channel is modeled as:

```
x[t] = nominal_mean + N(0, σ) + A · sin(2π t / T_orbit + φ)
```

where the sinusoidal component captures the ~96-minute orbital period visible
in power and thermal channels. Four anomaly types are injected at random:

- **Point spike** — single-sample deviation of 5–10σ
- **Drift** — gradual ramp over 20–80 samples
- **Flatline** — sensor freeze (constant output) for 10–40 samples
- **Pattern break** — variance explosion for 15–50 samples

---

## Baseline Detectors (Week 2)

Three statistical detectors are implemented with a shared `fit / score / predict` interface:

### 1. Z-Score Detector
Flags samples where `|x - μ| / σ > threshold`. Fitted on a clean nominal
training window. Fast, interpretable, sensitive to point spikes.

### 2. CUSUM (Cumulative Sum Control Chart)
Implements the two-sided tabular CUSUM (Page, 1954):

```
S+[t] = max(0, S+[t-1] + (x[t] - μ)/σ - k)
S-[t] = max(0, S-[t-1] - (x[t] - μ)/σ - k)
score[t] = max(S+[t], S-[t])
```

Detects sustained mean shifts (drifts) that z-score misses. Standard
choice for process control in aerospace and industrial systems.

### 3. Rolling IQR Detector
At each timestep, computes Tukey fences `[Q1 - k·IQR, Q3 + k·IQR]` over
a look-back window. Robust to non-Gaussian distributions. Score = number
of IQR-widths outside the fence.

### Ensemble
Majority vote across the three detectors. A sample is flagged if at least
2 out of 3 detectors agree.

---

## Evaluation Protocol

Two evaluation modes are used:

**Standard**: direct sample-wise comparison of predictions to ground-truth labels.

**Point-adjusted** (PA): if any predicted anomaly overlaps a true anomaly segment,
the entire segment is credited as detected. This is the standard protocol in
time-series anomaly detection literature (Xu et al., 2018) and is more
meaningful operationally — an operator who catches the *start* of a fault
has effectively detected it.

Metrics reported: per-channel precision / recall / F1, macro and micro averages,
PR-AUC (score-based, threshold-free).

---

## Quickstart

### Local

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/sat-telemetry-anomaly.git
cd sat-telemetry-anomaly
pip install -r requirements.txt

# Generate data, run detectors, save plots
python run_baseline.py --regenerate --plot

# Run tests
pytest tests/ -v
```

### Docker

```bash
docker build -t sat-anomaly .
docker run --rm -v $(pwd)/reports:/app/reports sat-anomaly
```

---

## Sample Results (Week 2 — Statistical Baselines)

| Detector | Micro F1 | Macro F1 | PA Micro F1 | Mean PR-AUC |
|---|---|---|---|---|
| Z-Score (σ=3.0) | 0.066 | 0.080 | 0.564 | 0.214 |
| Z-Score (σ=2.5) | 0.107 | 0.220 | 0.332 | 0.214 |
| CUSUM (h=4) | 0.008 | 0.032 | 0.008 | 0.012 |
| Rolling IQR (k=1.5) | 0.029 | 0.085 | 0.141 | 0.030 |
| Ensemble (2/3 vote) | 0.050 | 0.118 | 0.167 | — |

The low raw F1 scores at standard thresholds are expected for statistical
baselines on noisy telemetry — the point-adjusted F1 (PA) is the more
operationally relevant metric and is substantially higher. The ML-based
detectors (Week 3) are expected to improve significantly on all metrics.

---

## Roadmap

- [x] **Week 2**: Synthetic data generator, statistical baselines, evaluation framework, CI
- [ ] **Week 3**: Isolation Forest, LSTM Autoencoder, MLOps pipeline
- [ ] **Week 4**: Multi-satellite fleet coordination, dashboard, final write-up

---

## References

- Page, E.S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.
- Xu, H. et al. (2018). Unsupervised Anomaly Detection via Variational Auto-Encoder. *WWW 2018*.
- Kim, S. et al. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. *AAAI 2022*.
- NASA SMAP/MSL Anomaly Detection Dataset: https://github.com/khundman/telemanom
- ESA Anomaly Detection Benchmark: https://github.com/ESA-PhiLab/ESA-ADB

---

## License

MIT
