# Satellite Telemetry Anomaly Detection

[![CI](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end anomaly detection pipeline for satellite telemetry data, progressing from
statistical baselines to deep learning with a full MLOps layer: model registry, experiment
tracking, threshold tuning, containerization, and CI.

Built as a learning and portfolio project, with design choices motivated by real satellite
operations contexts (SAR constellations, telemetry at 10 s cadence, multi-subsystem channels).

---

## Motivation

Modern SAR satellite constellations generate continuous streams of telemetry across dozens
of subsystem channels — power, thermal, ADCS, onboard computer, communications — at
cadences of seconds to minutes. Detecting anomalies early enables faster root-cause analysis,
reduces operator workload, and protects mission continuity.

This project explores the full anomaly detection pipeline:

- Realistic multi-channel telemetry simulation with injected anomalies of known types
- Statistical baselines (Z-Score, CUSUM, Rolling IQR)
- ML models (Isolation Forest — per-channel and multivariate; LSTM Autoencoder)
- Rigorous evaluation including point-adjusted F1 and PR-AUC
- MLOps: threshold tuning on a validation set, model registry, experiment tracker

---

## Project Structure

```
sat-telemetry-anomaly/
│
├── src/
│   ├── ingestion/
│   │   ├── generate_telemetry.py   # Synthetic SAR satellite telemetry generator
│   │   └── loader.py               # Loading, preprocessing, feature engineering
│   ├── detection/
│   │   ├── statistical.py          # Z-Score, CUSUM, Rolling IQR + ensemble
│   │   ├── isolation_forest.py     # Per-channel and multivariate Isolation Forest
│   │   └── lstm_autoencoder.py     # LSTM Autoencoder (PyTorch)
│   ├── evaluation/
│   │   └── metrics.py              # P/R/F1, point-adjust, PR-AUC
│   └── utils/
│       └── mlops.py                # Registry, tracker, threshold tuner, config
│
├── tests/
│   ├── test_baseline.py            # 27 tests — ingestion + statistical detectors
│   └── test_ml_pipeline.py         # 29 tests — IF, LSTM-AE, MLOps utilities
│
├── run_baseline.py                 # Week 2 entry point
├── run_ml_pipeline.py              # Week 3 entry point
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Telemetry Simulation

The generator produces realistic multi-channel telemetry for a small SAR satellite
with 12 channels across four subsystems:

| Subsystem | Channels |
|---|---|
| Power | Bus voltage, solar current, battery SoC |
| Thermal | OBC temp, battery temp, SAR antenna temp |
| ADCS | Gyroscope X/Y/Z (°/s), reaction wheel RPM |
| OBC / Comms | CPU load, downlink SNR |

Each channel is modelled as:
```
x[t] = nominal_mean + N(0, σ) + A · sin(2π t / T_orbit + φ)
```
The sinusoidal component captures the ~96-minute orbital period visible in power
and thermal channels. Four anomaly types are injected at random positions:

| Type | Description |
|---|---|
| **Point spike** | Single-sample deviation of 5–10σ |
| **Drift** | Gradual ramp over 20–80 samples |
| **Flatline** | Sensor freeze (constant output) for 10–40 samples |
| **Pattern break** | Variance explosion for 15–50 samples |

---

## Detectors

### Statistical Baselines (Week 2)

| Detector | Method | Best suited for |
|---|---|---|
| Z-Score | \|x − μ\| / σ > k | Point spikes |
| CUSUM | Cumulative sum control chart (Page, 1954) | Sustained drifts |
| Rolling IQR | Tukey fences over a look-back window | Non-Gaussian channels |

### ML Models (Week 3)

**Isolation Forest (per-channel)**  
One independent Isolation Forest per channel. Fast, interpretable,
no sequence modelling. Scores in (0, 1) via inverted average path length.

**Isolation Forest (multivariate)**  
Single Isolation Forest over all channels + rolling features (mean, std).
Captures inter-channel correlation anomalies invisible to per-channel methods.

**LSTM Autoencoder**  
```
Encoder: LSTM(input → hidden) → final hidden state
Decoder: repeat hidden × seq_len → LSTM → Linear(hidden → input)
Score:   per-channel MSE reconstruction error, normalised by training stats
```
Trained exclusively on nominal data. Anomalies produce high reconstruction
error because the model has never seen them. Threshold calibrated as
`μ_train + k · σ_train` per channel, then refined via validation-set sweep.

---

## Evaluation Protocol

Two evaluation modes:

**Standard** — sample-wise binary comparison to ground-truth labels.

**Point-adjusted (PA)** — if any predicted anomaly overlaps a true anomaly
segment, the entire segment is credited as detected. Standard in time-series
anomaly detection (Xu et al., 2018) and more operationally meaningful:
catching the *start* of a fault is equivalent to catching the fault.

Metrics: per-channel P/R/F1, macro/micro aggregates, PR-AUC (threshold-free).

---

## Results

### Week 2 — Statistical Baselines

| Detector | Micro F1 | PA Micro F1 | Mean PR-AUC |
|---|---|---|---|
| Z-Score (σ=3) | 0.066 | 0.564 | 0.214 |
| CUSUM (h=4) | 0.008 | 0.008 | 0.012 |
| Rolling IQR (k=1.5) | 0.029 | 0.141 | 0.030 |

### Week 3 — ML Models (with validation-tuned thresholds)

| Detector | Micro F1 | PA Micro F1 | Mean PR-AUC |
|---|---|---|---|
| Z-Score | 0.053 | 0.590 | 0.216 |
| CUSUM | 0.010 | 0.010 | 0.016 |
| Rolling IQR | 0.033 | 0.160 | 0.034 |
| PerChannel-IF | 0.006 | 0.012 | 0.212 |
| Multivariate-IF | 0.008 | 0.010 | 0.063 |
| **LSTM-AE** | **0.017** | **0.020** | **0.549** |

**Key finding:** LSTM-AE achieves a mean PR-AUC of 0.549 — more than 2.5× better
than the best baseline (0.216). PR-AUC is the right metric here: it is
threshold-free and robust to class imbalance, which is severe in this setting
(~1% anomaly rate). Raw F1 scores are modest across all detectors, which is
expected and honest for this problem class. Threshold tuning and longer training
(the pipeline was run at 15 epochs; 50+ epochs improve convergence further)
will close the F1 gap.

---

## MLOps Layer

`src/utils/mlops.py` implements four production-relevant components:

**PipelineConfig** — dataclass capturing every hyperparameter. Saved as JSON
alongside each run for full reproducibility.

**ModelRegistry** — lightweight directory + JSON manifest. Tracks artifact path,
metrics, config, and timestamp per model version. `get_best()` retrieves the
highest-scoring version of a named model.

**ExperimentTracker** — append-only JSON-lines log. Records params, metrics,
and timing per run. `load_history()` returns a DataFrame for comparison.

**ThresholdTuner** — sweeps candidate thresholds on a held-out validation set.
Strategies: `f1` (maximise F1) or `precision_at_r` (maximise precision subject
to recall ≥ target). Returns per-channel optimal thresholds.

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/sat-telemetry-anomaly.git
cd sat-telemetry-anomaly
pip install -r requirements.txt

# Week 2: statistical baselines
python run_baseline.py --regenerate --plot

# Week 3: ML models + MLOps
python run_ml_pipeline.py --plot --epochs 30

# All tests (56 total)
pytest tests/ -v
```

### Docker

```bash
docker build -t sat-anomaly .
docker run --rm -v $(pwd)/reports:/app/reports sat-anomaly
```

---

## Roadmap

- [x] **Week 2** — Telemetry simulator, Z-Score / CUSUM / Rolling IQR, evaluation framework, CI
- [x] **Week 3** — Isolation Forest, LSTM Autoencoder, MLOps (registry, tracker, threshold tuning)
- [ ] **Week 4** — Multi-satellite fleet coordination module, interactive dashboard

---

## References

- Page, E.S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.
- Liu, F.T. et al. (2008). Isolation Forest. *ICDM 2008*.
- Xu, H. et al. (2018). Unsupervised Anomaly Detection via Variational Auto-Encoder. *WWW 2018*.
- Kim, S. et al. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. *AAAI 2022*.
- NASA SMAP/MSL Anomaly Detection Dataset: https://github.com/khundman/telemanom
- ESA Anomaly Detection Benchmark: https://github.com/ESA-PhiLab/ESA-ADB

---

## License

MIT
