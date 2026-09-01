# Satellite Telemetry Anomaly Detection → Hybrid Fleet Anomaly Detector

[![CI](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/sat-telemetry-anomaly/actions)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An anomaly detection pipeline that started as a single-satellite telemetry project
(statistical baselines → ML models → MLOps layer) and is extended here into a
**hybrid structured + learned fleet anomaly detector under distribution shift** —
condition monitoring across a small heterogeneous fleet of machines, combining a
lightweight structured baseline (physically motivated where that's honest, a plain
control-limit model where it isn't) with a learned residual model, and explicitly
testing what happens when a machine's operating regime changes mid-run.

The project focuses on a set of challenges common to reliable autonomous and
industrial systems: heterogeneous fleets, changing operating conditions, limited
failure data, and integrating prior system knowledge with learned anomaly models.

---

## Table of contents

- [Motivation](#motivation)
- [Project structure](#project-structure)
- [Week 2/3 recap — single-satellite pipeline](#week-23-recap--single-satellite-pipeline)
- [Diagnosing v1 — why the original results were bad, and the actual fixes](#diagnosing-v1--why-the-original-results-were-bad-and-the-actual-fixes)
- [Week 4 — Hybrid Fleet Extension](#week-4--hybrid-fleet-extension)
  - [Heterogeneous machine profiles](#heterogeneous-machine-profiles)
  - [Structured baseline + learned residual](#structured-baseline--learned-residual)
  - [Distribution-shift experiment](#distribution-shift-experiment-the-headline-result)
  - [Fleet-wide detection results](#fleet-wide-detection-results)
  - [LOCAL vs FLEET_WIDE coordination](#local-vs-fleet_wide-coordination)
- [Quickstart](#quickstart)
- [Docker](#docker)
- [Roadmap](#roadmap)
- [Scope note](#scope-note)
- [References](#references)

---

## Motivation

Modern SAR satellite constellations generate continuous streams of telemetry across
dozens of subsystem channels — power, thermal, ADCS, onboard computer,
communications — at cadences of seconds to minutes. Detecting anomalies early
enables faster root-cause analysis, reduces operator workload, and protects
mission continuity. The same shape of problem shows up well outside satellites:
any fleet of machines producing streaming sensor data, where each unit's normal
operating envelope is partly known (physics, control limits) and partly has to
be learned from data — and where that envelope can legitimately shift (a
maintenance event, a load change, a sensor recalibration) without the machine
having failed.

This project explores that full pipeline in two stages:

- **Weeks 2–3** (single satellite): realistic multi-channel telemetry
  simulation, statistical baselines (Z-Score, CUSUM, Rolling IQR), ML models
  (Isolation Forest, LSTM Autoencoder), rigorous evaluation (point-adjusted F1,
  PR-AUC), and an MLOps layer (threshold tuning, model registry, experiment
  tracker).
- **Week 4** (this extension): generalizes to a small heterogeneous **fleet**,
  adds a **structured baseline** per machine type, detects anomalies in the
  **residual** between that baseline's prediction and the observed signal
  rather than on raw signal, and runs an explicit **distribution-shift**
  experiment comparing hybrid vs learned-only detectors before and after a
  machine's operating point changes.

---

## Project structure

```
sat-telemetry-anomaly/
│
├── src/
│   ├── ingestion/
│   │   ├── generate_telemetry.py   # Original single-satellite telemetry generator (Week 2/3)
│   │   ├── fleet_profiles.py       # NEW — 3 heterogeneous machine profiles, shift injection
│   │   └── loader.py               # Loading, preprocessing, feature engineering
│   ├── detection/
│   │   ├── statistical.py          # Z-Score, CUSUM, Rolling IQR + ensemble
│   │   ├── isolation_forest.py     # Per-channel and multivariate Isolation Forest (bugfixed)
│   │   ├── lstm_autoencoder.py     # LSTM Autoencoder (PyTorch) — reused unchanged by the hybrid
│   │   ├── physical_baseline.py    # NEW — harmonic-regression structured baseline (see docstring
│   │   │                           #        for why "structured", not uniformly "physical")
│   │   └── hybrid_detector.py      # NEW — structured baseline + learned residual detector
│   ├── fleet/
│   │   └── coordination.py         # NEW — LOCAL vs FLEET_WIDE alert aggregation
│   ├── evaluation/
│   │   └── metrics.py              # P/R/F1, point-adjust, PR-AUC
│   └── utils/
│       └── mlops.py                # Registry, tracker, threshold tuner (bugfixed), config
│
├── tests/
│   ├── test_baseline.py            # 27 tests — ingestion + statistical detectors
│   ├── test_ml_pipeline.py         # 29 tests — IF, LSTM-AE, MLOps utilities
│   └── test_fleet_extension.py     # NEW — 22 tests — fleet profiles, structured baseline,
│                                    #        hybrid detector, fleet coordination
│
├── run_baseline.py                 # Week 2 entry point
├── run_ml_pipeline.py              # Week 3 entry point
├── run_fleet_pipeline.py           # NEW — Week 4 entry point
├── Dockerfile
├── docker-compose.yml              # baseline / ml_pipeline / fleet / test services
├── requirements.txt
├── pyproject.toml
└── .github/workflows/ci.yml
```

78 tests total, all passing (`pytest tests/ -v`).

---

## Week 2/3 recap — single-satellite pipeline

The generator produces 12-channel telemetry for a small SAR satellite (power,
thermal, ADCS, OBC/comms), modelled as
`x[t] = nominal_mean + N(0, sigma) + A * sin(2*pi*t / T_orbit + phi)`, with four
injected anomaly types (point spike, drift, flatline, pattern break).
Detectors range from statistical baselines (Z-Score, CUSUM, Rolling IQR)
through ML models (per-channel and multivariate Isolation Forest, an LSTM
Autoencoder trained on nominal data with per-channel reconstruction-error
thresholds), evaluated with both standard and point-adjusted (Xu et al., 2018)
precision/recall/F1, plus PR-AUC. See the module docstrings in
`src/detection/` for the full method descriptions — unchanged from v1.

---

## Diagnosing v1 — why the original results were bad, and the actual fixes

Before extending anything, I went back into the existing pipeline: the Week 3
numbers weren't good enough to build on top of as-is (LSTM-AE micro F1 of
0.017, most detectors at or near zero). Three concrete, fixable causes:

**1. Threshold-tuner fallback flooded the fleet-wide metric with false positives.**
`ThresholdTuner.tune()` fell back to `median(scores)` for any channel with zero
anomalies in the validation split — flagging ~50% of *all* test-set samples on
that channel as anomalous. Since `aggregate_metrics` sums true/false positives
across every channel (not just ones with true anomalies) for the micro-averaged
F1, a handful of these poisoned channels were enough to crater the fleet-wide
score even when the underlying detector was actually discriminative. **Fix:**
channels with no validation-set anomalies now get a conservative high
percentile (default: 99.5th) of the observed scores instead of the median
(`src/utils/mlops.py`).

**2. Isolation Forest scores weren't calibrated to a fixed reference.**
`score()` min-max-rescaled to `[0, 1]` using whichever DataFrame was passed
in — recomputed independently for validation and test. So "0.6" on validation
and "0.6" on test didn't represent the same anomalousness, and a threshold
tuned on validation never transferred to test. **Fix:** calibration bounds
(`lo`, `hi`) are now fixed once on the training distribution inside `fit()`,
and every later `score()` call reuses them, clipping to `[0, 1]`
(`src/detection/isolation_forest.py`).

**3. Anomaly injection was too sparse to evaluate meaningfully.**
`generate_dataset`'s event count (`n * anomaly_fraction / 20`) produced only
~8 anomaly events for an entire 8640-sample, 12-channel run. After the
60/15/25 split, most channels had zero anomalies in validation — exactly what
makes bug #1 so damaging, and what makes a single-run F1 close to noise. Not
patched in the original `generate_telemetry.py` (to avoid disturbing its
existing tests); instead, the Week 4 generator (`fleet_profiles.py`) takes an
**explicit anomaly-event count** so every channel gets enough events per split
by construction. Week 2/3 numbers below still carry real run-to-run variance
from this.

**Combined effect of fixes #1 and #2 alone**, rerunning the *unchanged*
Week 3 pipeline:

| Detector | Micro F1 (v1) | Micro F1 (fixed) | PA Micro F1 (fixed) | Mean PR-AUC |
|---|---|---|---|---|
| Z-Score | 0.066 | 0.053 | 0.590 | 0.216 |
| CUSUM | 0.008 | 0.010 | 0.010 | 0.016 |
| Rolling IQR | 0.029 | 0.033 | 0.160 | 0.034 |
| PerChannel-IF | 0.006 | **0.150** | 0.361 | 0.212 |
| Multivariate-IF | — | 0.000 | 0.000 | 0.063 |
| **LSTM-AE** | 0.017 | **0.267** | 0.490 | 0.406 |

LSTM-AE micro F1 improved ~15x and PerChannel-IF ~25x, purely from the
threshold-calibration fixes — no change to the detectors themselves.
Multivariate-IF stays at 0.000; its single pooled score broadcast to every
channel is a structurally weaker signal for per-channel evaluation and is
left as a known limitation. Statistical baselines are essentially unchanged,
as expected — they don't go through `ThresholdTuner` or `IsolationForest.score()`.

---

## Week 4 — Hybrid Fleet Extension

### Heterogeneous machine profiles

Three machine profiles (`src/ingestion/fleet_profiles.py`), chosen to be
visibly different nominal signatures rather than three re-skins of the same
sine wave:

| Profile | Nominal signature | Channels |
|---|---|---|
| **SAR Satellite** | Smooth ~96 min orbital sinusoid | bus voltage, solar current, battery SoC, OBC temp, reaction-wheel RPM, downlink SNR |
| **Ground Rover** | Square-wave move/idle duty cycle (10 min period) | drive current, battery voltage, wheel RPM, CPU temp (thermal-lagged), gyro Z |
| **Industrial Pump** | Near-constant operating point, no periodicity | vibration RMS, motor current, bearing temp, flow rate |

Two units per profile (6 machines total), 12 hours of telemetry each at 10 s
cadence.

### Structured baseline + learned residual

Rather than a full physics simulation (explicitly out of scope — a
control-limit fallback is "entirely sufficient" per the brief), each channel
gets a **harmonic regression** against a small set of known periods:

```
x(t) ~= a0 + sum_i [ a_i * cos(2*pi*t/T_i) + b_i * sin(2*pi*t/T_i) ]
```

fit by ordinary least squares on nominal data. One formulation covers the
whole heterogeneity spectrum above with no per-profile special-casing — but
it's worth being precise about how physical each case actually is, rather
than calling all three "physical":

- **Satellite** — one period (the orbital period, a genuine physical
  quantity) -> recovers a clean sinusoid.
- **Rover** — three periods (fundamental + two odd harmonics of the duty
  cycle, an operational/scheduling fact, not physics) -> recovers an
  approximate square wave via a short Fourier series, the standard result
  for periodic duty cycles. The model is only ever told the *periods*, never
  "this is a square wave".
- **Pump** — zero periods -> the regression keeps only its constant term,
  degenerating exactly into a plain statistical control-limit model. No
  physical content at all — this is the brief's fallback, arrived at
  naturally rather than hardcoded.

So "structured baseline" is the accurate umbrella term; "physical" only
really applies to the satellite case. `physical_periods_s` stays as the
parameter name for API stability, but see `physical_baseline.py`'s
docstring for the full distinction.

The learned layer is the **same `LSTMAutoencoderDetector` used in Week 3**,
unchanged, trained on `observed - baseline_prediction` (the residual) instead
of the raw signal. That reuse is deliberate: every behavioral difference
between "LSTM-AE on raw signal" (learned-only) and "LSTM-AE on residual"
(hybrid) comes from the residual transform itself, not from a different
learned model — which is exactly what the distribution-shift experiment needs.

### Distribution-shift experiment (the headline result)

One machine (an industrial pump) has its `flow_rate_Lmin` operating point
step up mid-run — e.g. ramped up to serve higher demand — a legitimate
regime change, not a fault. Detectors are trained on the first 70% of the
**pre-shift** portion, thresholds are tuned (via the same `ThresholdTuner`
used everywhere else in the pipeline) on the remaining pre-shift portion as
a validation split, then **frozen** and applied unchanged across the whole
run — train / tune-on-validation / freeze / evaluate, the same discipline
used in the fleet-wide comparison below, so this experiment isn't run to a
different, less-calibrated methodology than the rest of the pipeline. No
validation sample ever sees post-shift data.

Three detectors, evaluated against their frozen threshold:

1. **Learned-only** — `LSTMAutoencoderDetector` on raw signal.
2. **Hybrid, static baseline** — structured baseline fit once, never updated.
3. **Hybrid, adaptive baseline** — the baseline's constant term is
   periodically re-estimated from the *previous* chunk's median residual
   (never the current chunk — see `predict_adaptive`'s docstring for the
   exact causal ordering), moving only a bounded, rate-limited step toward
   that target each cycle. A genuine multi-cycle sustained shift gets
   tracked; a single-chunk transient fault only nudges the baseline
   slightly rather than being absorbed as "the new normal" in one step.

![Distribution shift response](docs/assets/distribution_shift_response.png)

Mean anomaly score, well after the shift has settled, against each
detector's own frozen threshold (learned-only: 5.93; hybrid: 5.84 — both
tuned on pre-shift validation, see console output of
`run_fleet_pipeline.py`):

| Detector | Pre-shift mean score | Post-shift mean score (steady state) | % samples above frozen threshold, post-shift |
|---|---|---|---|
| Learned-only | 0.35 | 76.7 | 100% |
| Hybrid — static baseline | 0.35 | 76.5 | 100% |
| **Hybrid — adaptive baseline** | 0.35 | **0.39** | **0.5%** |

Learned-only and the static hybrid both stay pinned well above threshold
**indefinitely** — the whole notion of "normal" they hold is now stale, and
nothing in either architecture lets them update it. The adaptive hybrid's
residual returns close to its pre-shift noise floor within a couple of
recalibration cycles once the baseline catches up.

**What this does and doesn't show:** for a sustained operating-point (mean)
shift specifically, separating a structured baseline from a learned residual
lets the baseline be recalibrated cheaply and independently, without
retraining the learned half at all. It doesn't establish that this holds for
other kinds of shift (a variance change, a changed duty-cycle frequency, a
non-additive load profile) — those aren't tested here. It also doesn't yet
show that the adaptive baseline avoids absorbing a *genuine* fault that
happens to arrive during a recalibration window as if it were the new
normal; the rate-limited step is designed to make that unlikely, but a
"shift, then a later real fault" experiment would be the direct test of
that, and isn't part of this version.

### Fleet-wide detection results

Pooling test-set predictions across all 6 machines (hybrid vs learned-only,
same LSTM-AE architecture and hyperparameters on both sides):

![Hybrid vs learned-only, fleet-wide](docs/assets/hybrid_vs_learned_only.png)

| Detector | Micro F1 | Macro F1 | PA Micro F1 | Mean PR-AUC |
|---|---|---|---|---|
| Learned-only (LSTM-AE, raw signal) | 0.226 | 0.315 | 0.422 | 0.389 |
| **Hybrid (Structured + LSTM-AE residual)** | **0.308** | 0.319 | **0.602** | **0.417** |

A single seed is noisy here — some channels have very few test-set anomalies
(one satellite unit has exactly 1), which swings macro F1 a lot run to run.
Rather than report one favorable run, `run_fleet_pipeline.py --multiseed`
repeats the comparison across 5 seeds:

| Detector | Micro F1 | Macro F1 | PA Micro F1 | Mean PR-AUC |
|---|---|---|---|---|
| Learned-only | 0.282 +/- 0.039 | **0.336 +/- 0.016** | 0.476 +/- 0.056 | 0.410 +/- 0.016 |
| **Hybrid** | **0.309 +/- 0.012** | 0.319 +/- 0.007 | **0.596 +/- 0.023** | **0.415 +/- 0.003** |

Hybrid wins 3 of 4 metrics on average and has 2-3x lower run-to-run variance
on every metric — plausibly more useful for a system that gets retrained
periodically than a single favorable number. Under stable operation the two
are broadly comparable (a well-trained LSTM-AE can eventually learn a smooth
periodic signal directly, so a large steady-state gap was never guaranteed).
The clear, large-margin, reproducible separation is the distribution-shift
result above, which is also the scenario the hybrid architecture was built
to help with.

### LOCAL vs FLEET_WIDE coordination

*(Note: this module didn't exist in v1 — it was a "Week 4" roadmap bullet,
not implemented code. It's built here as part of this extension.)*

Per-machine anomaly flags are aggregated by profile: if >=2 units of the same
machine type are flagged within a short trailing window, that's classified
`FLEET_WIDE` (more likely a common-cause issue — a bad batch of components, a
shared environmental factor) rather than `LOCAL` (a single unit acting up on
its own). On the pooled 6-machine test window, roughly 15-20% of alert
segments per profile are classified `FLEET_WIDE`, correctly never crossing
profile boundaries (a satellite anomaly and a pump anomaly at the same
timestamp are never merged into one fleet-wide event — see
`test_profiles_are_evaluated_independently`).

---

## Quickstart

```bash
git clone https://github.com/Francesco-Vitale/sat-telemetry-anomaly.git
cd sat-telemetry-anomaly
pip install -r requirements.txt

# Week 2: statistical baselines
python run_baseline.py --regenerate --plot

# Week 3: ML models + MLOps (bugfixed thresholding — see "Diagnosing v1")
python run_ml_pipeline.py --regenerate --plot --epochs 30

# Week 4: hybrid fleet extension — heterogeneous profiles, distribution shift,
# fleet coordination. --multiseed reproduces the robustness table above.
python run_fleet_pipeline.py --plot --multiseed 1234 1 42 777 2024

# All tests (78 total)
pytest tests/ -v
```

## Docker

```bash
docker compose up fleet         # Week 4 pipeline (also the image's default CMD)
docker compose up baseline      # Week 2
docker compose up ml_pipeline   # Week 3
docker compose up test          # full test suite
```

or directly:

```bash
docker build -t sat-anomaly .
docker run --rm -v $(pwd)/reports:/app/reports sat-anomaly
```

---

## Roadmap

- [x] **Week 2** — Telemetry simulator, Z-Score / CUSUM / Rolling IQR, evaluation framework, CI
- [x] **Week 3** — Isolation Forest, LSTM Autoencoder, MLOps (registry, tracker, threshold tuning)
- [x] **Week 4** — Hybrid structured + learned fleet anomaly detector: heterogeneous machine
      profiles, structured/control-limit baseline, residual learned detector, distribution-shift
      experiment, LOCAL/FLEET_WIDE coordination
- [ ] Interactive dashboard (Streamlit) over `reports/fleet/`
- [ ] A "benign shift, then a later genuine fault" experiment — the direct test of whether the
      adaptive baseline's rate-limited recalibration avoids absorbing a real fault as normal
- [ ] Extend the structured baseline beyond harmonic regression where a known ODE actually
      exists (e.g. a first-order thermal RC model for `obc_temp_C` / `cpu_temp_C`)

---

## Scope note

This is a simulation-based demo of applying hybrid anomaly-detection and
condition-monitoring thinking to a fault-prediction framing — synthetic
telemetry, synthetic anomalies, synthetic distribution shifts. It does not
claim physical-robot, hardware, or manipulation experience; the "rover" and
"pump" profiles are telemetry-shaped data generators, not simulated dynamics
or physical testbeds. It also focuses on detection and adaptation, not on
remaining-useful-life estimation or explicit fault prognostics.

---

## References

- Page, E.S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100-115.
- Liu, F.T. et al. (2008). Isolation Forest. *ICDM 2008*.
- Xu, H. et al. (2018). Unsupervised Anomaly Detection via Variational Auto-Encoder. *WWW 2018*.
- Kim, S. et al. (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. *AAAI 2022*.
- NASA SMAP/MSL Anomaly Detection Dataset: https://github.com/khundman/telemanom
- ESA Anomaly Detection Benchmark: https://github.com/ESA-PhiLab/ESA-ADB

---

## License

MIT
