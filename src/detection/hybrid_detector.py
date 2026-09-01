"""
Hybrid structured + learned anomaly detector.

This is the conceptual centerpiece of the fleet extension: combine a
known-structure baseline (`physical_baseline.PhysicalBaselineModel` — see
that module's docstring for why it's "structured" rather than uniformly
"physical") with a learned model of what's LEFT OVER once that structure
is removed.

    residual(t) = observed(t) - structured_baseline(t)
    anomaly_score(t) = learned_model.score(residual(t))

The learned layer is the same `LSTMAutoencoderDetector` used elsewhere in
this repo — trained on residuals instead of raw signal, with no other
change. That reuse is deliberate: it means every difference in behavior
between "LSTM-AE on raw signal" (learned-only baseline) and "LSTM-AE on
structured residual" (hybrid) comes from the residual transform itself,
not from a different learned model, which is exactly the comparison the
distribution-shift experiment is built to show.

Why residuals help the learned model specifically: the raw satellite/rover
signals contain a large, entirely predictable periodic component. An
autoencoder trained directly on that raw signal has to spend its limited
capacity learning the periodic shape before it can even start noticing
genuine anomalies riding on top of it, and — critically for the shift demo
— if the periodic shape's operating point moves, the WHOLE signal looks
unfamiliar to it. A residual, by construction, has that predictable
component already removed, so (a) the learned model only has to model
noise-scale deviations, and (b) if the structured baseline recalibrates
after a shift (see `predict_adaptive`), the residual returns to looking
familiar even though the raw signal now sits at a different level.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from detection.physical_baseline import PhysicalBaselineModel
from detection.lstm_autoencoder import LSTMAutoencoderDetector


class HybridPhysicalLearnedDetector:
    """
    fit/score/predict interface consistent with the rest of the repo's
    detectors (see `detection.statistical.BaseDetector`).

    Parameters
    ----------
    physical_periods_s : dict[str, list[float]]
        Passed straight to `PhysicalBaselineModel`.
    lstm_kwargs : dict
        Passed straight to `LSTMAutoencoderDetector` — same knobs
        (seq_len, hidden_size, epochs, threshold_k, ...) as the
        learned-only baseline, so the two are directly comparable.
    """

    def __init__(
        self,
        physical_periods_s: dict[str, list[float]],
        lstm_kwargs: Optional[dict] = None,
    ) -> None:
        self.physical = PhysicalBaselineModel(physical_periods_s)
        self.learned = LSTMAutoencoderDetector(**(lstm_kwargs or {}))

    def fit(self, df: pd.DataFrame) -> "HybridPhysicalLearnedDetector":
        self.physical.fit(df)
        residual = self.physical.residual(df)
        self.learned.fit(residual)
        return self

    def score(
        self,
        df: pd.DataFrame,
        adaptive: bool = False,
        recalibrate_every: int = 180,
        max_step_frac: float = 0.5,
    ) -> pd.DataFrame:
        """
        Anomaly score = learned model's score on the structured-baseline residual.

        `adaptive=True` uses `PhysicalBaselineModel.residual_adaptive`
        instead of the static `residual` — i.e. the structured baseline
        re-centers itself periodically. This is what makes the hybrid
        detector recover after a distribution shift; see README.
        """
        if adaptive:
            residual, _offsets = self.physical.residual_adaptive(
                df, recalibrate_every=recalibrate_every, max_step_frac=max_step_frac
            )
        else:
            residual = self.physical.residual(df)
        return self.learned.score(residual)

    def predict(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
        adaptive: bool = False,
        recalibrate_every: int = 180,
        max_step_frac: float = 0.5,
    ) -> pd.DataFrame:
        t = threshold if threshold is not None else self.learned.threshold_k
        return (self.score(df, adaptive, recalibrate_every, max_step_frac) > t).astype(int)

    def residual_diagnostics(self, df: pd.DataFrame, adaptive: bool = False, **kwargs) -> pd.DataFrame:
        """Expose the residual itself, mainly for plotting."""
        if adaptive:
            residual, _ = self.physical.residual_adaptive(df, **kwargs)
        else:
            residual = self.physical.residual(df)
        return residual

    def save(self, physical_path_unused: str, lstm_path: str) -> None:
        # The physical model is cheap to refit (closed-form least squares)
        # and small, so only the learned half is persisted as an artifact;
        # the physical periods are reconstructed from the profile at load time.
        self.learned.save(lstm_path)
