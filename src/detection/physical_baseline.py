"""
Structured (model-informed) baseline.

This is the structured half of the hybrid detector — "structured" rather
than "physical", deliberately: what each channel actually gets is a
harmonic regression against a small set of KNOWN periods, and how
physically motivated that is varies a lot by profile:

  - sat_sar:         the orbital period is a genuine physical quantity, so
                      the resulting sinusoid is close to an actual physical
                      model of the orbit-driven signal.
  - ground_rover:     the duty-cycle period is an engineering/scheduling
                      fact (how the rover is operated), not a physical law.
                      Giving the regression a fundamental + two odd
                      harmonics recovers an approximate square wave via a
                      short Fourier series — a standard DSP technique, not
                      physics.
  - industrial_pump:  zero periods -> the regression keeps only its
                      constant term a0, i.e. it degenerates exactly into a
                      plain statistical control-limit / moving-baseline
                      model. No physical content at all — this is the
                      project brief's explicit fallback ("a simple
                      control-limit or moving-baseline model is entirely
                      sufficient"), arrived at naturally rather than
                      hand-coded as a special case.

One formula covers all three cases:

    x(t) ~= a0 + sum_i [ a_i * cos(2*pi*t/T_i) + b_i * sin(2*pi*t/T_i) ]

fit by ordinary least squares on the nominal training window. The point of
calling this "structured" rather than "physical" is precision: only the
satellite case is physically motivated, and the README uses the same
distinction rather than papering over it.

`predict_adaptive` (below) adds the ability to re-center a channel's
constant term after a distribution shift, using a rate-limited step so it
tracks a genuine sustained regime change without absorbing a transient
fault into "the new normal" in one step. See its docstring for the exact
causal ordering (chunk k's offset is estimated from chunk k-1's data only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class _ChannelFit:
    periods_s: list[float]
    coefficients: np.ndarray   # [a0, a1, b1, a2, b2, ...]


class PhysicalBaselineModel:
    """
    Per-channel harmonic-regression baseline (see module docstring for why
    this is called "structured" rather than "physical" — the periods
    themselves range from genuinely physical, for the satellite's orbit, to
    purely operational/statistical, for the rover's duty cycle and the
    pump's control limits).

    Parameter and attribute names keep `physical_periods_s` for API
    stability with `fleet_profiles.py` and the tests; treat it as "known
    periods", not a claim that every period is a physical quantity.

    Parameters
    ----------
    physical_periods_s : dict[str, list[float]]
        Channel name -> list of known periods in seconds.
        An empty list means "no known periodicity" (constant baseline).
    """

    def __init__(self, physical_periods_s: dict[str, list[float]]) -> None:
        self.physical_periods_s = physical_periods_s
        self._fits: dict[str, _ChannelFit] = {}
        self._t0: Optional[pd.Timestamp] = None

    # ------------------------------------------------------------------
    def _elapsed_seconds(self, index: pd.DatetimeIndex) -> np.ndarray:
        if self._t0 is None:
            raise RuntimeError("Not fitted.")
        return (index - self._t0).total_seconds().to_numpy()

    def _design_matrix(self, t: np.ndarray, periods_s: list[float]) -> np.ndarray:
        cols = [np.ones_like(t)]
        for T in periods_s:
            cols.append(np.cos(2 * np.pi * t / T))
            cols.append(np.sin(2 * np.pi * t / T))
        return np.stack(cols, axis=1)

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "PhysicalBaselineModel":
        self._t0 = df.index[0]
        t = self._elapsed_seconds(df.index)
        for ch in df.columns:
            periods = self.physical_periods_s.get(ch, [])
            X = self._design_matrix(t, periods)
            y = df[ch].to_numpy()
            coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
            self._fits[ch] = _ChannelFit(periods_s=periods, coefficients=coeffs)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Physical-model prediction for each channel at each timestamp of df.index."""
        if not self._fits:
            raise RuntimeError("Not fitted. Call fit() first.")
        t = self._elapsed_seconds(df.index)
        out = {}
        for ch in df.columns:
            fit = self._fits[ch]
            X = self._design_matrix(t, fit.periods_s)
            out[ch] = X @ fit.coefficients
        return pd.DataFrame(out, index=df.index)

    def residual(self, df: pd.DataFrame) -> pd.DataFrame:
        """Observed minus physical-model prediction — the input to the learned layer."""
        return df - self.predict(df)

    # ------------------------------------------------------------------
    # Adaptive recalibration
    # ------------------------------------------------------------------
    def predict_adaptive(
        self,
        df: pd.DataFrame,
        recalibrate_every: int = 180,
        max_step_frac: float = 0.5,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Same harmonic prediction as `predict`, but with a per-channel
        constant offset that is periodically re-estimated and applied
        going forward.

        Causality is strictly window-k-informs-window-(k+1), never
        same-window:

            window k observations
                    |
                    v
            estimate offset from window k's residual
                    |
                    v
            apply that offset to window k+1's predictions

        Concretely, each loop iteration first predicts the CURRENT chunk
        using the offset carried over from the PREVIOUS chunk (line
        `pred_out.iloc[start:end] = base_pred.iloc[start:end] + offset`,
        using `offset` as it stood before this iteration touches it), and
        only afterward computes this chunk's residual to update `offset`
        for the NEXT iteration. No sample's prediction ever uses that same
        sample's observed value.

        The offset moves toward the chunk's median residual (robust to a
        modest fraction of anomalous samples within the chunk) but only by
        `max_step_frac` of the remaining gap each cycle — a rate-limited
        step, so a multi-cycle sustained shift gets tracked while a
        single-chunk transient fault only nudges the baseline slightly
        rather than being absorbed as "the new normal" in one step.

        Returns
        -------
        (predictions, offsets) : both DataFrames indexed like df.
            `offsets` records the per-channel offset applied to each
            sample, useful for diagnostic plots.
        """
        base_pred = self.predict(df)
        n = len(df)
        columns = df.columns
        offset = pd.Series(0.0, index=columns)

        pred_out = base_pred.copy()
        offset_out = pd.DataFrame(0.0, index=df.index, columns=columns)

        for start in range(0, n, recalibrate_every):
            end = min(start + recalibrate_every, n)
            pred_out.iloc[start:end] = base_pred.iloc[start:end] + offset
            offset_out.iloc[start:end] = offset.to_numpy()

            chunk_resid_median = (df.iloc[start:end] - base_pred.iloc[start:end]).median()
            offset = offset + (chunk_resid_median - offset) * max_step_frac

        return pred_out, offset_out

    def residual_adaptive(
        self, df: pd.DataFrame, recalibrate_every: int = 180, max_step_frac: float = 0.5,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        pred, offsets = self.predict_adaptive(df, recalibrate_every, max_step_frac)
        return df - pred, offsets
