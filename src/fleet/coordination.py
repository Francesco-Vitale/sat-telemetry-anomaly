"""
Fleet coordination layer: LOCAL vs FLEET_WIDE alert classification.

Individual machines' per-timestep anomaly flags (from any detector in
`detection/`) are aggregated across machines of the same profile. If
several units of the same machine type are flagged at overlapping times,
that is more likely a common-cause issue (a bad batch of components, a
shared environmental factor, a systemic fault) than several independent
coincidences — and worth escalating differently from a single unit acting
up on its own.

Kept deliberately simple (per the project brief: don't let this
complicate the shift demo): a sliding window smooths out small timing
offsets between machines, a machine counts as "flagged" if ANY of its
channels alarm within that window, and a profile-level alert is
FLEET_WIDE once at least `fleet_wide_min_machines` units are
simultaneously flagged, else LOCAL.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class FleetAlertSegment:
    profile: str
    classification: str        # "LOCAL" or "FLEET_WIDE"
    start: pd.Timestamp
    end: pd.Timestamp
    machine_ids: tuple[str, ...]
    n_machines_flagged: int


def _any_channel_flagged(pred: pd.DataFrame) -> pd.Series:
    return pred.any(axis=1)


def classify_fleet_alerts(
    per_machine_pred: dict[str, pd.DataFrame],
    profile_of: dict[str, str],
    window_samples: int = 6,
    fleet_wide_min_machines: int = 2,
) -> list[FleetAlertSegment]:
    """
    Parameters
    ----------
    per_machine_pred : dict[machine_id -> binary prediction DataFrame]
        Output of any detector's `.predict()`, one entry per machine.
    profile_of : dict[machine_id -> profile name]
    window_samples : int
        Trailing smoothing window (in samples) for "simultaneously" flagged.
    fleet_wide_min_machines : int
        Minimum number of concurrently flagged machines (of the same
        profile) to classify an alert as FLEET_WIDE rather than LOCAL.

    Returns
    -------
    List of contiguous alert segments, one profile at a time.
    """
    any_flag = {mid: _any_channel_flagged(pred) for mid, pred in per_machine_pred.items()}

    profiles = sorted(set(profile_of.values()))
    segments: list[FleetAlertSegment] = []

    for profile in profiles:
        machines = [m for m in any_flag if profile_of[m] == profile]
        if not machines:
            continue

        # Align on the union of indices (machines of the same profile share
        # the same generation cadence, so this is normally an exact match).
        idx = sorted(set().union(*[any_flag[m].index for m in machines]))
        flag_df = pd.DataFrame({m: any_flag[m].reindex(idx).fillna(False) for m in machines})
        smoothed = flag_df.rolling(window_samples, min_periods=1).max().astype(bool)
        concurrent = smoothed.sum(axis=1)

        # Walk the timeline once, merging consecutive samples with the same
        # classification into a single alert segment.
        current = None
        for ts in idx:
            cnt = int(concurrent.loc[ts])
            if cnt == 0:
                if current is not None:
                    segments.append(current)
                    current = None
                continue

            active = tuple(sorted(m for m in machines if smoothed.loc[ts, m]))
            classification = "FLEET_WIDE" if cnt >= fleet_wide_min_machines else "LOCAL"

            if (current is not None
                    and current.classification == classification
                    and set(current.machine_ids) == set(active)):
                current.end = ts
                current.n_machines_flagged = max(current.n_machines_flagged, cnt)
            else:
                if current is not None:
                    segments.append(current)
                current = FleetAlertSegment(
                    profile=profile, classification=classification,
                    start=ts, end=ts, machine_ids=active, n_machines_flagged=cnt,
                )
        if current is not None:
            segments.append(current)

    return segments


def summarize_fleet_alerts(segments: list[FleetAlertSegment]) -> pd.DataFrame:
    """Tabular summary, one row per alert segment, for reports/README."""
    if not segments:
        return pd.DataFrame(columns=[
            "profile", "classification", "start", "end",
            "duration_samples", "machine_ids", "n_machines_flagged",
        ])
    rows = [{
        "profile":            s.profile,
        "classification":     s.classification,
        "start":              s.start,
        "end":                s.end,
        "machine_ids":        ",".join(s.machine_ids),
        "n_machines_flagged": s.n_machines_flagged,
    } for s in segments]
    return pd.DataFrame(rows).sort_values(["profile", "start"]).reset_index(drop=True)
