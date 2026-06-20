"""
Target label generation for supervised GNN / multi-task heads.

Targets
-------
congestion_severity : Low | Medium | High | Critical
congestion_severity_score : continuous [0, 1] before bucketing
predicted_delay_minutes : regression target
closure_probability : probability of road closure impact
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from eatis.common.constants import SEVERITY_LABELS

if TYPE_CHECKING:
    from eatis.common.config import TargetsConfig

logger = logging.getLogger(__name__)


def _minmax(series: pd.Series) -> pd.Series:
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)


def _score_to_severity(score: pd.Series, thresholds: dict[str, float]) -> pd.Series:
    """Map continuous severity score to ordinal labels using configured cut points."""
    labels = pd.Series(index=score.index, dtype="object")
    labels[score < thresholds["low"]] = "Low"
    labels[(score >= thresholds["low"]) & (score < thresholds["medium"])] = "Medium"
    labels[(score >= thresholds["medium"]) & (score < thresholds["high"])] = "High"
    labels[score >= thresholds["high"]] = "Critical"
    return labels


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _event_impact_score(frame: pd.DataFrame, config: TargetsConfig) -> pd.Series:
    """
    Combine planned/unplanned event_type with specific event_cause impact.

    The 0.15 weight slot in severity scoring represents overall event impact.
    Cause-specific weights (accident, water_logging, …) capture disruption type;
    event_type (planned vs unplanned) captures scheduled mass-event risk.
    """
    type_score = (
        frame["event_type"]
        .astype(str)
        .str.lower()
        .map(config.event_type_weights)
        .fillna(config.event_type_weights.get("unplanned", 0.55))
    )
    cause_weights = config.event_cause_weights or config.event_type_weights
    cause_score = (
        frame["event_cause"]
        .astype(str)
        .str.lower()
        .map(cause_weights)
        .fillna(cause_weights.get("others", 0.4))
    )
    blend = config.event_cause_blend
    return (blend * cause_score + (1.0 - blend) * type_score).clip(0, 1)


def build_targets(df: pd.DataFrame, config: TargetsConfig) -> pd.DataFrame:
    """
    Create congestion severity, delay, and closure probability targets.

    Severity score is a weighted combination of:
    - priority (High/Low)
    - requires_road_closure
    - duration_minutes (normalised)
    - historical event frequency (24h rolling)
    - event impact (event_type + event_cause blend)
    """
    frame = df.copy()
    weights = config.severity_weights

    priority_score = frame["priority"].map(config.priority_weights).fillna(0.35)
    closure_score = frame["requires_road_closure"].astype(float)
    duration_score = _minmax(frame.get("duration_minutes", pd.Series(0, index=frame.index)))
    hist_freq = frame.get("rolling_event_freq_24h", pd.Series(0, index=frame.index))
    hist_score = _minmax(hist_freq)
    event_score = _minmax(_event_impact_score(frame, config))

    severity_score = (
        weights["priority"] * priority_score
        + weights["road_closure"] * closure_score
        + weights["duration"] * duration_score
        + weights["historical_frequency"] * hist_score
        + weights["event_type"] * event_score
    ).clip(0, 1)

    frame["congestion_severity_score"] = severity_score
    frame["congestion_severity"] = _score_to_severity(severity_score, config.severity_thresholds)

    delay_cfg = config.delay
    duration_for_delay = frame.get("duration_minutes", pd.Series(0, index=frame.index)).clip(upper=180)
    frame["predicted_delay_minutes"] = (
        delay_cfg["base_minutes"]
        + delay_cfg["severity_multiplier"] * severity_score
        + delay_cfg["closure_bonus"] * closure_score
        + delay_cfg["duration_weight"] * duration_for_delay
    ).clip(lower=0, upper=240)

    logit = (
        2.5 * closure_score
        + 1.8 * severity_score
        + 1.2 * event_score
        + 0.8 * _minmax(frame.get("rolling_closure_prob_24h", pd.Series(0, index=frame.index)))
        - 1.5
    )
    frame["closure_probability"] = _sigmoid(logit.to_numpy(dtype=np.float64))

    distribution = frame["congestion_severity"].value_counts().to_dict()
    logger.info("Target distribution: %s", distribution)
    return frame


def validate_targets(df: pd.DataFrame) -> None:
    """Assert target columns exist and contain expected value ranges."""
    assert "congestion_severity" in df.columns
    assert set(df["congestion_severity"].dropna().unique()).issubset(set(SEVERITY_LABELS))
    assert df["congestion_severity_score"].between(0, 1).all()
    assert (df["predicted_delay_minutes"] >= 0).all()
    assert df["closure_probability"].between(0, 1).all()
