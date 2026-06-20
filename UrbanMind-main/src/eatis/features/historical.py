"""
Historical (rolling / expanding) features computed in strict temporal order.

All rolling windows are **causal** — each row only sees events strictly before
its `start_datetime` (plus optionally same-timestamp tie-break by row order)
to prevent temporal leakage during training.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from eatis.common.config import HistoricalConfig

logger = logging.getLogger(__name__)


def _expanding_count(series: pd.Series) -> pd.Series:
    """Events seen before the current row (exclusive)."""
    return series.expanding(min_periods=1).count().shift(1).fillna(0)


def _rolling_time_feature(
    df: pd.DataFrame,
    value_col: str,
    window_hours: int,
    agg: str,
) -> np.ndarray:
    """
    Causal time-window aggregate: only events strictly before the current row.

    Row-order tie-breaking handles duplicate timestamps without index collisions.
    Complexity O(n²) — acceptable for tens of thousands of historical events.
    """
    times = df["start_datetime"].to_numpy(dtype="datetime64[ns]")
    values = df[value_col].to_numpy(dtype=np.float64)
    window = np.timedelta64(window_hours, "h")
    result = np.zeros(len(df), dtype=np.float64)

    for idx in range(len(df)):
        current_time = times[idx]
        mask = (times >= current_time - window) & (times < current_time)
        window_vals = values[mask]
        if len(window_vals) == 0:
            result[idx] = 0.0 if agg == "sum" else 0.0
        elif agg == "sum":
            result[idx] = float(window_vals.sum())
        elif agg == "mean":
            result[idx] = float(window_vals.mean())
        else:
            raise ValueError(f"Unsupported aggregation: {agg}")
    return result


def build_historical_features(df: pd.DataFrame, config: HistoricalConfig) -> pd.DataFrame:
    """
    Add historical frequency, rolling statistics, and congestion proxy.

    Features
    --------
    historical_event_count
    rolling_event_freq_{1,6,24,168}h
    rolling_priority_avg_{windows}
    rolling_closure_prob_{windows}
    historical_congestion_score
    junction_frequency, corridor_frequency, zone_frequency
    """
    frame = df.copy().sort_values("start_datetime").reset_index(drop=True)

    frame["historical_event_count"] = _expanding_count(pd.Series(np.ones(len(frame))))

    priority_numeric = frame["priority"].map({"High": 1.0, "Low": 0.35}).fillna(0.35)
    closure_numeric = frame["requires_road_closure"].astype(float)

    for hours in config.rolling_windows_hours:
        frame[f"rolling_event_freq_{hours}h"] = _rolling_time_feature(
            frame.assign(_ones=1.0), "_ones", hours, "sum"
        )
        frame[f"rolling_priority_avg_{hours}h"] = _rolling_time_feature(
            frame.assign(_priority=priority_numeric), "_priority", hours, "mean"
        )
        frame[f"rolling_closure_prob_{hours}h"] = _rolling_time_feature(
            frame.assign(_closure=closure_numeric), "_closure", hours, "mean"
        )

    # Congestion proxy: weighted blend of recent event rate, priority, and closures.
    freq_24h = frame.get("rolling_event_freq_24h", pd.Series(0, index=frame.index))
    pri_24h = frame.get("rolling_priority_avg_24h", pd.Series(0, index=frame.index))
    cls_24h = frame.get("rolling_closure_prob_24h", pd.Series(0, index=frame.index))
    raw_score = 0.45 * _minmax(freq_24h) + 0.35 * pri_24h + 0.20 * cls_24h
    frame["historical_congestion_score"] = raw_score.clip(0, 1)

    for col, out in [
        ("junction", "junction_frequency"),
        ("corridor", "corridor_frequency"),
        ("zone", "zone_frequency"),
    ]:
        counts = frame.groupby(col).cumcount()
        frame[out] = counts

    logger.info("Built historical features with windows=%s", config.rolling_windows_hours)
    return frame


def _minmax(series: pd.Series) -> pd.Series:
    """Safe min-max normalisation; constant series maps to 0."""
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series(0.0, index=series.index)
    return (series - min_val) / (max_val - min_val)
