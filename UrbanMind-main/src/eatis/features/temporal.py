"""
Temporal feature engineering for traffic events.

All time flags are derived from `start_datetime` (UTC). For a production deployment
you would localise to Asia/Kolkata; here we document that timestamps are treated
as UTC wall-clock hours which aligns with the source export format.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import holidays
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from eatis.common.config import TemporalConfig

logger = logging.getLogger(__name__)


def _in_hour_windows(hour: pd.Series, windows: list[list[int]]) -> pd.Series:
    """Return True when hour falls inside any [start, end) window."""
    mask = pd.Series(False, index=hour.index)
    for start, end in windows:
        if start <= end:
            mask |= hour.between(start, end - 1)
        else:
            # Wrap-around window (e.g. 22:00 – 06:00).
            mask |= (hour >= start) | (hour < end)
    return mask


def _resolve_end_time(row: pd.Series) -> pd.Timestamp | pd.NaT:
    """Pick the best available end timestamp for duration computation."""
    for column in ("end_datetime", "resolved_datetime", "closed_datetime", "modified_datetime"):
        value = row.get(column)
        if pd.notna(value):
            return value
    return pd.NaT


def build_temporal_features(df: pd.DataFrame, config: TemporalConfig) -> pd.DataFrame:
    """
    Add calendar, peak-traffic, duration, and holiday features.

    Features
    --------
    hour, day_of_week, month, quarter, weekend,
    is_peak_hour, is_rush_hour, is_night, is_holiday, duration_minutes
    """
    frame = df.copy()
    start = frame["start_datetime"]

    frame["hour"] = start.dt.hour
    frame["day_of_week"] = start.dt.dayofweek
    frame["month"] = start.dt.month
    frame["quarter"] = start.dt.quarter
    frame["weekend"] = (frame["day_of_week"] >= 5).astype(np.int8)

    frame["is_peak_hour"] = _in_hour_windows(frame["hour"], config.peak_hours).astype(np.int8)
    frame["is_rush_hour"] = _in_hour_windows(frame["hour"], config.rush_hours).astype(np.int8)
    frame["is_night"] = _in_hour_windows(frame["hour"], config.night_hours).astype(np.int8)

    holiday_calendar = holidays.country_holidays(config.country, subdiv=config.subdiv)
    frame["is_holiday"] = start.dt.date.map(lambda d: d in holiday_calendar).astype(np.int8)

    end_times = frame.apply(_resolve_end_time, axis=1)
    duration = (end_times - start).dt.total_seconds() / 60.0
    frame["duration_minutes"], capped_count = _cap_duration_outliers(duration, config)
    frame.attrs["duration_outliers_capped"] = capped_count

    logger.info("Built temporal features for %d events", len(frame))
    return frame


def _cap_duration_outliers(duration: pd.Series, config: TemporalConfig) -> tuple[pd.Series, int]:
    """
    Cap duration outliers using IQR fences, then hard-limit at max_duration_minutes.

    Negative durations (bad timestamps) are set to 0 before outlier detection.
    """
    cleaned = duration.fillna(0.0).clip(lower=0)
    positive = cleaned[cleaned > 0]
    capped_count = 0

    if len(positive) >= config.duration_min_periods:
        q1, q3 = positive.quantile(0.25), positive.quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + config.duration_iqr_multiplier * iqr
        upper_bound = min(upper_fence, config.max_duration_minutes)
        before = cleaned.copy()
        cleaned = cleaned.clip(upper=upper_bound)
        capped_count = int((before > upper_bound).sum())

    cleaned = cleaned.clip(upper=config.max_duration_minutes)
    return cleaned, capped_count
