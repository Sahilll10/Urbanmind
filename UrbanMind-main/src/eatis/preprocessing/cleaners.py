"""
Data cleaning module for historical traffic event records.

Transformations (in order):
1. Column selection — retain ML-relevant fields.
2. Datetime parsing — coerce all temporal columns to UTC-aware timestamps.
3. Missing value imputation — categorical defaults; duration fallbacks later.
4. Coordinate validation — drop nulls, sentinels (0,0), and bbox violations.
5. Outlier detection — IQR-based lat/lon filter relative to city distribution.
6. Duplicate removal — exact duplicates on spatiotemporal + cause keys.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from eatis.common.constants import CORE_EVENT_COLUMNS
from eatis.preprocessing.report import CleaningReport

if TYPE_CHECKING:
    from eatis.common.config import CleaningConfig

logger = logging.getLogger(__name__)

DATETIME_COLUMNS: tuple[str, ...] = (
    "start_datetime",
    "end_datetime",
    "resolved_datetime",
    "closed_datetime",
    "modified_datetime",
)

def _coerce_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise TRUE/FALSE strings and mixed types to native bool."""
    frame = df.copy()
    if "requires_road_closure" not in frame.columns:
        return frame

    def _to_bool(value: object) -> bool | float:
        if pd.isna(value):
            return np.nan  # type: ignore[return-value]
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return True
        if text in {"false", "0", "no", "n"}:
            return False
        return np.nan  # type: ignore[return-value]

    frame["requires_road_closure"] = frame["requires_road_closure"].map(_to_bool)
    return frame


CATEGORICAL_FILL: dict[str, str] = {
    "corridor": "Non-corridor",
    "priority": "Low",
    "event_cause": "others",
    "event_type": "unplanned",
    "zone": "UNKNOWN_ZONE",
    "junction": "UNKNOWN_JUNCTION",
    "police_station": "UNKNOWN_STATION",
    "description": "",
    "status": "unknown",
}


def _parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Parse string timestamps to timezone-aware UTC datetimes."""
    frame = df.copy()
    for column in DATETIME_COLUMNS:
        if column not in frame.columns:
            continue
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    return frame


def _impute_missing(frame: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Fill categorical gaps with domain-safe defaults; track imputation counts."""
    df = frame.copy()
    if "requires_road_closure" in df.columns:
        missing_closure = df["requires_road_closure"].isna().sum()
        df["requires_road_closure"] = df["requires_road_closure"].fillna(False)
        if missing_closure:
            report.imputations["requires_road_closure"] = int(missing_closure)

    for column, fill_value in CATEGORICAL_FILL.items():
        if column not in df.columns:
            continue
        missing = df[column].isna().sum()
        if missing:
            df[column] = df[column].fillna(fill_value)
            report.imputations[column] = int(missing)

    return df


def _validate_coordinates(df: pd.DataFrame, config: CleaningConfig, report: CleaningReport) -> pd.DataFrame:
    """Remove rows with missing, sentinel, or out-of-bounds coordinates."""
    frame = df.copy()
    valid = frame["latitude"].notna() & frame["longitude"].notna()
    report.missing_coord_dropped = int((~valid).sum())
    frame = frame.loc[valid].copy()

    if config.zero_coord_sentinel:
        sentinel = (frame["latitude"] == 0) & (frame["longitude"] == 0)
        report.missing_coord_dropped += int(sentinel.sum())
        frame = frame.loc[~sentinel].copy()

    bbox = (
        frame["latitude"].between(config.lat_min, config.lat_max)
        & frame["longitude"].between(config.lon_min, config.lon_max)
    )
    report.invalid_bbox_dropped = int((~bbox).sum())
    frame = frame.loc[bbox].copy()
    return frame


def _detect_coordinate_outliers(
    df: pd.DataFrame, config: CleaningConfig, report: CleaningReport
) -> pd.DataFrame:
    """
    Flag lat/lon outliers via per-axis IQR fences.

    Uses robust statistics so a handful of bad GPS fixes do not distort the fence.
    """
    frame = df.copy()
    keep = pd.Series(True, index=frame.index)

    for column in ("latitude", "longitude"):
        series = frame[column]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - config.coord_iqr_multiplier * iqr
        upper = q3 + config.coord_iqr_multiplier * iqr
        keep &= series.between(lower, upper)

    report.outlier_coords_dropped = int((~keep).sum())
    return frame.loc[keep].copy()


def _remove_duplicates(df: pd.DataFrame, config: CleaningConfig, report: CleaningReport) -> pd.DataFrame:
    """Drop duplicate event IDs and rows sharing the same spatiotemporal signature."""
    frame = df.copy()

    if "id" in frame.columns:
        before = len(frame)
        frame = frame.drop_duplicates(subset=["id"], keep="first")
        report.duplicate_ids_removed = before - len(frame)

    subset = [col for col in config.duplicate_subset if col in frame.columns]
    before = len(frame)
    deduped = frame.drop_duplicates(subset=subset, keep="first")
    report.duplicates_removed = before - len(deduped)
    return deduped


def _fix_invalid_end_times(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """
    Nullify end timestamps that precede start (data entry errors).

    Duration is recovered later from resolved/closed timestamps.
    """
    frame = df.copy()
    if "end_datetime" not in frame.columns:
        return frame

    invalid = frame["end_datetime"].notna() & (frame["end_datetime"] < frame["start_datetime"])
    report.invalid_end_before_start = int(invalid.sum())
    frame.loc[invalid, "end_datetime"] = pd.NaT
    return frame


def clean_events(df: pd.DataFrame, config: CleaningConfig) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Run the full cleaning pipeline on raw event data.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Rows ready for feature engineering.
    report : CleaningReport
        Auditable counts for each transformation.
    """
    report = CleaningReport(initial_rows=len(df))
    logger.info("Starting data cleaning on %d rows", report.initial_rows)

    available = [col for col in CORE_EVENT_COLUMNS if col in df.columns]
    frame = df[available].copy()

    frame = _parse_datetimes(frame)
    frame = _coerce_booleans(frame)
    invalid_start = frame["start_datetime"].isna()
    report.invalid_datetime_dropped = int(invalid_start.sum())
    frame = frame.loc[~invalid_start].copy()
    frame = _fix_invalid_end_times(frame, report)

    frame = _impute_missing(frame, report)
    frame = _validate_coordinates(frame, config, report)
    frame = _detect_coordinate_outliers(frame, config, report)
    frame = _remove_duplicates(frame, config, report)

    frame = frame.sort_values("start_datetime").reset_index(drop=True)
    report.final_rows = len(frame)
    logger.info(report.summary())
    return frame, report
