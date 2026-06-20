"""
Raw data ingestion with schema validation.

Loads anonymized CSV exports and validates required columns before cleaning.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "id",
    "event_type",
    "latitude",
    "longitude",
    "event_cause",
    "requires_road_closure",
    "start_datetime",
    "corridor",
    "priority",
)


def load_raw_events(path: str | Path, *, nrows: int | None = None) -> pd.DataFrame:
    """
    Load raw event CSV and validate required columns exist.

    Parameters
    ----------
    path : str | Path
        Path to anonymized Astram event export.
    nrows : int, optional
        Limit rows for smoke tests.

    Returns
    -------
    pd.DataFrame
        Unmodified raw dataframe.

    Raises
    ------
    FileNotFoundError
        If the CSV path does not exist.
    ValueError
        If required columns are missing.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False, nrows=nrows)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Raw CSV missing required columns: {missing}")

    logger.info("Loaded %d raw rows from %s", len(df), csv_path.name)
    return df
