"""Tests for data cleaning transformations."""

from __future__ import annotations

import pandas as pd

from eatis.common.config import CleaningConfig
from eatis.preprocessing.cleaners import clean_events


def _sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["A1", "A2", "A2", "A3", "A4"],
            "event_type": ["unplanned", "planned", "planned", "unplanned", "unplanned"],
            "latitude": [12.97, 12.98, 12.98, 0.0, 12.97],
            "longitude": [77.59, 77.60, 77.60, 0.0, 77.59],
            "event_cause": ["accident", "public_event", "public_event", "others", "accident"],
            "requires_road_closure": ["TRUE", "FALSE", "FALSE", "FALSE", "TRUE"],
            "start_datetime": [
                "2024-03-01 10:00:00+00",
                "2024-03-01 11:00:00+00",
                "2024-03-01 11:00:00+00",
                "2024-03-01 12:00:00+00",
                "2024-03-01 13:00:00+00",
            ],
            "end_datetime": [None, None, None, None, None],
            "status": ["closed"] * 5,
            "description": ["crash", "match", "match", "note", "crash"],
            "corridor": ["ORR East 1"] * 5,
            "priority": ["High", "High", "High", "Low", "High"],
            "police_station": ["PS-1"] * 5,
            "zone": ["ZONE-1"] * 5,
            "junction": ["J-1"] * 5,
            "resolved_datetime": [None] * 5,
            "closed_datetime": [None] * 5,
            "modified_datetime": [None] * 5,
        }
    )


def test_clean_events_drops_sentinel_coords_and_duplicate_ids() -> None:
    cleaned, report = clean_events(_sample_raw(), CleaningConfig())

    assert len(cleaned) == 3
    assert report.duplicate_ids_removed == 1
    assert report.missing_coord_dropped >= 1
    assert cleaned["requires_road_closure"].dtype == bool
    assert bool(cleaned.loc[cleaned["id"] == "A1", "requires_road_closure"].iloc[0]) is True


def test_clean_events_parses_utc_datetimes() -> None:
    cleaned, _ = clean_events(_sample_raw(), CleaningConfig())
    assert cleaned["start_datetime"].dt.tz is not None
