"""Tests for temporal, spatial, and target feature builders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eatis.common.config import HistoricalConfig, SpatialConfig, TargetsConfig, TemporalConfig
from eatis.features.spatial import build_spatial_features
from eatis.features.targets import build_targets, validate_targets
from eatis.features.temporal import build_temporal_features


def _clean_frame() -> pd.DataFrame:
    start = pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "latitude": np.linspace(12.90, 13.05, 20),
            "longitude": np.linspace(77.50, 77.70, 20),
            "start_datetime": start,
            "end_datetime": start + pd.Timedelta(hours=2),
            "event_type": ["unplanned"] * 18 + ["planned"] * 2,
            "event_cause": ["vehicle_breakdown"] * 10 + ["accident"] * 10,
            "requires_road_closure": [False] * 15 + [True] * 5,
            "priority": ["Low"] * 10 + ["High"] * 10,
            "junction": [f"J-{i % 4}" for i in range(20)],
            "corridor": [f"C-{i % 3}" for i in range(20)],
            "zone": ["Z-1"] * 20,
            "description": ["event"] * 20,
        }
    )


def test_temporal_features_columns() -> None:
    frame = build_temporal_features(_clean_frame(), TemporalConfig())
    expected = {
        "hour",
        "day_of_week",
        "month",
        "quarter",
        "weekend",
        "is_peak_hour",
        "is_rush_hour",
        "is_night",
        "is_holiday",
        "duration_minutes",
    }
    assert expected.issubset(set(frame.columns))
    assert frame["duration_minutes"].between(0, 7 * 24 * 60).all()


def test_spatial_features_cluster_ids() -> None:
    frame = build_spatial_features(_clean_frame(), SpatialConfig())
    assert "dbscan_cluster_id" in frame.columns
    assert "kmeans_cluster_id" in frame.columns
    assert "cluster_id" in frame.columns
    assert "distance_to_city_center_km" in frame.columns
    assert "neighboring_event_density" in frame.columns


def test_targets_severity_and_delay() -> None:
    from eatis.features.historical import build_historical_features

    frame = build_temporal_features(_clean_frame(), TemporalConfig())
    frame = build_historical_features(frame, HistoricalConfig())
    frame = build_targets(frame, TargetsConfig())
    validate_targets(frame)

    assert set(frame["congestion_severity"].unique()).issubset({"Low", "Medium", "High", "Critical"})
    assert frame["predicted_delay_minutes"].min() >= 0
    assert frame["closure_probability"].between(0, 1).all()
