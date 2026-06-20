"""Configuration loading and pipeline metadata schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    raw_csv_path: str
    output_dir: str = "data/processed"
    embeddings_dir: str = "data/processed/embeddings"


class CleaningConfig(BaseModel):
    lat_min: float = 12.75
    lat_max: float = 13.35
    lon_min: float = 77.25
    lon_max: float = 77.85
    zero_coord_sentinel: bool = True
    coord_iqr_multiplier: float = 3.0
    duplicate_subset: list[str] = Field(
        default_factory=lambda: [
            "latitude",
            "longitude",
            "start_datetime",
            "event_cause",
            "corridor",
        ]
    )


class TemporalConfig(BaseModel):
    country: str = "IN"
    subdiv: str = "KA"
    peak_hours: list[list[int]] = Field(default_factory=lambda: [[8, 10], [17, 20]])
    rush_hours: list[list[int]] = Field(default_factory=lambda: [[7, 10], [16, 19]])
    night_hours: list[list[int]] = Field(default_factory=lambda: [[22, 24], [0, 6]])
    duration_iqr_multiplier: float = 3.0
    max_duration_minutes: float = 7 * 24 * 60
    duration_min_periods: int = 100


class SpatialConfig(BaseModel):
    city_center_lat: float = 12.9716
    city_center_lon: float = 77.5946
    dbscan: dict[str, Any] = Field(default_factory=lambda: {"eps_km": 1.5, "min_samples": 5})
    kmeans: dict[str, Any] = Field(default_factory=lambda: {"n_clusters": 12, "random_state": 42})
    neighbor_radius_km: float = 2.0


class HistoricalConfig(BaseModel):
    rolling_windows_hours: list[int] = Field(default_factory=lambda: [1, 6, 24, 168])
    min_periods: int = 1


class TextConfig(BaseModel):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    text_columns: list[str] = Field(default_factory=lambda: ["description", "event_cause"])


class TargetsConfig(BaseModel):
    severity_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "priority": 0.30,
            "road_closure": 0.25,
            "duration": 0.15,
            "historical_frequency": 0.15,
            "event_type": 0.15,
        }
    )
    severity_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"low": 0.35, "medium": 0.55, "high": 0.75}
    )
    event_type_weights: dict[str, float] = Field(
        default_factory=lambda: {"planned": 0.90, "unplanned": 0.55}
    )
    event_cause_weights: dict[str, float] = Field(default_factory=dict)
    event_cause_blend: float = 0.65
    priority_weights: dict[str, float] = Field(
        default_factory=lambda: {"High": 1.0, "Low": 0.35}
    )
    delay: dict[str, float] = Field(
        default_factory=lambda: {
            "base_minutes": 8.0,
            "severity_multiplier": 45.0,
            "closure_bonus": 20.0,
            "duration_weight": 0.35,
        }
    )


class FeaturePipelineConfig(BaseModel):
    data: DataConfig
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    temporal: TemporalConfig = Field(default_factory=TemporalConfig)
    spatial: SpatialConfig = Field(default_factory=SpatialConfig)
    historical: HistoricalConfig = Field(default_factory=HistoricalConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    targets: TargetsConfig


def load_config(path: str | Path) -> FeaturePipelineConfig:
    """Load YAML configuration into a typed Pydantic model."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return FeaturePipelineConfig.model_validate(raw)
