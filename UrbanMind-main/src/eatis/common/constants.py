"""Shared constants for the EATIS preprocessing pipeline."""

from __future__ import annotations

SEVERITY_LABELS: tuple[str, ...] = ("Low", "Medium", "High", "Critical")

SEVERITY_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(SEVERITY_LABELS)}

IDX_TO_SEVERITY: dict[int, str] = {idx: label for label, idx in SEVERITY_TO_IDX.items()}

# Edge-type identifiers used in edge_attr construction.
EDGE_TYPE_KNN: int = 0
EDGE_TYPE_CORRIDOR: int = 1
EDGE_TYPE_ZONE: int = 2
EDGE_TYPE_POLICE: int = 3
NUM_EDGE_TYPES: int = 4

# Columns retained after cleaning for downstream feature engineering.
CORE_EVENT_COLUMNS: tuple[str, ...] = (
    "id",
    "event_type",
    "latitude",
    "longitude",
    "event_cause",
    "requires_road_closure",
    "start_datetime",
    "end_datetime",
    "status",
    "description",
    "corridor",
    "priority",
    "police_station",
    "zone",
    "junction",
    "resolved_datetime",
    "closed_datetime",
    "modified_datetime",
)

EARTH_RADIUS_KM: float = 6371.0
