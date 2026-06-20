"""Geospatial helpers used across spatial and historical feature modules."""

from __future__ import annotations

import numpy as np

from eatis.common.constants import EARTH_RADIUS_KM


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Great-circle distance in kilometres between (lat, lon) point pairs."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def lat_lon_to_radians(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Stack latitude/longitude as radian coordinates for haversine DBSCAN."""
    return np.column_stack([np.radians(lat), np.radians(lon)])
