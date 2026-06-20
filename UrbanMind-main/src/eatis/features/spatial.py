"""
Spatial feature engineering using event coordinates.

Features
--------
dbscan_cluster_id, kmeans_cluster_id, cluster_id (primary = DBSCAN),
distance_to_city_center_km, neighboring_event_density
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import BallTree

from eatis.common.geo import EARTH_RADIUS_KM, haversine_km, lat_lon_to_radians

if TYPE_CHECKING:
    from eatis.common.config import SpatialConfig

logger = logging.getLogger(__name__)

NOISE_CLUSTER_ID: int = -1


def _fit_dbscan(lat: np.ndarray, lon: np.ndarray, config: SpatialConfig) -> np.ndarray:
    """
    Density-based spatial clustering with haversine metric.

    `eps` is converted from kilometres to radians for sklearn's haversine metric.
    Noise points receive label -1.
    """
    coords_rad = lat_lon_to_radians(lat, lon)
    eps_rad = config.dbscan["eps_km"] / EARTH_RADIUS_KM
    model = DBSCAN(
        eps=eps_rad,
        min_samples=config.dbscan["min_samples"],
        metric="haversine",
        algorithm="ball_tree",
    )
    return model.fit_predict(coords_rad)


def _fit_kmeans(lat: np.ndarray, lon: np.ndarray, config: SpatialConfig) -> np.ndarray:
    """
    Partition the city into K geographic zones.

    Lat/lon are scaled to approximate kilometres from the configured city centre
    so Euclidean KMeans aligns with ground distance.
    """
    centre_lat = config.city_center_lat
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(centre_lat))
    x = (lat - centre_lat) * km_per_deg_lat
    y = (lon - config.city_center_lon) * km_per_deg_lon
    coords_km = np.column_stack([x, y])

    model = KMeans(
        n_clusters=config.kmeans["n_clusters"],
        random_state=config.kmeans["random_state"],
        n_init=10,
    )
    return model.fit_predict(coords_km)


def _neighbor_density(
    lat: np.ndarray,
    lon: np.ndarray,
    timestamps: pd.Series,
    radius_km: float,
    window_hours: float = 24.0,
) -> np.ndarray:
    """
    Count neighbouring events within `radius_km` occurring in a ±window/2 time band.

    Uses BallTree haversine queries for O(n log n) spatial lookups per snapshot.
    """
    coords_rad = lat_lon_to_radians(lat, lon)
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = radius_km / EARTH_RADIUS_KM

    ts = timestamps.values.astype("datetime64[ns]")
    counts = np.zeros(len(lat), dtype=np.float32)
    window = np.timedelta64(int(window_hours * 3600 / 2), "s")

    for idx in range(len(lat)):
        spatial_idx = tree.query_radius(coords_rad[idx : idx + 1], r=radius_rad)[0]
        spatial_idx = spatial_idx[spatial_idx != idx]
        if len(spatial_idx) == 0:
            continue
        time_delta = np.abs(ts[spatial_idx] - ts[idx])
        counts[idx] = float(np.sum(time_delta <= window))

    return counts


def build_spatial_features(df: pd.DataFrame, config: SpatialConfig) -> pd.DataFrame:
    """Add clustering, centrality, and local density features."""
    frame = df.copy()
    lat = frame["latitude"].to_numpy(dtype=np.float64)
    lon = frame["longitude"].to_numpy(dtype=np.float64)

    frame["dbscan_cluster_id"] = _fit_dbscan(lat, lon, config)
    frame["kmeans_cluster_id"] = _fit_kmeans(lat, lon, config)
    # Primary cluster label for downstream models — DBSCAN captures event hotspots.
    frame["cluster_id"] = frame["dbscan_cluster_id"]

    frame["distance_to_city_center_km"] = haversine_km(
        lat,
        lon,
        config.city_center_lat,
        config.city_center_lon,
    )

    frame["neighboring_event_density"] = _neighbor_density(
        lat,
        lon,
        frame["start_datetime"],
        radius_km=config.neighbor_radius_km,
    )

    n_dbscan_clusters = frame.loc[frame["dbscan_cluster_id"] != NOISE_CLUSTER_ID, "dbscan_cluster_id"].nunique()
    logger.info(
        "Spatial features: DBSCAN clusters=%d, KMeans k=%d",
        n_dbscan_clusters,
        config.kmeans["n_clusters"],
    )
    return frame
