"""
Graph edge construction for junction-level road networks.

Edge types (multi-relational, stored in edge_attr):
  0 — k-nearest neighbour (GPS BallTree)
  1 — same corridor
  2 — same zone
  3 — same police station

Each directed edge stores:
  - normalised haversine distance
  - one-hot edge type (4 dims)

Design choice: topology is **static** across temporal snapshots because
road connectivity does not change; only node features evolve over time.
This mirrors production ITS systems where the digital twin graph is stable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree, NearestNeighbors

from eatis.common.constants import (
    EDGE_TYPE_CORRIDOR,
    EDGE_TYPE_KNN,
    EDGE_TYPE_POLICE,
    EDGE_TYPE_ZONE,
    NUM_EDGE_TYPES,
)
from eatis.common.geo import EARTH_RADIUS_KM, lat_lon_to_radians

if TYPE_CHECKING:
    from eatis.graph.config import GraphBuildConfig

logger = logging.getLogger(__name__)


@dataclass
class EdgeBuildResult:
    """Container for PyG-compatible edge tensors and metadata."""

    edge_index: np.ndarray  # shape (2, E)
    edge_attr: np.ndarray  # shape (E, 1 + NUM_EDGE_TYPES)
    num_edges: int


def build_edges(catalog: pd.DataFrame, config: GraphBuildConfig) -> EdgeBuildResult:
    """
    Construct multi-relational junction edges.

    Parameters
    ----------
    catalog : pd.DataFrame
        Junction registry with lat/lon and categorical attributes.
    config : GraphBuildConfig
        kNN and semantic linking hyperparameters.

    Returns
    -------
    EdgeBuildResult
        Unique directed edges with concatenated attributes.
    """
    n_nodes = len(catalog)
    lat = catalog["latitude"].to_numpy(dtype=np.float64)
    lon = catalog["longitude"].to_numpy(dtype=np.float64)

    edge_records: list[tuple[int, int, float, int]] = []

    edge_records.extend(_knn_edges(lat, lon, config))
    edge_records.extend(_semantic_group_edges(catalog, "corridor", EDGE_TYPE_CORRIDOR, config))
    edge_records.extend(_semantic_group_edges(catalog, "zone", EDGE_TYPE_ZONE, config))
    edge_records.extend(
        _semantic_group_edges(catalog, "police_station", EDGE_TYPE_POLICE, config)
    )

    if not edge_records:
        raise ValueError("No edges constructed — check junction catalog and config.")

    # Deduplicate directed edges; keep minimum distance when types differ.
    deduped = _deduplicate_edges(edge_records)
    edge_index = np.array([[src, dst] for src, dst, _, _ in deduped], dtype=np.int64).T

    distances = np.array([dist for _, _, dist, _ in deduped], dtype=np.float32)
    types = np.array([etype for _, _, _, etype in deduped], dtype=np.int64)
    dist_norm = distances / max(config.max_edge_distance_km, distances.max())

    type_onehot = np.zeros((len(deduped), NUM_EDGE_TYPES), dtype=np.float32)
    type_onehot[np.arange(len(types)), types] = 1.0
    edge_attr = np.concatenate([dist_norm.reshape(-1, 1), type_onehot], axis=1)

    logger.info(
        "Built %d directed edges for %d junction nodes (kNN + corridor + zone + police)",
        edge_index.shape[1],
        n_nodes,
    )
    return EdgeBuildResult(edge_index=edge_index, edge_attr=edge_attr, num_edges=edge_index.shape[1])


def _knn_edges(
    lat: np.ndarray, lon: np.ndarray, config: GraphBuildConfig
) -> list[tuple[int, int, float, int]]:
    """Connect each junction to k GPS-nearest neighbours within max distance."""
    coords_rad = lat_lon_to_radians(lat, lon)
    nn = NearestNeighbors(
        n_neighbors=min(config.knn_k + 1, len(lat)),
        metric="haversine",
        algorithm="ball_tree",
    )
    nn.fit(coords_rad)
    distances_rad, indices = nn.kneighbors(coords_rad)

    edges: list[tuple[int, int, float, int]] = []
    for src in range(len(lat)):
        for dist_rad, dst in zip(distances_rad[src, 1:], indices[src, 1:]):
            dist_km = float(dist_rad * EARTH_RADIUS_KM)
            if dist_km <= config.max_edge_distance_km:
                edges.append((src, int(dst), dist_km, EDGE_TYPE_KNN))
                edges.append((int(dst), src, dist_km, EDGE_TYPE_KNN))
    return edges


def _semantic_group_edges(
    catalog: pd.DataFrame,
    column: str,
    edge_type: int,
    config: GraphBuildConfig,
) -> list[tuple[int, int, float, int]]:
    """
    Link junctions sharing a categorical attribute (corridor / zone / station).

    Within each group, connect each node to its k nearest geographic neighbours
    to avoid O(n²) cliques on large zones while preserving local connectivity.
    """
    lat = catalog["latitude"].to_numpy(dtype=np.float64)
    lon = catalog["longitude"].to_numpy(dtype=np.float64)
    edges: list[tuple[int, int, float, int]] = []

    for _, group in catalog.groupby(column):
        if len(group) < 2:
            continue
        idx = group.index.to_numpy(dtype=np.int64)
        g_lat, g_lon = lat[idx], lon[idx]
        k = min(config.semantic_neighbor_k + 1, len(idx))
        coords_rad = lat_lon_to_radians(g_lat, g_lon)
        tree = BallTree(coords_rad, metric="haversine")

        for local_i, global_i in enumerate(idx):
            dist_rad, neighbours = tree.query(coords_rad[local_i : local_i + 1], k=k)
            for dist_r, local_j in zip(dist_rad[0, 1:], neighbours[0, 1:]):
                global_j = int(idx[int(local_j)])
                dist_km = float(dist_r * EARTH_RADIUS_KM)
                if dist_km <= config.max_edge_distance_km:
                    edges.append((int(global_i), global_j, dist_km, edge_type))
    return edges


def _deduplicate_edges(
    records: list[tuple[int, int, float, int]],
) -> list[tuple[int, int, float, int]]:
    """Keep one record per (src, dst), preferring the shortest distance."""
    best: dict[tuple[int, int], tuple[int, int, float, int]] = {}
    for record in records:
        key = (record[0], record[1])
        if key not in best or record[2] < best[key][2]:
            best[key] = record
    return list(best.values())
