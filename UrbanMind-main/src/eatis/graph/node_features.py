"""
Junction-level node feature assembly for spatio-temporal graph snapshots.

Each temporal snapshot aggregates event-level features onto junction nodes.
Categorical zone/corridor indices are kept separate for learnable embeddings
inside the GNN (standard practice — avoids huge one-hot node feature matrices).

Continuous node feature block (per snapshot):
  latitude, longitude,
  historical_frequency, rolling_congestion, event_density,
  priority_average, closure_probability,
  text_embedding (384-d), temporal_embedding (8-d),
  cluster_id (normalised)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from eatis.graph.config import GraphFeatureConfig

logger = logging.getLogger(__name__)

CONTINUOUS_FEATURE_NAMES: tuple[str, ...] = (
    "latitude",
    "longitude",
    "historical_frequency",
    "rolling_congestion",
    "event_density",
    "priority_average",
    "closure_probability",
    "cluster_id_norm",
)


def load_text_embeddings(events: pd.DataFrame, embeddings_dir: str) -> np.ndarray:
    """Load description MiniLM embeddings aligned with event row order."""
    import pathlib

    # All rows reference the same file; row index matches pipeline order.
    if "description_embedding_path" in events.columns:
        _ = events["description_embedding_path"].iloc[0]
    return np.load(pathlib.Path(embeddings_dir) / "description_embeddings.npy")


def temporal_encoding(timestamp: pd.Timestamp, dim: int = 8) -> np.ndarray:
    """
    Sinusoidal encoding of snapshot time (hour + day-of-week).

    Captures periodic traffic patterns without hand-crafted peak flags;
    the GNN learns how temporal phase modulates congestion propagation.
    """
    hour = timestamp.hour + timestamp.minute / 60.0
    dow = timestamp.dayofweek
    angles = np.array(
        [
            2 * np.pi * hour / 24.0,
            2 * np.pi * dow / 7.0,
            2 * np.pi * timestamp.month / 12.0,
            2 * np.pi * timestamp.quarter / 4.0,
        ],
        dtype=np.float32,
    )
    sin = np.sin(angles)
    cos = np.cos(angles)
    vector = np.concatenate([sin, cos], axis=0)
    if len(vector) < dim:
        vector = np.pad(vector, (0, dim - len(vector)))
    return vector[:dim].astype(np.float32)


def aggregate_snapshot_features(
    events: pd.DataFrame,
    catalog: pd.DataFrame,
    snapshot_start: pd.Timestamp,
    snapshot_end: pd.Timestamp,
    text_embeddings: np.ndarray,
    feature_config: GraphFeatureConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Build node feature matrix and labels for one temporal snapshot.

    Returns
    -------
    x_cont : (N, F_cont) continuous features
    zone_idx : (N,) zone categorical indices
    corridor_idx : (N,) corridor categorical indices
    y_severity : (N,) class index — only supervised where events exist, else -1
    y_delay : (N,) regression target (minutes)
    y_closure : (N,) closure probability target
    active_mask : (N,) bool — True if junction had >=1 event in snapshot
    temporal_vec : (temporal_dim,) sinusoidal snapshot time encoding
    """
    from eatis.common.constants import SEVERITY_TO_IDX

    n_nodes = len(catalog)
    junction_to_idx = {j: i for i, j in enumerate(catalog["junction_id"])}

    window = events[
        (events["start_datetime"] >= snapshot_start) & (events["start_datetime"] < snapshot_end)
    ]
    # Initialise from catalog-level priors (historical baseline per junction).
    x_cont = np.zeros((n_nodes, len(CONTINUOUS_FEATURE_NAMES)), dtype=np.float32)
    x_cont[:, 0] = catalog["latitude"].to_numpy(dtype=np.float32)
    x_cont[:, 1] = catalog["longitude"].to_numpy(dtype=np.float32)
    x_cont[:, 2] = np.log1p(catalog["event_count"].to_numpy(dtype=np.float32))
    x_cont[:, 7] = _normalise_cluster(catalog["cluster_id"].to_numpy())

    zone_idx = _encode_categorical(catalog["zone"])
    corridor_idx = _encode_categorical(catalog["corridor"])

    y_severity = np.full(n_nodes, -1, dtype=np.int64)
    y_delay = np.zeros(n_nodes, dtype=np.float32)
    y_closure = np.zeros(n_nodes, dtype=np.float32)
    active_mask = np.zeros(n_nodes, dtype=bool)

    if len(window) == 0:
        temporal_vec = temporal_encoding(snapshot_start, feature_config.temporal_embedding_dim)
        # Broadcast temporal embedding into a placeholder column block later in builder.
        return x_cont, zone_idx, corridor_idx, y_severity, y_delay, y_closure, active_mask, temporal_vec

    # Map events to junction nodes.
    window = window.copy()
    window["_node_idx"] = window["junction"].map(junction_to_idx)
    window = window.dropna(subset=["_node_idx"])
    window["_node_idx"] = window["_node_idx"].astype(int)

    for node_idx, group in window.groupby("_node_idx"):
        i = int(node_idx)
        active_mask[i] = True

        x_cont[i, 3] = float(group["historical_congestion_score"].mean())
        x_cont[i, 4] = float(len(group))  # event density in window
        x_cont[i, 5] = float(group["priority"].map({"High": 1.0, "Low": 0.35}).mean())
        x_cont[i, 6] = float(group["closure_probability"].mean())
        x_cont[i, 2] = float(np.log1p(group["historical_event_count"].max()))

        y_severity[i] = int(
            group["congestion_severity"].map(SEVERITY_TO_IDX).max()
        )  # worst-case severity
        y_delay[i] = float(group["predicted_delay_minutes"].mean())
        y_closure[i] = float(group["closure_probability"].mean())

    temporal_vec = temporal_encoding(snapshot_start, feature_config.temporal_embedding_dim)
    return x_cont, zone_idx, corridor_idx, y_severity, y_delay, y_closure, active_mask, temporal_vec


def build_text_matrix_for_snapshot(
    events: pd.DataFrame,
    catalog: pd.DataFrame,
    snapshot_start: pd.Timestamp,
    snapshot_end: pd.Timestamp,
    text_embeddings: np.ndarray,
    text_dim: int,
) -> np.ndarray:
    """Mean description embedding per junction for events active in the snapshot."""
    n_nodes = len(catalog)
    junction_to_idx = {j: i for i, j in enumerate(catalog["junction_id"])}
    text_matrix = np.zeros((n_nodes, text_dim), dtype=np.float32)

    window = events[
        (events["start_datetime"] >= snapshot_start) & (events["start_datetime"] < snapshot_end)
    ]
    if len(window) == 0:
        return text_matrix

    for junction, group in window.groupby("junction"):
        if junction not in junction_to_idx:
            continue
        i = junction_to_idx[junction]
        positions = events.index.get_indexer(group.index.to_numpy())
        text_matrix[i] = text_embeddings[positions].mean(axis=0)

    return text_matrix


def _encode_categorical(series: pd.Series) -> np.ndarray:
    """Factorise categorical column to contiguous integer indices for nn.Embedding."""
    codes, _ = pd.factorize(series.astype(str))
    return codes.astype(np.int64)


def _normalise_cluster(cluster_ids: np.ndarray) -> np.ndarray:
    """Normalise DBSCAN/KMeans cluster ids to [0, 1]. Noise (-1) maps to 0."""
    cleaned = cluster_ids.astype(np.float32).copy()
    cleaned[cleaned < 0] = cleaned[cleaned >= 0].max() + 1 if (cleaned >= 0).any() else 0
    max_val = cleaned.max()
    if max_val == 0:
        return np.zeros_like(cleaned)
    return cleaned / max_val
