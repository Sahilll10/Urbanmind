"""
Junction graph builder — assembles PyTorch Geometric ``Data`` snapshots and temporal sequences.

Pipeline
--------
1. Load event-level feature parquet + text embeddings.
2. Build junction catalog (stable node registry).
3. Construct static multi-relational edges (kNN + corridor + zone + police).
4. Bucket events into temporal snapshots (``snapshot_hours``).
5. Aggregate per-junction node features and labels for each snapshot.
6. Save PyG-compatible tensors and metadata for the training dataset.

Design choices
--------------
* **Static topology** — road connectivity is fixed; only node features evolve over time.
* **Categorical embeddings** — zone/corridor indices are stored separately so the GNN
  learns dense embeddings instead of sparse one-hot vectors (standard graph ML practice).
* **Snapshot bucketing** — 6-hour windows align with operational traffic reporting cycles
  and give the GRU enough temporal resolution without excessive sparsity.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from eatis.graph.config import GraphPipelineConfig, load_graph_config
from eatis.graph.edges import build_edges
from eatis.graph.junction_catalog import build_junction_catalog
from eatis.graph.node_features import (
    CONTINUOUS_FEATURE_NAMES,
    build_text_matrix_for_snapshot,
    load_text_embeddings,
)

logger = logging.getLogger(__name__)


@dataclass
class GraphBuildResult:
    """Artifacts produced by ``build_junction_graph``."""

    catalog: pd.DataFrame
    edge_index: np.ndarray
    edge_attr: np.ndarray
    snapshots: list[Data]
    sequences: list[list[int]]
    zone_vocab_size: int
    corridor_vocab_size: int
    num_nodes: int
    num_snapshots: int
    output_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)


def build_junction_graph(config_path: str | Path) -> GraphBuildResult:
    """
    End-to-end graph construction from processed feature parquet.

    Returns a ``GraphBuildResult`` with in-memory PyG snapshots and writes
    serialized tensors to ``data.graph_output_dir``.
    """
    config = load_graph_config(config_path)
    return build_junction_graph_from_config(config)


def build_junction_graph_from_config(config: GraphPipelineConfig) -> GraphBuildResult:
    """Build junction graph from an already-loaded ``GraphPipelineConfig``."""
    data_cfg = config.data
    graph_cfg = config.graph
    feat_cfg = config.features

    features_path = Path(data_cfg.features_parquet)
    if not features_path.exists():
        raise FileNotFoundError(f"Feature parquet not found: {features_path}")

    events = pd.read_parquet(features_path)
    events["start_datetime"] = pd.to_datetime(events["start_datetime"], utc=True)

    catalog = build_junction_catalog(events)
    catalog_path = Path(data_cfg.catalog_path)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_parquet(catalog_path, index=False)
    logger.info("Saved junction catalog → %s", catalog_path)

    edge_result = build_edges(catalog, graph_cfg)
    zone_vocab_size = int(catalog["zone"].astype(str).nunique())
    corridor_vocab_size = int(catalog["corridor"].astype(str).nunique())

    text_embeddings = load_text_embeddings(events, data_cfg.embeddings_dir)
    text_dim = feat_cfg.text_embedding_dim
    temporal_dim = feat_cfg.temporal_embedding_dim

    snapshot_starts = _snapshot_boundaries(events["start_datetime"], graph_cfg.snapshot_hours)
    snapshots: list[Data] = []

    for snap_start in snapshot_starts:
        snap_end = snap_start + pd.Timedelta(hours=graph_cfg.snapshot_hours)
        data_obj = _build_snapshot_data(
            events=events,
            catalog=catalog,
            snapshot_start=snap_start,
            snapshot_end=snap_end,
            text_embeddings=text_embeddings,
            edge_index=edge_result.edge_index,
            edge_attr=edge_result.edge_attr,
            feature_config=feat_cfg,
            text_dim=text_dim,
            temporal_dim=temporal_dim,
        )
        snapshots.append(data_obj)

    if not snapshots:
        raise ValueError("No temporal snapshots produced — check event datetime range.")

    sequences = build_temporal_sequences(len(snapshots), graph_cfg.sequence_length)
    output_dir = Path(data_cfg.graph_output_dir)
    _save_graph_artifacts(
        output_dir=output_dir,
        catalog=catalog,
        edge_index=edge_result.edge_index,
        edge_attr=edge_result.edge_attr,
        snapshots=snapshots,
        sequences=sequences,
        zone_vocab_size=zone_vocab_size,
        corridor_vocab_size=corridor_vocab_size,
        text_dim=text_dim,
        temporal_dim=temporal_dim,
    )

    metadata = {
        "num_nodes": len(catalog),
        "num_snapshots": len(snapshots),
        "num_sequences": len(sequences),
        "zone_vocab_size": zone_vocab_size,
        "corridor_vocab_size": corridor_vocab_size,
        "continuous_feature_names": list(CONTINUOUS_FEATURE_NAMES),
        "text_dim": text_dim,
        "temporal_dim": temporal_dim,
        "snapshot_hours": graph_cfg.snapshot_hours,
        "sequence_length": graph_cfg.sequence_length,
    }

    logger.info(
        "Graph build complete: %d nodes, %d edges, %d snapshots, %d sequences",
        len(catalog),
        edge_result.num_edges,
        len(snapshots),
        len(sequences),
    )

    return GraphBuildResult(
        catalog=catalog,
        edge_index=edge_result.edge_index,
        edge_attr=edge_result.edge_attr,
        snapshots=snapshots,
        sequences=sequences,
        zone_vocab_size=zone_vocab_size,
        corridor_vocab_size=corridor_vocab_size,
        num_nodes=len(catalog),
        num_snapshots=len(snapshots),
        output_dir=output_dir,
        metadata=metadata,
    )


def build_temporal_sequences(num_snapshots: int, sequence_length: int) -> list[list[int]]:
    """
    Build contiguous snapshot index sequences for the temporal GRU.

    Each sequence is ``[t, t+1, …, t+sequence_length-1]`` — causal, no future leakage.
    """
    if num_snapshots < sequence_length:
        logger.warning(
            "Only %d snapshots for sequence_length=%d — no sequences created.",
            num_snapshots,
            sequence_length,
        )
        return []

    sequences: list[list[int]] = []
    for start in range(num_snapshots - sequence_length + 1):
        sequences.append(list(range(start, start + sequence_length)))
    return sequences


def _snapshot_boundaries(
    datetimes: pd.Series, snapshot_hours: int
) -> list[pd.Timestamp]:
    """Align snapshot grid to the earliest event timestamp."""
    min_ts = datetimes.min().floor(f"{snapshot_hours}h")
    max_ts = datetimes.max()
    starts: list[pd.Timestamp] = []
    current = min_ts
    while current <= max_ts:
        starts.append(current)
        current = current + pd.Timedelta(hours=snapshot_hours)
    return starts


def _build_snapshot_data(
    events: pd.DataFrame,
    catalog: pd.DataFrame,
    snapshot_start: pd.Timestamp,
    snapshot_end: pd.Timestamp,
    text_embeddings: np.ndarray,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    feature_config: Any,
    text_dim: int,
    temporal_dim: int,
) -> Data:
    """Assemble one PyG ``Data`` object for a single temporal snapshot."""
    from eatis.graph.node_features import aggregate_snapshot_features

    (
        x_cont,
        zone_idx,
        corridor_idx,
        y_severity,
        y_delay,
        y_closure,
        active_mask,
        temporal_vec,
    ) = aggregate_snapshot_features(
        events=events,
        catalog=catalog,
        snapshot_start=snapshot_start,
        snapshot_end=snapshot_end,
        text_embeddings=text_embeddings,
        feature_config=feature_config,
    )

    text_matrix = build_text_matrix_for_snapshot(
        events=events,
        catalog=catalog,
        snapshot_start=snapshot_start,
        snapshot_end=snapshot_end,
        text_embeddings=text_embeddings,
        text_dim=text_dim,
    )

    # Broadcast snapshot-level temporal encoding to every node (same clock phase).
    temporal_matrix = np.tile(temporal_vec, (len(catalog), 1))

    return Data(
        x_cont=torch.from_numpy(x_cont),
        zone_idx=torch.from_numpy(zone_idx),
        corridor_idx=torch.from_numpy(corridor_idx),
        text_emb=torch.from_numpy(text_matrix),
        temporal_emb=torch.from_numpy(temporal_matrix),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        y_severity=torch.from_numpy(y_severity),
        y_delay=torch.from_numpy(y_delay),
        y_closure=torch.from_numpy(y_closure),
        active_mask=torch.from_numpy(active_mask),
        num_nodes=len(catalog),
        snapshot_start=str(snapshot_start),
    )


def _save_graph_artifacts(
    output_dir: Path,
    catalog: pd.DataFrame,
    edge_index: np.ndarray,
    edge_attr: np.ndarray,
    snapshots: list[Data],
    sequences: list[list[int]],
    zone_vocab_size: int,
    corridor_vocab_size: int,
    text_dim: int,
    temporal_dim: int,
) -> None:
    """Persist graph tensors for ``JunctionTemporalDataset``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir = output_dir / "snapshots"
    snapshots_dir.mkdir(exist_ok=True)

    np.save(output_dir / "edge_index.npy", edge_index)
    np.save(output_dir / "edge_attr.npy", edge_attr)

    for idx, snap in enumerate(snapshots):
        torch.save(snap, snapshots_dir / f"snapshot_{idx:05d}.pt")

    meta = {
        "num_snapshots": len(snapshots),
        "num_nodes": len(catalog),
        "zone_vocab_size": zone_vocab_size,
        "corridor_vocab_size": corridor_vocab_size,
        "text_dim": text_dim,
        "temporal_dim": temporal_dim,
        "continuous_feature_names": list(CONTINUOUS_FEATURE_NAMES),
        "sequences": sequences,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    catalog.to_parquet(output_dir / "junction_catalog.parquet", index=False)
    logger.info("Saved graph artifacts → %s", output_dir)
