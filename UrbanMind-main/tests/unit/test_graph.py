"""Unit tests for graph construction, dataset, and ST-GAT model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eatis.common.constants import SEVERITY_TO_IDX
from eatis.graph.builder import build_temporal_sequences, build_junction_graph_from_config
from eatis.graph.config import GraphPipelineConfig, GraphDataConfig, GraphBuildConfig, GraphFeatureConfig
from eatis.graph.dataset import JunctionTemporalDataset, collate_temporal_batch
from eatis.graph.edges import build_edges
from eatis.graph.junction_catalog import build_junction_catalog
from eatis.graph.node_features import aggregate_snapshot_features, temporal_encoding
from eatis.models.losses import MultiTaskLoss
from eatis.models.st_gat import STGATModel
from eatis.graph.config import ModelConfig, TrainingConfig


def _synthetic_events(n: int = 40) -> pd.DataFrame:
    """Minimal event frame matching feature pipeline output schema."""
    start = pd.date_range("2024-06-01", periods=n, freq="3h", tz="UTC")
    return pd.DataFrame(
        {
            "id": range(n),
            "latitude": np.linspace(12.91, 13.04, n),
            "longitude": np.linspace(77.51, 77.69, n),
            "start_datetime": start,
            "junction": [f"J-{i % 5}" for i in range(n)],
            "corridor": [f"C-{i % 2}" for i in range(n)],
            "zone": ["Z-A", "Z-B"] * (n // 2),
            "police_station": ["PS-1", "PS-2"] * (n // 2),
            "priority": ["High", "Low"] * (n // 2),
            "historical_congestion_score": np.random.default_rng(0).random(n),
            "historical_event_count": np.random.default_rng(1).integers(1, 20, n),
            "closure_probability": np.random.default_rng(2).random(n),
            "congestion_severity": np.random.choice(
                list(SEVERITY_TO_IDX.keys()), size=n
            ),
            "predicted_delay_minutes": np.random.default_rng(3).uniform(5, 60, n),
            "cluster_id": np.random.default_rng(4).integers(0, 3, n),
            "description_embedding_path": ["dummy"] * n,
        }
    )


def _write_synthetic_graph_artifacts(tmp_path: Path, events: pd.DataFrame) -> GraphPipelineConfig:
    """Build and save graph artifacts in a temp directory."""
    emb_dir = tmp_path / "embeddings"
    emb_dir.mkdir()
    text_dim = 384
    np.save(emb_dir / "description_embeddings.npy", np.random.randn(len(events), text_dim).astype(np.float32))

    parquet_path = tmp_path / "events.parquet"
    events.to_parquet(parquet_path, index=False)

    graph_dir = tmp_path / "graphs"
    config = GraphPipelineConfig(
        data=GraphDataConfig(
            features_parquet=str(parquet_path),
            embeddings_dir=str(emb_dir),
            graph_output_dir=str(graph_dir),
            catalog_path=str(tmp_path / "catalog.parquet"),
        ),
        graph=GraphBuildConfig(snapshot_hours=6, sequence_length=2, knn_k=3, max_edge_distance_km=10.0),
        features=GraphFeatureConfig(text_embedding_dim=text_dim, temporal_embedding_dim=8),
        model=ModelConfig(hidden_dim=32, gat_heads=2, num_gat_layers=2),
        training=TrainingConfig(batch_size=2, epochs=1),
    )
    build_junction_graph_from_config(config)
    return config


def test_temporal_encoding_dim() -> None:
    vec = temporal_encoding(pd.Timestamp("2024-01-01 08:30", tz="UTC"), dim=8)
    assert vec.shape == (8,)
    assert vec.dtype == np.float32


def test_build_junction_catalog() -> None:
    events = _synthetic_events(20)
    catalog = build_junction_catalog(events)
    assert len(catalog) == 5
    assert {"junction_id", "latitude", "longitude", "corridor", "zone"}.issubset(catalog.columns)


def test_build_edges() -> None:
    events = _synthetic_events(20)
    catalog = build_junction_catalog(events)
    result = build_edges(catalog, GraphBuildConfig(knn_k=3, max_edge_distance_km=10.0))
    assert result.edge_index.shape[0] == 2
    assert result.edge_attr.shape[1] == 5  # distance + 4 edge types
    assert result.num_edges > 0


def test_build_temporal_sequences() -> None:
    seqs = build_temporal_sequences(num_snapshots=5, sequence_length=2)
    assert len(seqs) == 4
    assert seqs[0] == [0, 1]


def test_graph_pipeline_and_model_forward(tmp_path: Path) -> None:
    events = _synthetic_events(48)
    config = _write_synthetic_graph_artifacts(tmp_path, events)

    train_ds = JunctionTemporalDataset(config.data.graph_output_dir, split="train")
    assert len(train_ds) > 0

    sample = train_ds[0]
    batch = collate_temporal_batch([sample, train_ds[min(1, len(train_ds) - 1)]])

    model = STGATModel(
        model_config=config.model,
        num_continuous=8,
        zone_vocab_size=train_ds.zone_vocab_size,
        corridor_vocab_size=train_ds.corridor_vocab_size,
        text_dim=train_ds.text_dim,
        temporal_dim=train_ds.temporal_dim,
    )

    outputs = model(
        snapshot_batches=[sb for sb in batch["snapshot_batches"]],
        batch_size=batch["batch_size"],
        num_nodes=batch["num_nodes"],
    )

    assert outputs.severity_logits.shape == (batch["batch_size"], batch["num_nodes"], 4)
    assert outputs.delay_pred.shape == (batch["batch_size"], batch["num_nodes"], 1)
    assert outputs.closure_logits.shape == (batch["batch_size"], batch["num_nodes"], 1)


def test_multitask_loss() -> None:
    b, n, c = 2, 5, 4
    criterion = MultiTaskLoss()
    sev = torch.randn(b, n, c)
    delay = torch.randn(b, n, 1)
    closure = torch.randn(b, n, 1)
    y_sev = torch.randint(0, c, (b, n))
    y_delay = torch.rand(b, n)
    y_closure = torch.rand(b, n)
    mask = torch.zeros(b, n, dtype=torch.bool)
    mask[:, :2] = True

    out = criterion(sev, delay, closure, y_sev, y_delay, y_closure, mask)
    assert out.total.ndim == 0
    assert out.total.item() >= 0


def test_aggregate_snapshot_features() -> None:
    events = _synthetic_events(10)
    catalog = build_junction_catalog(events)
    text_emb = np.random.randn(len(events), 384).astype(np.float32)
    snap_start = events["start_datetime"].min().floor("6h")
    snap_end = snap_start + pd.Timedelta(hours=6)

    result = aggregate_snapshot_features(
        events, catalog, snap_start, snap_end, text_emb, GraphFeatureConfig()
    )
    x_cont, zone_idx, corridor_idx, y_sev, y_delay, y_closure, active, temporal = result
    assert x_cont.shape == (len(catalog), 8)
    assert zone_idx.shape == (len(catalog),)
    assert temporal.shape == (8,)
