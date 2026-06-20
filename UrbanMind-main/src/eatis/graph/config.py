"""Typed configuration for graph construction and GNN training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class GraphDataConfig(BaseModel):
    features_parquet: str
    embeddings_dir: str
    graph_output_dir: str = "data/processed/graphs"
    catalog_path: str = "data/processed/junction_catalog.parquet"


class GraphBuildConfig(BaseModel):
    snapshot_hours: int = 6
    sequence_length: int = 4
    knn_k: int = 6
    max_edge_distance_km: float = 5.0
    semantic_neighbor_k: int = 4


class GraphFeatureConfig(BaseModel):
    text_embedding_dim: int = 384
    temporal_embedding_dim: int = 8


class ModelConfig(BaseModel):
    hidden_dim: int = 128
    gat_heads: int = 4
    gat_dropout: float = 0.2
    gru_layers: int = 1
    mlp_dropout: float = 0.3
    num_gat_layers: int = 2
    zone_embed_dim: int = 16
    corridor_embed_dim: int = 16


class TrainingConfig(BaseModel):
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    patience: int = 10
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    loss_weights: dict[str, float] = Field(
        default_factory=lambda: {"severity": 1.0, "delay": 0.5, "closure": 0.5}
    )
    device: str = "auto"
    checkpoint_dir: str = "data/processed/checkpoints"


class GraphPipelineConfig(BaseModel):
    data: GraphDataConfig
    graph: GraphBuildConfig = Field(default_factory=GraphBuildConfig)
    features: GraphFeatureConfig = Field(default_factory=GraphFeatureConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)


def load_graph_config(path: str | Path) -> GraphPipelineConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)
    return GraphPipelineConfig.model_validate(raw)
