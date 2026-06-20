"""
Spatio-Temporal Graph Attention Network (ST-GAT) for junction traffic prediction.

Architecture
------------
Input (per node, per snapshot)
  ├── continuous features  (lat, lon, freq, congestion, density, …)
  ├── zone / corridor nn.Embedding lookups
  ├── text embedding       (MiniLM 384-d, mean-pooled per junction)
  └── temporal embedding   (sinusoidal snapshot clock)

↓  Linear projection → hidden_dim

↓  Graph Attention Layer  (multi-head, edge-aware)
↓  Graph Attention Layer  (multi-head, edge-aware)

   GAT performs attention-weighted message passing over the static road graph.
   Edge attributes (GPS distance + relation type) modulate attention scores,
   letting the model distinguish geographic proximity from administrative grouping.

↓  GRU Layer  (temporal, per-node)

   For each junction, the GRU reads the sequence of GAT outputs across
   ``sequence_length`` snapshots.  This captures congestion propagation and
   event evolution without breaking the spatial graph structure at each step.

↓  Dropout

↓  Global Mean Pooling  (over GRU time steps)

   We pool the GRU hidden states across the temporal dimension (not across nodes)
   so each junction retains its own embedding for node-level multi-task heads.

↓  Shared Embedding  (MLP bottleneck)

↓  Three Prediction Heads
  1. Congestion Severity   — 4-class logits
  2. Delay Prediction      — scalar regression
  3. Road Closure Prob.    — scalar logit (BCE)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import GATConv

from eatis.common.constants import NUM_EDGE_TYPES
from eatis.graph.config import ModelConfig


@dataclass
class STGATOutput:
    """Forward-pass outputs from all three prediction heads."""

    severity_logits: torch.Tensor  # (B, N, num_classes)
    delay_pred: torch.Tensor  # (B, N, 1)
    closure_logits: torch.Tensor  # (B, N, 1)
    node_embeddings: torch.Tensor  # (B, N, hidden_dim)


class NodeFeatureEncoder(nn.Module):
    """
    Fuse heterogeneous node features into a unified hidden representation.

    Zone and corridor are embedded rather than one-hot encoded to keep the
    input dimension manageable and allow the model to learn semantic similarity
    between administratively related junctions.
    """

    def __init__(
        self,
        num_continuous: int,
        zone_vocab_size: int,
        corridor_vocab_size: int,
        text_dim: int,
        temporal_dim: int,
        zone_embed_dim: int,
        corridor_embed_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.zone_embed = nn.Embedding(zone_vocab_size, zone_embed_dim)
        self.corridor_embed = nn.Embedding(corridor_vocab_size, corridor_embed_dim)

        input_dim = num_continuous + zone_embed_dim + corridor_embed_dim + text_dim + temporal_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        x_cont: torch.Tensor,
        zone_idx: torch.Tensor,
        corridor_idx: torch.Tensor,
        text_emb: torch.Tensor,
        temporal_emb: torch.Tensor,
    ) -> torch.Tensor:
        zone_vec = self.zone_embed(zone_idx)
        corridor_vec = self.corridor_embed(corridor_idx)
        fused = torch.cat([x_cont, zone_vec, corridor_vec, text_emb, temporal_emb], dim=-1)
        return self.projection(fused)


class STGATModel(nn.Module):
    """
    Spatio-Temporal Graph Attention Network with multi-task heads.

    Parameters
    ----------
    model_config : ModelConfig
        Hidden size, GAT heads, dropout, etc.
    num_continuous : int
        Dimension of continuous node feature block.
    zone_vocab_size, corridor_vocab_size : int
        Vocabulary sizes for categorical embeddings.
    text_dim, temporal_dim : int
        Dimensions of text and temporal embedding blocks.
    num_severity_classes : int
        Number of congestion severity classes (default 4).
    """

    def __init__(
        self,
        model_config: ModelConfig,
        num_continuous: int,
        zone_vocab_size: int,
        corridor_vocab_size: int,
        text_dim: int,
        temporal_dim: int,
        num_severity_classes: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = model_config.hidden_dim
        self.num_severity_classes = num_severity_classes

        self.encoder = NodeFeatureEncoder(
            num_continuous=num_continuous,
            zone_vocab_size=zone_vocab_size,
            corridor_vocab_size=corridor_vocab_size,
            text_dim=text_dim,
            temporal_dim=temporal_dim,
            zone_embed_dim=model_config.zone_embed_dim,
            corridor_embed_dim=model_config.corridor_embed_dim,
            hidden_dim=model_config.hidden_dim,
        )

        edge_dim = 1 + NUM_EDGE_TYPES  # distance + relation one-hot
        self.gat_layers = nn.ModuleList()
        in_channels = model_config.hidden_dim
        for _ in range(model_config.num_gat_layers):
            self.gat_layers.append(
                GATConv(
                    in_channels=in_channels,
                    out_channels=model_config.hidden_dim // model_config.gat_heads,
                    heads=model_config.gat_heads,
                    dropout=model_config.gat_dropout,
                    edge_dim=edge_dim,
                    concat=True,  # concat heads → hidden_dim
                )
            )
            in_channels = model_config.hidden_dim

        self.gru = nn.GRU(
            input_size=model_config.hidden_dim,
            hidden_size=model_config.hidden_dim,
            num_layers=model_config.gru_layers,
            batch_first=True,
        )

        self.dropout = nn.Dropout(model_config.mlp_dropout)

        # Shared bottleneck after temporal pooling.
        self.shared_mlp = nn.Sequential(
            nn.Linear(model_config.hidden_dim, model_config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(model_config.mlp_dropout),
        )

        # Multi-task prediction heads (hard parameter sharing).
        self.head_severity = nn.Linear(model_config.hidden_dim, num_severity_classes)
        self.head_delay = nn.Linear(model_config.hidden_dim, 1)
        self.head_closure = nn.Linear(model_config.hidden_dim, 1)

    def _encode_snapshot(self, batch: Batch) -> torch.Tensor:
        """Run GAT message passing on one batched snapshot. Returns (B*N, hidden_dim)."""
        h = self.encoder(
            batch.x_cont,
            batch.zone_idx,
            batch.corridor_idx,
            batch.text_emb,
            batch.temporal_emb,
        )
        for gat in self.gat_layers:
            h = gat(h, batch.edge_index, batch.edge_attr)
            h = torch.relu(h)
        return h

    def forward(
        self,
        snapshot_batches: list[Batch],
        batch_size: int,
        num_nodes: int,
    ) -> STGATOutput:
        """
        Forward pass over a temporal sequence of graph snapshots.

        Parameters
        ----------
        snapshot_batches : list[Batch]
            ``sequence_length`` PyG batches, each batching ``batch_size`` graphs.
        batch_size : int
            Number of sequences in the mini-batch.
        num_nodes : int
            Junction count per graph (identical across snapshots).
        """
        seq_len = len(snapshot_batches)
        temporal_embeddings: list[torch.Tensor] = []

        for snap_batch in snapshot_batches:
            h = self._encode_snapshot(snap_batch)  # (B*N, hidden)
            h = h.view(batch_size, num_nodes, self.hidden_dim)
            temporal_embeddings.append(h)

        # (B, T, N, hidden) → GRU per node: reshape to (B*N, T, hidden)
        stacked = torch.stack(temporal_embeddings, dim=1)
        bn, t, hidden = batch_size * num_nodes, seq_len, self.hidden_dim
        gru_input = stacked.view(batch_size, seq_len, num_nodes, hidden)
        gru_input = gru_input.permute(0, 2, 1, 3).reshape(bn, t, hidden)

        gru_out, _ = self.gru(gru_input)  # (B*N, T, hidden)

        # Global mean pooling over temporal dimension (not over nodes).
        pooled = gru_out.mean(dim=1)  # (B*N, hidden)
        pooled = self.dropout(pooled)

        shared = self.shared_mlp(pooled)  # (B*N, hidden)
        shared = shared.view(batch_size, num_nodes, self.hidden_dim)

        severity_logits = self.head_severity(shared)
        delay_pred = self.head_delay(shared)
        closure_logits = self.head_closure(shared)

        return STGATOutput(
            severity_logits=severity_logits,
            delay_pred=delay_pred,
            closure_logits=closure_logits,
            node_embeddings=shared,
        )
