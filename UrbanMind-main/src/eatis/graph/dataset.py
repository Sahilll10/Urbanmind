"""
PyTorch Geometric dataset for spatio-temporal junction graph sequences.

Each sample is a contiguous window of ``sequence_length`` graph snapshots sharing
the same static ``edge_index`` / ``edge_attr``.  The ST-GAT model applies GAT
layers per snapshot, then a GRU over the resulting node embedding trajectories.

Temporal train/val/test splits are **chronological** (no random shuffling across
time) to prevent future-information leakage — standard practice in traffic forecasting.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

logger = logging.getLogger(__name__)


class JunctionTemporalDataset(Dataset):
    """
    Dataset of temporal graph snapshot sequences for multi-task ST-GAT training.

    Parameters
    ----------
    graph_dir : str | Path
        Directory written by ``build_junction_graph`` (metadata.json + snapshots/).
    split : {"train", "val", "test"}
        Chronological partition of sequences.
    train_ratio, val_ratio : float
        Fraction of sequences assigned to train / val; remainder is test.
    """

    def __init__(
        self,
        graph_dir: str | Path,
        split: str = "train",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> None:
        self.graph_dir = Path(graph_dir)
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.metadata = self._load_metadata()
        self.sequences: list[list[int]] = self.metadata["sequences"]
        self.num_nodes: int = self.metadata["num_nodes"]
        self.zone_vocab_size: int = self.metadata["zone_vocab_size"]
        self.corridor_vocab_size: int = self.metadata["corridor_vocab_size"]
        self.text_dim: int = self.metadata["text_dim"]
        self.temporal_dim: int = self.metadata["temporal_dim"]
        self.sequence_length: int = len(self.sequences[0]) if self.sequences else 0

        self.edge_index = torch.from_numpy(np.load(self.graph_dir / "edge_index.npy"))
        self.edge_attr = torch.from_numpy(np.load(self.graph_dir / "edge_attr.npy"))

        self._split_indices = self._compute_split_indices()
        logger.info(
            "JunctionTemporalDataset [%s]: %d / %d sequences",
            split,
            len(self._split_indices),
            len(self.sequences),
        )

    def _load_metadata(self) -> dict[str, Any]:
        meta_path = self.graph_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Graph metadata not found at {meta_path}. Run graph pipeline first."
            )
        with meta_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _compute_split_indices(self) -> list[int]:
        """Chronological split — earlier sequences for train, later for val/test."""
        n = len(self.sequences)
        if n == 0:
            return []

        train_end = int(n * self.train_ratio)
        val_end = train_end + int(n * self.val_ratio)

        if self.split == "train":
            return list(range(0, train_end))
        if self.split == "val":
            return list(range(train_end, val_end))
        return list(range(val_end, n))

    def __len__(self) -> int:
        return len(self._split_indices)

    def _load_snapshot(self, snapshot_idx: int) -> Data:
        path = self.graph_dir / "snapshots" / f"snapshot_{snapshot_idx:05d}.pt"
        return torch.load(path, weights_only=False)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq_idx = self._split_indices[idx]
        snapshot_indices = self.sequences[seq_idx]

        snapshots = [self._load_snapshot(i) for i in snapshot_indices]
        # Labels taken from the **last** snapshot in the window (prediction target).
        target = snapshots[-1]

        return {
            "snapshots": snapshots,
            "edge_index": self.edge_index,
            "edge_attr": self.edge_attr,
            "y_severity": target.y_severity,
            "y_delay": target.y_delay,
            "y_closure": target.y_closure,
            "active_mask": target.active_mask,
            "num_nodes": self.num_nodes,
        }


def collate_temporal_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Collate a batch of temporal sequences.

    Returns stacked snapshot batches of shape ``(T, B*N, …)`` via PyG ``Batch``,
    plus label tensors of shape ``(B, N)``.
    """
    sequence_length = len(batch[0]["snapshots"])
    batch_size = len(batch)
    num_nodes = batch[0]["num_nodes"]

    batched_snapshots: list[Batch] = []
    for t in range(sequence_length):
        time_slice = [sample["snapshots"][t] for sample in batch]
        batched_snapshots.append(Batch.from_data_list(time_slice))

    return {
        "snapshot_batches": batched_snapshots,
        "edge_index": batch[0]["edge_index"],
        "edge_attr": batch[0]["edge_attr"],
        "y_severity": torch.stack([s["y_severity"] for s in batch]),
        "y_delay": torch.stack([s["y_delay"] for s in batch]),
        "y_closure": torch.stack([s["y_closure"] for s in batch]),
        "active_mask": torch.stack([s["active_mask"] for s in batch]),
        "batch_size": batch_size,
        "num_nodes": num_nodes,
    }
