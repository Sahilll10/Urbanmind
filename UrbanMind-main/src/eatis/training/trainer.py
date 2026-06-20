"""
ST-GAT training loop with early stopping and checkpointing.

Uses AdamW optimiser with weight decay (standard for GNNs to regularise
attention weights) and chronologically split validation for model selection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eatis.graph.config import GraphPipelineConfig
from eatis.graph.dataset import JunctionTemporalDataset, collate_temporal_batch
from eatis.models.losses import MultiTaskLoss, MultiTaskLossOutput
from eatis.models.st_gat import STGATModel

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Training run summary."""

    best_val_loss: float
    epochs_run: int
    checkpoint_path: Path


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def train_st_gat(config: GraphPipelineConfig) -> TrainResult:
    """Train ST-GAT on pre-built graph artifacts."""
    train_cfg = config.training
    model_cfg = config.model
    graph_dir = config.data.graph_output_dir

    device = _resolve_device(train_cfg.device)
    logger.info("Training on device: %s", device)

    train_ds = JunctionTemporalDataset(
        graph_dir,
        split="train",
        train_ratio=train_cfg.train_ratio,
        val_ratio=train_cfg.val_ratio,
    )
    val_ds = JunctionTemporalDataset(
        graph_dir,
        split="val",
        train_ratio=train_cfg.train_ratio,
        val_ratio=train_cfg.val_ratio,
    )

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty — build graph with more snapshots.")

    num_continuous = len(train_ds.metadata.get("continuous_feature_names", []))
    if num_continuous == 0:
        num_continuous = 8  # fallback matching CONTINUOUS_FEATURE_NAMES

    model = STGATModel(
        model_config=model_cfg,
        num_continuous=num_continuous,
        zone_vocab_size=train_ds.zone_vocab_size,
        corridor_vocab_size=train_ds.corridor_vocab_size,
        text_dim=train_ds.text_dim,
        temporal_dim=train_ds.temporal_dim,
    ).to(device)

    criterion = MultiTaskLoss(loss_weights=train_cfg.loss_weights)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        collate_fn=collate_temporal_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        collate_fn=collate_temporal_batch,
    ) if len(val_ds) > 0 else None

    checkpoint_dir = Path(train_cfg.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "st_gat_best.pt"

    best_val_loss = float("inf")
    patience_counter = 0
    epochs_run = 0

    for epoch in range(1, train_cfg.epochs + 1):
        epochs_run = epoch
        train_loss = _run_epoch(model, train_loader, criterion, optimiser, device, train=True)
        logger.info("Epoch %03d | train_loss=%.4f", epoch, train_loss)

        if val_loader is not None:
            val_loss = _run_epoch(model, val_loader, criterion, None, device, train=False)
            logger.info("Epoch %03d | val_loss=%.4f", epoch, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, best_path)
                logger.info("Saved best checkpoint → %s", best_path)
            else:
                patience_counter += 1
                if patience_counter >= train_cfg.patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break
        else:
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch}, best_path)
            best_val_loss = train_loss

    return TrainResult(
        best_val_loss=best_val_loss,
        epochs_run=epochs_run,
        checkpoint_path=best_path,
    )


def _run_epoch(
    model: STGATModel,
    loader: DataLoader,
    criterion: MultiTaskLoss,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool,
) -> float:
    """Run one train or validation epoch."""
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    num_batches = 0

    for batch in loader:
        snapshot_batches = [sb.to(device) for sb in batch["snapshot_batches"]]
        y_severity = batch["y_severity"].to(device)
        y_delay = batch["y_delay"].to(device)
        y_closure = batch["y_closure"].to(device)
        active_mask = batch["active_mask"].to(device)

        if train and optimiser is not None:
            optimiser.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(
                snapshot_batches=snapshot_batches,
                batch_size=batch["batch_size"],
                num_nodes=batch["num_nodes"],
            )
            loss_out: MultiTaskLossOutput = criterion(
                severity_logits=outputs.severity_logits,
                delay_pred=outputs.delay_pred,
                closure_logits=outputs.closure_logits,
                y_severity=y_severity,
                y_delay=y_delay,
                y_closure=y_closure,
                active_mask=active_mask,
            )

            if train and optimiser is not None:
                loss_out.total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

        total_loss += loss_out.total.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)
