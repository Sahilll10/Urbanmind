"""
Multi-task loss for junction-level traffic prediction.

Three supervised heads with task-specific losses:
  1. Congestion severity  — CrossEntropy (4-class ordinal buckets)
  2. Delay prediction     — Huber (robust to outlier delay spikes)
  3. Road closure prob.   — Binary Cross Entropy

Losses are computed only on **active** junctions (``active_mask``) to avoid
diluting gradients with unlabelled nodes that had no events in the snapshot window.

Huber over MSE: less sensitive to rare extreme delays (accidents, water-logging)
while still providing smooth gradients near zero — common in ITS regression literature.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MultiTaskLossOutput:
    """Container for decomposed and total multi-task loss."""

    total: torch.Tensor
    severity: torch.Tensor
    delay: torch.Tensor
    closure: torch.Tensor


class MultiTaskLoss(nn.Module):
    """
    Weighted sum of severity, delay, and closure losses.

    Parameters
    ----------
    loss_weights : dict
        Keys ``severity``, ``delay``, ``closure`` with non-negative weights.
    num_severity_classes : int
        Number of congestion severity buckets (default 4).
    huber_delta : float
        Huber loss transition threshold for delay regression.
    """

    def __init__(
        self,
        loss_weights: dict[str, float] | None = None,
        num_severity_classes: int = 4,
        huber_delta: float = 5.0,
    ) -> None:
        super().__init__()
        weights = loss_weights or {"severity": 1.0, "delay": 0.5, "closure": 0.5}
        self.w_severity = weights.get("severity", 1.0)
        self.w_delay = weights.get("delay", 0.5)
        self.w_closure = weights.get("closure", 0.5)
        self.num_severity_classes = num_severity_classes
        self.huber = nn.HuberLoss(delta=huber_delta, reduction="none")

    def forward(
        self,
        severity_logits: torch.Tensor,
        delay_pred: torch.Tensor,
        closure_logits: torch.Tensor,
        y_severity: torch.Tensor,
        y_delay: torch.Tensor,
        y_closure: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> MultiTaskLossOutput:
        """
        Compute weighted multi-task loss.

        All tensors are shape ``(B, N)`` except severity/closure logits ``(B, N, C)``.
        """
        mask = active_mask.bool()
        if not mask.any():
            zero = severity_logits.new_zeros(())
            return MultiTaskLossOutput(total=zero, severity=zero, delay=zero, closure=zero)

        # --- Severity: CrossEntropy on active nodes only ---
        sev_logits = severity_logits[mask]  # (K, C)
        sev_targets = y_severity[mask].long()
        valid_sev = sev_targets >= 0
        if valid_sev.any():
            loss_severity = F.cross_entropy(sev_logits[valid_sev], sev_targets[valid_sev])
        else:
            loss_severity = severity_logits.new_zeros(())

        # --- Delay: Huber on active nodes ---
        delay_p = delay_pred[mask].squeeze(-1) if delay_pred.dim() == 3 else delay_pred[mask]
        delay_t = y_delay[mask]
        loss_delay = self.huber(delay_p, delay_t).mean()

        # --- Closure: BCE with logits ---
        closure_p = closure_logits[mask].squeeze(-1) if closure_logits.dim() == 3 else closure_logits[mask]
        closure_t = y_closure[mask]
        loss_closure = F.binary_cross_entropy_with_logits(closure_p, closure_t)

        total = (
            self.w_severity * loss_severity
            + self.w_delay * loss_delay
            + self.w_closure * loss_closure
        )

        return MultiTaskLossOutput(
            total=total,
            severity=loss_severity,
            delay=loss_delay,
            closure=loss_closure,
        )
