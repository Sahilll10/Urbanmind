"""Spatio-temporal GNN models for EATIS."""

from eatis.models.losses import MultiTaskLoss, MultiTaskLossOutput
from eatis.models.st_gat import STGATModel, STGATOutput

__all__ = [
    "MultiTaskLoss",
    "MultiTaskLossOutput",
    "STGATModel",
    "STGATOutput",
]
