#!/usr/bin/env python3
"""CLI entry point for ST-GAT multi-task training."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eatis.graph.config import load_graph_config
from eatis.training.trainer import train_st_gat


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train ST-GAT model on junction temporal graph sequences",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/graph.yaml"),
        help="Path to graph + training YAML configuration",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    _configure_logging(args.verbose)

    if not args.config.exists():
        logging.error("Config file not found: %s", args.config)
        return 1

    config = load_graph_config(args.config)
    result = train_st_gat(config)
    print(f"Training complete after {result.epochs_run} epochs")
    print(f"Best validation loss: {result.best_val_loss:.4f}")
    print(f"Checkpoint: {result.checkpoint_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
