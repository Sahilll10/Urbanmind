#!/usr/bin/env python3
"""CLI entry point for junction graph construction."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eatis.graph.builder import build_junction_graph


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build spatio-temporal junction graph from processed features",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/graph.yaml"),
        help="Path to graph pipeline YAML configuration",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()
    _configure_logging(args.verbose)

    if not args.config.exists():
        logging.error("Config file not found: %s", args.config)
        return 1

    result = build_junction_graph(args.config)
    print(f"Graph built: {result.num_nodes} nodes, {result.num_snapshots} snapshots")
    print(f"Sequences: {len(result.sequences)} (length={result.metadata.get('sequence_length', '?')})")
    print(f"Artifacts saved to: {result.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
