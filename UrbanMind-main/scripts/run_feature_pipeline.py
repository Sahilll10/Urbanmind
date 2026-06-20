#!/usr/bin/env python3
"""CLI entry point for the EATIS feature engineering pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from eatis.features.pipeline import run_feature_pipeline


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run EATIS preprocessing and feature engineering pipeline",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/feature_pipeline.yaml"),
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()
    _configure_logging(args.verbose)

    if not args.config.exists():
        logging.error("Config file not found: %s", args.config)
        return 1

    result = run_feature_pipeline(args.config)
    print(result.cleaning_report.summary())
    print(f"Features saved to: {result.output_path}")
    print(f"Columns ({len(result.features.columns)}): {', '.join(result.features.columns[:12])}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
