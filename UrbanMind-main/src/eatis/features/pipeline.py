"""
End-to-end feature engineering pipeline orchestrator.

Stages
------
1. Load raw CSV
2. Clean data
3. Temporal features
4. Spatial features
5. Historical features
6. Text embeddings
7. Target creation
8. Persist artefacts
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from eatis.common.config import FeaturePipelineConfig, load_config
from eatis.data.ingest import load_raw_events
from eatis.features.historical import build_historical_features
from eatis.features.spatial import build_spatial_features
from eatis.features.targets import build_targets, validate_targets
from eatis.features.temporal import build_temporal_features
from eatis.features.text import build_text_embeddings
from eatis.preprocessing.cleaners import clean_events

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Container for pipeline outputs and metadata."""

    features: pd.DataFrame
    cleaning_report: Any
    metadata: dict[str, Any] = field(default_factory=dict)
    output_path: Path | None = None


def run_feature_pipeline(config: FeaturePipelineConfig | str | Path) -> PipelineResult:
    """
    Execute the full preprocessing and feature engineering pipeline.

    Parameters
    ----------
    config : FeaturePipelineConfig | str | Path
        Typed config object or path to YAML config file.

    Returns
    -------
    PipelineResult
        Feature dataframe, reports, and output path.
    """
    if not isinstance(config, FeaturePipelineConfig):
        config = load_config(config)

    raw_path = Path(config.data.raw_csv_path)
    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw data from %s", raw_path)
    raw_df = load_raw_events(raw_path)

    cleaned_df, cleaning_report = clean_events(raw_df, config.cleaning)

    frame = build_temporal_features(cleaned_df, config.temporal)
    cleaning_report.duration_outliers_capped = int(
        frame.attrs.get("duration_outliers_capped", 0)
    )
    frame = build_spatial_features(frame, config.spatial)
    frame = build_historical_features(frame, config.historical)
    frame, _ = build_text_embeddings(frame, config.text, config.data.embeddings_dir)
    frame = build_targets(frame, config.targets)
    validate_targets(frame)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"events_features_{timestamp}.parquet"
    frame.to_parquet(output_path, index=False)

    # Always write a stable symlink-style latest copy for downstream consumers.
    latest_path = output_dir / "events_features_latest.parquet"
    frame.to_parquet(latest_path, index=False)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_rows": len(raw_df),
        "output_rows": len(frame),
        "cleaning_report": cleaning_report.__dict__,
        "feature_columns": list(frame.columns),
        "output_path": str(output_path),
        "latest_path": str(latest_path),
        "embeddings_dir": config.data.embeddings_dir,
    }
    metadata_path = output_dir / "pipeline_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, default=str)

    logger.info("Pipeline complete — %d feature rows written to %s", len(frame), output_path)
    return PipelineResult(
        features=frame,
        cleaning_report=cleaning_report,
        metadata=metadata,
        output_path=output_path,
    )
