"""Feature engineering modules."""

from eatis.features.historical import build_historical_features
from eatis.features.pipeline import PipelineResult, run_feature_pipeline
from eatis.features.spatial import build_spatial_features
from eatis.features.targets import build_targets, validate_targets
from eatis.features.temporal import build_temporal_features
from eatis.features.text import build_text_embeddings

__all__ = [
    "PipelineResult",
    "build_historical_features",
    "build_spatial_features",
    "build_targets",
    "build_temporal_features",
    "build_text_embeddings",
    "run_feature_pipeline",
    "validate_targets",
]
