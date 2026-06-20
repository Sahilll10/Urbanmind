"""Event-Aware Traffic Intelligence System — preprocessing & feature engineering."""

from eatis.features.pipeline import PipelineResult, run_feature_pipeline
from eatis.preprocessing.cleaners import clean_events

__all__ = ["PipelineResult", "clean_events", "run_feature_pipeline"]
__version__ = "0.1.0"
