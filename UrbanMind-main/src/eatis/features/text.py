"""
Text embedding features using Sentence Transformers (MiniLM).

Embeddings are persisted to `.npy` files and referenced from the feature table
via `{column}_embedding_path` columns to keep the main parquet lean.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from eatis.common.config import TextConfig

logger = logging.getLogger(__name__)


def _prepare_text(series: pd.Series) -> list[str]:
    """Normalise text: fill nulls, strip whitespace, use column name as fallback token."""
    return series.fillna("").astype(str).str.strip().tolist()


def build_text_embeddings(
    df: pd.DataFrame,
    config: TextConfig,
    embeddings_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """
    Encode configured text columns and store embeddings on disk.

    Returns
    -------
    frame : pd.DataFrame
        Original rows plus `{col}_embedding_path` columns.
    embeddings : dict
        In-memory embedding arrays keyed by column name (also saved to disk).
    """
    from sentence_transformers import SentenceTransformer

    frame = df.copy()
    out_dir = Path(embeddings_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(config.model_name)
    embeddings: dict[str, np.ndarray] = {}

    for column in config.text_columns:
        if column not in frame.columns:
            logger.warning("Text column '%s' not found — skipping", column)
            continue

        texts = _prepare_text(frame[column])
        logger.info("Encoding %d '%s' texts with %s", len(texts), column, config.model_name)

        vectors = model.encode(
            texts,
            batch_size=config.batch_size,
            show_progress_bar=len(texts) > 500,
            normalize_embeddings=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        embeddings[column] = vectors

        file_name = f"{column}_embeddings.npy"
        np.save(out_dir / file_name, vectors)
        frame[f"{column}_embedding_path"] = str(out_dir / file_name)
        frame[f"{column}_embedding_dim"] = vectors.shape[1]

    logger.info("Stored text embeddings in %s", out_dir)
    return frame, embeddings
