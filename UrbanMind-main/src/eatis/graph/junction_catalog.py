"""
Junction catalog — one row per road junction node in the traffic graph.

Each junction aggregates metadata from all historical events mapped to it.
The catalog is the stable node registry used by edge construction and feature assembly.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def build_junction_catalog(events: pd.DataFrame) -> pd.DataFrame:
    """
    Derive the junction node registry from event-level features.

    For each unique ``junction`` we store:
    - representative GPS (mean lat/lon of events)
    - dominant corridor, zone, police station
    - total historical event count at this junction

    Returns
    -------
    pd.DataFrame
        Indexed by ``junction_id`` with columns needed for graph topology.
    """
    grouped = (
        events.groupby("junction", as_index=False)
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            corridor=("corridor", _mode_or_first),
            zone=("zone", _mode_or_first),
            police_station=("police_station", _mode_or_first),
            event_count=("id", "count"),
            cluster_id=("cluster_id", _mode_or_first),
        )
        .rename(columns={"junction": "junction_id"})
        .sort_values("junction_id")
        .reset_index(drop=True)
    )

    logger.info("Built junction catalog with %d nodes", len(grouped))
    return grouped


def _mode_or_first(series: pd.Series) -> object:
    """Return the modal categorical value, falling back to the first observation."""
    mode = series.mode()
    if len(mode):
        return mode.iloc[0]
    return series.iloc[0]
