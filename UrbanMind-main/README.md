# EATIS — Event-Aware Traffic Intelligence System

Preprocessing and feature engineering pipeline for historical traffic event data.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/run_feature_pipeline.py --config configs/feature_pipeline.yaml
```

Output is written to `data/processed/events_features_latest.parquet`.

## Pipeline stages

1. **Data cleaning** — missing values, duplicates, datetime parsing, coordinate validation, outliers
2. **Temporal features** — hour, day_of_week, peak/rush/night flags, holidays, duration
3. **Spatial features** — DBSCAN/KMeans clusters, city-centre distance, neighbour density
4. **Historical features** — rolling frequencies, priority/closure stats, congestion proxy
5. **Text embeddings** — MiniLM vectors for `description` and `event_cause`
6. **Targets** — congestion severity, predicted delay, closure probability

## Configuration

Edit `configs/feature_pipeline.yaml` to change paths, clustering parameters, and target weights.
