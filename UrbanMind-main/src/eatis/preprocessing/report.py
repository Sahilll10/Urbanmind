"""Structured report returned by the data cleaning stage."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CleaningReport:
    """Audit trail for every cleaning transformation applied."""

    initial_rows: int = 0
    final_rows: int = 0
    missing_coord_dropped: int = 0
    invalid_bbox_dropped: int = 0
    outlier_coords_dropped: int = 0
    duplicates_removed: int = 0
    invalid_datetime_dropped: int = 0
    invalid_end_before_start: int = 0
    duplicate_ids_removed: int = 0
    duration_outliers_capped: int = 0
    imputations: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        removed = self.initial_rows - self.final_rows
        return (
            f"CleaningReport(rows {self.initial_rows} -> {self.final_rows}, "
            f"removed={removed}, dupes={self.duplicates_removed}, "
            f"coord_outliers={self.outlier_coords_dropped})"
        )
