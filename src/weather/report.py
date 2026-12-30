"""What was measured about a model, in tables a caller can read or filter."""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

NAMES = {"t": "temperature", "wind": "wind speed", "wet": "precipitation"}


@dataclass
class Report:
    """Out-of-sample scores, and what the caller should know about each location.

    ``scores`` has a row for each variable, station group, lead band, and method: the score (CRPS, or log loss for
    precipitation), the error (mean absolute, or Brier), and the share of outcomes inside the central 80 percent
    interval. ``comparisons`` has the paired differences with 95 percent intervals, where a negative number favors
    the model. ``stations`` has the nearest stations to each location.
    """

    scores: pl.DataFrame
    comparisons: pl.DataFrame
    stations: pl.DataFrame
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = list(self.notes)
        with pl.Config(tbl_rows=200, tbl_cols=20, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True,
                       float_precision=3, tbl_width_chars=140):
            for title, table in (("Scores", self.scores), ("Comparisons", self.comparisons), ("Stations", self.stations)):
                if table.height:
                    lines += ["", title, str(table)]
        return "\n".join(lines)
