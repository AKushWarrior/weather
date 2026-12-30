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
    the model. ``places`` compares the forecasts with and without the local layer at stations of each kind, first as a
    caller gets them and then with the average of each station's network known to both (``beyond_network``). ``stations`` has the nearest stations to each location. ``tuning`` has the error of the local layer
    around the locations, as it is for the whole country and as it was tuned to them. ``features`` has the effect of
    each feature on an average forecast, in degrees Fahrenheit or percent of the wind.
    """

    scores: pl.DataFrame
    comparisons: pl.DataFrame
    stations: pl.DataFrame = field(default_factory=pl.DataFrame)
    notes: list[str] = field(default_factory=list)
    places: pl.DataFrame = field(default_factory=pl.DataFrame)
    tuning: pl.DataFrame = field(default_factory=pl.DataFrame)
    features: pl.DataFrame = field(default_factory=pl.DataFrame)

    def __str__(self) -> str:
        lines = list(self.notes)
        with pl.Config(tbl_rows=200, tbl_cols=20, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True,
                       float_precision=3, tbl_width_chars=140):
            for title, table in (("Scores", self.scores), ("Comparisons", self.comparisons), ("Kinds of place", self.places),
                                 ("Tuning", self.tuning), ("Features", self.features), ("Stations", self.stations)):
                if table.height:
                    lines += ["", title, str(table)]
        return "\n".join(lines)
