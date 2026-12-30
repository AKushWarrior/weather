"""What was measured about a model, in tables a caller can read or filter."""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

NAMES = {"t": "temperature", "wind": "wind_speed", "direction": "wind_direction", "windy_direction": "wind_direction_when_windy",
         "wet": "precipitation_chance", "rain": "precipitation", "open_wind": "open_wind_speed", "open_direction": "open_wind_direction"}
#: The kinds of station in ``local.KINDS``, as a report names them.
KINDS = {"airport": "airport", "sited": "standard mast", "monitor": "city air monitor", "loose": "other network"}


@dataclass
class Report:
    """Out-of-sample scores, and what the caller should know about each location.

    Printing it shows ``overview`` and the tables about the caller's own locations. ``scores`` has a row for each
    variable, station group, lead band, and method: the score (CRPS, or log loss for the chance of precipitation), the
    error (mean absolute, or Brier), and the share of outcomes inside the central 80 percent interval. ``comparisons`` has the
    paired differences with 95 percent intervals, where a negative number favors the model. ``places`` compares the forecasts with and without the local layer at stations of each kind, first as a
    caller gets them and then with the average of each station's network known to both (``beyond_network``). ``stations`` has the nearest stations to each location. ``tuning`` has the error of the local layer
    around the locations, as it is for the whole country and as it was tuned to them. ``features`` has the effect of
    each feature on an average forecast, in degrees Fahrenheit or percent of the wind. ``past`` is about ``history``: the mean
    absolute error at stations left out, for each source and for the same source before correction.
    """

    scores: pl.DataFrame
    comparisons: pl.DataFrame
    stations: pl.DataFrame = field(default_factory=pl.DataFrame)
    notes: list[str] = field(default_factory=list)
    places: pl.DataFrame = field(default_factory=pl.DataFrame)
    tuning: pl.DataFrame = field(default_factory=pl.DataFrame)
    features: pl.DataFrame = field(default_factory=pl.DataFrame)
    past: pl.DataFrame = field(default_factory=pl.DataFrame)

    def overview(self) -> pl.DataFrame:
        """The model beside its rivals in each lead band: the scores, where lower is better, and the model's score minus
        NBM's with a 95 percent interval. At unseen stations NBM is carried from the stations around, as it is to a
        caller's own locations."""
        if not self.scores.height:
            return pl.DataFrame()
        rival = pl.when(pl.col("group") == "unseen").then(pl.lit("nbm_carried")).otherwise(pl.lit("nbm"))
        keys = ["variable", "group", "lead"]
        of = lambda name, method, column="score": self.scores.filter(pl.col("method") == method).select(
            *keys, pl.col(column).alias(name))
        out = of("model", "model").join(of("inside_80", "model", "inside"), on=keys, maintain_order="left")
        for name, method in (("raw_gefs", "gefs_raw"), ("stage_1", "stage_1"), ("nbm", rival)):
            out = out.join(of(name, method), on=keys, how="left", maintain_order="left")
        against = self.comparisons.filter(pl.col("than") == rival).select(
            *keys, pl.col("difference").alias("minus_nbm"), "low", "high")
        out = out.join(against, on=keys, how="left", maintain_order="left").with_columns(
            pl.when(pl.col("variable") != "precipitation_chance").then("inside_80").alias("inside_80"))
        return out.select(*keys, "model", "raw_gefs", "stage_1", "nbm", "minus_nbm", "low", "high", "inside_80")

    def __str__(self) -> str:
        lines = list(self.notes)
        with pl.Config(tbl_rows=200, tbl_cols=20, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True,
                       float_precision=3, tbl_width_chars=160):
            for title, table in (("Scores on years the model never saw", self.overview()),
                                 ("With and without the local layer, by kind of station", self.places),
                                 ("Error of past weather at stations left out", self.past),
                                 ("Tuning to these locations", self.tuning), ("Effects of the features", self.features),
                                 ("Nearest stations", self.stations)):
                if table.height:
                    lines += ["", title, str(table)]
        return "\n".join(lines)
