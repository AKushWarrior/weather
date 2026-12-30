"""Readings in cities and suburbs, from EPA's Air Quality System (AQS).

Most air monitors stand where people live, which airports and wildfire stations do not. About a third of them also
measure wind and temperature, by the hour, and EPA publishes every year as one file for each. State and local agencies
take the readings, and EPA places no limit on their use.

The heights of the instruments are not recorded, and some stand on roofs. So a network of these has habits of its own,
which ``local`` learns apart from the place.
"""

from __future__ import annotations

import io
import zipfile
from datetime import datetime

import polars as pl

from . import net
from .stations import LOWER_48

URL = "https://aqs.epa.gov/aqsweb/airdata"
#: Parameter codes: the network name each is given, and the slope and offset to degrees Celsius or m/s. A scalar mean
#: averages speed. A resultant one averages the vector first, and reads lower when the wind turns.
_WIND = {"61101": ("AQS-scalar", 0.514444), "61103": ("AQS-resultant", 0.514444)}
#: The direction that goes with each kind of speed.
_DIRECTION = {"61101": "61102", "61103": "61104"}
#: The names its sites go by. The last measures temperature only.
NETWORKS = ("AQS-scalar", "AQS-resultant", "AQS")
_KEY = ("State Code", "County Code", "Site Num")


def _rows(name: str, year: int, hours: list[datetime], codes: tuple[str, ...]) -> pl.DataFrame:
    """The readings of one yearly file that begin in ``hours``, a row for each site, hour, and parameter."""
    body = net.get(f"{URL}/hourly_{name}_{year}.zip")
    text = zipfile.ZipFile(io.BytesIO(body)).read(f"hourly_{name}_{year}.csv")
    wanted = pl.DataFrame({"hour": hours}).with_columns(
        **{"Date GMT": pl.col("hour").dt.strftime("%Y-%m-%d"), "Time GMT": pl.col("hour").dt.strftime("%H:%M")})
    held = pl.read_csv(text, columns=[*_KEY, "Parameter Code", "POC", "Latitude", "Longitude", "Date GMT", "Time GMT",
                                      "Sample Measurement", "Units of Measure"], infer_schema=False)
    return (
        held.join(wanted, on=["Date GMT", "Time GMT"], how="inner").filter(pl.col("Parameter Code").is_in(codes))
        .with_columns(id=pl.concat_str(_KEY, separator="-"), value=pl.col("Sample Measurement").cast(pl.Float64, strict=False),
                      latitude=pl.col("Latitude").cast(pl.Float64), longitude=pl.col("Longitude").cast(pl.Float64),
                      poc=pl.col("POC").cast(pl.Int32))
        .drop_nulls("value").sort("poc").unique(["id", "hour", "Parameter Code"], keep="first")
        .select("id", "hour", "latitude", "longitude", pl.col("Parameter Code").alias("code"), "value",
                pl.col("Units of Measure").alias("units"))
    )


def read(year: int, hours: list[datetime]) -> pl.DataFrame:
    """One year at some hours, in the columns of ``mesonet.parse`` with the hour: degrees Celsius, m/s, and degrees.

    A reading is the mean of the hour that begins at its stamp. A site that reports both kinds of wind gives the scalar.
    """
    south, north, west, east = LOWER_48
    wind = _rows("WIND", year, hours, (*_WIND, *_DIRECTION.values()))
    turned = wind.filter(pl.col("code").is_in(list(_DIRECTION.values())), pl.col("units").str.starts_with("Degrees"),
                         pl.col("value").is_between(0, 360)).select("id", "hour", "code", direction="value")
    wind = wind.filter(pl.col("code").is_in(list(_WIND)))
    if not wind["units"].is_in(["Knots"]).all():
        raise ValueError(f"AQS wind of {year} holds units other than knots: {wind['units'].unique().to_list()}")
    scalar = wind.filter(code="61101")["id"].unique()
    wind = wind.filter((pl.col("code") == "61101") | ~pl.col("id").is_in(scalar.implode())).with_columns(
        network=pl.col("code").replace_strict({k: v[0] for k, v in _WIND.items()}), wind=pl.col("value") * 0.514444,
        partner=pl.col("code").replace_strict(_DIRECTION)).join(
        turned, left_on=["id", "hour", "partner"], right_on=["id", "hour", "code"], how="left")
    t = _rows("TEMP", year, hours, ("62101",))
    if not t["units"].is_in(["Degrees Fahrenheit"]).all():
        raise ValueError(f"AQS temperature of {year} holds units other than °F: {t['units'].unique().to_list()}")
    t = t.with_columns(t=(pl.col("value") - 32) / 1.8)
    kind = wind.select("id", "network").unique("id")
    both = wind.select("id", "hour", "latitude", "longitude", "wind", "direction").join(
        t.select("id", "hour", "latitude", "longitude", "t"), on=["id", "hour"], how="full", coalesce=True)
    return (
        both.with_columns(latitude=pl.coalesce("latitude", "latitude_right"), longitude=pl.coalesce("longitude", "longitude_right"))
        .join(kind, on="id", how="left").with_columns(pl.col("network").fill_null("AQS"))
        .filter(pl.col("latitude").is_between(south, north), pl.col("longitude").is_between(west, east),
                pl.col("t").is_between(-50, 57) | pl.col("t").is_null(), pl.col("wind").is_between(0, 60) | pl.col("wind").is_null())
        .with_columns(direction=pl.when(pl.col("wind") > 0).then(pl.when(pl.col("direction") == 0).then(360.0).otherwise("direction")))
        .select("network", "id", "hour", "latitude", "longitude", "t", "wind", "direction").sort("hour", "id")
    )
