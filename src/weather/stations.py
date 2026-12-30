"""Hourly station observations from GHCNh, the Global Historical Climatology Network, hourly.

A station-year is one parquet file of every report. It is reduced to one reading an hour, because the forecasts are
scored over windows of whole hours and stations report at different minutes.
"""

from __future__ import annotations

import csv
import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import net

BUCKET = "noaa-ghcnh-pds"
ARCHIVE = "https://www.ncei.noaa.gov/oa/global-historical-climatology-network"
#: The lower 48 states and their coast, as (south, north, west, east).
LOWER_48 = (24.0, 49.6, -125.0, -66.5)

#: Values are stored as 16-bit integers of ``value * 10``: degrees Celsius, m/s, mm, and the direction the wind blows
#: from in degrees clockwise from north. A calm or variable wind has no direction. A gust is in m/s and is missing from most
#: hours, because a station reports one only when the wind rises and falls by enough.
FIELDS = ("t", "wind", "rain", "direction", "gust")
SCALE = 10
MISSING = -32768

#: Quality codes that let a value stand. A digit or capital comes from the source network and a lowercase letter from
#: GHCNh's own checks, each of which marks a failure. The sources below use 5 for a removed value; elsewhere 5 is a
#: pass.
_PASS = ("0", "1", "4", "5", "9", "A", "U", "P", "I", "M", "R")
_FIVE_IS_REMOVED = ("220", "221", "222", "223", "347", "348")
#: Reports are preferred in this order when two fall in the same hour. The 2026 files hold some with no type.
_ROUTINE = ("FM15", "SYMT", "SAO", "SAOSP", "AUTO", "SYSA", "SAAU")
#: This source's reports, which begin in 2026, put 6-hour and 24-hour rain in the hourly column.
_LONG_RAIN = "412"
#: More rain than this in an hour, in mm, is a coding error rather than weather.
_MOST_RAIN = 130.0


@dataclass(frozen=True)
class Station:
    id: str
    icao: str
    name: str
    latitude: float
    longitude: float
    elevation: float


def catalog(bounds: tuple[float, float, float, float] = LOWER_48) -> list[Station]:
    """Every US station in ``bounds`` with an airport code, which is what ties it to an NBM bulletin."""
    body = net.get(f"https://{BUCKET}.s3.amazonaws.com/hourly/doc/ghcnh-station-list.csv").decode("utf-8", "replace")
    south, north, west, east = bounds
    out = []
    for row in csv.DictReader(io.StringIO(body)):
        if not row["GHCN_ID"].startswith("US") or not (row["ICAO"] or "").strip():
            continue
        latitude, longitude = float(row["LATITUDE"]), float(row["LONGITUDE"])
        if south <= latitude <= north and west <= longitude <= east:
            out.append(Station(row["GHCN_ID"], row["ICAO"].strip(), row["NAME"].strip(), latitude, longitude,
                               float(row["ELEVATION"])))
    return sorted(out, key=lambda s: s.id)


def file_sizes(year: int) -> dict[str, int]:
    """``{station id: bytes}`` for every US file of one year. A file's size stands in for how much it holds."""
    found = net.list_objects(BUCKET, f"hourly/access/by-year/{year}/parquet/GHCNh_US")
    return {key.rsplit("GHCNh_", 1)[1].split("_")[0]: size for key, size in found.items()}


def _clean(value: str) -> pl.Expr:
    """A column with the values its quality code rejects set to null."""
    code = pl.col(f"{value}_Quality_Code").cast(pl.String).str.strip_chars()
    source = pl.col(f"{value}_Source_Code").cast(pl.String).str.strip_chars()
    passed = code.is_null() | (code == "") | code.is_in(_PASS)
    removed = (code == "5").fill_null(False) & source.is_in(_FIVE_IS_REMOVED).fill_null(False)
    return pl.when(passed & ~removed).then(pl.col(value).cast(pl.Float64, strict=False))


def hourly(body: bytes, year: int) -> np.ndarray:
    """One station-year file as ``(hours of the year, FIELDS)``, with NaN where nothing usable was reported.

    A reading belongs to hour ``h`` when it was taken between ``h - 20`` and ``h + 10`` minutes, which takes in the
    routine report at 51 to 56 minutes past. Rain is the largest amount among the routine reports for the hour,
    because each one carries the total since the last. Special reports are left out: they hold partial totals, and a
    few hold absurd ones.
    """
    parts = ("", "_Quality_Code", "_Source_Code")
    columns = ["DATE", "temperature_Report_Type"]
    columns += [f"{v}{p}" for v in ("temperature", "wind_speed", "precipitation", "wind_direction", "wind_gust") for p in parts]
    frame = pl.read_parquet(io.BytesIO(body), columns=columns)
    kind = pl.col("temperature_Report_Type").cast(pl.String).str.strip_chars()
    rank = pl.when(kind.is_in(_ROUTINE)).then(0).when(kind == "FM16").then(2).otherwise(1)
    at = pl.col("DATE").str.to_datetime("%Y-%m-%dT%H:%M:%S", strict=False)
    frame = (
        frame.with_columns(at=at, rank=rank.fill_null(1))
        .with_columns(hour=(pl.col("at") + pl.duration(minutes=20)).dt.truncate("1h"))
        .with_columns(off=(pl.col("at") - pl.col("hour")).dt.total_minutes())
        .filter(pl.col("at").is_not_null(), pl.col("off") <= 10)
        .select(
            "hour", "rank", "off", t=_clean("temperature"), wind=_clean("wind_speed"), rain=_clean("precipitation"),
            direction=_clean("wind_direction"), gust=_clean("wind_gust"),
            own=(pl.col("precipitation_Source_Code").cast(pl.String) != _LONG_RAIN).fill_null(True),
        )
        .with_columns(
            t=pl.when(pl.col("t").is_between(-60, 57)).then("t"),
            wind=pl.when(pl.col("wind").is_between(0, 60)).then("wind"),
            rain=pl.when(pl.col("rain").is_between(0, _MOST_RAIN) & (pl.col("rank") == 0) & pl.col("own")).then("rain"),
            # A direction of 999 stands for a calm or variable wind, and 360 for north.
            direction=pl.when(pl.col("direction").is_between(1, 360) & (pl.col("wind") > 0)).then("direction"),
            # Files of the 2000s hold gusts of 0 for none.
            gust=pl.when((pl.col("gust") > pl.col("wind")) & (pl.col("gust") <= 90)).then("gust"),
            off=pl.col("off").abs(),
        )
        .sort("hour", "rank", "off", "t", "wind", nulls_last=True)
        .group_by("hour", maintain_order=True)
        .agg(pl.col("t").drop_nulls().first(), pl.col("wind").drop_nulls().first(), pl.col("rain").max(),
             # The direction and the gust come from the report that gave the speed.
             pl.col("direction", "gust").filter(pl.col("wind").is_not_null()).first())
    )
    start = datetime(year, 1, 1)
    hours = int((datetime(year + 1, 1, 1) - start) / timedelta(hours=1))
    out = np.full((hours, len(FIELDS)), np.nan)
    place = frame.select(((pl.col("hour") - start).dt.total_hours()).alias("i"))["i"].to_numpy()
    inside = (place >= 0) & (place < hours)
    out[place[inside]] = frame.select(FIELDS).to_numpy()[inside]
    return _screen(out)


def _screen(values: np.ndarray) -> np.ndarray:
    """Drop temperatures that jump 12 degrees Celsius from the hours on both sides and back, and settle what an hour
    with no rain amount means.

    A station that reports rain only when there is some leaves the dry hours blank, as every file did in the 2000s. A
    station with no gauge leaves all of them blank. The two are told apart by whether the station reports any rain in
    the 60 days around the hour.
    """
    t = values[:, 0]
    before, after = np.roll(t, 1), np.roll(t, -1)
    spike = (np.abs(t - before) > 12) & (np.abs(t - after) > 12) & (np.sign(t - before) == np.sign(t - after))
    values[spike, 0] = np.nan
    rain = values[:, 2]
    wet = np.cumsum(np.concatenate([[0], rain > 0]))
    n, half = len(rain), 24 * 30
    low, high = np.maximum(np.arange(n) - half, 0), np.minimum(np.arange(n) + half, n)
    alive = wet[high] - wet[low] > 0
    blank = np.isnan(rain)
    # The hour must have a report at all: a blank hour with no temperature is an outage.
    values[blank & alive & ~np.isnan(t), 2] = 0.0
    # Zeros written by a gauge that never reports rain in two months are kept out in the same way.
    values[~blank & ~alive & (blank.mean() > 0.5), 2] = np.nan
    return values


def read_year(stations: list[str], year: int, parallel: int = 12) -> np.ndarray:
    """``(hours, FIELDS, stations)`` of 16-bit integers for one year. A station with no file is all missing."""

    def one(station: str) -> np.ndarray | None:
        key = f"hourly/access/by-year/{year}/parquet/GHCNh_{station}_{year}.parquet"
        # The bucket holds no yearly files for 1931 through 1999, and NOAA's website does.
        host = f"https://{BUCKET}.s3.amazonaws.com" if year >= 2000 else ARCHIVE
        try:
            return hourly(net.get(f"{host}/{key}"), year)
        except net.NotFound:
            return None

    hours = int((datetime(year + 1, 1, 1) - datetime(year, 1, 1)) / timedelta(hours=1))
    out = np.full((hours, len(FIELDS), len(stations)), MISSING, dtype=np.int16)
    with ThreadPoolExecutor(parallel) as pool:
        for i, values in enumerate(pool.map(one, stations)):
            if values is not None:
                out[:, :, i] = np.where(np.isnan(values), MISSING, np.rint(values * SCALE))
    return out
