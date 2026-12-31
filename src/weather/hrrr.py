"""NOAA's High-Resolution Rapid Refresh (HRRR): hourly runs on a 3 km grid over the lower 48 states.

A run starts from the hour's own readings at airports, so its first field looks better at an airport than it is between them.
The field an hour later has let go of most of that, and it comes out at about the hour it describes.

The mean wind at a cell says as much about the trees and buildings that a version of HRRR puts there as about the weather. Two
neighbors can differ by a fifth, and a cell can change by as much from one version to the next. ``Level`` takes that out: it
brings each version's mean wind at each cell to ERA5's over the same hours. What HRRR adds is then the hour's weather.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from . import net
from .grid import decode_flat
from .urma import Lambert

URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
#: The archive has runs from here on, and lacks a few hours in each year before 2019.
FIRST = datetime(2014, 8, 1)
#: The first runs of the second, third, and fourth versions.
VERSIONS = (datetime(2016, 8, 23, 12), datetime(2018, 7, 12, 12), datetime(2020, 12, 2, 12))
GRID = Lambert(1059, 1799, 21.138123, -122.719528, 38.5, -97.5, 3000.0, 6371229.0)
#: Every run goes at least this many hours ahead.
LAST_STEP = 18
_EPOCH = datetime(1970, 1, 1)
_FIELDS = (":TMP:2 m above ground:", ":UGRD:10 m above ground:", ":VGRD:10 m above ground:", ":GUST:surface:")


def version(hours: np.ndarray, lead: int = 1) -> np.ndarray:
    """Which version of HRRR, from 0, made the forecasts for ``hours`` since 1970."""
    return np.searchsorted([(v - _EPOCH) / timedelta(hours=1) + lead for v in VERSIONS], hours, side="right")


@dataclass(frozen=True)
class Level:
    """What HRRR's wind is multiplied by, for each version and cell, in hundredths of a natural logarithm."""

    ratio: np.ndarray

    @classmethod
    def of(cls, theirs: np.ndarray, ours: np.ndarray) -> Level:
        """From the mean wind of ERA5 and of HRRR, as ``(versions, rows, columns)``."""
        return cls(np.clip(np.rint(100 * np.log(theirs / ours)), -127, 127).astype(np.int8))

    def at(self, hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        """``(hours, points)``."""
        return np.exp(GRID.at(self.ratio, latitude, longitude) / 100)[version(hours)]


def _url(run: datetime, step: int) -> str:
    return f"{URL}/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{step:02d}.grib2"


def read(run: datetime, step: int, wanted: tuple[str, ...]) -> list[np.ndarray] | None:
    """The fields of a run ``step`` hours after its start, or None if the archive lacks them."""
    url = _url(run, step)
    try:
        return [decode_flat(net.get(url, span)) for span in net.spans(net.get(url + ".idx").decode(), wanted)]
    except net.NotFound:
        return None


def newest_run(at: datetime) -> datetime:
    """The newest run that is complete to ``LAST_STEP`` at ``at``."""
    run = at.replace(minute=0, second=0, microsecond=0)
    for back in range(1, 13):
        try:
            net.get(_url(run - timedelta(hours=back), LAST_STEP) + ".idx")
            return run - timedelta(hours=back)
        except net.NotFound:
            continue
    raise LookupError(f"NOAA holds no complete HRRR run from the 12 hours before {at:%Y-%m-%d %H:%M} UTC")


def _before(hour: int, lead: int) -> datetime:
    return _EPOCH + timedelta(hours=int(hour) - lead)


def fields(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, level: Level | None = None, lead: int = 1,
           parallel: int = 8) -> np.ndarray:
    """``(hours, 4, points)`` at ``hours`` since 1970: degrees Celsius, and m/s eastward, northward, and in gusts, from the runs
    that began ``lead`` hours before. An hour or a point that the archive lacks is NaN. ``level`` changes the wind, and leaves
    the gust as published."""
    hours, latitude, longitude = np.asarray(hours), np.asarray(latitude, float), np.asarray(longitude, float)
    row, column = GRID.cell(latitude, longitude)
    away = (row < 0) | (column < 0) | (row > GRID.rows - 1) | (column > GRID.columns - 1)
    # The grid's north leans from true north by this angle.
    lean = np.sin(np.radians(GRID.cone)) * np.radians(longitude - GRID.center)

    def one(hour: int) -> np.ndarray:
        found = read(_before(hour, lead), lead, _FIELDS)
        if found is None:
            return np.full((4, len(latitude)), np.nan)
        t, x, y, gust = (GRID.at(f, latitude, longitude) for f in found)
        out = np.stack([t - 273.15, np.cos(lean) * x + np.sin(lean) * y, np.cos(lean) * y - np.sin(lean) * x, gust])
        out[:, away] = np.nan
        return out

    with ThreadPoolExecutor(parallel) as pool:
        out = np.stack(list(pool.map(one, hours))).astype(np.float32)
    if level is not None:
        out[:, 1:3] *= level.at(hours, latitude, longitude)[:, None].astype(np.float32)
    return out


def speeds(hours: np.ndarray, lead: int = 1, parallel: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The sum of the wind speed at each cell over ``hours``, in m/s, and which of the hours the archive has."""
    def one(hour: int) -> np.ndarray | None:
        found = read(_before(hour, lead), lead, _FIELDS[1:3])
        return None if found is None else np.hypot(*found)

    total, there = np.zeros((GRID.rows, GRID.columns)), []
    with ThreadPoolExecutor(parallel) as pool:
        for speed in pool.map(one, hours):
            there.append(speed is not None)
            if speed is not None:
                total += speed
    return total, np.array(there, bool)
