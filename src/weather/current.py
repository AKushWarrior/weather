"""The weather at this moment: what each airport last reported, what the newest forecasts said it would, and NOAA's radar.

GEFS and HRRR, corrected as for past weather, say what an airport at each point would read. The 16 airports that say most
about a point then tell how far off those forecasts are, each by its newest report against the forecast for the minute it was
taken. ``docs/results.md`` has the errors at stations left out.

Reports of two hours' age do nearly as well as new ones here, because the forecasts carry the change since.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import cases, gefs, hrrr, live, net, past
from .grid import decode_mosaic
from .past import Past
from .place import Sites

#: The newest report of every airport in one file, which NOAA writes again each minute.
REPORTS = "https://aviationweather.gov/data/cache/metars.cache.csv.gz"
#: What NOAA's radars and gauges say is falling in each hundredth of a degree, every two minutes.
RADAR, FLAG = "noaa-mrms-pds", "PrecipFlag_00.00"
_CORNER = 54.995, -129.995  # the center of its first cell, in the northwest

#: The age in minutes at which a report no longer counts.
OLDEST = 120
VARIABLES = ("t", "wind", "vector")
SHARES = {"GEFS": 0.35, "HRRR": 0.65}
#: A reading further than this from what was expected there is taken for a fault: degrees Fahrenheit and mph.
_FAULT = {"t": 30.0, "wind": 45.0}
#: HRRR is read at least this many hours ahead, as in the test.
_LEAD = 2

#: The chance that something falls, as a logistic function of a constant, the square roots of the share of the cells within 0.025
#: degrees where the radar shows it and of the share of nearby reports that have it, and the product of the two. The second set is
#: for a point the radar does not cover.
_FALLS = (-5.4, 4.88, 5.88, -3.19), (-4.73, 0.0, 6.61, 0.0)
#: From this chance up, something is said to fall. It is then said about as often as it is so.
SAID = 0.4
#: And whether it is snow or ice instead of rain: a constant, degrees Celsius, and the share of nearby reports of any that have it.
_FREEZES = -1.78, -0.33, 3.7
WET, ICE = re.compile("RA|DZ|UP"), re.compile("(?<!BL)(?<!DR)SN|SG|PL|GS|GR|IC|PE")


@dataclass(frozen=True)
class Reports:
    """The newest report of each airport that has one."""

    station: np.ndarray  # the position in the station table
    minute: np.ndarray  # since 1970
    seen: dict[str, np.ndarray]  # by ``VARIABLES``, as ``past.readings``
    wet: np.ndarray
    ice: np.ndarray
    #: Whether the station can tell that something falls.
    senses: np.ndarray


def _minutes(when: datetime) -> float:
    return (when - cases.EPOCH) / timedelta(minutes=1)


def reports(table: pl.DataFrame, at: datetime) -> Reports:
    """What the airports of ``table`` reported in the ``OLDEST`` minutes before ``at``."""
    number = {icao: i for i, icao in enumerate(table["icao"].to_list())}
    body = net.get(REPORTS)
    lines = (gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body).decode("utf-8", "replace")
    rows = csv.reader(io.StringIO(lines[max(lines.find("raw_text,"), 0) :]))
    column = {name: i for i, name in reversed(list(enumerate(next(rows))))}

    def number_of(text: str) -> float:
        try:
            return float(text)
        except ValueError:  # blank, or VRB for a wind from no one side
            return np.nan

    newest: dict[int, tuple] = {}
    for row in rows:
        station = number.get(row[column["station_id"]])
        if station is None:
            continue
        minute = _minutes(datetime.fromisoformat(row[column["observation_time"]]).replace(tzinfo=None))
        t, wind, turned = (number_of(row[column[c]]) for c in ("temp_c", "wind_speed_kt", "wind_dir_degrees"))
        if not _minutes(at) - OLDEST <= minute <= _minutes(at) + 5 or not (np.isfinite(t) or np.isfinite(wind)):
            continue
        falling = [word for word in row[column["wx_string"]].split() if "VC" not in word]
        text = row[column["raw_text"]]
        senses = bool(falling) or ("PWINO" not in text and ("AO2" in text or "A02" in text or " AUTO " not in text))
        if station not in newest or newest[station][0] < minute:
            newest[station] = (minute, t * 1.8 + 32, wind * 1.150779, turned if 0 < turned <= 360 else np.nan,
                               any(map(WET.search, falling)), any(map(ICE.search, falling)), senses)
    if not newest:
        raise LookupError(f"{REPORTS} holds no report from the {OLDEST} minutes before {at:%Y-%m-%d %H:%M} UTC")
    minute, t, wind, turned, wet, ice, senses = (np.array(x) for x in zip(*newest.values()))
    seen = past.readings(t, wind, turned, np.full(len(t), np.nan))
    return Reports(np.array(list(newest)), minute, {v: seen[v] for v in VARIABLES}, wet, ice, senses)


@dataclass(frozen=True)
class Expected:
    """What the newest forecasts say at whole hours, as ``(hours, sites)``, or ``(2, hours, sites)`` for a vector the wind comes
    from. An airport that the corrections did not learn from is NaN."""

    hours: np.ndarray  # since 1970
    #: What an airport at each point would read.
    points: dict[str, np.ndarray]
    #: What sets the place itself apart: degrees to add, and a factor for the wind.
    warmer: np.ndarray
    ratio: np.ndarray
    airports: dict[str, np.ndarray]


def expected(learned: dict[str, Past], everyone: Sites, sites: Sites, trait: np.ndarray, index: np.ndarray,
             nudge: dict[str, np.ndarray], hours: np.ndarray, run: int, newest: datetime) -> Expected:
    """``run`` is the start of the newest HRRR run in hours since 1970, and ``newest`` that of GEFS. The rest is as in
    ``history.reconstruct``."""
    latitude, longitude = (np.concatenate([getattr(sites, f), getattr(everyone, f)]) for f in ("latitude", "longitude"))

    def fine(lead: int) -> tuple[np.ndarray, np.ndarray]:
        some = np.flatnonzero(leads == lead)
        return some, hrrr.fields(hours[some], latitude, longitude, learned["HRRR"].level, lead=lead)[:, :3]

    leads = np.maximum(hours - run, _LEAD)
    held = np.full((len(hours), 3, len(latitude)), np.nan, np.float32)
    with ThreadPoolExecutor(4) as pool:
        coarse = pool.submit(gefs.first_hours, hours, latitude, longitude, newest)
        for some, values in pool.map(fine, np.unique(leads[leads <= hrrr.LAST_STEP]).tolist()):
            held[some] = values
    return corrected(learned, everyone, sites, trait, index, nudge, hours, {"GEFS": coarse.result()[:, :3], "HRRR": held})


def corrected(learned: dict[str, Past], everyone: Sites, sites: Sites, trait: np.ndarray, index: np.ndarray,
              nudge: dict[str, np.ndarray], hours: np.ndarray, forecasts: dict[str, np.ndarray]) -> Expected:
    """``forecasts`` holds what each of ``SHARES`` says at the points and then at the airports: ``(hours, 3, sites)`` of degrees
    Celsius, and m/s eastward and northward."""
    n, parts = len(sites), {}
    for source, values in forecasts.items():
        made, guess = learned[source], past.plain(values)
        speed = guess["wind"]
        here = {v: made.airports.expected(v, sites, guess[v][..., :n], speed[:, :n], hours, index) for v in VARIABLES}
        there = {v: made.airports.expected_there(v, everyone, guess[v][..., n:], speed[:, n:], hours) for v in VARIABLES}
        own = {}
        for v in ("t", "wind"):
            coefficients = np.where(index[:, None] >= 0, 0.0, made.local[v].surface.at(sites, trait) + nudge.get(v, 0))
            own[v] = made.place(v, here[v], here["wind"], hours, sites.longitude, coefficients)
        parts[source] = {**here, "warmer": own["t"] - here["t"], "ratio": own["wind"] / np.maximum(here["wind"], 1e-3)}, there
    here = {v: past.mean_of(SHARES, {k: p[0][v] for k, p in parts.items()}) for v in (*VARIABLES, "warmer", "ratio")}
    there = {v: past.mean_of(SHARES, {k: p[1][v] for k, p in parts.items()}) for v in VARIABLES}
    return Expected(hours, {v: here[v] for v in VARIABLES}, here["warmer"], np.where(here["wind"] > 1e-3, here["ratio"], 1.0), there)


def between(values: np.ndarray, hours: np.ndarray, minute: np.ndarray, station: np.ndarray | None = None) -> np.ndarray:
    """``(..., hours, sites)`` drawn between whole hours to one minute, or to a minute for each position in ``station``."""
    at = np.clip(np.asarray(minute) / 60 - hours[0], 0, len(hours) - 1)
    low = np.minimum(at.astype(int), len(hours) - 2)
    share, pick = at - low, slice(None) if station is None else station
    return (1 - share) * values[..., low, pick] + share * values[..., low + 1, pick]


@dataclass(frozen=True)
class Heard:
    """The reports that count toward one variable, by how far each was from what was expected, and ``(reports, points)`` weights."""

    report: np.ndarray  # the position in ``Reports``
    left: np.ndarray
    weights: np.ndarray


def listen(learned: dict[str, Past], everyone: Sites, sites: Sites, index: np.ndarray, said: Expected, heard: Reports) -> dict[str, Heard]:
    """How each variable's reports are carried to the points."""
    out = {}
    for v in VARIABLES:
        left = heard.seen[v] - between(said.airports[v], said.hours, heard.minute, heard.station)
        fine = np.isfinite(left).all(0) if v == "vector" else np.isfinite(left)
        fine &= (np.hypot(*left) if v == "vector" else np.abs(np.nan_to_num(left))) < _FAULT["t" if v == "t" else "wind"]
        some = np.flatnonzero(fine)
        place = {int(s): i for i, s in enumerate(heard.station[some])}
        same = np.array([place.get(int(s), -1) for s in index])
        # Carrying one report at a time gives its weight.
        weights = past.carry_hours(np.eye(len(some)), learned["HRRR"].airports.hourly[v], everyone[heard.station[some]], sites, same)
        out[v] = Heard(some, left[..., some], weights)
    return out


def radar(sites: Sites, at: datetime) -> tuple[datetime | None, np.ndarray, np.ndarray]:
    """The time of NOAA's newest radar mosaic, the share of the cells around each point where something falls, and whether the
    radars reach the point."""
    nothing = None, np.zeros(len(sites)), np.zeros(len(sites), bool)
    for day in (at, at - timedelta(days=1)):
        found = sorted(net.list_objects(RADAR, f"CONUS/{FLAG}/{day:%Y%m%d}/"))
        if found:
            break
    else:
        return nothing
    when = datetime.strptime(found[-1].split("_")[-1].split(".")[0], "%Y%m%d-%H%M%S")
    if at - when > timedelta(minutes=30):
        return nothing
    grid = decode_mosaic(gzip.decompress(net.get(f"https://{RADAR}.s3.amazonaws.com/{found[-1]}")))
    return when, *around(grid, sites)


def around(grid: np.ndarray, sites: Sites) -> tuple[np.ndarray, np.ndarray]:
    """The last two of ``radar``, from a mosaic."""
    row, column = np.rint((_CORNER[0] - sites.latitude) * 100).astype(int), np.rint((sites.longitude - _CORNER[1]) * 100).astype(int)
    inside = (row >= 2) & (column >= 2) & (row < grid.shape[0] - 2) & (column < grid.shape[1] - 2)
    r, c = np.where(inside, row, 2), np.where(inside, column, 2)
    close = np.stack([grid[r + i, c + j] for i in range(-2, 3) for j in range(-2, 3)])
    return np.where(inside, (close > 0).mean(0), 0), inside & (grid[r, c] >= 0)


def falling(heard: Reports, everyone: Sites, sites: Sites, celsius: np.ndarray, minute: float, share: np.ndarray, covered: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray]:
    """The chance that rain, snow, or ice is falling at each point, and the chance that it is snow or ice if so."""
    able = np.flatnonzero(heard.senses)
    away = sites.distance(everyone[heard.station[able]])
    close = np.argsort(away, axis=1)[:, :8]
    weight = np.exp(-np.take_along_axis(away, close, 1) / 40 - (minute - heard.minute[able])[close] / 60)
    some, ice = ((weight * x[able][close]).sum(1) for x in (heard.wet | heard.ice, heard.ice))
    shown, nearby = np.sqrt(share), np.sqrt(some / (weight.sum(1) + 0.05))
    with_radar, without = (a + b * shown + c * nearby + d * shown * nearby for a, b, c, d in _FALLS)
    a, b, c = _FREEZES
    logistic = lambda x: 1 / (1 + np.exp(-x))
    return logistic(np.where(covered, with_radar, without)), logistic(a + b * celsius + c * (ice + 0.02) / (some + 0.04))


def hours_for(first: datetime, last: datetime) -> np.ndarray:
    """The whole hours around every minute from ``first`` to ``last``, in hours since 1970."""
    low, high = int(_minutes(first) // 60), int(-(-_minutes(last) // 60))
    return np.arange(low, max(high, low + 1) + 1)


def runs(at: datetime) -> tuple[int, datetime]:
    """The newest HRRR run, in hours since 1970, and the newest GEFS run."""
    with ThreadPoolExecutor(2) as pool:
        fine, coarse = pool.submit(hrrr.newest_run, at), pool.submit(live.newest_run, at, 9)
        return cases.hours_since(fine.result()), coarse.result()
