"""Past conditions at a point, hour by hour.

Four sources of past weather are read, each for what it does best:

* ERA5, for the wind over open ground in every year, for temperature through 2015, and for the wind at the place through
  2017. Its cells are 28 km wide, so ``past`` corrects it to the airports of each hour and then to the place.
* AORC, NOAA's 1 km analysis, for temperature from 2016, for the wind at the place from 2018, and for precipitation in every
  year. In those years its source is an analysis that has taken in most stations, and it needs only the last correction.
  Before then its hourly wind and temperature are worse than ERA5's.
* The first hours of GEFS runs, for the months that ERA5 and AORC do not hold yet. They are out the same day.
* HRRR, NOAA's 3 km forecast of the hour ahead, where the caller asks for it. It begins in August 2014, and is averaged with
  the others.

``aorc`` and ``era5`` say what a year of each takes to read. A year of an airport's readings is 1 MB.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import aorc, cases, era5, gefs, hrrr, live, past, stations, urma
from .past import Past
from .place import Sites

FIRST = aorc.FIRST
#: The first year in which AORC serves each variable at the place itself.
_FROM = {"t": 2016, "wind": 2018, "vector": 2018}
#: HRRR's share of an estimate that it makes with ERA5 or GEFS, and the share of each of the two where they join AORC. These
#: did best at stations left out from July 2021 to June 2024, and HRRR's share did well in each year since 2014.
_HRRR, _BESIDE_AORC = 0.65, 0.2


def _readings(table: pl.DataFrame, near: np.ndarray, hours: np.ndarray) -> dict[str, np.ndarray]:
    """The readings of the stations ``near`` at ``hours`` since 1970, by ``past.VARIABLES``. The yearly files run a few days
    behind, and the Weather Service holds the last ones."""
    out = np.full((len(hours), 4, len(near)), np.nan, np.float32)
    when = [cases.EPOCH + timedelta(hours=int(h)) for h in hours]
    for year in sorted({w.year for w in when}):
        rows = np.array([i for i, w in enumerate(when) if w.year == year])
        inside = hours[rows] - int((datetime(year, 1, 1) - cases.EPOCH) / timedelta(hours=1))
        held = stations.read_year([table["id"][int(i)] for i in near], year)[inside][:, [0, 1, 3, 4]].astype(np.float32)
        out[rows] = np.where(held == stations.MISSING, np.nan, held / stations.SCALE)
    out[:, 0], out[:, [1, 3]] = out[:, 0] * 1.8 + 32, out[:, [1, 3]] * cases.MPH
    late = np.flatnonzero(hours >= int((live.now() - timedelta(days=live.NWS_DAYS) - cases.EPOCH) / timedelta(hours=1)) + 1)
    if len(late):
        first, many = int(hours[late].min()), int(hours[late].max() - hours[late].min()) + 1
        fresh = live.readings(table, near, cases.EPOCH + timedelta(hours=first), many)[hours[late] - first][:, :, near]
        # The parts of a report on the wind stay together.
        out[late, 0] = np.where(np.isfinite(fresh[:, 0]), fresh[:, 0], out[late, 0])
        out[late, 1:] = np.where(np.isfinite(fresh[:, 1:2]), fresh[:, 1:], out[late, 1:])
    return past.readings(*np.moveaxis(out, 1, 0))


def _neighbors(made: list[Past], table: pl.DataFrame, sites: Sites, index: np.ndarray, hours: np.ndarray, wanted: np.ndarray,
               variables: Iterable[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The airports that correct the points in each analysis of ``made``, and their readings. In early years many airports did
    not report, so more are read until each point has ``past.NEAREST`` reports in every hour wanted, or its ``past.MOST``
    nearest have been."""
    near, count, left = np.empty(0, int), past.NEAREST, np.arange(len(sites))
    seen = {v: np.empty((*((2,) if v == "vector" else ()), len(hours), 0), np.float32) for v in variables}
    while len(left):
        close = np.concatenate([index[index >= 0], *(m.airports.nearest(sites[left], variables, count) for m in made)])
        more = np.setdiff1d(close, near).astype(int)
        read, near = _readings(table, more, hours), np.concatenate([near, more])
        order = np.argsort(near)
        near, seen = near[order], {v: np.concatenate([x, read[v]], axis=-1)[..., order] for v, x in seen.items()}
        if count >= past.MOST:
            break
        left = left[np.any([m.airports.lacking(sites[left], count, near, seen, wanted[:, left]) for m in made], axis=0)]
        count *= 2
    return near, seen


def _groups(hours: np.ndarray) -> dict[tuple[int, str], np.ndarray]:
    """The hours by year and by which coarse analysis holds them: ERA5, or else GEFS."""
    out: dict[tuple[int, str], list[int]] = {}
    for i, h in enumerate(hours):
        when = cases.EPOCH + timedelta(hours=int(h))
        out.setdefault((when.year, "ERA5" if era5.covers(when.year, when.month) else "GEFS"), []).append(i)
    return {k: np.array(rows) for k, rows in out.items()}


def reconstruct(learned: dict[str, Past], table: pl.DataFrame, sites: Sites, trait: np.ndarray, index: np.ndarray,
                nudge: dict[str, np.ndarray], hours: np.ndarray, wanted: np.ndarray | None = None, gusts: bool = False,
                with_hrrr: bool = False) -> dict[str, np.ndarray]:
    """Past weather at ``hours`` since 1970 and the points of ``sites``, as ``(hours, points)``, or ``(2, hours, points)`` for
    a vector the wind comes from.

    ``learned`` holds ``Past`` by analysis, ``index`` the station each point is at, or -1, and ``nudge`` what the caller's
    features add to the coefficients of each place. ``wanted``, ``(hours, points)``, limits what is read. ``gusts`` adds
    ``open_gust`` and ``raw_gust``, for which ERA5's files are large, and ``with_hrrr`` adds HRRR to the sources.
    """
    hours, n = np.asarray(hours), len(sites)
    wanted = np.ones((len(hours), n), bool) if wanted is None else wanted
    out = {v: np.full((len(hours), n), np.nan, np.float32) for v in ("t", "wind", "open", "rain") + (("open_gust", "raw_gust") if gusts else ())}
    out |= {v: np.full((2, len(hours), n), np.nan, np.float32) for v in ("vector", "open_vector")}
    out |= {f"{v}_from": np.full(len(hours), "", dtype=object) for v in ("t", "wind", "open") + (("raw_gust",) if gusts else ())}
    for (year, coarse), rows in _groups(hours).items():
        points = np.flatnonzero(wanted[rows].any(0))
        if not len(points):
            continue
        at = np.ix_(rows, points)
        here = _one(learned, coarse, year, table, sites[points], trait[points], index[points],
                    {v: c[points] for v, c in nudge.items()}, hours[rows], wanted[at], gusts, with_hrrr)
        for name, value in here.items():
            if name.endswith("_from"):
                out[name][rows] = value
            else:
                out[name][(slice(None), *at) if value.ndim == 3 else at] = value
    return out


def _open(made: Past, coarse: str, table: pl.DataFrame, sites: Sites, index: np.ndarray, hours: np.ndarray, near: np.ndarray,
          seen: dict[str, np.ndarray]) -> tuple[dict, dict, dict]:
    """The readings of the airports ``near`` with every gust filled in, what the coarse analysis says at the points and then at
    those airports, and what an airport at each point would have read."""
    everyone, gusts = Sites.of(table), "gust" in seen
    latitude, longitude = (np.concatenate([getattr(sites, f), getattr(everyone, f)[near]]) for f in ("latitude", "longitude"))
    if coarse == "ERA5":
        held = era5.fields(hours, latitude, longitude)
        if gusts:
            held = np.concatenate([held, era5.gusts(hours, latitude, longitude)[:, None]], axis=1)
    elif coarse == "HRRR":
        held = hrrr.fields(hours, latitude, longitude, made.level)[:, : 4 if gusts else 3]
    else:
        held = gefs.first_hours(hours, latitude, longitude, newest=live.newest_run(live.now(), 9))[:, : 4 if gusts else 3]
    guess, n = past.plain(held), len(sites)
    speed = guess["wind"]
    if gusts:
        seen = past.with_gusts(coarse, seen, guess["gust"][:, n:])
    said = {v: made.airports.at(v, sites, guess[v][..., :n], speed[:, :n], hours, near, guess[v][..., n:], speed[:, n:], seen[v], index)
            for v in guess}
    return seen, guess, said


def _mean(shares: dict[str, float], values: dict[str, np.ndarray]) -> np.ndarray:
    """The weighted mean of several sources, or the first of them alone where another has nothing."""
    whole = sum(share * values[source] for source, share in shares.items())
    return np.where(np.isfinite(whole), whole, values[next(iter(shares))])


def _one(learned: dict[str, Past], coarse: str, year: int, table: pl.DataFrame, sites: Sites, trait: np.ndarray, index: np.ndarray,
         nudge: dict[str, np.ndarray], hours: np.ndarray, wanted: np.ndarray, gusts: bool, with_hrrr: bool) -> dict:
    """``reconstruct`` within one year and one coarse analysis."""
    n, fine, with_hrrr = len(sites), year in aorc.years(), with_hrrr and year >= hrrr.FIRST.year
    ask, names = (table, sites, index), [v for v in past.VARIABLES if gusts or v != "gust"]
    near, heard = _neighbors([learned[k] for k in (coarse, "HRRR")[: 1 + with_hrrr]], *ask, hours, wanted, names)
    seen, guess, said = _open(learned[coarse], coarse, *ask, hours, near, heard)
    if gusts:
        raw, lost = guess["gust"][:, :n], ~np.isfinite(guess["gust"]).any(1)
        if coarse == "ERA5" and lost.any():
            # The archive adds a month's gust after its wind. GEFS stands in until then.
            stand = _neighbors([learned["GEFS"]], *ask, hours[lost], wanted[lost], names)
            _, other, stand = _open(learned["GEFS"], "GEFS", *ask, hours[lost], *stand)
            said["gust"][lost], raw[lost] = stand["gust"], other["gust"][:, :n]
        raw_from = np.where(lost, "GEFS", coarse).astype(object)
    # What each source says over open ground, or at its own cells, and its wind there as published.
    given = {coarse: (said, guess["vector"][..., :n])}
    open_shares, there = {coarse: 1.0}, np.zeros(len(hours), bool)
    if with_hrrr:
        _, new, also = _open(learned["HRRR"], "HRRR", *ask, hours, near, heard)
        given["HRRR"], there = (also, new["vector"][..., :n]), np.isfinite(new["wind"][:, :n]).any(1)
        open_shares = {coarse: 1 - _HRRR, "HRRR": _HRRR}
        if gusts:
            raw, raw_from = np.where(there[:, None], new["gust"][:, :n], raw), np.where(there, "HRRR", raw_from)
    # Hours without HRRR name only the source that is left.
    named = lambda shares: np.where(there, "+".join(shares), next(iter(shares))).astype(object)
    over = {v: _mean(open_shares, {k: g[0][v] for k, g in given.items()}) for v in names}
    out = {"open": over["wind"], "open_vector": over["vector"], "open_from": named(open_shares)}
    if gusts:
        # Each is corrected by itself, and a gust is no weaker than the wind.
        out |= {"open_gust": np.maximum(over["gust"], over["wind"]), "raw_gust": raw, "raw_gust_from": raw_from}
    if fine:
        origin = int((datetime(year, 1, 1) - cases.EPOCH) / timedelta(hours=1))
        read = (("t",) if year >= _FROM["t"] else ()) + (("u", "v") if year >= _FROM["wind"] else ()) + ("rain",)
        held = dict(zip(read, np.moveaxis(aorc.analysis(year, hours - origin, sites, read, wanted=wanted), 1, 0)))
        out["rain"] = held["rain"] / 25.4
        blank = np.full_like(held["rain"], np.nan)
        close = past.plain(np.stack([held.get(k, blank) for k in ("t", "u", "v")], axis=1))
        given["AORC"] = close, close["vector"]
    else:
        out["rain"] = urma.rain(hours, sites.latitude, sites.longitude) / 25.4

    def place(source: str, v: str) -> np.ndarray:
        by, base = learned[source], given[source][0]
        brisk = said["wind"] if source == "AORC" and year < _FROM["wind"] else base["wind"]
        coefficients = by.local[v].surface.at(sites, trait) + nudge.get(v, 0)
        return by.place(v, base[v], brisk, hours, sites.longitude, np.where(index[:, None] >= 0, 0.0, coefficients))

    for v in ("t", "wind"):
        shares = open_shares
        if fine and year >= _FROM[v]:
            shares = {"AORC": 1.0}
            if with_hrrr and v == "wind":
                shares = {"AORC": 1 - 2 * _BESIDE_AORC, coarse: _BESIDE_AORC, "HRRR": _BESIDE_AORC}
        made = {source: place(source, v) for source in shares}
        out[v], out[f"{v}_from"] = _mean(shares, made), named(shares)
        if v == "wind":
            out["vector"] = _mean(shares, {k: np.where(index >= 0, given[k][0]["vector"], learned[k].turned(given[k][1]) * made[k])
                                           for k in shares})
    # At a station, its own reading stands wherever there is one.
    own = np.flatnonzero(index >= 0)
    spot = np.searchsorted(near, index[own])
    for name, v in (("t", "t"), ("wind", "wind"), ("open", "wind"), ("vector", "vector"), ("open_vector", "vector"),
                    *((("open_gust", "gust"),) if gusts else ())):
        reading = seen[v][..., spot]
        out[name][..., own] = np.where(np.isfinite(reading), reading, out[name][..., own])
    return out


def to_frame(made: dict[str, np.ndarray], hours: np.ndarray) -> pl.DataFrame:
    """One row for each hour and location."""
    many, n = made["t"].shape
    times = np.repeat(np.array([cases.EPOCH + timedelta(hours=int(h)) for h in hours], dtype="datetime64[us]"), n)
    out = {"location": np.tile(np.arange(n), many), "time": times, "temperature": made["t"].ravel()}
    for name, speed, vector in (("wind", made["wind"], made["vector"]), ("open_wind", made["open"], made["open_vector"])):
        turned = np.degrees(np.arctan2(vector[0], vector[1])) % 360
        out |= {f"{name}_speed": speed.ravel(), f"{name}_direction": turned.ravel(),
                f"{name}_to_east": -vector[0].ravel(), f"{name}_to_north": -vector[1].ravel()}
    if "open_gust" in made:
        out |= {"open_wind_gust": made["open_gust"].ravel(), "uncorrected_wind_gust": made["raw_gust"].ravel()}
    out["precipitation"] = made["rain"].ravel()
    names = (("temperature", "t"), ("wind", "wind"), ("open_wind", "open")) + ((("wind_gust", "raw_gust"),) if "raw_gust" in made else ())
    out |= {f"{name}_from": np.repeat(made[f"{v}_from"].astype(str), n) for name, v in names}
    return pl.DataFrame(out).with_columns(pl.col(pl.Float32, pl.Float64).cast(pl.Float64).fill_nan(None))
