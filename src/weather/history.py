"""Past conditions at a point, hour by hour, from NOAA's Analysis of Record for Calibration (AORC).

AORC is hourly on a 1 km grid from 1979, and its wind runs several mph below what stations read. It is corrected here
in two steps: its wind is scaled by the ratio found at the stations around the point, and then part of what the
stations still differ by at each hour is carried to the point. AORC has already taken in many of these stations, so
little is left to correct, and carrying too much makes it worse. How much to carry, and whether to scale at all, is
chosen for each request by leaving out one of the stations at a time. Carrying nothing is one of the choices.

The archive is cut into blocks of 6 days by 1.07 degrees by 2.13 degrees, and a block is the least that can be read. A
year at one point takes about 200 MB. The stations used are the ones inside the blocks the points need, because they
cost nothing more. For years that AORC does not cover, the stations alone give the answer.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import polars as pl

from . import cases, live, net, stations
from .place import Kriging, Sites

URL = "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com"
_FIRST_YEAR = 1979
#: The grid: its south-west corner in degrees, cells to a degree, and its size.
_SOUTH, _WEST, _CELLS = 20.0, -130.0, 120
_ROWS, _COLUMNS = 4201, 8401
_HOURS, _HIGH, _WIDE = 144, 128, 256
_MISSING = -32767
_SCALE = 0.1


def _cell(sites: Sites) -> tuple[np.ndarray, np.ndarray]:
    row = np.rint((sites.latitude - _SOUTH) * _CELLS).astype(int)
    column = np.rint((sites.longitude - _WEST) * _CELLS).astype(int)
    return np.clip(row, 0, _ROWS - 1), np.clip(column, 0, _COLUMNS - 1)


@lru_cache(maxsize=1)
def years() -> tuple[int, ...]:
    """The years AORC covers."""
    for year in range(live.now().year, _FIRST_YEAR, -1):
        try:
            net.get(f"{URL}/{year}.zarr/TMP_2maboveground/.zarray")
        except net.NotFound:
            continue
        return tuple(range(_FIRST_YEAR, year + 1))
    raise LookupError(f"{URL} holds no years")


def _block(year: int, name: str, block: tuple[int, int, int]) -> np.ndarray | None:
    import zstandard

    try:
        body = net.get(f"{URL}/{year}.zarr/{name}/{'.'.join(map(str, block))}")
    except net.NotFound:
        return None  # The archive leaves out a block that holds nothing.
    raw = zstandard.ZstdDecompressor().decompress(body, max_output_size=2 * _HOURS * _HIGH * _WIDE)
    return np.frombuffer(raw, "<i2").reshape(_HOURS, _HIGH, _WIDE)


_NAMES = {"t": "TMP_2maboveground", "u": "UGRD_10maboveground", "v": "VGRD_10maboveground", "rain": "APCP_surface",
          "sun": "DSWRF_surface"}


def analysis(year: int, hours: np.ndarray, sites: Sites, names: tuple[str, ...] = ("t", "u", "v", "rain"), parallel: int = 12) -> np.ndarray:
    """``(hours, names, points)`` at hours of a year, counted from its start: degrees C, m/s eastward and northward, mm in
    the hour before, and watts of sunlight on a square meter."""
    row, column = _cell(sites)
    hours = np.asarray(hours)
    out = np.full((len(hours), len(names), len(sites)), np.nan, np.float32)
    block = row // _HIGH * (_COLUMNS // _WIDE + 1) + column // _WIDE
    order = np.argsort(block, kind="stable")
    held_by = np.split(order, np.flatnonzero(np.diff(block[order])) + 1)
    asks = [(k, int(t), here) for t in np.unique(hours // _HOURS) for here in held_by for k in range(len(names))]

    def read(ask: tuple[int, int, np.ndarray]) -> None:
        k, t, here = ask
        held = _block(year, _NAMES[names[k]], (t, int(row[here[0]]) // _HIGH, int(column[here[0]]) // _WIDE))
        if held is None:
            return
        at = np.flatnonzero(hours // _HOURS == t)
        values = held[(hours[at] % _HOURS)[:, None], row[here] % _HIGH, column[here] % _WIDE].astype(np.float32)
        out[at[:, None], k, here] = np.where(values == _MISSING, np.nan, values * _SCALE)

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(read, asks))
    if "t" in names:
        out[:, names.index("t")] -= 273.15
    return out


def _aorc(year: int, first: int, last: int, sites: Sites) -> np.ndarray:
    """``(hours, 3, points)`` for hours ``first`` to ``last`` of a year: degrees C, m/s, and mm in the hour before."""
    out = analysis(year, np.arange(first, last + 1), sites)
    return np.stack([out[:, 0], np.hypot(out[:, 1], out[:, 2]), out[:, 3]], axis=1)


def _near(sites: Sites, held: Sites, good: np.ndarray, hide: np.ndarray) -> np.ndarray:
    """The stations in the blocks the points need, with the nearest few wherever those blocks hold too few."""
    row, column = _cell(sites)
    their_row, their_column = _cell(held)
    blocks = set(zip((row // _HIGH).tolist(), (column // _WIDE).tolist()))
    inside = {int(s) for s in good if (int(their_row[s]) // _HIGH, int(their_column[s]) // _WIDE) in blocks}
    away = sites.distance(held)
    for i in range(len(sites)):
        order = good[np.argsort(away[i][good])]
        inside |= {int(s) for s in order[:4]}
    return np.array(sorted(inside - set(hide[hide >= 0].tolist())))


def _carry(left: np.ndarray, near: Sites, to: Sites, kernel: Kriging, own: float) -> np.ndarray:
    """Simple kriging of ``(hours, stations)`` differences to ``to``. Stations missing in an hour take no part in it.

    ``own`` is the share of a difference that belongs to its station alone, from 0 to 1.
    """
    out = np.zeros((len(left), len(to)), np.float32)
    if own >= 1:
        return out
    shared = (1 - own) * Kriging._shared(near, near, kernel.reach, kernel.climb) + own * np.eye(len(near))
    cross = (1 - own) * Kriging._shared(to, near, kernel.reach, kernel.climb)
    there = np.isfinite(left)
    patterns, which = np.unique(there, axis=0, return_inverse=True)
    for p, pattern in enumerate(patterns):
        use, rows = np.flatnonzero(pattern), np.flatnonzero(which.ravel() == p)
        if len(use):
            weights = np.linalg.solve(shared[np.ix_(use, use)] + 1e-6 * np.eye(len(use)), cross[:, use].T)
            out[rows] = left[np.ix_(rows, use)] @ weights
    return out


_SHARES = (1.0, 0.96, 0.9, 0.8, 0.5, 0.3, 0.1)


def _ratio(seen: np.ndarray, grid: np.ndarray) -> float:
    both = np.isfinite(seen) & np.isfinite(grid)
    total = np.where(both, grid, 0).sum()
    return float(np.where(both, seen, 0).sum() / total) if total > 0 else 1.0


def _choose(seen: np.ndarray, grid: np.ndarray, near: Sites, kernel: Kriging, scaled: bool) -> tuple[bool, float]:
    """Whether to scale the grid and the ``own`` to carry with, by the error at each station when it is left out."""
    m = len(near)
    some = np.linspace(0, len(seen) - 1, min(len(seen), 240)).astype(int)
    seen, grid = seen[some], grid[some]
    if m < 4:
        return False, 1.0
    best = (np.inf, False, 1.0)
    for scale in (False, True) if scaled else (False,):
        for own in _SHARES:
            miss = []
            for j in range(m):
                rest = np.delete(np.arange(m), j)
                ratio = _ratio(seen[:, rest], grid[:, rest]) if scale else 1.0
                left = seen[:, rest] - ratio * grid[:, rest]
                miss.append(ratio * grid[:, j] + _carry(left, near[rest], near[[j]], kernel, own)[:, 0] - seen[:, j])
            best = min(best, (float(np.nanmean(np.abs(miss))), scale, own))
    return best[1], best[2]


def history(sites: Sites, table: pl.DataFrame, kernels: dict[str, Kriging], start: datetime, end: datetime,
            hide: np.ndarray | None = None) -> pl.DataFrame:
    """Hourly conditions from ``start`` through ``end``. ``hide`` names stations to leave out, for a test."""
    if end < start:
        raise ValueError(f"the end ({end}) is before the start ({start})")
    if start.year < _FIRST_YEAR:
        raise ValueError(f"the record begins in {_FIRST_YEAR}")
    held = Sites.of(table)
    good = np.flatnonzero(cases.usable(table))
    near = _near(sites, held, good, np.full(1, -1) if hide is None else np.asarray(hide))
    both = Sites(*(np.concatenate([getattr(held[near], f), getattr(sites, f)]) for f in Sites.__dataclass_fields__))
    m, frames = len(near), []
    for year in range(start.year, end.year + 1):
        origin = datetime(year, 1, 1)
        first = max(int((start - origin) / timedelta(hours=1)), 0)
        last = min(int((end - origin) / timedelta(hours=1)), int((datetime(year + 1, 1, 1) - origin) / timedelta(hours=1)) - 1)
        seen = stations.read_year([table["id"][int(i)] for i in near], year).astype(np.float32)[first : last + 1]
        seen = np.where(seen == stations.MISSING, np.nan, seen / stations.SCALE)
        analysis = year in years()
        if analysis:
            grid = _aorc(year, first, last, both)
        else:
            # With no analysis, the first guess is flat but for the change of temperature with height.
            grid = np.zeros((last - first + 1, 3, len(both)), np.float32)
            grid[:, 0] = np.nanmean(seen[:, 0] + 0.0065 * both.height[:m], 1)[:, None] - 0.0065 * both.height
            grid[:, 1] = np.nanmean(seen[:, 1], 1)[:, None]
            grid[:, 2] = np.nan
        around, there = both[np.arange(m)], []
        for k, kernel in ((0, kernels["gap_t"]), (1, kernels["gap_wind"])):
            scale, own = _choose(seen[:, k], grid[:, k, :m], around, kernel, scaled=k == 1)
            ratio = _ratio(seen[:, k], grid[:, k, :m]) if scale else 1.0
            there.append(ratio * grid[:, k, m:] + _carry(seen[:, k] - ratio * grid[:, k, :m], around, sites, kernel, own))
        t, wind = there[0], np.maximum(there[1], 0)
        hours = np.array([origin + timedelta(hours=h) for h in range(first, last + 1)], dtype="datetime64[us]")
        n = len(sites)
        frames.append(pl.DataFrame({
            "time": np.repeat(hours, n), "location": np.tile(np.arange(n), len(hours)),
            "temperature": (t * 1.8 + 32).ravel(), "wind_speed": (wind * cases.MPH).ravel(),
            "precipitation": (grid[:, 2, m:] / 25.4).ravel(),
            "source": ["AORC and stations" if analysis else "stations"] * (n * len(hours)),
        }))
    return pl.concat(frames)
