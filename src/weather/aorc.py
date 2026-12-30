"""AORC, NOAA's Analysis of Record for Calibration: hourly weather on a 1 km grid over the lower 48 states since 1979.

It is cut into blocks of 6 days by 1.07 degrees by 2.13 degrees, and a block is the least that can be read. A year of one
variable at one point takes about 50 MB. A finished year is added some months after it ends.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache

import numpy as np

from . import net
from .place import Sites

URL = "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com"
FIRST = datetime(1979, 2, 1)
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
    for year in range(datetime.now(UTC).year, FIRST.year, -1):
        try:
            net.get(f"{URL}/{year}.zarr/TMP_2maboveground/.zarray")
        except net.NotFound:
            continue
        return tuple(range(FIRST.year, year + 1))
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


def analysis(year: int, hours: np.ndarray, sites: Sites, names: tuple[str, ...] = ("t", "u", "v", "rain"), parallel: int = 12,
             wanted: np.ndarray | None = None) -> np.ndarray:
    """``(hours, names, points)`` at hours of a year, counted from its start: degrees C, m/s eastward and northward, mm in
    the hour before, and watts of sunlight on a square meter. ``wanted``, ``(hours, points)``, limits what is read, and the
    rest can be NaN."""
    row, column = _cell(sites)
    hours = np.asarray(hours)
    out = np.full((len(hours), len(names), len(sites)), np.nan, np.float32)
    block = row // _HIGH * (_COLUMNS // _WIDE + 1) + column // _WIDE
    order = np.argsort(block, kind="stable")
    held_by = np.split(order, np.flatnonzero(np.diff(block[order])) + 1)
    asks = [(k, int(t), here) for t in np.unique(hours // _HOURS) for here in held_by
            if wanted is None or wanted[np.ix_(hours // _HOURS == t, here)].any() for k in range(len(names))]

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
