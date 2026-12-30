"""ERA5, the hourly reanalysis of the European Centre for Medium-Range Weather Forecasts, at points.

It is read from the public copy that the National Center for Atmospheric Research keeps on AWS, which begins in 1940 and
runs about three months behind. ERA5 comes from the Copernicus Climate Change Service, which allows any use that credits it.

A month of one variable is one HDF5 file, cut into blocks of 27 hours by 35 degrees of latitude by 69 of longitude. Two
blocks hold the lower 48 states. A block is about 1.4 MB, so a year of temperature and wind takes about 1.4 GB for one half
of the country, however many points are asked for. Gusts are stored otherwise, as blocks of 12 hours over the whole globe,
and a year of them is 16 GB. The blocks are found and unpacked here without an HDF5 library, because those read one at a
time.
"""

from __future__ import annotations

import re
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

from . import net
from .grid import Sampler

URL = "https://nsf-ncar-era5.s3.amazonaws.com"
NAMES = {"t": "167_2t", "u": "165_10u", "v": "166_10v"}
_ROWS, _COLUMNS, _CELLS = 721, 1440, 4  # from the North Pole southward and from Greenwich eastward, and cells to a degree
_EPOCH = datetime(1970, 1, 1)
#: Where a file's header says that a variable of three or four dimensions is stored in blocks: the address of the index, and
#: then the size of a block and of a value.
_LAYOUT = re.compile(rb"\x03\x02(?:\x04(.{8})(.{12})|\x05(.{8})(.{16}))\x04\x00\x00\x00", re.DOTALL)
_HEADER = 1 << 17


def _file(year: int, month: int, name: str) -> str:
    last = datetime(year + month // 12, month % 12 + 1, 1) - timedelta(hours=1)
    return f"{URL}/e5.oper.an.sfc/{year}{month:02d}/e5.oper.an.sfc.128_{NAMES[name]}.ll025sc.{year}{month:02d}0100_{last:%Y%m%d%H}.nc"


@lru_cache(maxsize=4096)
def covers(year: int, month: int) -> bool:
    """Whether the archive holds a month."""
    try:
        net.get(_file(year, month, "v"), (0, 0))
    except net.NotFound:
        return False
    return True


@lru_cache(maxsize=4096)
def _index(url: str) -> tuple[tuple[int, ...], dict[tuple[int, ...], tuple[int, int]]]:
    """The size of a block, and where each block of the file starts and how long it is."""
    # The latitudes, longitudes, and times have fewer dimensions, so the first match is the variable.
    found = _LAYOUT.search(net.get(url, (0, _HEADER - 1)))
    if found is None:
        raise ValueError(f"{url} is not laid out as ERA5's files are")
    address, size = found[1] or found[3], found[2] or found[4]
    size = struct.unpack(f"<{len(size) // 4}I", size)
    key = struct.Struct(f"<2I{len(size) + 2}Q")
    blocks, level = {}, [struct.unpack("<Q", address)[0]]
    while level:
        below = []
        for body in net.get_many([(url, (at, at + 8191)) for at in level]):
            if body[:4] != b"TREE" or body[4] != 1:
                raise ValueError(f"the index of {url} can't be read")
            used = struct.unpack("<H", body[6:8])[0]
            # A key is the block's length, a mask, its place, and a zero. An address follows each key.
            for k in range(used):
                length, _, *place, _, address = key.unpack_from(body, 24 + key.size * k)
                if body[5]:
                    below.append(address)
                else:
                    blocks[tuple(p // s for p, s in zip(place, size))] = address, length
        level = below
    return size, blocks


def _block(url: str, at: tuple[int, ...]) -> np.ndarray:
    size, blocks = _index(url)
    start, length = blocks[at]
    raw = np.frombuffer(zlib.decompress(net.get(url, (start, start + length - 1))), np.uint8)
    # The first bytes of all the values come first, then the second bytes, and so on.
    return raw.reshape(4, -1).T.copy().view("<f4").reshape(size)


def fields(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, names: tuple[str, ...] = ("t", "u", "v"),
           parallel: int = 12) -> np.ndarray:
    """``(hours, names, points)`` at ``hours`` since 1970: degrees Celsius, and m/s eastward and northward. Values between
    the points of the grid are weighed by distance. Months that the archive lacks are NaN."""
    hours = np.asarray(hours)
    out = np.full((len(hours), len(names), len(latitude)), np.nan, np.float32)
    down, along = (90 - np.asarray(latitude, float)) * _CELLS, (np.asarray(longitude, float) % 360) * _CELLS
    row, column = np.floor(down).astype(int), np.floor(along).astype(int)
    south, east = (down - row).astype(np.float32), (along - column).astype(np.float32)
    corners = [((row + i, (column + j) % _COLUMNS), (south if i else 1 - south) * (east if j else 1 - east))
               for i in (0, 1) for j in (0, 1)]
    when = [_EPOCH + timedelta(hours=int(h)) for h in hours]
    months: dict[tuple[int, int], list[int]] = {}
    for i, w in enumerate(when):
        months.setdefault((w.year, w.month), []).append(i)
    months = {m: np.array(rows) for m, rows in months.items() if covers(*m)}

    asks = []
    for (year, month), rows in months.items():
        inside = hours[rows] - int((datetime(year, month, 1) - _EPOCH) / timedelta(hours=1))
        for k, name in enumerate(names):
            url = _file(year, month, name)
            size, _ = _index(url)
            tiles = {(int(r), int(c)) for (rs, cs), _ in corners for r, c in zip(rs // size[1], cs // size[2])}
            asks += [(url, k, rows[inside // size[0] == t], inside[inside // size[0] == t] % size[0], (int(t), *tile))
                     for t in np.unique(inside // size[0]) for tile in tiles]
        out[rows] = 0

    def read(ask: tuple) -> list[tuple]:
        url, k, rows, inside, at = ask
        held, size = _block(url, at), _index(url)[0]
        parts = []
        for (r, c), share in corners:
            here = np.flatnonzero((r // size[1] == at[1]) & (c // size[2] == at[2]))
            parts.append((rows, k, here, held[inside[:, None], r[here] % size[1], c[here] % size[2]] * share[here]))
        return parts

    with ThreadPoolExecutor(parallel) as pool:
        for parts in pool.map(read, asks):
            for rows, k, here, values in parts:
                out[rows[:, None], k, here] += values
    if "t" in names:
        out[:, names.index("t")] -= 273.15
    return out


def gusts(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, parallel: int = 4) -> np.ndarray:
    """``(hours, points)`` of the gust at ``hours`` since 1970, in m/s. Months that the archive lacks are NaN."""
    hours = np.asarray(hours)
    out, sampler = np.full((len(hours), len(latitude)), np.nan, np.float32), Sampler(latitude, longitude)
    asks: dict[tuple[str, int], list[tuple[int, int]]] = {}
    for i, h in enumerate(hours):
        # A file begins at 6 a.m. on the 1st or the 16th, and holds forecasts of 1 to 12 hours from every 12th hour.
        when = _EPOCH + timedelta(hours=int(h))
        back = when - timedelta(hours=7)
        start = datetime(back.year, back.month, 16 if back.day >= 16 else 1, 6)
        stop = datetime(start.year, start.month, 16, 6) if start.day == 1 else datetime(start.year + start.month // 12, start.month % 12 + 1, 1, 6)
        step = int((when - start) / timedelta(hours=1)) - 1
        url = (f"{URL}/e5.oper.fc.sfc.instan/{start:%Y%m}/e5.oper.fc.sfc.instan.228_029_i10fg.ll025sc."
               f"{start:%Y%m%d%H}_{stop:%Y%m%d%H}.nc")
        asks.setdefault((url, step // 12), []).append((i, step % 12))

    def read(ask: tuple[tuple[str, int], list[tuple[int, int]]]) -> None:
        (url, run), rows = ask
        try:
            held = _block(url, (run, 0, 0, 0))[0]
        except net.NotFound:
            return
        for i, step in rows:
            out[i] = sampler.at(held[step])

    with ThreadPoolExecutor(parallel) as pool:
        list(pool.map(read, asks.items()))
    return out
