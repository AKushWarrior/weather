"""The fine shape of temperature and wind over the country, from NOAA's UnRestricted Mesoscale Analysis (URMA).

URMA is hourly on a 2.5 km grid. Each hour has two versions: a first guess, which is a short high-resolution forecast
fitted to the terrain, and the analysis, which then takes in every station's reading. Only the first guess is used
here. The analysis at a station already contains that station's reading, so a test on it would mean nothing.

What is wanted is how a place differs from its surroundings at each hour of the day and time of year. That is a few
coefficients at each grid cell, fitted over many hours and kept as one map, the atlas. A point then takes a lookup.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

from . import net
from .grid import decode_flat

URL = "https://noaa-urma-pds.s3.amazonaws.com"
#: Discipline, category, number, and height above ground of what is read.
_WANTED = {"t": (0, 0, 0, 2), "wind": (0, 2, 1, 10)}
VARIABLES = tuple(_WANTED)
_VECTOR = {"x": (0, 2, 2, 10), "y": (0, 2, 3, 10)}
_MPH = 2.23694


@dataclass(frozen=True)
class Lambert:
    """The grid's map projection, from the numbers in its files."""

    rows: int
    columns: int
    first_latitude: float
    first_longitude: float
    cone: float
    center: float
    step: float
    radius: float = 6371200.0

    def _xy(self, latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, phi = np.sin(np.radians(self.cone)), np.radians(latitude)
        scale = np.cos(np.radians(self.cone)) * np.tan(np.pi / 4 + np.radians(self.cone) / 2) ** n / n
        rho = self.radius * scale / np.tan(np.pi / 4 + phi / 2) ** n
        turn = n * np.radians((np.asarray(longitude) - self.center + 180) % 360 - 180)
        return rho * np.sin(turn), -rho * np.cos(turn)

    def cell(self, latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The row and column of each point, with fractions."""
        x, y = self._xy(np.asarray(latitude, float), np.asarray(longitude, float))
        x0, y0 = self._xy(np.array(self.first_latitude), np.array(self.first_longitude))
        return (y - y0) / self.step, (x - x0) / self.step

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """The latitude and the longitude of each cell, as ``(rows, columns)``."""
        n = np.sin(np.radians(self.cone))
        x0, y0 = self._xy(np.array(self.first_latitude), np.array(self.first_longitude))
        x, y = np.meshgrid(x0 + np.arange(self.columns) * self.step, y0 + np.arange(self.rows) * self.step)
        scale = np.cos(np.radians(self.cone)) * np.tan(np.pi / 4 + np.radians(self.cone) / 2) ** n / n
        latitude = 2 * np.arctan((self.radius * scale / np.hypot(x, y)) ** (1 / n)) - np.pi / 2
        return np.degrees(latitude), self.center + np.degrees(np.arctan2(x, -y) / n)

    def at(self, field: np.ndarray, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        """``field`` (``..., rows, columns``) at each point, bilinear."""
        row, column = self.cell(latitude, longitude)
        i = np.clip(np.floor(row).astype(int), 0, self.rows - 2)
        j = np.clip(np.floor(column).astype(int), 0, self.columns - 2)
        a, b = np.clip(row - i, 0, 1), np.clip(column - j, 0, 1)
        return ((1 - a) * (1 - b) * field[..., i, j] + (1 - a) * b * field[..., i, j + 1]
                + a * (1 - b) * field[..., i + 1, j] + a * b * field[..., i + 1, j + 1])


#: The grid of every file since 2018.
GRID = Lambert(1597, 2345, 19.228976, -126.276552, 25.0, -95.0, 2539.703)


def _what(head: bytes) -> tuple[int, int, int, int]:
    """Discipline, category, number, and level of a GRIB message, from its first bytes."""
    at, discipline = 16, head[6]
    while at + 5 < len(head):
        size, section = int.from_bytes(head[at : at + 4], "big"), head[at + 4]
        if section == 4:
            level = int.from_bytes(head[at + 24 : at + 28], "big") if head[at + 22] == 103 else -1
            return discipline, head[at + 9], head[at + 10], level
        at += size
    raise ValueError("a GRIB message does not describe itself in its first bytes")


def first_guess(hour: datetime) -> dict[str, np.ndarray]:
    """The first guess at one hour, by ``VARIABLES``: degrees Celsius and m/s, south to north."""
    out = _read(hour, _WANTED)
    out["t"] = out["t"] - 273.15
    return out


def _read(hour: datetime, wanted: dict[str, tuple[int, int, int, int]]) -> dict[str, np.ndarray]:
    """Messages of the first guess. Most years have no index beside the file, so they are found by stepping from header to
    header."""
    url = f"{URL}/urma2p5.{hour:%Y%m%d}/urma2p5.t{hour:%H}z.2dvarges_ndfd.grb2_wexp"
    out, at = {}, 0
    for _ in range(20):
        try:
            head = net.get(url, (at, at + 399))
        except OSError:
            break  # past the last message
        size = int.from_bytes(head[8:16], "big")
        what = _what(head)
        for name, sought in wanted.items():
            if what == sought:
                out[name] = decode_flat(net.get(url, (at, at + size - 1)))
        if len(out) == len(wanted):
            break
        at += size
    if len(out) < len(wanted):
        raise net.NotFound(f"{url} lacks {sorted(set(wanted) - set(out))}")
    return out


@lru_cache(maxsize=4)
def _turn(grid: Lambert = GRID) -> np.ndarray:
    """The angle from the projection's middle meridian to each cell's own, in radians, east positive. On the map it is the
    angle between the grid's north and true north."""
    x0, y0 = grid._xy(np.array(grid.first_latitude), np.array(grid.first_longitude))
    x = x0 + np.arange(grid.columns) * grid.step
    y = y0 + np.arange(grid.rows) * grid.step
    return np.arctan2(x[None, :], -y[:, None]).astype(np.float32)


@lru_cache(maxsize=4)
def solar_hour_shift(grid: Lambert = GRID) -> np.ndarray:
    """Hours to add to UTC for local solar time, at each cell."""
    return ((grid.center + np.degrees(_turn(grid) / np.sin(np.radians(grid.cone)))) / 15).astype(np.float32)


def comes_from(hour: datetime) -> np.ndarray:
    """``(2, rows, columns)``: the first guess's wind as a vector toward where it comes from, east and then north, in mph.
    The file gives it along the grid's own axes."""
    held = _read(hour, _VECTOR)
    a, b = -held["x"] * _MPH, -held["y"] * _MPH
    c, s = np.cos(_turn()), np.sin(_turn())
    return np.stack([a * c + b * s, b * c - a * s]).astype(np.float32)


#: Columns of the atlas: a constant, the hour of the day, the time of year, and the products of the last two.
TERMS = 9


def basis(hour: datetime, shift: np.ndarray) -> np.ndarray:
    """``(TERMS, ...)`` at one UTC hour, where ``shift`` turns it into local solar time."""
    clock = 2 * np.pi * (hour.hour + 0.5 + shift) / 24
    season = 2 * np.pi * (hour.timetuple().tm_yday - 0.5) / 365.2425
    a, b = np.cos(clock), np.sin(clock)
    c, d = np.cos(season), np.sin(season)
    one = np.ones_like(shift)
    return np.stack([one, a, b, c * one, d * one, a * c, a * d, b * c, b * d])


def accumulate(hours: list[datetime]) -> tuple[np.ndarray, dict[str, np.ndarray], int]:
    """The normal equations of the atlas over some hours: ``(columns, TERMS, TERMS)``, and for each variable
    ``(TERMS, rows, columns)``. Also the count of hours the archive lacks.

    Solar time barely changes along a grid column, so one matrix serves the column.
    """
    from concurrent.futures import ThreadPoolExecutor

    shift = solar_hour_shift()
    middle = shift[GRID.rows // 2]
    gram = np.zeros((GRID.columns, TERMS, TERMS))
    sums = {v: np.zeros((TERMS, GRID.rows, GRID.columns), np.float32) for v in VARIABLES}

    def read(hour: datetime):
        try:
            return hour, first_guess(hour)
        except net.NotFound:
            return hour, None

    lost = 0
    with ThreadPoolExecutor(3) as pool:
        for hour, fields in pool.map(read, hours):
            if fields is None:
                lost += 1
                continue
            x = basis(hour, middle).astype(np.float32)
            gram += np.einsum("ic,jc->cij", x, x)
            for name, values in fields.items():
                for k in range(TERMS):
                    sums[name][k] += x[k] * values
    return gram, sums, lost


def solve(gram: np.ndarray, sums: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The atlas: ``(TERMS, rows, columns)`` coefficients for each variable."""
    out = {}
    for name, held in sums.items():
        flat = held.transpose(2, 0, 1).astype(float)  # columns, TERMS, rows
        out[name] = np.linalg.solve(gram, flat).transpose(1, 2, 0).astype(np.float32)
    return out


#: Half the side, in cells, of the square a point is compared with. GEFS has a cell of about 25 km, so what lies inside
#: this square is what the forecast can't resolve.
BLOCK = 12


def stands_out(atlas: dict[str, np.ndarray], latitude: np.ndarray, longitude: np.ndarray, grid: Lambert = GRID,
               ) -> np.ndarray:
    """``(points, 2 * TERMS)``: how the atlas at each point differs from its mean over the 60 km around."""
    return grid.at(relief(atlas), latitude, longitude).T


def relief(atlas: dict[str, np.ndarray]) -> np.ndarray:
    """``(2 * TERMS, rows, columns)``: the atlas less its mean over the 60 km around."""
    from scipy.ndimage import uniform_filter

    return np.stack([field - uniform_filter(field, 2 * BLOCK + 1, mode="nearest") for name in VARIABLES
                     for field in atlas[name]])


#: The step in which the file a caller downloads holds the relief, in °F or shares of the wind. A typical value is 0.25.
_STEP = 0.01


def pack(whole: np.ndarray, grid: Lambert = GRID) -> np.ndarray:
    """``relief`` in whole steps, each cell less the one to its west. Neighbors are alike, so this compresses well. Cells
    outside the lower 48 states are left as zeros."""
    corner = np.array([[a, b] for a in (24.0, 50.0) for b in (-125.5, -96.0, -66.0)])
    row, column = grid.cell(corner[:, 0], corner[:, 1])
    out = np.zeros(whole.shape, np.int16)
    cut = (slice(None), slice(max(int(row.min()), 0), int(row.max()) + 2), slice(max(int(column.min()), 0), int(column.max()) + 2))
    out[cut] = np.rint(np.nan_to_num(whole[cut]) / _STEP)
    return np.diff(out, axis=2, prepend=np.int16(0))


def unpack(held: np.ndarray) -> np.ndarray:
    return np.cumsum(held, axis=2, dtype=np.int16).astype(np.float32) * np.float32(_STEP)


#: Rows of the bend: the two parts of the wind around, and then ``TERMS``.
BENDS = 2 + TERMS
#: The normal equations of the bend change as slowly as a 60 km mean does, so they are kept at every fourth cell.
_EVERY = 4


def accumulate_bend(hours: list[datetime]) -> tuple[np.ndarray, np.ndarray, int]:
    """The normal equations of the bend over some hours, ``(BENDS, BENDS, rows / 4, columns / 4)`` and
    ``(BENDS, 2, rows, columns)``, and the count of hours the archive lacks.

    The bend says what the ground at a cell does to the wind over the 60 km around it: how it turns and channels that wind,
    as a matrix, and what it adds at each hour and season, such as a breeze off a lake or down a valley.
    """
    from concurrent.futures import ThreadPoolExecutor

    from scipy.ndimage import uniform_filter

    shift = solar_hour_shift()
    coarse = (slice(None, None, _EVERY), slice(None, None, _EVERY))
    gram = np.zeros((BENDS, BENDS, *shift[coarse].shape), np.float32)
    sums = np.zeros((BENDS, 2, GRID.rows, GRID.columns), np.float32)

    def read(hour: datetime):
        try:
            there = comes_from(hour)
        except net.NotFound:
            return hour, None, None
        return hour, there, np.stack([uniform_filter(part, 2 * BLOCK + 1, mode="nearest") for part in there])

    lost = 0
    with ThreadPoolExecutor(3) as pool:
        for hour, there, around in pool.map(read, hours):
            if there is None:
                lost += 1
                continue
            x = np.concatenate([around, basis(hour, shift)]).astype(np.float32)
            some = x[(slice(None), *coarse)]
            gram += np.einsum("irc,jrc->ijrc", some, some)
            left = there - around
            for k in range(BENDS):
                sums[k] += x[k] * left
    return gram, sums, lost


def solve_bend(gram: np.ndarray, sums: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """``(BENDS, 2, rows, columns)`` coefficients."""
    out = np.empty_like(sums)
    heavy = gram.transpose(2, 3, 0, 1).astype(float)
    heavy += ridge * np.einsum("rcii,ij->rcij", heavy, np.eye(BENDS))
    for row in range(heavy.shape[0]):
        cut = slice(row * _EVERY, (row + 1) * _EVERY)
        held = sums[:, :, cut]  # BENDS, 2, up to 4 rows, columns
        wide = np.zeros((BENDS, 2, held.shape[2], heavy.shape[1] * _EVERY))
        wide[..., : held.shape[3]] = held
        flat = wide.reshape(BENDS, 2, held.shape[2], heavy.shape[1], _EVERY).transpose(3, 0, 1, 2, 4)
        done = np.linalg.solve(heavy[row], flat.reshape(heavy.shape[1], BENDS, -1)).reshape(flat.shape)
        out[:, :, cut] = done.transpose(1, 2, 3, 0, 4).reshape(wide.shape)[..., : held.shape[3]]
    return out


#: A bend is kept to 0.01 in its matrix and to 0.05 mph in what it adds.
_FINE = np.array([1.0, 1.0] + [0.2] * TERMS, np.float32)[:, None, None, None]


def pack_bend(held: np.ndarray) -> np.ndarray:
    """``solve_bend`` as ``pack`` keeps a map."""
    return pack((held * _FINE).reshape(-1, *held.shape[2:]))


def unpack_bend(held: np.ndarray) -> np.ndarray:
    return unpack(held).reshape(BENDS, 2, *held.shape[1:]) / _FINE


def bent(over: np.ndarray, middle: np.ndarray, longitude: np.ndarray, bend: np.ndarray) -> np.ndarray:
    """The wind over the country around each point, after the ground at the point has turned, channeled, and added to it.
    ``over`` is ``(2, ...)`` in mph, ``middle`` the hours since 1970, and ``bend`` ``(..., BENDS, 2)``, to match."""
    clock = 2 * np.pi * ((middle + longitude / 15) % 24) / 24
    season = 2 * np.pi * ((middle / 24 / 365.2425) % 1.0)
    a, b, c, d = np.cos(clock), np.sin(clock), np.cos(season), np.sin(season)
    # In the order of ``basis``.
    x = np.stack(np.broadcast_arrays(*over, 1.0, a, b, c, d, a * c, a * d, b * c, b * d))
    return over + np.einsum("k...,...ka->a...", x, bend)


def bend_at(held: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, grid: Lambert = GRID) -> np.ndarray:
    """``(points, BENDS, 2)``."""
    return grid.at(held, latitude, longitude).transpose(2, 0, 1)


def rain(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, parallel: int = 12) -> np.ndarray:
    """``(hours, points)`` of precipitation in mm over the hour that ends at each of ``hours`` since 1970, in the cell each
    point lies in. An hour or a point that URMA lacks is NaN. An hour's file is about 1 MB."""
    row, column = (np.rint(x).astype(int) for x in GRID.cell(latitude, longitude))
    inside = (row >= 0) & (row < GRID.rows) & (column >= 0) & (column < GRID.columns)
    row, column = np.clip(row, 0, GRID.rows - 1), np.clip(column, 0, GRID.columns - 1)

    def read(hour: int) -> np.ndarray:
        when = datetime(1970, 1, 1) + timedelta(hours=int(hour))
        try:
            body = net.get(f"{URL}/urma2p5.{when:%Y%m%d}/urma2p5.{when:%Y%m%d%H}.pcp_01h.wexp.grb2")
        except net.NotFound:
            return np.full(len(row), np.nan, np.float32)
        value = decode_flat(body)[row, column]
        return np.where(inside & (value < 900), value, np.nan)

    with ThreadPoolExecutor(parallel) as pool:
        return np.stack(list(pool.map(read, hours)))
