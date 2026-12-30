"""Each station's climate: what a window is like on average, by time of year and hour of the day.

A forecast two weeks out holds little about the day's weather, and the best estimate falls back toward normal. Normal
has to be known at each place and hour, so it is fitted here as a few harmonics of the year and the day at every
station and then carried to points between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .place import Kriging, Sites
from .sun import day_of_year

#: Observations are summed over 73 five-day periods by 24 hours before fitting, so a new set of years costs nothing.
PERIODS, HOURS = 73, 24
VARIABLES = ("t", "wind", "wet")
#: Harmonics of the year, harmonics of the day, for each variable.
_ORDER = {"t": (3, 3), "wind": (2, 2), "wet": (2, 1)}


def cells(hours: np.ndarray) -> np.ndarray:
    """The cell of each window start, given in hours since 1970."""
    period = np.minimum((day_of_year(hours) / (2 * np.pi) * PERIODS).astype(int), PERIODS - 1)
    return period * HOURS + (np.asarray(hours) % 24).astype(int)


def tally(hours: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``(3, cells, stations)``: the count, sum, and sum of squares of ``(windows, stations)`` values by cell."""
    where = cells(hours)
    order = np.argsort(where, kind="stable")
    where, values = where[order], values[order]
    first = np.flatnonzero(np.r_[True, np.diff(where) > 0])
    seen = np.isfinite(values)
    clean = np.where(seen, values, 0.0)
    out = np.zeros((3, PERIODS * HOURS, values.shape[1]))
    for k, block in enumerate((seen.astype(float), clean, clean**2)):
        out[k, where[first]] = np.add.reduceat(block, first, axis=0)
    return out


def basis(hours: np.ndarray, variable: str) -> np.ndarray:
    """The harmonics at each time: every product of a yearly term and a daily one."""
    year, day = _ORDER[variable]
    season, clock = day_of_year(hours), 2 * np.pi * (np.asarray(hours) % 24) / 24
    of_year = [np.ones_like(season)] + [f(k * season) for k in range(1, year + 1) for f in (np.cos, np.sin)]
    of_day = [np.ones_like(clock)] + [f(k * clock) for k in range(1, day + 1) for f in (np.cos, np.sin)]
    return np.stack([a * b for a in of_year for b in of_day], axis=-1)


@dataclass(frozen=True)
class Climate:
    """Harmonic coefficients at every station, with the kernel that carries them to other points."""

    mean: dict[str, Kriging]
    spread: dict[str, Kriging]
    #: For each variable, which of the stations fitted from had enough of a record to be held.
    kept: dict[str, np.ndarray]

    @classmethod
    def fit(cls, sites: Sites, tallies: dict[str, np.ndarray], stations: np.ndarray) -> Climate:
        """``tallies`` holds, for each variable, the sum of ``tally`` over the years to learn from. ``stations`` gives
        the positions in ``sites`` that may be read."""
        middle = (np.arange(PERIODS) + 0.5) / PERIODS * 365.2425 * 24
        when = (np.floor(middle / 24)[:, None] * 24 + np.arange(HOURS)[None]).ravel()
        mean, spread, kept = {}, {}, {}
        for variable in VARIABLES:
            count, total, square = tallies[variable]
            x = basis(when, variable)
            coefficients = np.full((len(sites), x.shape[1]), np.nan)
            deviations = np.full((len(sites), 5), np.nan)
            slow = basis(when, "wet")[:, [0, 3, 6, 1, 2]]
            for s in stations:
                weight = count[:, s]
                if weight.sum() < 4000 or (weight > 0).mean() < 0.6:
                    continue
                here = weight > 0
                average = total[here, s] / weight[here]
                w = weight[here][:, None]
                ridge = np.eye(x.shape[1]) * weight.sum() * 1e-5
                coefficients[s] = np.linalg.solve(x[here].T @ (w * x[here]) + ridge, x[here].T @ (weight[here] * average))
                variance = np.maximum(square[here, s] / weight[here] - 2 * average * (x[here] @ coefficients[s])
                                      + (x[here] @ coefficients[s]) ** 2, 1e-4)
                log_sd = 0.5 * np.log(variance)
                small = np.eye(5) * weight.sum() * 1e-5
                deviations[s] = np.linalg.solve(slow[here].T @ (w * slow[here]) + small,
                                                slow[here].T @ (weight[here] * log_sd))
            known = kept[variable] = np.flatnonzero(np.isfinite(coefficients[:, 0]))
            years = np.maximum(count.sum(0)[known] / 8766, 0.3)
            # A year of windows holds about 100 independent days, which sets how far to trust a short record.
            noise = np.exp(2 * deviations[known, :1]) / (100 * years[:, None]) * np.ones(x.shape[1])
            mean[variable] = Kriging.fit(sites[known], coefficients[known], noise)
            spread[variable] = Kriging.fit(sites[known], deviations[known])
        return cls(mean, spread, kept)
