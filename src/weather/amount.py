"""How much precipitation falls in a window that gets any.

``learn`` gives the chance that a window reaches 0.01 inch, the least a gauge records. ``Amount`` gives the total when it does:

1. a mean total, from what GEFS forecasts and how sure it is, by a regression on a log scale;
2. trees on the features that the chance of precipitation has, which move that mean;
3. how totals scatter about their mean, read from training cases whose mean was much the same.

A forecast of the total is then the chance that nothing falls, and above it this distribution. Everything here is in mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
from scipy.special import ndtri

from . import dist
from .cases import BANDS

#: The least total a gauge records, and half the step it records in, in mm.
LEAST, HALF = 0.254, 0.127
_EDGE = ndtri(dist.LEVELS[-1])


def recorded(total: np.ndarray) -> np.ndarray:
    """Totals as the gauge had them, in hundredths of an inch. The store holds each hour to a tenth of a mm, so that 0.01 inch
    reads 0.3 mm, and a window of three such hours 0.9 mm in place of 0.76."""
    return LEAST * np.round((total - 0.03) / LEAST)


def spread_out(total: np.ndarray, seed: int) -> np.ndarray:
    """Totals moved at random within the step a gauge rounds to. Without this, a third of them would share one value."""
    return np.maximum(recorded(total) + np.random.default_rng(seed).uniform(-HALF, HALF, len(total)), HALF)


def _basis(frame: dict[str, np.ndarray], chance: np.ndarray, season: np.ndarray) -> np.ndarray:
    """``chance`` is the location of the chance of precipitation, on its log-odds scale."""
    rain, sd = np.log(np.maximum(frame["rain"], 0) + 0.1), np.log(np.maximum(frame["rain_sd"], 0) + 0.1)
    chance, day = np.clip(chance, -6, 6), np.clip(frame["lead"] / 24, 0, 16)
    return np.stack([np.ones(len(rain)), rain, sd, rain * sd, rain * day / 16, day / 16, chance, chance * rain,
                     np.cos(season), np.sin(season)], axis=1)


@dataclass(frozen=True)
class Scatter:
    """Totals as a multiple of their mean, at each of ``dist.LEVELS``, by lead band and by the size of the mean."""

    middle: np.ndarray  # (bands, sizes): the log of the mean that each table was made at
    table: np.ndarray  # (bands, sizes, LEVELS)

    @classmethod
    def fit(cls, total: np.ndarray, mean: np.ndarray, band: np.ndarray, sizes: int = 8, least: int = 400) -> Scatter:
        share, size = total / mean, np.log(mean)
        whole = np.quantile(share, dist.LEVELS)
        middle, table = np.tile(np.arange(sizes, dtype=float), (len(BANDS), 1)), np.tile(whole, (len(BANDS), sizes, 1))
        for b in range(len(BANDS)):
            rows = np.flatnonzero(band == b)
            if len(rows) >= sizes * least:
                for j, part in enumerate(np.array_split(rows[np.argsort(size[rows], kind="stable")], sizes)):
                    middle[b, j], table[b, j] = np.median(size[part]), np.quantile(share[part], dist.LEVELS)
        return cls(middle, table)

    def at(self, mean: np.ndarray, band: np.ndarray) -> np.ndarray:
        """``(cases, LEVELS)`` totals in mm."""
        size, out = np.log(mean), np.empty((len(mean), len(dist.LEVELS)))
        for b in np.unique(band):
            rows = np.flatnonzero(band == b)
            place = np.interp(size[rows], self.middle[b], np.arange(self.middle.shape[1]))
            low = np.minimum(place.astype(int), self.middle.shape[1] - 2)
            share = (place - low)[:, None]
            out[rows] = (1 - share) * self.table[b, low] + share * self.table[b, low + 1]
        return out * mean[:, None]


@dataclass
class Amount:
    weights: np.ndarray
    trees: lgb.Booster
    #: The share of the trees' correction that is kept in each lead band.
    kept: np.ndarray
    #: The scatter about the mean of the regression alone, and about that of the trees.
    first: Scatter
    scatter: Scatter
    #: Totals in the past, whatever was forecast, for a forecast from the climate alone.
    usual: np.ndarray = field(default_factory=lambda: np.ones(len(dist.LEVELS)))

    @classmethod
    def fit(cls, total: np.ndarray, x: np.ndarray, frame: dict[str, np.ndarray], chance: np.ndarray, season: np.ndarray,
            band: np.ndarray, late: np.ndarray, settings: dict, rounds: int, seed: int = 0, log=lambda *_: None) -> Amount:
        """Learn from windows that got some. ``x`` holds the features of the trees, and ``late`` marks the cases that set
        their number and the scatter."""
        y, basis = spread_out(total.astype(float), seed), _basis(frame, chance, season)
        weights = regress(basis[~late], y[~late])
        start = _bounded(basis @ weights)
        settings = {**settings, "objective": "gamma", "metric": "gamma"}

        def grow(rows: np.ndarray, count: int, check: np.ndarray | None = None) -> lgb.Booster:
            data = lgb.Dataset(x[rows], y[rows], init_score=start[rows], free_raw_data=True)
            if check is None:
                return lgb.train(settings, data, count)
            against = lgb.Dataset(x[check], y[check], init_score=start[check], reference=data)
            return lgb.train(settings, data, count, valid_sets=[against], callbacks=[lgb.early_stopping(40, verbose=False)])

        held = np.flatnonzero(late)
        trial = grow(np.flatnonzero(~late), rounds, held)
        count = max(trial.best_iteration, 1)
        moved = trial.predict(x[held], num_iteration=count, raw_score=True)
        kept = np.ones(len(BANDS))
        for b in range(len(BANDS)):
            some = held[band[held] == b]
            if len(some) > 2000:
                shares = np.linspace(0, 1, 21)
                by = moved[band[held] == b]
                kept[b] = shares[np.argmin([deviance(y[some], np.exp(start[some] + s * by)) for s in shares])]
        log(f"amount: {len(y):,} windows, {count} trees, kept by lead {np.round(kept, 2).tolist()}")
        mean = np.exp(_bounded(start[held] + kept[band[held]] * moved))
        return cls(weights, grow(np.arange(len(y)), count), kept, Scatter.fit(y[held], np.exp(start[held]), band[held]),
                   Scatter.fit(y[held], mean, band[held]), np.quantile(y, dist.LEVELS))

    def start(self, frame: dict[str, np.ndarray], chance: np.ndarray, season: np.ndarray) -> np.ndarray:
        """The log of the mean total given that some falls, by the regression. ``chance`` is that of the second stage."""
        return _bounded(_basis(frame, chance, season) @ self.weights)

    def grown(self, start: np.ndarray, x: np.ndarray, band: np.ndarray) -> np.ndarray:
        """The same by the trees."""
        return _bounded(start + self.kept[band] * self.trees.predict(x, raw_score=True))


def _bounded(log_mean: np.ndarray) -> np.ndarray:
    """From the least a gauge records to 100 mm in a window. A regression on a log scale can run far past what it saw."""
    return np.clip(log_mean, np.log(LEAST), np.log(100.0))


def deviance(y: np.ndarray, mean: np.ndarray) -> float:
    return float(np.mean(y / mean + np.log(mean)))


def regress(x: np.ndarray, y: np.ndarray, rounds: int = 30, ridge: float = 1e-4) -> np.ndarray:
    """A gamma regression with a log link, by Newton's method."""
    w = np.zeros(x.shape[1])
    w[0] = np.log(y.mean())
    for _ in range(rounds):
        mean = np.exp(np.clip(x @ w, -6, 6))
        slope = x.T @ (1 - y / mean) / len(y)
        curve = (x * (y / mean)[:, None]).T @ x / len(y) + ridge * np.eye(len(w))
        step = np.linalg.solve(curve, slope)
        w -= step * min(1.0, 2.0 / max(np.abs(step).max(), 1e-12))
        if np.abs(step).max() < 1e-6:
            break
    return w


def totals(chance: np.ndarray, given: np.ndarray) -> np.ndarray:
    """``(cases, LEVELS)`` of the total, from the chance that some falls and the distribution when it does."""
    dry = 1 - chance[:, None]
    share = np.clip((dist.LEVELS[None] - dry) / np.maximum(chance[:, None], 1e-9), 0, 1)
    place = np.clip((ndtri(np.clip(share, 1e-12, 1 - 1e-12)) / _EDGE + 1) / 2, 0, 1) * (len(dist.LEVELS) - 1)
    low = np.minimum(place.astype(int), len(dist.LEVELS) - 2)
    part = place - low
    read = (1 - part) * np.take_along_axis(given, low, 1) + part * np.take_along_axis(given, low + 1, 1)
    return np.where(dist.LEVELS[None] > dry, np.maximum(read, 0), 0.0)


def mean_of(chance: np.ndarray, given: np.ndarray, shape=lambda x: x) -> np.ndarray:
    """The mean of ``shape(total)``, where ``shape(0)`` is 0. Reading it from ``totals`` would lose most of a rare downpour
    between two levels."""
    return chance * dist.mean_of(shape(given))
