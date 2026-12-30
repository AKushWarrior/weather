"""Carrying what stations teach to a point that has none.

A station's climate and its forecast errors are both known at the station and wanted somewhere else. Each is written
as a short vector of coefficients and interpolated by kriging: a trend on the ground (height, latitude, water), plus a
weighted average of what nearby stations have beyond that trend. The weights fall with distance and with the
difference in height. How fast they fall, and how much of a station's value belongs to that station alone, are fitted.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

EARTH = 6371.0  # km
#: How far the search for a kernel may go: the logs of ``reach`` and ``climb``, and the log odds of ``own``.
_RANGE = ((np.log(20), np.log(3000)), (np.log(50), np.log(20_000)), (-6.0, 4.0))


@dataclass(frozen=True)
class Sites:
    """Points and what the ground there is like."""

    latitude: np.ndarray
    longitude: np.ndarray
    height: np.ndarray
    #: Height above the mean within 10 km, in meters. Valley floors pool cold air.
    rise: np.ndarray
    #: Distance to open water in km, at most 20.
    water: np.ndarray
    #: Height above the forecast model's own ground, in meters. A forecast for a peak is made for the slope below it.
    lift: np.ndarray

    @classmethod
    def of(cls, table: pl.DataFrame) -> Sites:
        """The rows of a station table, or of a table of points with the same columns."""
        take = lambda name: table[name].to_numpy().astype(float)
        height = take("ground_height")
        return cls(take("latitude"), take("longitude"), height, take("ground_rise_far"), take("ground_water_km"),
                   height - take("model_height"))

    def __len__(self) -> int:
        return len(self.latitude)

    def __getitem__(self, keep) -> Sites:
        return Sites(*(getattr(self, f)[keep] for f in ("latitude", "longitude", "height", "rise", "water", "lift")))

    def distance(self, other: Sites) -> np.ndarray:
        """Great-circle distance in km, ``(self, other)``."""
        a, b = np.radians(self.latitude)[:, None], np.radians(other.latitude)[None]
        east = np.radians(self.longitude)[:, None] - np.radians(other.longitude)[None]
        half = np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(east / 2) ** 2
        return 2 * EARTH * np.arcsin(np.sqrt(np.clip(half, 0, 1)))

    def trend(self, order: int) -> np.ndarray:
        """The regressors under the interpolation: a constant, then the ground, then a smooth map of the country."""
        one = np.ones(len(self))
        if order == 0:
            return one[:, None]
        x, y = (self.longitude + 96) / 15, (self.latitude - 38) / 8
        ground = [self.height / 1000, self.rise / 100, np.exp(-self.water / 5), self.lift / 300]
        if order == 1:
            return np.stack([one, *ground], axis=1)
        return np.stack([one, *ground, x, y, x * x, x * y, y * y], axis=1)


@dataclass(frozen=True)
class Kriging:
    """Kriging of several coefficients that share one kernel.

    ``reach`` is the e-folding distance in km, ``climb`` the e-folding height difference in m, and ``own`` the share
    of variance that belongs to a station alone. ``noise`` is each station's sampling variance over the variance of
    what is interpolated.
    """

    sites: Sites
    order: int
    reach: float
    climb: float
    own: float
    noise: np.ndarray
    values: np.ndarray  # (stations, coefficients)
    scale: np.ndarray  # the variance of each coefficient about its trend

    def only(self, keep: np.ndarray) -> Kriging:
        """The same kernel over some of the stations."""
        return replace(self, sites=self.sites[keep], noise=self.noise[keep], values=self.values[keep])

    @staticmethod
    def _shared(a: Sites, b: Sites, reach: float, climb: float) -> np.ndarray:
        return np.exp(-a.distance(b) / reach - np.abs(a.height[:, None] - b.height[None]) / climb)

    @classmethod
    def fit(cls, sites: Sites, values: np.ndarray, noise: np.ndarray | None = None, order: int = 2,
            most: int = 900, seed: int = 0, sized: bool = False) -> Kriging:
        """Fit the kernel by maximum likelihood, on at most ``most`` stations, and then hold every station.

        ``noise`` is the sampling variance of each value, in the values' own units squared. The size of what is interpolated
        is worked out along the way, and the noise is then taken as a share of the values' variance. ``sized`` searches for
        the size too and holds the noise to its units. It matters where the noise is small and uneven: without it, a long
        reach and a large size can pass a station's own effect off as noise.
        """
        values = np.asarray(values, dtype=float)
        values = values[:, None] if values.ndim == 1 else values
        n, k = values.shape
        noise = np.zeros((n, k)) if noise is None else np.broadcast_to(np.asarray(noise, float).reshape(n, -1), (n, k))
        spread = np.maximum(np.var(values, axis=0), 1e-12)
        relative = np.clip((noise / spread).mean(1), 0, 50)
        pick = np.arange(n)
        if n > most:
            pick = np.sort(np.random.default_rng(seed).choice(n, most, replace=False))
        near, x, z = sites[pick], sites[pick].trend(order), values[pick] / np.sqrt(spread)
        away = near.distance(near)
        climb = np.abs(near.height[:, None] - near.height[None])

        def cost(theta: np.ndarray) -> float:
            reach, height, own = np.exp(theta[0]), np.exp(theta[1]), 1 / (1 + np.exp(-theta[2]))
            size = np.exp(theta[3]) if sized else 1.0
            kernel = (1 - own) * np.exp(-away / reach - climb / height)
            kernel[np.diag_indices_from(kernel)] += own + relative[pick] / size + 1e-6
            try:
                factor = cho_factor(kernel, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            kx, kz = cho_solve(factor, x, check_finite=False), cho_solve(factor, z, check_finite=False)
            inner = x.T @ kx
            beta = np.linalg.solve(inner, x.T @ kz)
            rest = ((z - x @ beta) * (kz - kx @ beta)).sum(0) / (len(z) - x.shape[1])
            half_log = np.log(np.diag(factor[0])).sum() + 0.5 * np.linalg.slogdet(inner)[1]
            # Mild priors keep a kernel that the data cannot see from running off to nothing or to everything.
            prior = 0.5 * (((theta - start) / np.array([1.5, 1.5, 2.0, 1.0])[: len(theta)]) ** 2).sum()
            if sized:
                return z.shape[1] * (half_log + 0.5 * (len(z) - x.shape[1]) * np.log(size)) + (
                    0.5 * (len(z) - x.shape[1]) * rest.sum() / size) + prior
            return z.shape[1] * half_log + 0.5 * (len(z) - x.shape[1]) * np.log(rest).sum() + prior

        start = np.array([np.log(150.0), np.log(500.0), 0.0, 0.0][: 4 if sized else 3])
        # The search is told how far to step first. Left alone it takes a step of nothing from a start of zero.
        steps = np.diag([0.8, 0.8, -1.5, -0.4][: len(start)])
        simplex = start + np.concatenate([np.zeros((1, len(start))), steps])
        best = minimize(cost, start, method="Nelder-Mead", bounds=[*_RANGE, (-3.0, 3.0)][: len(start)],
                        options={"xatol": 0.03, "fatol": 0.1, "maxiter": 200 if sized else 120, "initial_simplex": simplex}).x
        reach, height, own = float(np.exp(best[0])), float(np.exp(best[1])), float(1 / (1 + np.exp(-best[2])))
        relative = relative / np.exp(best[3]) if sized else relative
        made = cls(sites, order, reach, height, own, relative, values, spread)
        inverse = made._projected()
        rest = values * (inverse @ values)
        return cls(sites, order, reach, height, own, relative, values, rest.sum(0) / (n - sites.trend(order).shape[1]))

    def _kernel(self) -> np.ndarray:
        kernel = (1 - self.own) * self._shared(self.sites, self.sites, self.reach, self.climb)
        kernel[np.diag_indices_from(kernel)] += self.own + self.noise + 1e-6
        return kernel

    def _projected(self) -> np.ndarray:
        """The inverse kernel with the trend projected out."""
        x = self.sites.trend(self.order)
        inverse = cho_solve(cho_factor(self._kernel(), lower=True), np.eye(len(self.sites)))
        kx = inverse @ x
        return inverse - kx @ np.linalg.solve(x.T @ kx, kx.T)

    def weights(self, to: Sites, same: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(points, stations)`` weights that carry any station value to ``to``, and the variance left over, in units
        of ``scale``. ``same`` gives the station that a point is, or -1, and lets it use what is its own there."""
        x, trend = self.sites.trend(self.order), to.trend(self.order)
        factor = cho_factor(self._kernel(), lower=True)
        cross = (1 - self.own) * self._shared(to, self.sites, self.reach, self.climb)
        if same is not None:
            known = np.flatnonzero(same >= 0)
            cross[known, same[known]] += self.own
        kx, plain = cho_solve(factor, x), cho_solve(factor, cross.T).T
        inner = x.T @ kx
        gap = trend - cross @ kx  # what the neighbors leave of the trend
        share = np.linalg.solve(inner, gap.T).T
        left = 1 - (cross * plain).sum(1) + (gap * share).sum(1)
        return plain + share @ kx.T, np.maximum(left, 1e-6)

    def leave_one_out(self) -> tuple[np.ndarray, np.ndarray]:
        """The weights and leftover variance at each station when that station's own value is hidden."""
        projected = self._projected()
        diagonal = np.diag(projected).copy()
        out = -projected / diagonal[:, None]
        out[np.diag_indices_from(out)] = 0.0
        # The value hidden is a noisy one. What is wanted is the station's true value, so its noise comes off.
        return out, np.maximum(1 / diagonal - self.noise, 1e-6)


def settle(weights: np.ndarray, values: np.ndarray, rounds: int = 6) -> np.ndarray:
    """Fill missing station values, ``(stations, fields)``, from their neighbors, so that one set of weights serves
    every hour whatever was missing."""
    missing = ~np.isfinite(values)
    filled = np.where(missing, np.nan_to_num(np.nanmean(np.where(missing, np.nan, values), axis=0)), values)
    for _ in range(rounds):
        filled = np.where(missing, weights @ filled, filled)
    return filled
