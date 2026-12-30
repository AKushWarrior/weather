"""How a place differs from the airports around it.

The pooled model learns from airports, so on its own it forecasts the weather an airport would have at the point asked
for. This layer adds the rest: the cold pool in a valley, the breeze at a shoreline, the warmth a city keeps at night.
It learns from two things airports can't show. MADIS holds thousands of stations away from airports, and the pooled
model's persistent error at each one is what the place does. URMA's terrain-fitted first guess says at every point in
the country how the hour and the season usually stand out from the 60 km around.

Each place's error is written on a few columns (the time of day, the season, and how calm it is, because wind mixes
these differences away). A regression on the traits of the ground predicts those coefficients, and kriging carries what
the regression leaves. Both are fitted together, by maximum likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize, minimize_scalar

from . import dist, mesonet, terrain
from .learn import Batch, _offset_basis
from .place import Kriging, Sites

VARIABLES = ("t", "wind")
#: The columns a place's difference is written on: five from ``learn``, then calm, and calm by the time of day.
BASIS = 8
#: The log of wind speed plus 2 mph, centered and scaled to about one.
_USUAL_LOG_WIND, _SPREAD_LOG_WIND = 2.2, 0.5
_GROUND = ("rise_near", "rise_far", "relief", "water", "built_near", "built_far", "trees_near", "trees_far")
#: Kinds of record, which differ in how much of their difference is theirs alone.
AIRPORT, SITED, LOOSE = 0, 1, 2


def basis(batch: Batch, longitude: np.ndarray) -> np.ndarray:
    base = _offset_basis(batch, longitude)
    calm = (_USUAL_LOG_WIND - np.log(np.maximum(batch.frame["speed"], 0) + 2)) / _SPREAD_LOG_WIND
    return np.concatenate([base, calm[:, None] * base[:, :3]], axis=1)


def traits(table: pl.DataFrame, stands_out: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """``(points, traits)`` for a table with ground columns. ``stands_out`` comes from the atlas."""
    ground = {f: table[f"ground_{f}"].to_numpy().astype(float) for f in terrain.FIELDS}
    height, lift = ground["height"], ground["height"] - table["model_height"].to_numpy()
    rough = np.mean([ground[f"rough_{i}"] for i in range(terrain.SECTORS)], axis=0)
    held = {"height": height / 1000, "lift": lift / 300, "lift_squared": (lift / 300) ** 2, "rough": rough,
            "shore": np.exp(-ground["water_km"] / 2), **{f: ground[f] for f in _GROUND}}
    held |= {f"atlas_{i}": stands_out[:, i] for i in range(stands_out.shape[1])}
    return np.stack(list(held.values()), axis=1), tuple(held)


def solve_each(batch: Batch, x: np.ndarray, left: np.ndarray, weight: np.ndarray, n: int, least: int = 60,
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``left`` regressed on ``x`` at each point by itself: ``(kept points, coefficients, sampling variance)``.

    Readings of one run share their weather, so the variance is measured from how much a point's runs disagree. A
    weak pull toward zero keeps a point with few readings at one time of day from extrapolating to the others.
    """
    k = x.shape[1]
    who = batch.point
    gram, lean = np.zeros((n, k, k)), np.zeros((n, k))
    for i in range(k):
        lean[:, i] = np.bincount(who, weight * x[:, i] * left, n)
        for j in range(i, k):
            gram[:, i, j] = gram[:, j, i] = np.bincount(who, weight * x[:, i] * x[:, j], n)
    kept = np.flatnonzero(np.bincount(who, minlength=n) >= least)
    solid = gram[kept] + np.eye(k) * (np.trace(gram[kept], axis1=1, axis2=2)[:, None, None] / k * 0.02)
    inverse = np.linalg.inv(solid)
    value = np.einsum("nij,nj->ni", inverse, lean[kept])
    full = np.zeros((n, k))
    full[kept] = value
    rest = left - (x * full[who]).sum(1)
    _, group = np.unique(who.astype(np.int64) * (int(batch.run.max()) + 1) + batch.run, return_inverse=True)
    pushes = np.stack([np.bincount(group, weight * x[:, i] * rest) for i in range(k)], axis=1)
    owner = np.zeros(len(pushes), dtype=int)
    owner[group] = who
    meat = np.stack([np.bincount(owner, pushes[:, i] * pushes[:, j], n) for i in range(k) for j in range(k)], axis=1)
    noise = np.einsum("nij,njk,nki->ni", inverse, meat.reshape(n, k, k)[kept], inverse)
    return kept, value, np.maximum(noise, 1e-9)


@dataclass(frozen=True)
class Surface:
    """Coefficients at any point: a regression on traits plus kriging of what it leaves.

    ``pull`` holds the solved kriging weights, one row for each place learned from, so reading a new point takes one
    product and no matrix is inverted.
    """

    sites: Sites
    center: np.ndarray
    spread: np.ndarray
    slope: np.ndarray  # (1 + traits, coefficients): the intercept first
    pull: np.ndarray  # (places, coefficients)
    reach: float
    climb: float
    #: The variance shared with neighbors, then that of each kind of record alone, over the total.
    share: np.ndarray

    def at(self, to: Sites, trait: np.ndarray) -> np.ndarray:
        """``(points, coefficients)``."""
        x = np.concatenate([np.ones((len(to), 1)), np.clip((trait - self.center) / self.spread, -4, 4)], axis=1)
        out = x @ self.slope
        for at in range(0, len(to), 2000):
            cut = slice(at, at + 2000)
            out[cut] += self.share[0] * Kriging._shared(to[cut], self.sites, self.reach, self.climb) @ self.pull
        return out

    @classmethod
    def fit(cls, sites: Sites, trait: np.ndarray, network: np.ndarray, kind: np.ndarray, value: np.ndarray,
            noise: np.ndarray, most: int = 1500, seed: int = 0) -> Surface:
        """``network`` numbers the networks whose sensors have habits of their own, with -1 for those that have none.
        Each one's habit is taken out as a constant and is left out of what ``at`` returns."""
        n, k = value.shape
        center, spread = trait.mean(0), np.maximum(trait.std(0), 1e-6)
        x = np.concatenate([np.ones((n, 1)), np.clip((trait - center) / spread, -4, 4)], axis=1)
        habits = (network[:, None] == np.arange(network.max() + 1)[None]).astype(float) if network.max() >= 0 else np.zeros((n, 0))
        design = np.concatenate([x, habits], axis=1)
        size = np.sqrt(np.maximum(np.average((value - np.median(value, 0)) ** 2, axis=0), 1e-12))
        z, grain = value / size, (noise / size**2).mean(1)
        # A slope of one deviation of the outcome per deviation of the trait is already large. This prior says so.
        ridge = np.diag([1e-6, *np.ones(trait.shape[1]), *np.full(habits.shape[1], 0.1)])
        pick = np.sort(np.random.default_rng(seed).choice(n, min(n, most), replace=False))
        near, dx, dz = sites[pick], design[pick], z[pick]
        away, climb = near.distance(near), np.abs(near.height[:, None] - near.height[None])
        kinds = np.unique(kind)

        def cost(theta: np.ndarray) -> float:
            alone = np.zeros(3)
            alone[kinds] = np.exp(theta[3:])
            kernel = np.exp(theta[2] - away / np.exp(theta[0]) - climb / np.exp(theta[1]))
            kernel[np.diag_indices_from(kernel)] += alone[kind[pick]] + grain[pick] + 1e-6
            try:
                factor = cho_factor(kernel, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            kx, kz = cho_solve(factor, dx, check_finite=False), cho_solve(factor, dz, check_finite=False)
            inner = dx.T @ kx + ridge
            beta = np.linalg.solve(inner, dx.T @ kz)
            fit = (dz * kz).sum() - (beta * (dx.T @ kz)).sum()
            half_log = np.log(np.diag(factor[0])).sum() + 0.5 * np.linalg.slogdet(inner)[1]
            return k * half_log + 0.5 * fit + 0.05 * ((theta - start) ** 2).sum()

        start = np.array([np.log(60.0), np.log(300.0), np.log(0.3), *np.full(len(kinds), np.log(0.3))])
        simplex = np.concatenate([start[None], start + 0.8 * np.eye(len(start))])
        low = [np.log(3), np.log(20), np.log(1e-3), *np.full(len(kinds), np.log(1e-3))]
        high = [np.log(1500), np.log(5000), np.log(3), *np.full(len(kinds), np.log(5))]
        best = minimize(cost, start, method="Nelder-Mead", bounds=list(zip(low, high)),
                        options={"xatol": 0.05, "fatol": 0.5, "maxiter": 220, "initial_simplex": simplex}).x
        reach, height, shared = (float(np.exp(b)) for b in best[:3])
        alone = np.zeros(3)
        alone[kinds] = np.exp(best[3:])
        kernel = shared * Kriging._shared(sites, sites, reach, height)
        kernel[np.diag_indices_from(kernel)] += alone[kind] + grain + 1e-6
        factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
        kx, kz = cho_solve(factor, design), cho_solve(factor, z)
        beta = np.linalg.solve(design.T @ kx + ridge, design.T @ kz)
        return cls(sites, center, spread, beta[: x.shape[1]] * size, (kz - kx @ beta) * size, reach, height,
                   np.array([shared, *alone]))


@dataclass(frozen=True)
class Local:
    """The layer for one variable: temperature moves by the difference, and wind is multiplied by one plus it."""

    variable: str
    surface: Surface
    #: The deviation of what is left unknown about a place, in °F, or as a share of the wind.
    unknown: float

    def move(self, batch: Batch, longitude: np.ndarray, coefficients: np.ndarray, where: np.ndarray, scale: np.ndarray,
             ) -> tuple[np.ndarray, np.ndarray]:
        """The forecast at the places of ``batch``. ``coefficients`` is what ``surface.at`` gave for them, and a row of
        zeros marks a place at a station, whose own record already holds its difference."""
        by = np.empty(len(batch))
        for at in range(0, len(batch), 1_000_000):
            cut = slice(at, at + 1_000_000)
            by[cut] = difference(batch[cut], longitude, coefficients)
        apart = coefficients.any(1)[batch.point]
        return shifted(self.variable, where, scale, by, np.where(apart, self.unknown, 0.0))


def difference(batch: Batch, longitude: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """How far each case's place stands from an airport there: °F, or a share of the wind."""
    return (basis(batch, longitude) * coefficients[batch.point]).sum(1)


def shifted(variable: str, where: np.ndarray, scale: np.ndarray, by: np.ndarray, unknown) -> tuple:
    if variable == "t":
        return where + by, np.hypot(scale, unknown)
    ratio = np.clip(1 + by, 0.25, 3.0)
    return where * ratio, np.hypot(scale * ratio, unknown * np.maximum(where, 0) * ratio)


def kind_of(network: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The kind of each place, and a number for the network's habit, or -1 where its sensors are mounted to a
    standard."""
    sited = np.array([n in mesonet.SITED for n in network])
    loose = sorted({n for n, s in zip(network, sited) if not s})
    number = {name: i for i, name in enumerate(loose)}
    return np.where(sited, SITED, LOOSE), np.array([-1 if s else number[n] for n, s in zip(network, sited)])


def fit(variable: str, batch: Batch, y: np.ndarray, where: np.ndarray, scale: np.ndarray, sites: Sites,
        trait: np.ndarray, network: np.ndarray, kind: np.ndarray, block: np.ndarray, log=lambda *_: None) -> Local:
    """``block`` numbers clusters of places. The leftover deviation is chosen on places whose cluster was left out."""
    good = np.isfinite(y) & np.isfinite(where)
    batch, y, where, scale = batch[good], y[good].astype(float), where[good].astype(float), scale[good].astype(float)
    x, middle = basis(batch, sites.longitude), dist.QUANTILE[variable](0.5, where, scale)
    left = y - middle
    if variable == "wind":
        x = x * np.maximum(middle, 1.0)[:, None]
    kept, value, noise = solve_each(batch, x, left, 1 / scale**2, len(sites))
    log(f"{variable}: {len(kept)} places with readings")

    def surface(some: np.ndarray) -> Surface:
        return Surface.fit(sites[kept[some]], trait[kept[some]], network[kept[some]], kind[kept[some]], value[some],
                           noise[some])

    guess = np.zeros((len(sites), BASIS))
    part = block[kept] % 4
    for f in range(4):
        guess[kept[part == f]] = surface(np.flatnonzero(part != f)).at(sites[kept[part == f]], trait[kept[part == f]])
    judged = np.isin(batch.point, kept[kind[kept] == SITED])
    b = batch[judged]
    by = difference(b, sites.longitude, guess)

    def miss(unknown: float) -> float:
        moved = shifted(variable, where[judged], scale[judged], by, unknown)
        return float(dist.CRPS[variable](y[judged], *moved)[0].mean())

    top = 6.0 if variable == "t" else 0.8
    best = minimize_scalar(miss, bounds=(0.0, top), method="bounded", options={"xatol": 0.02 * top})
    made = surface(np.arange(len(kept)))
    log(f"{variable}: reach {made.reach:.0f} km, climb {made.climb:.0f} m, shares {np.round(made.share, 3).tolist()}, "
        f"unknown {best.x:.2f}, score left out {best.fun:.3f} against "
        f"{float(dist.CRPS[variable](y[judged], where[judged], scale[judged])[0].mean()):.3f}")
    return Local(variable, made, float(best.x))
