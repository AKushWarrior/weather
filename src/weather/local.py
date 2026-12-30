"""How a place differs from the airports around it.

The pooled model learns from airports, so on its own it forecasts the weather an airport would have at the point asked
for. This layer adds the rest: the cold pool in a valley, the breeze at a shoreline, the warmth a city keeps at night.
It learns from two things airports can't show. MADIS holds thousands of stations away from airports, and the pooled
model's persistent error at each one is what the place does. URMA's terrain-fitted first guess says at every point in
the country how the hour and the season usually stand out from the 60 km around.

Each place's error is written on a few columns (the time of day, the season, and how calm it is, because wind mixes
these differences away). A regression on the traits of the ground predicts those coefficients, and kriging carries what
the regression leaves. Both are fitted together, by maximum likelihood.

A place's record holds its instrument as well as the place. Networks differ in the height of the mast, the averaging
time, and the threshold below which a cup stops turning, so every network has a habit of its own in the fit. A habit is
known because its network stands on many kinds of ground and other networks stand on the same kinds. What is asked for
is the place, so the habits are left out of the answer.

One thing is shared by all of them: they do not stand on an airfield, which is the most open ground for miles. What the
networks have in common against the airports is therefore taken as the place's, and only where a network departs from the
others is it taken as habit.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from . import airquality, dist, mesonet, terrain
from .learn import Batch, _offset_basis, subset
from .place import Sites

VARIABLES = ("t", "wind")
#: The columns a place's difference is written on: five from ``learn``, then calm, and calm by the time of day.
BASIS = 8
#: The log of wind speed plus 2 mph, centered and scaled to about one.
_USUAL_LOG_WIND, _SPREAD_LOG_WIND = 2.2, 0.5
_GROUND = ("rise_near", "rise_far", "relief", "water", "built_near", "built_far", "trees_near", "trees_far")
#: Kinds of record, which differ in how much of their difference is theirs alone.
AIRPORT, SITED, MONITOR, LOOSE = 0, 1, 2, 3
KINDS = ("airport", "sited", "monitor", "loose")
#: The name airports go by among the networks.
AT_AIRPORTS = "airport"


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
class Shares:
    """How one coefficient varies from place to place, as learned by maximum likelihood. Variances are shares of ``size``
    squared, the coefficient's mean square around its median."""

    size: float
    #: Distance and height difference over which neighbors stop resembling each other, in km and m.
    reach: float
    climb: float
    shared: float
    #: Variance of the effect of one deviation of a trait, and of a network's habit.
    slope: float
    habit: float
    #: Variance that is a place's own, by its position in ``KINDS``.
    alone: tuple[float, ...]

    @classmethod
    def fit(cls, near: Sites, x: np.ndarray, habits: np.ndarray, kind: np.ndarray, value: np.ndarray, noise: np.ndarray) -> Shares:
        size = float(np.sqrt(max(np.mean((value - np.median(value)) ** 2), 1e-12)))
        z, grain, design = value / size, noise / size**2, np.concatenate([x, habits], axis=1)
        away, climb = near.distance(near), np.abs(near.height[:, None] - near.height[None])
        kinds = np.unique(kind)

        def cost(theta: np.ndarray) -> float:
            alone = np.zeros(len(KINDS))
            alone[kinds] = np.exp(theta[5:])
            kernel = np.exp(theta[2] - away * np.exp(-theta[0]) - climb * np.exp(-theta[1]))
            kernel[np.diag_indices_from(kernel)] += alone[kind] + grain + 1e-6
            try:
                factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            solved = cho_solve(factor, np.column_stack([design, z]), check_finite=False)
            pulls = _ridge(x.shape[1], habits.shape[1], *np.exp(theta[3:5]))
            inner, lean = design.T @ solved[:, :-1] + np.diag(pulls), design.T @ solved[:, -1]
            fit = z @ solved[:, -1] - lean @ np.linalg.solve(inner, lean)
            half_log = np.log(np.diag(factor[0])).sum() + 0.5 * np.linalg.slogdet(inner)[1] - 0.5 * np.log(pulls).sum()
            return half_log + 0.5 * fit + 0.05 * ((theta - start) ** 2).sum()

        start = np.log([60.0, 300.0, 0.3, 0.05, 0.1, *np.full(len(kinds), 0.3)])
        simplex = np.concatenate([start[None], start + 0.8 * np.eye(len(start))])
        low = np.log([3, 20, 1e-3, 1e-4, 1e-4, *np.full(len(kinds), 1e-3)])
        high = np.log([1500, 5000, 3, 3, 10, *np.full(len(kinds), 5)])
        best = np.exp(minimize(cost, start, method="Nelder-Mead", bounds=list(zip(low, high)),
                               options={"xatol": 0.1, "fatol": 0.3, "maxiter": 300, "initial_simplex": simplex}).x)
        alone = np.full(len(KINDS), float(best[5:].mean()))
        alone[kinds] = best[5:]
        return cls(size, *(float(b) for b in best[:5]), tuple(alone.tolist()))

    def solve(self, away: np.ndarray, climb: np.ndarray, x: np.ndarray, habits: np.ndarray, kind: np.ndarray, value: np.ndarray,
              noise: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The effects of the columns, and the kriging weights of the places."""
        kernel = self.shared * np.exp(-away / self.reach - climb / self.climb)
        kernel[np.diag_indices_from(kernel)] += np.array(self.alone)[kind] + noise / self.size**2 + 1e-6
        factor = cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False)
        design = np.concatenate([x, habits], axis=1)
        solved = cho_solve(factor, np.column_stack([design, value / self.size]), check_finite=False)
        pulls = np.diag(_ridge(x.shape[1], habits.shape[1], self.slope, self.habit))
        beta = np.linalg.solve(design.T @ solved[:, :-1] + pulls, design.T @ solved[:, -1])
        return beta * self.size, (solved[:, -1] - solved[:, :-1] @ beta) * self.size * self.shared


def _ridge(columns: int, habits: int, slope: float, habit: float) -> np.ndarray:
    """The first two columns are the intercept, which is left free, and what every place off an airfield shares."""
    return np.concatenate([[1e-6, 1.0], np.full(columns - 2, 1 / slope), np.full(habits, 1 / habit)])


@dataclass(frozen=True)
class Surface:
    """Coefficients at any point: a regression on traits plus kriging of what it leaves.

    ``pull`` holds the solved kriging weights, one row for each place learned from, so reading a new point takes one
    product and no matrix is inverted.
    """

    sites: Sites
    center: np.ndarray
    spread: np.ndarray
    slope: np.ndarray  # (2 + traits, coefficients): the intercept, then the step off an airfield, then the traits
    pull: np.ndarray  # (places, coefficients)
    shares: tuple[Shares, ...]
    #: What the instruments of each network add to a place's coefficients: ``(networks, coefficients)``.
    networks: tuple[str, ...]
    habit: np.ndarray

    def at(self, to: Sites, trait: np.ndarray, airfield: np.ndarray | bool = False) -> np.ndarray:
        """``(points, coefficients)``. ``airfield`` marks points that stand on one."""
        out = columns(trait, self.center, self.spread, airfield) @ self.slope
        for at in range(0, len(to), 1000):
            cut = slice(at, at + 1000)
            away, climb = to[cut].distance(self.sites), np.abs(to.height[cut][:, None] - self.sites.height[None])
            for k, s in enumerate(self.shares):
                out[cut, k] += np.exp(-away / s.reach - climb / s.climb) @ self.pull[:, k]
        return out

    def habits(self, network: np.ndarray) -> np.ndarray:
        """What to add to ``at`` for the reading an instrument of each ``network`` would give there."""
        table = np.concatenate([self.habit, np.zeros((1, self.habit.shape[1]))])
        place = {name: i for i, name in enumerate(self.networks)}
        return table[[place.get(name, -1) for name in network]]

    @classmethod
    def fit(cls, sites: Sites, trait: np.ndarray, network: np.ndarray, value: np.ndarray, noise: np.ndarray,
            shares: tuple[Shares, ...] | None = None, most: int = 1200, seed: int = 0) -> Surface:
        """``network`` names each place's network. All but the airports have a habit. ``shares`` are learned from ``most``
        of the places unless they are given."""
        kind = kind_of(network)
        center, spread = trait.mean(0), np.maximum(trait.std(0), 1e-6)
        x = columns(trait, center, spread, network == AT_AIRPORTS)
        names = tuple(sorted(set(network.tolist()) - {AT_AIRPORTS}))
        habits = (network[:, None] == np.array(names, dtype=object)[None]).astype(float) if names else np.zeros((len(x), 0))
        if shares is None:
            pick = _some_of_each(network, most, seed)
            learn_from = lambda k: Shares.fit(sites[pick], x[pick], habits[pick], kind[pick], value[pick, k], noise[pick, k])
            with ThreadPoolExecutor(4) as pool:
                shares = tuple(pool.map(learn_from, range(value.shape[1])))
        away, climb = sites.distance(sites), np.abs(sites.height[:, None] - sites.height[None])
        solved = [s.solve(away, climb, x, habits, kind, value[:, k], noise[:, k]) for k, s in enumerate(shares)]
        beta, pull = (np.stack(part, axis=1) for part in zip(*solved))
        return cls(sites, center, spread, beta[: x.shape[1]], pull, shares, names, beta[x.shape[1] :])


def columns(trait: np.ndarray, center: np.ndarray, spread: np.ndarray, airfield: np.ndarray | bool = False) -> np.ndarray:
    off = np.broadcast_to(1.0 - np.asarray(airfield, float), len(trait))[:, None]
    return np.concatenate([np.ones((len(trait), 1)), off, np.clip((trait - center) / spread, -4, 4)], axis=1)


def _some_of_each(network: np.ndarray, most: int, seed: int) -> np.ndarray:
    """At most ``most`` places, with the small networks whole, because the spread of the habits is learned from them."""
    order = np.random.default_rng(seed).permutation(len(network))
    turn = np.empty(len(network))
    for name in set(network):
        own = order[network[order] == name]
        turn[own] = np.arange(len(own)) / np.sqrt(len(own))
    return np.sort(np.argsort(turn, kind="stable")[:most])


@dataclass(frozen=True)
class Local:
    """The layer for one variable: temperature moves by the difference, and wind is multiplied by one plus it."""

    variable: str
    surface: Surface
    #: The deviation of what is left unknown about a place, in °F, or as a share of the wind.
    unknown: float
    #: How much wider a forecast is than at an airport. The hours at a sheltered or broken site stray further.
    wider: float = 1.0

    def move(self, batch: Batch, longitude: np.ndarray, coefficients: np.ndarray, where: np.ndarray, scale: np.ndarray,
             ) -> tuple[np.ndarray, np.ndarray]:
        """The forecast at the places of ``batch``. ``coefficients`` is what ``surface.at`` gave for them, and a row of
        zeros marks a place at a station, whose own record already holds its difference."""
        by = np.empty(len(batch))
        for at in range(0, len(batch), 1_000_000):
            cut = slice(at, at + 1_000_000)
            by[cut] = difference(batch[cut], longitude, coefficients)
        apart = coefficients.any(1)[batch.point]
        return shifted(self.variable, where, scale * np.where(apart, self.wider, 1.0), by, np.where(apart, self.unknown, 0.0))


def difference(batch: Batch, longitude: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """How far each case's place stands from an airport there: °F, or a share of the wind."""
    return (basis(batch, longitude) * coefficients[batch.point]).sum(1)


def shifted(variable: str, where: np.ndarray, scale: np.ndarray, by: np.ndarray, unknown) -> tuple:
    if variable == "t":
        return where + by, np.hypot(scale, unknown)
    ratio = np.clip(1 + by, 0.25, 3.0)
    return where * ratio, np.hypot(scale * ratio, unknown * np.maximum(where, 0) * ratio)


def kind_of(network: np.ndarray) -> np.ndarray:
    """The position in ``KINDS`` of each place, from the name of its network."""
    known = {name: LOOSE for name in set(network)}
    known |= {name: SITED for name in mesonet.SITED} | {name: MONITOR for name in airquality.NETWORKS} | {AT_AIRPORTS: AIRPORT}
    return np.array([known[name] for name in network])


@dataclass(frozen=True)
class Lessons:
    """What each place taught: the coefficients of its difference, and their sampling variance.

    The surface is fitted to this table alone, so it can be fitted again without the cases.
    """

    kept: np.ndarray
    value: np.ndarray
    noise: np.ndarray
    #: ``(coefficients, coefficients)``: the mean square, in °F or mph, that an error in the coefficients makes in a
    #: forecast is this matrix between the error and itself.
    square: np.ndarray

    @classmethod
    def of(cls, variable: str, batch: Batch, y: np.ndarray, where: np.ndarray, scale: np.ndarray, longitude: np.ndarray,
           ) -> Lessons:
        good = np.isfinite(y) & np.isfinite(where)
        batch, y, where, scale = batch[good], y[good].astype(float), where[good].astype(float), scale[good].astype(float)
        x, middle = basis(batch, longitude), dist.QUANTILE[variable](0.5, where, scale)
        if variable == "wind":
            x = x * np.maximum(middle, 1.0)[:, None]
        return cls(*solve_each(batch, x, y - middle, 1 / scale**2, len(longitude)), x.T @ x / len(x))

    def surface(self, some: np.ndarray, sites: Sites, trait: np.ndarray, network: np.ndarray, shares=None) -> Surface:
        """``some`` picks from ``kept``. The other three describe every place."""
        at = self.kept[some]
        return Surface.fit(sites[at], trait[at], network[at], self.value[some], self.noise[some], shares)


def fit(variable: str, lessons: Lessons, batch: Batch, y: np.ndarray, where: np.ndarray, scale: np.ndarray, sites: Sites,
        trait: np.ndarray, network: np.ndarray, block: np.ndarray, log=lambda *_: None) -> Local:
    """``block`` numbers clusters of places. The leftover deviation is chosen on places whose cluster was left out."""
    kept = lessons.kept
    broken = kept[~np.isfinite(np.column_stack([lessons.value, lessons.noise])).all(1)]
    if len(broken):
        # One of them would turn every coefficient of the surface into NaN.
        raise ValueError(f"The {variable} readings at {len(broken)} places gave no finite difference. The first is place {broken[0]}.")
    log(f"{variable}: {len(kept)} places with readings")
    made = lessons.surface(np.arange(len(kept)), sites, trait, network)
    for k, held in enumerate(made.shares):
        log(f"{variable} {k}: size {held.size:.3f}, reach {held.reach:.0f} km, climb {held.climb:.0f} m, shared {held.shared:.3f}, "
            f"slope {held.slope:.4f}, habit {held.habit:.4f}, alone {np.round(held.alone, 3).tolist()}")
    guess = np.zeros((len(sites), BASIS))
    part = block[kept] % 4
    for f in range(4):
        out = kept[part == f]
        without = lessons.surface(np.flatnonzero(part != f), sites, trait, network, made.shares)
        guess[out] = without.at(sites[out], trait[out], network[out] == AT_AIRPORTS) + without.habits(network[out])
    kind = kind_of(network)
    judged = np.flatnonzero(np.isin(batch.point, kept[np.isin(kind[kept], (SITED, MONITOR))]) & np.isfinite(y) & np.isfinite(where))
    judged = judged[subset(len(judged), 400_000, np.random.default_rng(0))]
    b, y, where, scale = batch[judged], y[judged].astype(float), where[judged].astype(float), scale[judged].astype(float)
    by = difference(b, sites.longitude, guess)
    size = 3.0 if variable == "t" else 0.3

    def miss(theta: np.ndarray) -> float:
        return float(dist.CRPS[variable](y, *shifted(variable, where, scale * np.exp(theta[1]), by, size * np.exp(theta[0])))[0].mean())

    best = minimize(miss, np.array([-1.0, 0.1]), method="Nelder-Mead", bounds=[(-5, 1.5), (-0.5, 1.5)],
                    options={"xatol": 0.02, "fatol": 1e-4, "maxiter": 80})
    unknown, wider = size * float(np.exp(best.x[0])), float(np.exp(best.x[1]))
    log(f"{variable}: unknown {unknown:.2f}, wider by {wider:.2f}, score left out {best.fun:.3f} against "
        f"{float(dist.CRPS[variable](y, where, scale)[0].mean()):.3f}")
    return Local(variable, made, unknown, wider)
