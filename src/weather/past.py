"""How the 1 km analysis of past weather is brought to a point.

NOAA's analysis (AORC) knows the hour's weather over the country and little of the point itself: its wind runs several mph
low, and its valleys are too smooth. Three corrections follow it, each learned from what is left after the one before:

1. what airports usually differ from it by, at each hour of the day, season, and strength of wind, carried between them;
2. what they still differ by in the hour itself, carried from the airports that reported;
3. how a place differs from an airport, learned as ``local`` learns it for the forecasts, at about 12,000 stations in
   mountains, valleys, cities, and suburbs.

Wind direction is corrected as a vector. The ground bends the analysis's wind first (``urma.bent``), and then the first two
corrections apply to the vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import local, urma
from .learn import Batch, _offset_basis
from .place import Kriging, Sites

VARIABLES = ("t", "wind", "vector")
_LEAST, _MOST = 0.25, 4.0


def grid_of(hours: np.ndarray, speed: np.ndarray) -> Batch:
    """Every hour at every point as cases, hour by hour. ``speed`` is ``(hours, points)`` in mph."""
    many, n = speed.shape
    run = np.repeat(np.arange(many), n)
    return Batch({"init": np.asarray(hours)[run], "lead": np.full(many * n, -1), "speed": speed.ravel()},
                 np.tile(np.arange(n), many), np.zeros(many * n, np.int8), run)


def _apart(batch: Batch, longitude: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """``local.difference`` in parts, for many cases."""
    parts = [local.difference(batch[slice(a, a + 1_000_000)], longitude, coefficients) for a in range(0, len(batch), 1_000_000)]
    return np.concatenate(parts)


def _columns(vector: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """``(2, cases, 12)``: what a station can do to a wind vector: stretch it, turn it, and push it east and north by the
    hour and the season."""
    none = np.zeros_like(clock)
    return np.stack([np.concatenate([vector[0][:, None], vector[1][:, None], clock, none], axis=1),
                     np.concatenate([vector[1][:, None], -vector[0][:, None], none, clock], axis=1)])


def usual(variable: str, guess: np.ndarray, hours: np.ndarray, speed: np.ndarray, longitude: np.ndarray, held: np.ndarray) -> np.ndarray:
    """The analysis with each point's usual difference taken out. ``guess`` is ``(hours, points)``, or ``(2, hours, points)``
    for the vector, and ``held`` the points' coefficients."""
    batch = grid_of(hours, speed)
    if variable == "vector":
        flat, out = guess.reshape(2, -1), np.empty((2, guess[0].size), np.float32)
        for at in range(0, flat.shape[1], 1_000_000):
            cut = slice(at, at + 1_000_000)
            some = batch[cut]
            out[:, cut] = flat[:, cut] + np.einsum("anc,nc->an", _columns(flat[:, cut], _offset_basis(some, longitude)), held[some.point])
        return out.reshape(guess.shape)
    by = _apart(batch, longitude, held).reshape(guess.shape)
    return guess + by if variable == "t" else guess * np.clip(1 + by, _LEAST, _MOST)


def lessons(variable: str, guess: np.ndarray, seen: np.ndarray, hours: np.ndarray, speed: np.ndarray, longitude: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The usual difference of each station: which stations, their coefficients, and the sampling variance."""
    n, batch = speed.shape[1], grid_of(hours, speed)
    if variable == "vector":
        good = np.flatnonzero(np.isfinite(guess + seen).all(0).ravel())
        batch, was = batch[good], guess.reshape(2, -1)[:, good]
        x = _columns(was, _offset_basis(batch, longitude))
        both = Batch({k: np.concatenate([v, v]) for k, v in batch.frame.items()}, np.tile(batch.point, 2), np.tile(batch.mode, 2), np.tile(batch.run, 2))
        left = (seen.reshape(2, -1)[:, good] - was).ravel()
        return local.solve_each(both, x.reshape(-1, x.shape[2]), left, np.ones(len(left)), n)
    good = np.flatnonzero(np.isfinite(guess + seen).ravel())
    batch, was = batch[good], guess.ravel()[good].astype(float)
    x = local.basis(batch, longitude)
    if variable == "wind":
        x = x * np.maximum(was, 1.0)[:, None]
    return local.solve_each(batch, x, seen.ravel()[good] - was, np.ones(len(good)), n)


def carry_hours(left: np.ndarray, kernel: Kriging, near: Sites, to: Sites, same: np.ndarray | None = None) -> np.ndarray:
    """Simple kriging of ``(..., hours, stations)`` differences to ``to``, hour by hour. A station that did not report takes
    no part. ``same`` gives the station a point is at, or -1, and lets it use the whole of its own difference."""
    shared = (1 - kernel.own) * Kriging._shared(near, near, kernel.reach, kernel.climb) + (kernel.own + 1e-6) * np.eye(len(near))
    cross = (1 - kernel.own) * Kriging._shared(to, near, kernel.reach, kernel.climb)
    if same is not None:
        at = np.flatnonzero(same >= 0)
        cross[at, same[at]] += kernel.own
    flat = left.reshape(-1, left.shape[-1])
    out = np.zeros((len(flat), len(to)), np.float32)
    patterns, which = np.unique(np.isfinite(flat), axis=0, return_inverse=True)
    for p, pattern in enumerate(patterns):
        use, rows = np.flatnonzero(pattern), np.flatnonzero(which.ravel() == p)
        if len(use):
            weights = np.linalg.solve(shared[np.ix_(use, use)], flat[np.ix_(rows, use)].T.astype(float))
            out[rows] = (cross[:, use] @ weights).T
    return out.reshape(*left.shape[:-1], len(to))


@dataclass(frozen=True)
class Past:
    """The corrections, as learned from a set of stations and places."""

    #: Each airport's usual difference, by variable, and the kernel for what is left in an hour.
    usual: dict[str, Kriging]
    stations: dict[str, np.ndarray]
    hourly: dict[str, Kriging]
    local: dict[str, local.Local] = field(default_factory=dict)

    @classmethod
    def fit(cls, sites: Sites, guess: dict[str, np.ndarray], seen: dict[str, np.ndarray], hours: np.ndarray, log=lambda *_: None,
            seed: int = 0) -> Past:
        """``guess`` and ``seen`` hold the analysis and the readings at the airports, by variable: ``(hours, stations)``, or
        ``(2, hours, stations)`` for the vector."""
        made, kept, hourly, rng = {}, {}, {}, np.random.default_rng(seed)
        for v in VARIABLES:
            who, value, noise = lessons(v, guess[v], seen[v], hours, guess["wind"], sites.longitude)
            made[v], kept[v] = Kriging.fit(sites[who], value, noise, order=1, sized=True), who
            full = np.zeros((len(sites), value.shape[1]))
            full[who] = value
            left = seen[v] - usual(v, guess[v], hours, guess["wind"], sites.longitude, full)
            some = rng.choice(len(hours), min(len(hours), 150), replace=False)
            block = np.concatenate(list(left[:, some])) if v == "vector" else left[some]
            whole = who[np.isfinite(block[:, who]).mean(0) > 0.9]
            hourly[v] = Kriging.fit(sites[whole], np.nan_to_num(block[:, whole].T), order=0, most=700)
            log(f"{v}: {len(who)} airports, usual difference reaches {made[v].reach:.0f} km with {made[v].own:.2f} its own, the "
                f"hour's {hourly[v].reach:.0f} km with {hourly[v].own:.2f}")
        return cls(made, kept, hourly)

    def at(self, variable: str, to: Sites, guess: np.ndarray, speed: np.ndarray, hours: np.ndarray, near: np.ndarray, sites: Sites,
           guess_near: np.ndarray, speed_near: np.ndarray, seen_near: np.ndarray, same: np.ndarray | None = None) -> np.ndarray:
        """The first two corrections at the points of ``to``. ``near`` picks airports out of ``sites``, the ones the kernels were
        learned from, and the arrays that end in ``_near`` describe them. ``same`` gives the position in ``near`` of the
        airport a point is at, or -1."""
        kernel, who = self.usual[variable], self.stations[variable]
        same = np.full(len(to), -1) if same is None else same
        spot = np.full(len(sites), -1)
        spot[who] = np.arange(len(who))
        full = np.zeros((len(near), kernel.values.shape[1]))
        known = spot[near] >= 0
        full[known] = kernel.values[spot[near[known]]]
        there = kernel.weights(to, np.where(same >= 0, spot[near[same]], -1))[0] @ kernel.values
        left = seen_near - usual(variable, guess_near, hours, speed_near, sites.longitude[near], full)
        left[..., ~known] = np.nan
        out = usual(variable, guess, hours, speed, to.longitude, there)
        out = out + carry_hours(left, self.hourly[variable], sites[near], to, same)
        return np.maximum(out, 0) if variable == "wind" else out


def as_if_absent(fitted: Past, variable: str, sites: Sites, guess: np.ndarray, speed: np.ndarray, seen: np.ndarray,
                 hours: np.ndarray) -> np.ndarray:
    """``Past.at`` for the airports it was learned from, each as if it were not there. An hour it did not report is missing."""
    kernel, who = fitted.usual[variable], fitted.stations[variable]
    full, others = np.zeros((2, len(sites), kernel.values.shape[1]))
    full[who], others[who] = kernel.values, kernel.leave_one_out()[0] @ kernel.values
    left = seen - usual(variable, guess, hours, speed, sites.longitude, full)
    left[..., np.setdiff1d(np.arange(len(sites)), who)] = np.nan
    out = usual(variable, guess, hours, speed, sites.longitude, others) + without_own(left, fitted.hourly[variable], sites)
    return np.maximum(out, 0) if variable == "wind" else out


def without_own(left: np.ndarray, kernel: Kriging, sites: Sites) -> np.ndarray:
    """``carry_hours`` to the stations themselves, each from the others alone."""
    shared = (1 - kernel.own) * Kriging._shared(sites, sites, kernel.reach, kernel.climb) + (kernel.own + 1e-6) * np.eye(len(sites))
    flat = left.reshape(-1, left.shape[-1])
    out = np.full(flat.shape, np.nan, np.float32)
    for row, values in enumerate(flat):
        use = np.flatnonzero(np.isfinite(values))
        if len(use) > 1:
            inverse = np.linalg.inv(shared[np.ix_(use, use)])
            out[row, use] = values[use] - inverse @ values[use].astype(float) / np.diag(inverse)
    return out.reshape(left.shape)


def vector_of(u: np.ndarray, v: np.ndarray, hours: np.ndarray, longitude: np.ndarray, bend: np.ndarray | None) -> np.ndarray:
    """``(2, hours, points)``: the vector the analysis's wind comes from in mph, bent by the ground at each point."""
    from .cases import MPH

    over = np.stack([-u, -v]) * MPH
    return over if bend is None else urma.bent(over, np.asarray(hours)[:, None] + 0.5, longitude, bend).astype(np.float32)
