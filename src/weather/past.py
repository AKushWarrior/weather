"""How past weather is brought to a point, hour by hour, from an analysis that does not know the point.

ERA5 and the first hours of GEFS runs know the hour's weather over the country in cells of 28 km. Two corrections turn
them into what an airport at the point would have read, and a third into the weather of the place itself:

1. what airports usually differ from the analysis by, at each hour of the day, season, and strength of wind, carried
   between them;
2. what they still differ by in the hour itself, carried from the airports that reported;
3. how a place differs from an airport, learned as ``local`` learns it for the forecasts, at about 12,000 stations in
   mountains, valleys, cities, and suburbs.

NOAA's 3 km model (HRRR) gets the same three, after ``hrrr.Level`` has brought its mean wind to ERA5's.

NOAA's 1 km analysis (AORC) has taken in the stations' readings since 2018 and follows the ground, so it needs only the
third. ``history`` says which analysis serves which years.

The first two corrections treat the wind as a vector, too, for the direction an airport there would have read. At other places
no correction that I tried brought the direction closer to the readings, so it is the analysis's own.
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import direction, hrrr, local
from .learn import Batch, _offset_basis
from .place import Kriging, Sites

#: ``gust`` is the highest wind of 10 minutes, which an airport reports as a gust in about 15 percent of hours.
VARIABLES = ("t", "wind", "vector", "gust")
#: What a station's difference multiplies, and what can't fall below zero.
_SPEEDS = ("wind", "gust")
#: The airports whose readings correct an hour at one point.
NEAREST = 16
#: As many of a point's nearest airports are looked at to find them, because not every airport reports in every hour. In 1999
#: about a third did. ``_carry`` packs who reported into 64 bits.
MOST = 64
_LEAST, _MOST = 0.25, 4.0
#: By how many mph the gust passes the mean wind when an airport reports none, by analysis: a constant, what a calm adds, and
#: the shares of the mean wind and of the analysis's gust. ``minutes.fit`` learned them at 661 airports from July 2021 to
#: June 2024.
_UNREPORTED = {"ERA5": (0.735, 1.472, 0.129, 0.164), "GEFS": (1.509, 1.664, 0.209, 0.071),
               "HRRR": (1.333, 1.564, 0.159, 0.117)}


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
    if variable in _SPEEDS:
        x = x * np.maximum(was, 1.0)[:, None]
    return local.solve_each(batch, x, seen.ravel()[good] - was, np.ones(len(good)), n)


def carry_hours(left: np.ndarray, kernel: Kriging, near: Sites, to: Sites, same: np.ndarray | None = None,
                nearest: int = NEAREST) -> np.ndarray:
    """Simple kriging of ``(..., hours, stations)`` differences to ``to``, hour by hour, each from the ``nearest`` stations.
    A station that did not report takes no part. ``same`` gives the station a point is at, or -1, and lets it use the whole
    of its own difference."""
    cross = (1 - kernel.own) * Kriging._shared(to, near, kernel.reach, kernel.climb)
    if same is not None:
        at = np.flatnonzero(same >= 0)
        cross[at, same[at]] += kernel.own
    return _carry(left, kernel, near, cross, nearest)


def without_own(left: np.ndarray, kernel: Kriging, sites: Sites, nearest: int = NEAREST) -> np.ndarray:
    """``carry_hours`` to the stations themselves, each from the others alone."""
    cross = (1 - kernel.own) * Kriging._shared(sites, sites, kernel.reach, kernel.climb)
    np.fill_diagonal(cross, 0)
    return _carry(left, kernel, sites, cross, nearest)


def _carry(left: np.ndarray, kernel: Kriging, near: Sites, cross: np.ndarray, nearest: int) -> np.ndarray:
    # The parts of a vector are reported together, so they share their weights.
    parts = left.reshape(-1, *left.shape[-2:])
    there, held = np.isfinite(parts).all(0), np.nan_to_num(parts)
    out = np.zeros((*parts.shape[:2], len(cross)), np.float32)
    row = np.arange(parts.shape[1])[:, None]

    def one(j: int) -> None:
        close = np.argsort(-cross[j], kind="stable")[:MOST]
        close = close[cross[j, close] > 0]
        if not len(close):
            return
        # The nearest that reported in the hour itself, so that an hour's answer doesn't depend on which others are asked for.
        used = there[:, close]
        used &= np.cumsum(used, axis=1) <= nearest
        # The pattern of who reported repeats from hour to hour.
        bits = np.zeros((len(used), MOST // 8), np.uint8)
        bits[:, : -(-len(close) // 8)] = np.packbits(used, axis=1)
        _, first, which = np.unique(bits.view(np.uint64).ravel(), return_index=True, return_inverse=True)
        pick = np.argsort(~used[first], axis=1, kind="stable")[:, :nearest]
        full = np.take_along_axis(used[first], pick, axis=1)
        shared = (1 - kernel.own) * Kriging._shared(near[close], near[close], kernel.reach, kernel.climb)
        shared[np.diag_indices_from(shared)] += kernel.own + 1e-6
        # A station that is missing is one whose reading says nothing.
        systems = shared[pick[:, :, None], pick[:, None, :]] + np.where(full, 0, 1e9)[:, :, None] * np.eye(pick.shape[1])
        weights = np.linalg.solve(systems, (cross[j, close[pick]] * full)[:, :, None])[:, :, 0]
        out[:, :, j] = np.einsum("phs,hs->ph", held[:, row, close[pick][which]], weights[which])

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, range(len(cross))))
    return out.reshape(*left.shape[:-1], len(cross))


@dataclass(frozen=True)
class Airports:
    """The first two corrections, as learned from a set of airports."""

    #: Each airport's usual difference, by variable, its position among the sites learned from, and the kernel for what is
    #: left in an hour.
    usual: dict[str, Kriging]
    stations: dict[str, np.ndarray]
    hourly: dict[str, Kriging]

    @classmethod
    def fit(cls, sites: Sites, guess: dict[str, np.ndarray], seen: dict[str, np.ndarray], hours: np.ndarray, log=lambda *_: None,
            seed: int = 0) -> Airports:
        """``guess`` and ``seen`` hold the analysis and the readings, by variable: ``(hours, sites)``, or ``(2, hours, sites)``
        for the vector. What ``guess`` lacks is not learned."""
        made, kept, hourly, rng = {}, {}, {}, np.random.default_rng(seed)
        for v in (v for v in VARIABLES if v in guess):
            who, value, noise = lessons(v, guess[v], seen[v], hours, guess["wind"], sites.longitude)
            fine = np.isfinite(value).all(1) & np.isfinite(noise).all(1)
            who, value, noise = who[fine], value[fine], noise[fine]
            made[v], kept[v] = Kriging.fit(sites[who], value, noise, order=1, sized=True), who
            full = np.zeros((len(sites), value.shape[1]))
            full[who] = value
            left = seen[v] - usual(v, guess[v], hours, guess["wind"], sites.longitude, full)
            some = rng.choice(len(hours), min(len(hours), 150), replace=False)
            block = np.concatenate(list(left[:, some])) if v == "vector" else left[some]
            whole = who[np.isfinite(block[:, who]).mean(0) > 0.85]
            hourly[v] = Kriging.fit(sites[whole], np.nan_to_num(block[:, whole].T), order=0, most=700)
            log(f"{v}: {len(who)} airports, usual difference reaches {made[v].reach:.0f} km with {made[v].own:.2f} its own, the "
                f"hour's {hourly[v].reach:.0f} km with {hourly[v].own:.2f}")
        return cls(made, kept, hourly)

    def _close(self, variable: str, to: Sites, count: int) -> np.ndarray:
        """``(points, count)`` positions of the airports that say most about an hour at each point of ``to``."""
        kernel, who = self.hourly[variable], self.stations[variable]
        close = Kriging._shared(to, self.usual[variable].sites, kernel.reach, kernel.climb)
        return who[np.argsort(-close, axis=1, kind="stable")[:, :count]]

    def nearest(self, to: Sites, variables: Iterable[str], count: int = NEAREST) -> np.ndarray:
        """The positions of the ``count`` airports nearest to each point, for any of the variables."""
        return np.unique(np.concatenate([self._close(v, to, count).ravel() for v in variables])).astype(int)

    def lacking(self, to: Sites, count: int, near: np.ndarray, seen: dict[str, np.ndarray], wanted: np.ndarray) -> np.ndarray:
        """Which points have fewer than ``NEAREST`` reports from their ``count`` nearest airports, for a variable of ``seen``
        in an hour that ``wanted``, ``(hours, points)``, marks. ``near`` holds the positions of the airports in ``seen``."""
        out = np.zeros(len(to), bool)
        for v, x in seen.items():
            heard = np.isfinite(x).reshape(-1, *x.shape[-2:]).all(0)
            reports = heard[:, np.searchsorted(near, self._close(v, to, count))].sum(2)
            out |= ((reports < NEAREST) & wanted).any(0)
        return out

    def _own(self, variable: str, to: Sites, same: np.ndarray | None) -> np.ndarray:
        """The airport learned from that each point is at, or -1."""
        who = self.stations[variable]
        at = np.full(len(to), -1) if same is None else np.asarray(same)
        spot = np.minimum(np.searchsorted(who, at), len(who) - 1)
        return np.where(who[spot] == at, spot, -1)

    def _usually(self, variable: str, to: Sites, guess: np.ndarray, speed: np.ndarray, hours: np.ndarray, own: np.ndarray) -> np.ndarray:
        kernel = self.usual[variable]
        there = kernel.weights(to)[0] @ kernel.values
        there[own >= 0] = kernel.values[own[own >= 0]]
        return usual(variable, guess, hours, speed, to.longitude, there)

    def expected(self, variable: str, to: Sites, guess: np.ndarray, speed: np.ndarray, hours: np.ndarray, same: np.ndarray | None = None,
                 ) -> np.ndarray:
        """``at`` before any airport is heard from."""
        out = self._usually(variable, to, guess, speed, hours, self._own(variable, to, same))
        return np.maximum(out, 0) if variable in _SPEEDS else out

    def expected_there(self, variable: str, everyone: Sites, guess: np.ndarray, speed: np.ndarray, hours: np.ndarray) -> np.ndarray:
        """What each airport of ``everyone`` is expected to read. One that was not learned from is NaN."""
        who, out = self.stations[variable], np.full_like(guess, np.nan)
        out[..., who] = usual(variable, guess[..., who], hours, speed[:, who], everyone.longitude[who], self.usual[variable].values)
        return out

    def at(self, variable: str, to: Sites, guess: np.ndarray, speed: np.ndarray, hours: np.ndarray, near: np.ndarray,
           guess_near: np.ndarray, speed_near: np.ndarray, seen_near: np.ndarray, same: np.ndarray | None = None,
           nearest: int = NEAREST) -> np.ndarray:
        """What an airport at each point of ``to`` would have read. ``near`` holds positions of airports, and the arrays that
        end in ``_near`` describe them. ``same`` gives the position of the airport a point is at, or -1."""
        kernel, who = self.usual[variable], self.stations[variable]
        near_too = np.flatnonzero(np.isin(near, who))
        spot = np.searchsorted(who, near[near_too])
        own = self._own(variable, to, same)
        sites, pick = kernel.sites[spot], lambda x: x[..., near_too]
        left = pick(seen_near) - usual(variable, pick(guess_near), hours, pick(speed_near), sites.longitude, kernel.values[spot])
        out = self._usually(variable, to, guess, speed, hours, own)
        place = {int(s): i for i, s in enumerate(spot)}
        out = out + carry_hours(left, self.hourly[variable], sites, to, np.array([place.get(int(s), -1) for s in own]), nearest)
        return np.maximum(out, 0) if variable in _SPEEDS else out

    def as_if_absent(self, variable: str, sites: Sites, guess: np.ndarray, speed: np.ndarray, seen: np.ndarray, hours: np.ndarray,
                     nearest: int = NEAREST) -> np.ndarray:
        """``at`` for the sites it was learned from, each as if it were not there. The rest are NaN."""
        kernel, who = self.usual[variable], self.stations[variable]
        near, guess, speed, seen = kernel.sites, guess[..., who], speed[:, who], seen[..., who]
        left = seen - usual(variable, guess, hours, speed, near.longitude, kernel.values)
        others = kernel.leave_one_out()[0] @ kernel.values
        out = np.full((*seen.shape[:-1], len(sites)), np.nan, np.float32)
        out[..., who] = usual(variable, guess, hours, speed, near.longitude, others)
        out[..., who] += without_own(left, self.hourly[variable], near, nearest)
        return np.maximum(out, 0) if variable in _SPEEDS else out


@dataclass(frozen=True)
class Past:
    """Everything learned about one analysis."""

    #: None for an analysis that has taken in the stations' readings.
    airports: Airports | None
    #: What sets the temperature and the wind of a place apart from an airport there, or from the 1 km analysis there.
    local: dict[str, local.Local]
    #: How far the direction in the analysis can be trusted at a place, by the speed of the wind.
    needle: direction.Needle
    #: What the wind of the analysis is multiplied by before the rest. Only HRRR has one.
    level: hrrr.Level | None = None

    @classmethod
    def fit(cls, airports: Airports | None, sites: Sites, trait: np.ndarray, network: np.ndarray, block: np.ndarray,
            said: dict[str, np.ndarray], vector: np.ndarray, seen: dict[str, np.ndarray], hours: np.ndarray, log=lambda *_: None) -> Past:
        """``said`` holds temperature and wind in the analysis at airports and places after the first two corrections, none of
        which used a site's own readings, and ``vector`` the wind in the analysis as published. ``block`` numbers clusters of
        sites."""
        layers, speed = {}, said["wind"]
        batch = grid_of(hours, speed)
        for v in local.VARIABLES:
            # A place's difference depends on the wind, and an airport with too few reports of wind has temperatures without one.
            good = np.flatnonzero(np.isfinite(seen[v] + said[v] + speed).ravel())
            y, where = (x[v].ravel()[good].astype(float) for x in (seen, said))
            given = (batch[good], y, where, np.full(len(good), float(np.std(y - where))))
            layers[v] = local.fit(v, local.Lessons.of(v, *given, sites.longitude), *given, sites, trait, network, block, log)
        flat, came = vector.reshape(2, -1), seen["vector"].reshape(2, -1)
        good = np.flatnonzero(np.isfinite(came + flat).all(0) & (np.hypot(*came) > 0) & (network != local.AT_AIRPORTS)[batch.point])
        needle, _ = direction.of_analysis(flat[:, good].astype(float), None, direction.unit(came[:, good].astype(float)), np.ones(len(good)))
        return cls(airports, layers, needle)

    def place(self, variable: str, said: np.ndarray, speed: np.ndarray, hours: np.ndarray, longitude: np.ndarray,
              coefficients: np.ndarray) -> np.ndarray:
        """Temperature or wind at each place itself, from ``said``. ``coefficients`` is what ``local[variable].surface.at`` gave
        for the places."""
        return usual(variable, said, hours, speed, longitude, coefficients)

    def turned(self, vector: np.ndarray) -> np.ndarray:
        """The direction the wind comes from at a place, from the wind in the analysis as published: a vector whose length is 1
        for a direction that is certain and 0 for one that could be anything."""
        flat = vector.reshape(2, -1)
        _, eta = direction.of_analysis(np.nan_to_num(flat).astype(float), self.needle)
        return np.where(np.isfinite(flat).all(0), direction.unit(eta) * direction.resultant(np.hypot(*eta)), np.nan).reshape(vector.shape)


def mean_of(shares: dict[str, float], values: dict[str, np.ndarray]) -> np.ndarray:
    """The weighted mean of several sources, or the first of them alone where another has nothing."""
    whole = sum(share * values[source] for source, share in shares.items())
    return np.where(np.isfinite(whole), whole, values[next(iter(shares))])


def plain(values: np.ndarray) -> dict[str, np.ndarray]:
    """``(hours, 3 or 4, points)`` of degrees Celsius and m/s eastward, northward, and in gusts as temperature in degrees
    Fahrenheit, wind in mph, the vector the wind comes from in mph, and the gust in mph."""
    from .cases import MPH

    out = {"t": values[:, 0] * 1.8 + 32, "wind": np.hypot(values[:, 1], values[:, 2]) * MPH,
           "vector": -np.stack([values[:, 1], values[:, 2]]) * MPH}
    return out | ({"gust": values[:, 3] * MPH} if values.shape[1] > 3 else {})


def readings(t: np.ndarray, wind: np.ndarray, direction: np.ndarray, gust: np.ndarray) -> dict[str, np.ndarray]:
    """Readings by ``VARIABLES``, from degrees Fahrenheit, mph, and the direction the wind comes from. Where no gust was
    reported, the gust is the mean wind, until ``with_gusts`` estimates it."""
    from .cases import hourly_vectors

    return {"t": t, "wind": wind, "vector": hourly_vectors(wind, direction), "gust": np.where(np.isfinite(gust), gust, wind)}


def with_gusts(base: str, seen: dict[str, np.ndarray], gust: np.ndarray) -> dict[str, np.ndarray]:
    """``readings`` with an estimate of the gust in the hours when an airport reported none. ``gust`` is what the analysis
    ``base`` gives at the same hours and airports."""
    first, calm, share, theirs = _UNREPORTED[base]
    wind = seen["wind"]
    return seen | {"gust": np.where(seen["gust"] <= wind, wind + first + calm * (wind < 1) + share * wind + theirs * gust, seen["gust"])}
