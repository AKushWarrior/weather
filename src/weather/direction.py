"""The direction the wind comes from, as a distribution around the compass.

The other variables are numbers on a line, and their stages add corrections to a number. A direction lies on a circle,
where 350 and 10 degrees are neighbors. So each stage here adds vectors. A vector's direction is what a piece of evidence
says, and its length is how much the evidence is worth. Evidence that disagrees cancels, and what is left is short, which
stands for a wide distribution. The four stages are those of ``learn``:

1. ``Needle``: GEFS as it is and as the ground bends it, NBM, the climate, and the slope and water around the point, each
   weighted by lead time.
2. ``Effects``: how each station turns, channels, and pushes the wind, and its latest reading, carried between stations.
3. Trees, which predict the sine and cosine of the angle that is left.
4. ``Spread``: how far outcomes stood from forecasts of each certainty.

The score is the circular CRPS. It equals a sum of squared errors in the sines and cosines of the direction and its odd
multiples, and the first pair carries most of it. That is why the parents and trees are fitted by squared error in it.

A forecast is for the direction of the mean wind vector in the window, given that there is one. A calm or variable wind has
none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import lightgbm as lgb
import numpy as np
from scipy.special import i0e, i1e, ndtr

from . import cases, climate, terrain, urma
from .cases import BANDS
from .config import TrainConfig
from .learn import AWAY, OWN, Batch, Ground, Messenger, State, band, carry, positions, subset
from .parent import SPLINES, spline
from .place import Kriging, Sites
from .sun import cos_zenith, day_of_year

GAPS = ("gap_x", "gap_y")
#: Angles from the center of a forecast, in degrees, at which a distribution is kept.
EDGES = np.linspace(0, 180, 91)
#: The multiples of an angle that its score is summed over. What lies past the last is under a tenth of a degree.
_ODD = np.arange(1, 72, 2)
_MOST_SURE = 400.0


def unit(vector: np.ndarray) -> np.ndarray:
    """A vector's direction as one of length 1, or of length 0 where it has none."""
    long = np.hypot(vector[0], vector[1])
    return np.where(long > 1e-9, vector / np.maximum(long, 1e-9), 0.0)


def clockwise(vector: np.ndarray) -> np.ndarray:
    """The vector a quarter turn clockwise from each."""
    return np.stack([vector[1], -vector[0]])


def degrees(vector: np.ndarray) -> np.ndarray:
    """The compass direction of a vector, from 0 up to 360."""
    return np.degrees(np.arctan2(vector[0], vector[1])) % 360


# Distributions ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    """Symmetric distributions around a center, tabulated against one number that says how sure they are. One between
    two rows is a mixture of them."""

    knots: np.ndarray
    below: np.ndarray  # (knots, EDGES): the chance of an angle from the center of at most each edge
    moments: np.ndarray  # (knots, _ODD): the mean cosine of each multiple of that angle

    @classmethod
    def of(cls, knots: np.ndarray, below: np.ndarray) -> Family:
        mass = np.diff(below, axis=1)
        middle, half = np.radians((EDGES[1:] + EDGES[:-1]) / 2), np.radians(EDGES[1] - EDGES[0]) / 2
        # The mean of cos(k x) over a flat bin is its value in the middle, shrunk by a sinc.
        wave = np.cos(np.outer(middle, _ODD)) * np.sinc(_ODD * half / np.pi)
        return cls(knots, below, mass @ wave)

    def _between(self, sure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        at = np.interp(sure, self.knots, np.arange(len(self.knots)))
        low = np.minimum(at.astype(int), len(self.knots) - 2)
        return low, (at - low)[:, None]

    def cumulative(self, sure: np.ndarray) -> np.ndarray:
        low, share = self._between(sure)
        return (1 - share) * self.below[low] + share * self.below[low + 1]

    def score(self, sure: np.ndarray, miss: np.ndarray) -> np.ndarray:
        """The circular CRPS in degrees, for outcomes ``miss`` radians from the center."""
        low, share = self._between(sure)
        rho = (1 - share) * self.moments[low] + share * self.moments[low + 1]
        waves = np.cos(miss[:, None] * _ODD)
        return np.degrees(np.pi / 4 + 2 / np.pi * ((rho**2 - 2 * rho * waves) / _ODD**2).sum(1))

    def share(self, sure: np.ndarray, miss: np.ndarray) -> np.ndarray:
        """The chance of an angle no larger than the one that came."""
        return chance_within(self.cumulative(sure), np.degrees(np.abs(miss)))


def chance_within(below: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """The chance of an angle from the center of at most ``angle`` degrees, one for each row of ``below``."""
    at = np.clip(angle / (EDGES[1] - EDGES[0]), 0, len(EDGES) - 1)
    low = np.minimum(at.astype(int), len(EDGES) - 2)
    who = np.arange(len(below))
    return below[who, low] + (at - low) * (below[who, low + 1] - below[who, low])


def _table(knots: np.ndarray, density) -> Family:
    """A family from ``density(knots, cosine of the angle)``, known up to a factor."""
    fine = np.linspace(0, np.pi, 3601)
    held = density(knots[:, None], np.cos(fine)[None])
    steps = np.concatenate([np.zeros((len(knots), 1)), np.cumsum((held[:, 1:] + held[:, :-1]) / 2, axis=1)], axis=1)
    return Family.of(knots, steps[:, :: 3600 // (len(EDGES) - 1)] / steps[:, -1:])


@lru_cache(maxsize=1)
def von_mises() -> Family:
    """The circle's counterpart of the normal, by its concentration."""
    knots = np.concatenate([[0.0], np.geomspace(0.01, _MOST_SURE, 300)])
    return _table(knots, lambda k, c: np.exp(k * (c - 1)))


@lru_cache(maxsize=1)
def of_normal_vector() -> Family:
    """The direction of a normal vector whose parts are equally uncertain, by its mean length over their deviation. It
    is how raw GEFS, a mean vector with a spread, is read."""

    def density(r, c):
        z = r * c
        # The tail of the normal is written out where the product of a huge number and a tiny one would lose it.
        bulk = np.sqrt(2 * np.pi) * z * ndtr(z) * np.exp((z * z - r * r) / 2)
        return np.maximum(np.exp(-r * r / 2) + bulk, 0)

    return _table(np.concatenate([[0.0], np.geomspace(0.02, 30, 200)]), density)


def resultant(kappa: np.ndarray) -> np.ndarray:
    """The mean cosine of a von Mises distribution."""
    return i1e(kappa) / i0e(kappa)


def sureness(eta: np.ndarray) -> np.ndarray:
    """The mean cosine about the center of evidence ``(2, cases)``."""
    return resultant(np.clip(np.hypot(*eta), 0, _MOST_SURE))


@lru_cache(maxsize=1)
def _inverse() -> tuple[np.ndarray, np.ndarray]:
    kappa = np.concatenate([[0.0], np.geomspace(1e-3, _MOST_SURE, 4000)])
    return resultant(kappa), kappa


def concentration(mean_cosine: np.ndarray) -> np.ndarray:
    return np.interp(mean_cosine, *_inverse())


# Stage 1 ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    """Vectors, ``(2, cases)`` each. One in ``smooth`` is weighted by a spline in the lead and one in ``fixed`` by a number."""

    lead: np.ndarray
    smooth: dict[str, np.ndarray]
    fixed: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.lead)

    def __getitem__(self, keep) -> Evidence:
        cut = lambda held: {k: v[:, keep] for k, v in held.items()}
        return Evidence(self.lead[keep], cut(self.smooth), cut(self.fixed))


@dataclass(frozen=True)
class Needle:
    """The weight of each piece of evidence. The sum of the weighted vectors points at the center of the forecast, and its
    length is the concentration."""

    smooth: dict[str, np.ndarray]
    fixed: dict[str, np.ndarray]

    def predict(self, read: Evidence) -> np.ndarray:
        """``(2, cases)``."""
        b, out = spline(read.lead), np.zeros((2, len(read)))
        for name, vector in read.smooth.items():
            if name in self.smooth:
                out += (b @ self.smooth[name]) * vector
        for name, vector in read.fixed.items():
            if name in self.fixed:
                out += self.fixed[name][0] * vector
        return out


def _bends(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For the sum of the evidence: its direction, the mean cosine it gives, and how fast the mean vector moves as the sum
    grows longer and as it turns."""
    kappa = np.clip(np.hypot(*eta), 1e-6, _MOST_SURE)
    # Where there is no evidence any direction will do, but it must be one, or a fit that starts from nothing stays there.
    ahead = np.where(np.hypot(*eta) > 1e-9, unit(eta), np.array([[0.0], [1.0]]))
    r = resultant(kappa)
    return ahead, r, np.maximum(1 - r / kappa - r * r, 1e-6), r / kappa


def fit(read: Evidence, truth: np.ndarray, weight: np.ndarray, prior: Needle | None = None, ridge: float = 1e-5,
        steps: int = 12) -> Needle:
    """Least squares in the sine and cosine. ``truth`` is ``(2, cases)`` of unit vectors, and ``ridge`` the penalty for
    each case on a coefficient's squared distance from ``prior``, with every term scaled to unit size."""
    weight = weight / weight.sum()
    names = [(n, SPLINES) for n in read.smooth] + [(n, 1) for n in read.fixed]
    size = {n: float(np.sqrt((weight * (v.astype(float) ** 2).sum(0)).sum())) or 1.0 for n, v in (read.smooth | read.fixed).items()}
    b = spline(read.lead)
    held = {} if prior is None else prior.smooth | prior.fixed
    center = np.concatenate([held.get(n, np.zeros(m)) * size[n] for n, m in names])

    def design(cut: slice) -> np.ndarray:
        parts = [b[cut][None] * (v[:, cut] / size[n]).astype(np.float32)[:, :, None] for n, v in read.smooth.items()]
        parts += [(v[:, cut] / size[n]).astype(np.float32)[:, :, None] for n, v in read.fixed.items()]
        return np.concatenate(parts, axis=2)

    def walk(theta: np.ndarray, likely: bool) -> tuple[float, np.ndarray, np.ndarray]:
        loss, lean, gram = 0.0, np.zeros(len(theta)), np.zeros((len(theta), len(theta)))
        for at in range(0, len(read), 100_000):
            cut = slice(at, at + 100_000)
            x, w = design(cut), weight[cut]
            ahead, r, grow, turn = _bends(np.tensordot(x, theta.astype(np.float32), 1).astype(float))
            off = (truth[:, cut] * ahead).sum(0) - r, (truth[:, cut] * clockwise(ahead)).sum(0)
            loss += float((w * (off[0] ** 2 + off[1] ** 2)).sum())
            for direction, miss, moves in ((ahead, off[0], grow), (clockwise(ahead), off[1], turn)):
                along = (x * direction.astype(np.float32)[:, :, None]).sum(0)
                pull, curve = (miss, moves) if likely else (miss * moves, moves**2)
                lean += along.T @ (w * pull).astype(np.float32)
                gram += along.T @ (along * (w * curve).astype(np.float32)[:, None])
        away = theta - center
        return loss + ridge * float(away @ away), lean - ridge * away, gram + ridge * np.eye(len(theta))

    theta = center.copy()
    # Likelihood finds its way from nothing, and squared error, which is what counts, ends the search.
    for likely, most in ((True, 4 if prior is None else 0), (False, steps)):
        loss, lean, gram = walk(theta, likely)
        for _ in range(most):
            step = np.linalg.solve(gram, lean)
            for _ in range(5):
                tried = walk(theta + step, likely)
                if likely or tried[0] <= loss:
                    break
                step = step / 3
            else:
                break
            gained, theta, (loss, lean, gram) = loss - tried[0], theta + step, tried
            if not likely and gained < 1e-7:
                break
    out, at = {}, 0
    for name, m in names:
        out[name] = theta[at : at + m] / size[name]
        at += m
    return Needle({n: out[n] for n in read.smooth}, {n: out[n] for n in read.fixed})


# What is known at each point ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Roses:
    """Each station's climate of direction: the mean sine and cosine by hour and season, and those of twice the angle,
    which tell a valley's two winds from no wind in particular."""

    once: Kriging
    twice: Kriging
    kept: np.ndarray

    @classmethod
    def fit(cls, sites: Sites, tallies: dict[str, np.ndarray], stations: np.ndarray) -> Roses:
        middle = (np.arange(climate.PERIODS) + 0.5) / climate.PERIODS * 365.2425 * 24
        when = (np.floor(middle / 24)[:, None] * 24 + np.arange(climate.HOURS)[None]).ravel()
        x, count = climate.basis(when, "wind"), tallies["x"][0]
        made = np.full((len(sites), 4, x.shape[1]), np.nan)
        for s in stations:
            w = count[:, s]
            if w.sum() < 3000 or (w > 0).mean() < 0.5:
                continue
            gram = x.T @ (w[:, None] * x) + np.eye(x.shape[1]) * w.sum() * 1e-3
            made[s] = np.linalg.solve(gram, x.T @ np.stack([tallies[k][1][:, s] for k in ("x", "y", "x2", "y2")], axis=1)).T
        kept = np.flatnonzero(np.isfinite(made[:, 0, 0]))
        # The sampling variance after one year, measured by fitting odd and even years apart. It differs little by harmonic.
        noise = 0.001 / np.maximum(count.sum(0)[kept] / 8766, 0.3)
        both = made[kept].reshape(len(kept), 2, -1)
        fitted = [Kriging.fit(sites[kept], both[:, k], noise[:, None] * np.ones(both.shape[2]), sized=True) for k in (0, 1)]
        return cls(*fitted, kept)

    def carry(self, to: Sites, index: np.ndarray) -> np.ndarray:
        """``(2 modes, points, 4, harmonics)``."""
        at = positions(self.kept, index)
        held = [carry(k, to, at)[0] @ k.values for k in (self.once, self.twice)]
        return np.concatenate(held, axis=2).reshape(2, len(to), 4, -1)


#: What a station does to the wind: turns it clockwise, makes it surer, and draws it onto a north-south or a diagonal
#: axis, then pushes from the east and from the north, each constant, by hour, and by season.
_AXIS, _PUSH = 4, 10


def _clock(batch: Batch, longitude: np.ndarray) -> np.ndarray:
    clock = 2 * np.pi * ((batch.middle + longitude[batch.point] / 15) % 24) / 24
    season = day_of_year(batch.middle)
    return np.stack([np.ones(len(batch)), np.cos(clock), np.sin(clock), np.cos(season), np.sin(season)])


def _axes(eta: np.ndarray) -> np.ndarray:
    """``(_AXIS, 2, cases)``."""
    return np.stack([clockwise(eta), eta, np.stack([-eta[0], eta[1]]), np.stack([eta[1], eta[0]])])


@dataclass(frozen=True)
class Effects:
    """What each station does, and the kernels that carry it: one for the axes and one for the pushes."""

    axes: Kriging
    pushes: Kriging
    stations: np.ndarray

    @classmethod
    def fit(cls, pieces: list[tuple[Batch, np.ndarray, np.ndarray]], sites: Sites, rounds: int = 1) -> Effects:
        """``pieces`` holds cases with the sum of the evidence for each and the unit vector that came. Runs share their
        weather, so sampling error is measured from how much a station's runs disagree.

        One round is a step of Newton's method from no effect, which is enough at airports. A place whose wind strays far
        from a confident forecast needs several, each held to a small step, or the first one overshoots."""
        n, k = len(sites), _AXIS + _PUSH
        full, lower = np.zeros((n, k)), np.tril_indices(k, -1)
        longest = np.concatenate([np.full(_AXIS, 0.3), np.full(_PUSH, 1.0)])
        for turned in range(rounds):
            gram, lean, kept_rows = np.zeros((n, k, k)), np.zeros((n, k)), []
            for batch, eta, truth in pieces:
                for at in range(0, len(batch), 500_000):
                    cut = slice(at, at + 500_000)
                    part, e = batch[cut], eta[:, cut]
                    by = _clock(part, sites.longitude)
                    pushed = np.concatenate([np.stack([b * np.array([1.0, 0.0])[:, None], b * np.array([0.0, 1.0])[:, None]]) for b in by])
                    z = np.concatenate([_axes(e), pushed])
                    ahead, r, grow, turn = _bends(e + np.einsum("nk,kan->an", full[part.point], z) if turned else e)
                    za, zb = (z * ahead).sum(1), (z * clockwise(ahead)).sum(1)
                    off = (truth[:, cut] * ahead).sum(0) - r, (truth[:, cut] * clockwise(ahead)).sum(0)
                    for i in range(k):
                        lean[:, i] += np.bincount(part.point, za[i] * off[0] + zb[i] * off[1], n)
                        for j in range(i, k):
                            gram[:, i, j] += np.bincount(part.point, grow * za[i] * za[j] + turn * zb[i] * zb[j], n)
                    kept_rows.append((part.point, part.frame["init"], za.astype(np.float32), zb.astype(np.float32),
                                      *(v.astype(np.float32) for v in (*off, grow, turn))))
            gram[:, lower[0], lower[1]] = gram[:, lower[1], lower[0]]
            rows = np.bincount(np.concatenate([p[0] for p in kept_rows]), minlength=n)
            kept = np.flatnonzero(rows > 100)
            pull = gram[kept][:, np.arange(k), np.arange(k)] * 0.02 + 1e-6
            inverse = np.linalg.inv(gram[kept] + np.einsum("ni,ij->nij", pull, np.eye(k)))
            step = np.einsum("nij,nj->ni", inverse, lean[kept] - pull * full[kept])
            if rounds > 1:
                step = step / np.maximum(np.abs(step / longest).max(1), 1.0)[:, None]
            moved = np.zeros((n, k))
            moved[kept] = step
            full += moved
        value = full[kept]
        point, init = (np.concatenate([p[i] for p in kept_rows]) for i in (0, 1))
        _, group = np.unique(point.astype(np.int64) * 2_000_000 + init, return_inverse=True)
        pushes = np.zeros((group.max() + 1, k))
        at = 0
        for who, _, za, zb, off_a, off_b, grow, turn in kept_rows:
            mine = moved[who].T
            left = off_a - grow * (za * mine).sum(0), off_b - turn * (zb * mine).sum(0)
            g = group[at : at + len(who)]
            for i in range(k):
                pushes[:, i] += np.bincount(g, za[i] * left[0] + zb[i] * left[1], len(pushes))
            at += len(who)
        owner = np.zeros(len(pushes), int)
        owner[group] = positions(kept, point)
        good = owner >= 0
        strayed = np.einsum("nij,nj->ni", inverse[owner[good]], pushes[good])
        noise = np.stack([np.bincount(owner[good], strayed[:, i] ** 2, len(kept)) for i in range(k)], axis=1)
        return cls(Kriging.fit(sites[kept], value[:, :_AXIS], noise[:, :_AXIS], order=1, sized=True),
                   Kriging.fit(sites[kept], value[:, _AXIS:], noise[:, _AXIS:], order=1, sized=True), kept)

    def shift(self, held: np.ndarray, batch: Batch, eta: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What effects ``held``, ``(points, coefficients)``, do to each case: along and across its wind, and as a push."""
        mine = held[batch.point]
        return (np.einsum("nk,kan->an", mine[:, :_AXIS], _axes(eta)),
                np.einsum("nka,kn->an", mine[:, _AXIS:].reshape(len(batch), -1, 2), _clock(batch, longitude)))

    def carry(self, to: Sites, index: np.ndarray) -> np.ndarray:
        """``(2 modes, points, coefficients)``."""
        at = positions(self.stations, index)
        return np.concatenate([carry(k, to, at)[0] @ k.values for k in (self.axes, self.pushes)], axis=2)


@dataclass
class Known:
    """What the stations know of direction, carried to a set of points."""

    ground: Ground
    roses: np.ndarray
    state: State
    effects: dict[str, np.ndarray] = field(default_factory=dict)

    def normal(self, batch: Batch) -> np.ndarray:
        """``(4, cases)``: the normal sine and cosine, and those of twice the angle."""
        out = np.empty((4, len(batch)), np.float32)
        for at in range(0, len(batch), 500_000):
            cut = slice(at, at + 500_000)
            held = self.roses[batch.mode[cut], batch.point[cut]]
            out[:, cut] = np.einsum("nh,nkh->kn", climate.basis(np.floor(batch.middle[cut]), "wind"), held)
        for pair in (slice(0, 2), slice(2, 4)):
            out[pair] /= np.maximum(np.hypot(*out[pair]) / 0.95, 1.0)
        return out


# The stages ---------------------------------------------------------------------------------------------------------

_TURNS = np.radians(np.arange(terrain.SECTORS) * 360 / terrain.SECTORS)


def _sectors(ground: Ground, prefix: str) -> np.ndarray:
    first = terrain.FIELDS.index(f"{prefix}_0")
    return ground.fields[:, first : first + terrain.SECTORS]


def toward(ground: Ground) -> dict[str, np.ndarray]:
    """``(2, points)`` vectors in the ground: up the slope, toward open water, and toward rougher ground."""
    column = lambda name: ground.fields[:, terrain.FIELDS.index(name)]
    compass = np.stack([np.sin(_TURNS), np.cos(_TURNS)])
    slope = np.stack([column("slope_east"), column("slope_north")]) / 20
    return {"uphill": slope / np.sqrt(1 + (slope**2).sum(0)), "to_water": np.nan_to_num(compass @ _sectors(ground, "lake").T) / 2,
            "to_rough": np.nan_to_num(compass @ _sectors(ground, "rough").T) / terrain.SECTORS}


def read_by_mode(batch: Batch) -> Batch:
    """Give each case the NBM vector its point can read, as ``learn.read_by_mode`` does for the rest, and name the outcome
    and the two bulletins as directions."""
    f = batch.frame
    for axis in "xy":
        f[f"own_{axis}"] = f[f"nbm_{axis}"]
        f[f"nbm_{axis}"] = np.where(batch.mode == AWAY, f.pop(f"far_{axis}"), f[f"nbm_{axis}"])
    for source in ("own", "nbm"):
        there = np.isfinite(f[f"{source}_wind"]) & np.isfinite(f[f"{source}_wind_sd"])
        f[f"{source}_direction"] = np.where(there, degrees(np.stack([f[f"{source}_x"], f[f"{source}_y"]])), np.nan)
    return name_outcome(batch)


def blank_nbm(batch: Batch) -> None:
    empty = np.full(len(batch), np.nan, np.float32)
    batch.frame |= {f"{source}_{name}": empty for source in ("own", "nbm") for name in ("x", "y", "wind", "wind_sd", "direction")}


def without_nbm(batch: Batch) -> Batch:
    """The same for runs that no NBM went with: its columns are there and empty."""
    blank_nbm(batch)
    return name_outcome(batch)


def name_outcome(batch: Batch) -> Batch:
    f = batch.frame
    f["y_direction"] = degrees(np.stack([f["y_x"], f["y_y"]])).astype(np.float32)
    return batch


def outcome(batch: Batch, rows) -> np.ndarray:
    return cases.from_vector(batch.frame["y_direction"][rows].astype(float))


def _gefs(f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The vector the GEFS wind comes from, its length, and that length over the deviation of each part."""
    over = -np.stack([f["u"], f["v"]]).astype(float)
    long = np.hypot(*over)
    apart = np.sqrt(np.maximum((f["speed"].astype(float) ** 2 - long**2) / 2, 0.3**2))
    return over, long, long / apart


def bent(batch: Batch, ground: Ground, over: np.ndarray) -> np.ndarray:
    """``urma.bent`` for each case."""
    return urma.bent(over, batch.middle, ground.sites.longitude[batch.point], ground.bend[batch.point])


def evidence(batch: Batch, known: Known, which: str) -> Evidence:
    """What a parent reads. ``which`` is as in ``learn.terms``: ``gefs``, ``blend``, ``nbm``, or ``bulletin``."""
    f, where = batch.frame, known.ground.sites
    normal = known.normal(batch)
    smooth = {"normal": normal[:2]}
    alone, source = which in ("nbm", "bulletin"), "own" if which == "bulletin" else "nbm"
    if not alone:
        over, long, ratio = _gefs(f)
        e = unit(over)
        smooth |= {"gefs": e, "gefs_speed": e * np.log1p(long), "gefs_sure": e * np.log1p(ratio), "gefs_turn": clockwise(e),
                   "gefs_turn_speed": clockwise(e) * np.log1p(long)}
        if known.ground.bend is not None:
            fine = bent(batch, known.ground, over)
            smooth |= {"fine": unit(fine), "fine_speed": unit(fine) * np.log1p(np.hypot(*fine)), "fine_sure": unit(fine) * np.log1p(ratio)}
    if which != "gefs":
        e, speed = unit(np.stack([f[f"{source}_x"], f[f"{source}_y"]]).astype(float)), np.log1p(np.maximum(f[f"{source}_wind"], 0))
        smooth |= {"nbm": e, "nbm_speed": e * speed, "nbm_sure": e * np.log(np.maximum(f[f"{source}_wind_sd"], 0) + 0.5),
                   "nbm_turn": clockwise(e)}
    fixed = {}
    if not alone:
        sun = cos_zenith(batch.middle, where.latitude[batch.point], where.longitude[batch.point])
        for name, held in toward(known.ground).items():
            fixed |= {name: held[:, batch.point], f"{name}_sun": held[:, batch.point] * sun}
    return Evidence(f["lead"], {k: v.astype(np.float32) for k, v in smooth.items()}, {k: v.astype(np.float32) for k, v in fixed.items()})


def has_nbm(batch: Batch, source: str = "nbm") -> np.ndarray:
    return np.isfinite(batch.frame[f"{source}_direction"])


@dataclass
class Compass:
    """Every fitted piece."""

    roses: Roses
    messenger: Messenger
    gefs: Needle
    #: These three read NBM. They are None in a model learned from the years before it was archived.
    blend: Needle | None
    nbm: Needle | None
    bulletin: Needle | None
    effects: dict[str, Effects]
    #: Stage 2 by parent and mode. What a station did itself deserves more weight than what its neighbors suggest.
    placed: dict[tuple[str, int], Needle]
    #: Trees for the cosine and the sine of the angle between stage 2 and the outcome.
    ahead: lgb.Booster | None = None
    aside: lgb.Booster | None = None
    kept: np.ndarray = field(default_factory=lambda: np.ones(len(BANDS)))
    spread: Spread | None = None
    #: The same for NBM on its own, by the parent that reads it. A rival deserves tails as good as the model's.
    nbm_spread: dict[str, Spread] = field(default_factory=dict)
    vanes: cases.Vanes | None = None
    #: What places away from airports do to the wind, beyond what an airport there would see.
    apart: Setting | None = None
    #: The last stage that earned its place, and the lead bands left to NBM.
    stage: str = "stage_4"
    nbm_bands: tuple[int, ...] = ()

    def know(self, ground: Ground, index: np.ndarray, state: State) -> Known:
        made = Known(ground, self.roses.carry(ground.sites, index), state)
        made.effects = {which: held.carry(ground.sites, index) for which, held in self.effects.items()}
        return made


def second(fitted: Compass, batch: Batch, known: Known, which: str) -> tuple[Evidence, np.ndarray]:
    """What stage 2 reads over one parent: the parent's own evidence, what the place does to it, and the latest reading's
    distance from its forecast. The push of the place comes back too."""
    first = evidence(batch, known, which)
    eta = getattr(fitted, which).predict(first)
    held = known.effects[which][batch.mode, batch.point]
    axes = np.einsum("nk,kan->an", held[:, :_AXIS], _axes(eta))
    push = np.einsum("nka,kn->an", held[:, _AXIS:].reshape(len(batch), -1, 2), _clock(batch, known.ground.sites.longitude))
    gap = np.stack([known.state.at(batch)[name] for name in GAPS])
    smooth = first.smooth | {"axes": axes.astype(np.float32), "push": push.astype(np.float32), "gap": (gap / 5).astype(np.float32),
                             "gap_near": (unit(gap) * (np.hypot(*gap) > 0)).astype(np.float32)}
    return Evidence(first.lead, smooth, first.fixed), push


def place(fitted: Compass, batch: Batch, known: Known) -> tuple[np.ndarray, np.ndarray]:
    """Stage 2 for every case, ``(2, cases)``, and the push of its place."""
    out, push = np.zeros((2, len(batch))), np.zeros((2, len(batch)))
    reach = has_nbm(batch)
    for which, rows in (("blend", np.flatnonzero(reach)), ("gefs", np.flatnonzero(~reach))):
        for at in range(0, len(rows), 500_000):
            some = rows[at : at + 500_000]
            read, push[:, some] = second(fitted, batch[some], known, which)
            for mode in (OWN, AWAY):
                mine = np.flatnonzero(batch.mode[some] == mode)
                if len(mine):
                    out[:, some[mine]] = fitted.placed[which, mode].predict(read[mine])
    return out, push


_SCALARS = ("lead", "t_sd", "rh", "speed", "speed_sd", "p", "p_sd", "cloud", "rain", "t_change", "p_change", "speed_change",
            "t_range", "nbm_wind", "nbm_wind_sd")
_GROUND = ("rise_near", "rise_far", "relief", "water_km", "water", "built_far", "trees_far")
_VECTORS = ("gefs", "fine", "nbm", "normal", "gap", "push", "uphill", "to_water", "to_rough", "p_slope", "t_slope")
FEATURES = (*_SCALARS, *_GROUND, *(f"{v}_{way}" for v in _VECTORS for way in ("ahead", "aside")), "twice_ahead", "twice_aside",
            *(f"{p}_{q}" for p in ("rough", "lake") for q in range(4)), "sure", "ratio", "away", "center_x", "center_y", "sun", "clock_cos",
            "clock_sin", "season_cos", "season_sin", "lift", "latitude", "longitude")


def features(batch: Batch, known: Known, eta: np.ndarray, push: np.ndarray) -> np.ndarray:
    """``(cases, FEATURES)`` for the trees. Every vector is read along the center of stage 2 and across it, so what the trees
    learn of a slope or a shore holds whichever way it faces."""
    f, who, ground = batch.frame, batch.point, known.ground
    where, center = ground.sites, unit(eta)
    normal, land = known.normal(batch), toward(ground)
    over, _, ratio = _gefs(f)
    vectors = {"gefs": over, "fine": over if ground.bend is None else bent(batch, ground, over), "nbm": np.stack([f["nbm_x"], f["nbm_y"]]), "normal": normal[:2], "push": push,
               "gap": np.stack([known.state.at(batch)[name] for name in GAPS]), **{k: v[:, who] for k, v in land.items()},
               "p_slope": np.stack([f["p_dx"], f["p_dy"]]), "t_slope": np.stack([f["t_dx"], f["t_dy"]])}
    clock, sun = _clock(batch, where.longitude), cos_zenith(batch.middle, where.latitude[who], where.longitude[who])
    twice = np.stack([2 * center[0] * center[1], center[1] ** 2 - center[0] ** 2])
    made = {"twice_ahead": (normal[2:] * twice).sum(0), "twice_aside": (normal[2:] * clockwise(twice)).sum(0),
            "sure": np.log1p(np.hypot(*eta)), "ratio": ratio, "away": batch.mode == AWAY, "center_x": center[0], "center_y": center[1], "sun": sun,
            "clock_cos": clock[1], "clock_sin": clock[2], "season_cos": clock[3], "season_sin": clock[4],
            "lift": where.height[who] - ground.model_height[who], "latitude": where.latitude[who], "longitude": where.longitude[who],
            **{k: ground.fields[who, terrain.FIELDS.index(k)] for k in _GROUND}}
    for name, vector in vectors.items():
        made[f"{name}_ahead"], made[f"{name}_aside"] = (vector * center).sum(0), (vector * clockwise(center)).sum(0)
    # What lies upwind, to the right, downwind, and to the left of someone who faces the wind.
    n = terrain.SECTORS
    turned = degrees(center) / (360 / n)
    for prefix in ("rough", "lake"):
        held = _sectors(ground, prefix)
        for q in range(4):
            at = turned + q * n / 4
            low = np.floor(at).astype(int)
            made[f"{prefix}_{q}"] = (1 - (at - low)) * held[who, low % n] + (at - low) * held[who, (low + 1) % n]
    out = np.empty((len(batch), len(FEATURES)), np.float32)
    for k, name in enumerate(FEATURES):
        out[:, k] = made[name] if name in made else f[name]
    return out


@dataclass(frozen=True)
class Spread:
    """Stage 4: how far outcomes stood from the center of forecasts that were about as sure, for each mode and lead band."""

    tables: dict[str, Family]

    @classmethod
    def fit(cls, sure: np.ndarray, miss: np.ndarray, lead: np.ndarray, mode: np.ndarray, forms: int = 12, least: int = 800) -> Spread:
        b, out = band(lead), {}
        far = np.degrees(np.abs(miss))
        for m in (0, 1):
            for i in range(len(BANDS)):
                rows = np.flatnonzero((mode == m) & (b == i))
                if len(rows) < 2 * least:
                    continue
                parts = np.array_split(rows[np.argsort(sure[rows], kind="stable")], min(forms, len(rows) // least))
                knots = np.array([np.median(sure[p]) for p in parts])
                below = np.stack([np.searchsorted(np.sort(far[p]), EDGES, side="right") / len(p) for p in parts])
                below[:, 0], below[:, -1] = 0.0, 1.0
                out[f"{m}_{i}"] = Family.of(np.maximum.accumulate(knots + np.arange(len(knots)) * 1e-9), below)
        return cls(out)

    def groups(self, lead: np.ndarray, mode: np.ndarray):
        """The rows of each mode and band, with the family for them."""
        group = mode.astype(int) * len(BANDS) + band(lead)
        for g in np.unique(group):
            m, i = divmod(int(g), len(BANDS))
            yield np.flatnonzero(group == g), self.tables.get(f"{m}_{i}")


def by_cosine() -> Family:
    """The von Mises family by its mean cosine, which is what the trees predict."""
    held = von_mises()
    return Family(resultant(held.knots), held.below, held.moments)


def third(fitted: Compass, x: np.ndarray, eta: np.ndarray, lead: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stage 3: the center as a unit vector, ``(2, cases)``, and the mean cosine about it."""
    share = fitted.kept[band(lead)]
    return _turn(eta, share * fitted.ahead.predict(x, raw_score=True), share * fitted.aside.predict(x, raw_score=True))


def _turn(eta: np.ndarray, ahead: np.ndarray, aside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = unit(eta)
    center = np.where((center == 0).all(0), np.array([[0.0], [1.0]]), center)
    along, across = sureness(eta) + ahead, aside
    moved = along * center + across * clockwise(center)
    return unit(moved), np.clip(np.hypot(along, across), 0.0, 0.995)


def off(center: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The angle clockwise from a center to the outcome, in radians."""
    return np.arctan2((truth * clockwise(center)).sum(0), (truth * center).sum(0))


def _evenly(lead: np.ndarray) -> np.ndarray:
    b = band(lead)
    return (1 / np.maximum(np.bincount(b, minlength=len(BANDS)), 1))[b]


def _pulled(read: Evidence, truth: np.ndarray, late: np.ndarray, prior: Needle, log=lambda *_: None) -> Needle:
    """Fit over ``prior``, with the strength of the pull toward it chosen on the last season of training."""
    weight, early, best = _evenly(read.lead), np.flatnonzero(~late), (np.inf, 1e-5)
    some = early[subset(len(early), 300_000, np.random.default_rng(1))]
    held = np.flatnonzero(late)[:: max(1, int(late.sum()) // 300_000)]
    for ridge in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        eta = fit(read[some], truth[:, some], weight[some], prior, ridge, steps=5).predict(read[held])
        ahead, r, _, _ = _bends(eta)
        best = min(best, (float(np.average(((truth[:, held] - r * ahead) ** 2).sum(0), weights=weight[held])), ridge))
    log(f"direction: ridge {best[1]:.0e}, error {best[0]:.4f}")
    return fit(read, truth, weight, prior, best[1])


def train(ground: Ground, stations: np.ndarray, past: Batch | None, recent: Batch, state: np.ndarray, tallies: dict[str, np.ndarray],
          late: np.ndarray, config: TrainConfig, log=lambda *_: None) -> tuple[Compass, Known]:
    """Fit every stage. The arguments are those of ``learn.train``, with ``state`` and ``tallies`` those of direction."""
    rng, everyone = np.random.default_rng(config.seed), np.arange(len(ground.sites))
    index = np.where(np.isin(everyone, stations), everyone, -1)
    roses = Roses.fit(ground.sites, tallies, stations)
    messenger = Messenger.fit(state, ground, stations, config.seed, GAPS)
    known = Known(ground, roses.carry(ground.sites, index), messenger.carry(state, ground.sites, index))
    log(f"direction: network carried, climate reaches {roses.once.reach:.0f} km with {roses.once.own:.2f} its own")
    good = np.flatnonzero(np.isfinite(recent.frame["y_direction"]))
    pick = lambda rows: rows[subset(len(rows), config.parent_cases // 2, rng)]
    old = None
    if past is not None:
        before = np.flatnonzero(np.isfinite(past.frame["y_direction"]))
        rows = pick(before)
        read = evidence(past[rows], known, "gefs")
        old = fit(read, outcome(past, rows), _evenly(read.lead))
    rows = pick(good)
    read = evidence(recent[rows], known, "gefs")
    gefs = _pulled(read, outcome(recent, rows), late[rows], old, log) if old else fit(read, outcome(recent, rows), _evenly(read.lead))
    made = {}
    for which, source in (("blend", "nbm"), ("nbm", "nbm"), ("bulletin", "own")):
        rows = pick(good[has_nbm(recent, source)[good]])
        if not len(rows):
            continue
        read, truth = evidence(recent[rows], known, which), outcome(recent, rows)
        made[which] = _pulled(read, truth, late[rows], gefs, log) if which == "blend" else fit(read, truth, _evenly(read.lead))
    out = Compass(roses, messenger, gefs, made.get("blend"), made.get("nbm"), made.get("bulletin"), {}, {})
    for which, source in (("nbm", "nbm"), ("bulletin", "own")):
        if which not in made:
            continue
        rows = np.flatnonzero(late & np.isfinite(recent.frame["y_direction"]) & has_nbm(recent, source))
        eta = made[which].predict(evidence(recent[rows], known, which))
        out.nbm_spread[which] = Spread.fit(sureness(eta), off(unit(eta), outcome(recent, rows)),
                                           recent.frame["lead"][rows], recent.mode[rows])
    log("direction: parents fitted")
    for which in ("gefs", "blend") if "blend" in made else ("gefs",):
        rows = good if which == "gefs" else good[has_nbm(recent)[good]]
        pieces = []
        for batch, by, keep in ((recent, getattr(out, which), rows), *(((past, old, before),) if old and which == "gefs" else ())):
            for at in range(0, len(keep), 500_000):
                some = keep[at : at + 500_000]
                part = batch[some]
                pieces.append((Batch({k: part.frame[k] for k in ("init", "lead")}, part.point, part.mode, part.run),
                               by.predict(evidence(part, known, which)), outcome(batch, some)))
        out.effects[which] = Effects.fit(pieces, ground.sites)
        known.effects[which] = out.effects[which].carry(ground.sites, index)
        held = getattr(out, which)
        start = Needle(held.smooth | {k: np.ones(SPLINES) for k in ("axes", "push")}, held.fixed)
        for mode in (OWN, AWAY):
            some = pick(rows[recent.mode[rows] == mode])
            read, _ = second(out, recent[some], known, which)
            out.placed[which, mode] = _pulled(read, outcome(recent, some), late[some], start, log)
        e = out.effects[which]
        log(f"direction: {which} effects of {len(e.stations)} stations, axes reach {e.axes.reach:.0f} km with {e.axes.own:.2f} their "
            f"own, pushes {e.pushes.reach:.0f} km with {e.pushes.own:.2f}")
    _grow(out, recent, late, known, config, log)
    return out, known


def _grow(fitted: Compass, batch: Batch, late: np.ndarray, known: Known, config: TrainConfig, log) -> None:
    """Stages 3 and 4. As in ``learn.fit_trees``, the number of trees and the spread come from the last season of training,
    forecast by trees that never saw it, and the trees are then grown again on everything."""
    rows = np.flatnonzero(np.isfinite(batch.frame["y_direction"]))
    rows = rows[subset(len(rows), config.most_cases, np.random.default_rng(config.seed + 1))]
    batch, late, truth = batch[rows], late[rows], outcome(batch, rows)
    lead = batch.frame["lead"]
    eta, push = place(fitted, batch, known)
    x = np.concatenate([features(batch[c], known, eta[:, c], push[:, c]) for c in
                        (slice(a, a + 500_000) for a in range(0, len(batch), 500_000))])
    miss, start = off(unit(eta), truth), sureness(eta)
    left = np.cos(miss) - start, np.sin(miss)
    settings = {"objective": "l2", "metric": "l2", "learning_rate": config.learning_rate, "num_leaves": config.leaves,
                "min_data_in_leaf": config.leaf_cases, "feature_fraction": 0.6, "bagging_fraction": 0.6, "bagging_freq": 1,
                "max_bin": 127, "verbose": -1, "seed": config.seed, "num_threads": config.threads, "deterministic": True,
                "force_row_wise": True, "lambda_l2": 10.0, "boost_from_average": False}
    early, held = np.flatnonzero(~late), np.flatnonzero(late)
    grown, moved = [], []
    for y in left:
        data = lgb.Dataset(x[early], y[early])
        trial = lgb.train(settings, data, config.most_trees, valid_sets=[lgb.Dataset(x[held], y[held], reference=data)],
                          callbacks=[lgb.early_stopping(config.most_trees, verbose=False)])
        count = max(trial.best_iteration, 1)
        moved.append(trial.predict(x[held], num_iteration=count))
        grown.append(lgb.train(settings, lgb.Dataset(x, y), count))
    fitted.ahead, fitted.aside = grown
    b = band(lead[held])
    # The share of the trees' correction that squared error asks to keep in each band.
    tops, bottoms = (np.bincount(b, sum(p * q for p, q in pairs), len(BANDS)) for pairs in
                     (list(zip(moved, (y[held] for y in left))), list(zip(moved, moved))))
    fitted.kept = np.clip(tops / np.maximum(bottoms, 1e-9), 0.0, 1.0)
    share = fitted.kept[b]
    center, sure = _turn(eta[:, held], share * moved[0], share * moved[1])
    fitted.spread = Spread.fit(sure, off(center, truth[:, held]), lead[held], batch.mode[held])
    log(f"direction: {grown[0].num_trees()} and {grown[1].num_trees()} trees, kept by lead {np.round(fitted.kept, 2).tolist()}")


def middle(fitted: Compass, batch: Batch, known: Known) -> tuple[np.ndarray, np.ndarray]:
    """The center of the forecast to give a caller, as unit vectors, and its mean cosine, from the last stage kept."""
    n, reach = len(batch), has_nbm(batch)
    if fitted.stage == "stage_1":
        eta = np.zeros((2, n))
        for which, rows in (("blend", np.flatnonzero(reach)), ("gefs", np.flatnonzero(~reach))):
            if len(rows):
                eta[:, rows] = getattr(fitted, which).predict(evidence(batch[rows], known, which))
    else:
        eta, push = place(fitted, batch, known)
    center, sure = unit(eta), sureness(eta)
    if fitted.stage in ("stage_3", "stage_4"):
        for at in range(0, n, 500_000):
            cut = slice(at, at + 500_000)
            center[:, cut], sure[cut] = third(fitted, features(batch[cut], known, eta[:, cut], push[:, cut]), eta[:, cut],
                                              batch.frame["lead"][cut])
    rows = np.flatnonzero(np.isin(band(batch.frame["lead"]), fitted.nbm_bands) & reach)
    if len(rows):
        eta = fitted.nbm.predict(evidence(batch[rows], known, "nbm"))
        center[:, rows], sure[rows] = unit(eta), sureness(eta)
    return center, sure


def families(fitted: Compass, lead: np.ndarray, mode: np.ndarray):
    """Rows, with the family that gives the forecast's distribution there from its mean cosine."""
    for rows, family in fitted.spread.groups(lead, mode):
        one = rows[:1]
        if band(lead[one])[0] in fitted.nbm_bands:
            ((_, family),) = fitted.nbm_spread["nbm"].groups(lead[one], mode[one])
        elif fitted.stage != "stage_4":
            family = None
        yield rows, family or by_cosine()


def answer(fitted: Compass, batch: Batch, known: Known, trait: np.ndarray | None = None, apart: np.ndarray | None = None,
           made: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The forecast to give a caller: the center in degrees, and ``(cases, EDGES)`` chances of an angle from it of at most
    each edge. With ``trait``, the ground at each point as ``local.traits`` describes it, the points that ``apart`` marks get
    the direction at the place itself. The rest get that over open ground. ``made`` is what ``middle`` gives, if it is known."""
    center, sure = middle(fitted, batch, known) if made is None else (made[0].copy(), made[1])
    below = np.empty((len(batch), len(EDGES)))
    for rows, family in families(fitted, batch.frame["lead"], batch.mode):
        below[rows] = family.cumulative(sure[rows])
    if trait is not None and fitted.apart is not None and apart.any():
        rows = np.flatnonzero(apart[batch.point])
        there, moved = set_down(fitted, batch[rows], known.ground.sites, trait, center[:, rows], sure[rows])
        center[:, rows] = there
        for some, family in near_by(fitted, batch.frame["lead"][rows]):
            below[rows[some]] = family.cumulative(moved[some])
    return degrees(center), below


def set_down(fitted: Compass, batch: Batch, sites: Sites, trait: np.ndarray, center: np.ndarray, sure: np.ndarray,
             held: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The center and the certainty after ``Setting`` has moved a forecast from open ground to the places themselves."""
    layer = fitted.apart
    held = layer.carry(sites) if held is None else held
    eta = layer.move(batch, sites.longitude, held, trait, concentration(sure) * center)
    return unit(eta), sureness(eta)


def near_by(fitted: Compass, lead: np.ndarray):
    """``families`` for places away from airports. The tails were learned one to three days ahead and serve every lead."""
    tables = fitted.apart.family.tables
    held = [tables.get(f"{AWAY}_{i}") for i in range(len(BANDS))]
    last = next((f for f in reversed(held) if f is not None), None) or by_cosine()
    b = band(lead)
    for i in np.unique(b):
        yield np.flatnonzero(b == i), held[i] or last




@dataclass(frozen=True)
class Setting:
    """What a place away from airports does to a direction read at airports, or in an analysis: how much of its certainty
    survives on such ground, where the place turns, channels, and pushes the wind, and how far outcomes stray after that."""

    center: np.ndarray
    spread: np.ndarray
    #: The certainty that survives, by traits of the ground.
    trust: Needle
    effects: Effects
    weigh: Needle
    family: Spread | None = None

    def _trusted(self, batch: Batch, eta: np.ndarray, trait: np.ndarray) -> np.ndarray:
        return self.trust.predict(_by_ground(batch, eta, np.clip((trait - self.center) / self.spread, -4, 4)))

    def carry(self, to: Sites) -> np.ndarray:
        return self.effects.carry(to, np.full(len(to), -1))[AWAY]

    def move(self, batch: Batch, longitude: np.ndarray, held: np.ndarray, trait: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """The evidence at the places of ``batch``, from ``eta``. ``held`` is ``carry`` for them."""
        out = np.empty_like(eta)
        for at in range(0, len(batch), 500_000):
            cut = slice(at, at + 500_000)
            some = batch[cut]
            first = self._trusted(some, eta[:, cut], trait)
            out[:, cut] = self.weigh.predict(_weighed(some, first, *self.effects.shift(held, some, first, longitude)))
        return out

    @classmethod
    def fit(cls, batch: Batch, eta: np.ndarray, truth: np.ndarray, sites: Sites, trait: np.ndarray, block: np.ndarray,
            log=lambda *_: None) -> Setting:
        """``block`` numbers clusters of places. Weights and tails are learned at places whose cluster was left out, because
        that is how a caller's own places are read."""
        center, spread = trait.mean(0), np.maximum(trait.std(0), 1e-6)
        count = np.bincount(batch.point, minlength=len(sites)).astype(float)
        weight = 1 / np.sqrt(np.maximum(count, 1))[batch.point]
        some = subset(len(batch), 1_500_000, np.random.default_rng(0))
        z = np.clip((trait - center) / spread, -4, 4)
        trust = fit(_by_ground(batch[some], eta[:, some], z), truth[:, some], weight[some])
        first = np.concatenate([trust.predict(_by_ground(batch[slice(a, a + 500_000)], eta[:, a : a + 500_000], z))
                                for a in range(0, len(batch), 500_000)], axis=1)
        effects = Effects.fit([(batch, first, truth)], sites, rounds=6)
        log(f"direction: {len(effects.stations)} places, axes reach {effects.axes.reach:.0f} km with {effects.axes.own:.2f} their "
            f"own, pushes {effects.pushes.reach:.0f} km with {effects.pushes.own:.2f}")
        guess, part = np.zeros((len(sites), _AXIS + _PUSH)), block % 4
        held_by = part[effects.stations]
        for f in range(4):
            rest = np.flatnonzero(held_by != f)
            without = [k.only(rest) for k in (effects.axes, effects.pushes)]
            to = np.flatnonzero(part == f)
            guess[to] = np.concatenate([k.weights(sites[to])[0] @ k.values for k in without], axis=1)
        axes, push = (np.concatenate(p, axis=1) for p in zip(*(
            effects.shift(guess, batch[slice(a, a + 500_000)], first[:, a : a + 500_000], sites.longitude)
            for a in range(0, len(batch), 500_000))))
        weigh = fit(_weighed(batch[some], first[:, some], axes[:, some], push[:, some]), truth[:, some], weight[some])
        last = weigh.predict(_weighed(batch, first, axes, push))
        family = Spread.fit(sureness(last), off(unit(last), truth), batch.frame["lead"], batch.mode)
        log("direction: weights " + ", ".join(f"{n} {v[0]:.2f}" for n, v in weigh.fixed.items()))
        return cls(center, spread, trust, effects, weigh, family)


def of_analysis(vector: np.ndarray, needle: Needle | None = None, truth: np.ndarray | None = None, weight: np.ndarray | None = None,
                ) -> tuple[Needle, np.ndarray]:
    """The evidence in an analysis's own wind, ``(2, cases)`` in mph: how sure its direction is at each speed."""
    speed = np.hypot(*vector)
    fixed = {"wind": vector, "way": unit(vector), "slow": unit(vector) * np.exp(-speed / 4)}
    read = Evidence(np.full(vector.shape[1], 24), {}, fixed)
    needle = fit(read, truth, weight) if needle is None else needle
    return needle, needle.predict(read)


def _by_ground(batch: Batch, eta: np.ndarray, z: np.ndarray) -> Evidence:
    fixed = {"all": eta} | {f"ground_{j}": (z[batch.point, j] * eta).astype(np.float32) for j in range(z.shape[1])}
    return Evidence(np.full(len(batch), 24), {}, fixed)


def _weighed(batch: Batch, eta: np.ndarray, axes: np.ndarray, push: np.ndarray) -> Evidence:
    return Evidence(np.full(len(batch), 24), {}, {"all": eta, "axes": axes, "push": push})


def forecasts(fitted: Compass, batch: Batch, known: Known) -> dict[str, dict]:
    """Every method's score, point error, and coverage for each case, for ``validate.tabulate``. All but the last are in
    degrees."""
    n, frame, lead = len(batch), batch.frame, batch.frame["lead"]
    truth = cases.from_vector(np.nan_to_num(frame["y_direction"].astype(float)))
    out: dict[str, dict] = {}

    def add(name: str, rows: np.ndarray, center: np.ndarray, sure: np.ndarray, family: Family) -> None:
        held = out.setdefault(name, {k: np.full(n, np.nan) for k in ("score", "error", "inside")})
        miss = off(center, truth[:, rows])
        held["score"][rows], held["error"][rows] = family.score(sure, miss), np.degrees(np.abs(miss))
        held["inside"][rows] = family.share(sure, miss) <= 0.8

    reach = {"nbm": has_nbm(batch), "own": has_nbm(batch, "own")}
    for at in range(0, n, 200_000):
        rows = np.arange(at, min(at + 200_000, n))
        part = batch[rows]
        normal = known.normal(part)[:2]
        add("climatology", rows, unit(normal), np.hypot(*normal), by_cosine())
        over, _, ratio = _gefs(part.frame)
        add("gefs_raw", rows, unit(over), ratio, of_normal_vector())
        first = np.zeros((2, len(rows)))
        for which, some in (("gefs", ~reach["nbm"][rows]), ("blend", reach["nbm"][rows])):
            if some.any():
                first[:, some] = getattr(fitted, which).predict(evidence(part[some], known, which))
        add("stage_1", rows, unit(first), np.hypot(*first), von_mises())
        for name, which, some in (("nbm", "bulletin", reach["own"][rows]), ("nbm_carried", "nbm", reach["nbm"][rows])):
            if some.any():
                nbm = part[some]
                eta = getattr(fitted, which).predict(evidence(nbm, known, which))
                sure = sureness(eta)
                for here, family in fitted.nbm_spread[which].groups(nbm.frame["lead"], nbm.mode):
                    add(name, rows[some][here], unit(eta[:, here]), sure[here], family or by_cosine())
        eta, push = place(fitted, part, known)
        add("stage_2", rows, unit(eta), np.hypot(*eta), von_mises())
        center, sure = third(fitted, features(part, known, eta, push), eta, lead[rows])
        add("stage_3", rows, center, sure, by_cosine())
        for some, family in fitted.spread.groups(lead[rows], part.mode):
            add("stage_4", rows[some], center[:, some], sure[some], family or by_cosine())
    return out

