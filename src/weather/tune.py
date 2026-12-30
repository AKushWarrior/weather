"""Fitting the local layer to one caller's points and to the features the caller gives for them.

The surface in ``local`` is fitted once, to the whole country. Around a caller's points two things can differ. The
ground can act more strongly there than it does on average, as height does on a coast with a marine layer. And the
caller can know a trait that no map holds. Both are fitted here as changes to the national surface, on the training
places nearest the points, and both are judged on small blocks of those places left out in turn. A change is made only
where its gain is larger than chance would give, so on that test a caller never does worse than with the national surface.

A feature can be learned from without a single reading at the caller's points, in two ways. One given as a function of
latitude and longitude is read at every training place. One given as a table is lent to the training places within a
few kilometers of each location. That works for a trait of the area, such as a land use or a district. It does not for a
trait of the site alone, such as the height of a sensor, which takes ``observations``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.linalg import cho_factor, cho_solve

from . import features, local
from .place import Sites

#: Training places read around the points, and how near a location a place must be to take its features, in km.
_AROUND, _LENT = 1500, 5.0
#: Places that must take a feature before it is tried.
_LEAST = 30
#: Blocks of places are left out in five parts. A block is what lies near one location, or a square of this many degrees.
_FOLDS, _SQUARE = 5, 0.25
#: How many standard errors a change has to gain by. It is the best of a dozen tried.
_SURE = 1.64
#: What is tried for the variance of a regional slope, as a multiple of the national one, and of a feature's effect.
_SLOPES = (0.0, 0.1, 0.5)
_EFFECTS = (0.0, 0.003, 0.03, 0.3)
_NAMES = {"t": "temperature", "wind": "wind_speed"}


@dataclass(frozen=True)
class Taught:
    """What every training place taught, which is all a new fit needs."""

    sites: Sites
    trait: np.ndarray
    network: np.ndarray
    lessons: dict[str, local.Lessons]


@dataclass(frozen=True)
class Tuned:
    """The local layer's coefficients at the caller's points, and what was found on the way."""

    coefficients: dict[str, np.ndarray]
    #: One row for each variable, feature, and level: the change it makes to an average forecast, in °F or percent.
    effects: pl.DataFrame
    #: One row for each variable: the error at places left out with the national surface, and with what was chosen.
    checks: pl.DataFrame
    notes: list[str]


def _nearest(points: Sites, to: Sites) -> tuple[np.ndarray, np.ndarray]:
    """The location nearest to each training place, and whether it is near enough to lend the place its features."""
    nearest, away = np.empty(len(to), int), np.empty(len(to))
    for at in range(0, len(to), 2000):
        d = to[np.arange(at, min(at + 2000, len(to)))].distance(points)
        nearest[at : at + 2000], away[at : at + 2000] = d.argmin(1), d.min(1)
    return nearest, away <= _LENT


def _around(points: Sites, places: Sites, most: int) -> np.ndarray:
    """The places nearest the points, taken in turn from each point's own list."""
    rank = np.full(len(places), len(places))
    for at in range(0, len(points), 500):
        away = points[np.arange(at, min(at + 500, len(points)))].distance(places)
        near = np.argpartition(away, min(most, len(places)) - 1, axis=1)[:, :most]
        order = np.take_along_axis(near, np.argsort(np.take_along_axis(away, near, 1), axis=1), 1)
        for k in range(order.shape[1]):
            rank[order[:, k]] = np.minimum(rank[order[:, k]], k)
    return np.sort(np.argsort(rank, kind="stable")[:most])


class _Region:
    """One coefficient on the places around the points, ready to be solved for any strengths of the changes."""

    def __init__(self, shares: local.Shares, near: Sites, x: np.ndarray, f: np.ndarray, kind: np.ndarray, left: np.ndarray,
                 noise: np.ndarray, to: Sites, x_to: np.ndarray, f_to: np.ndarray):
        s = self.shares = shares
        cross = lambda a: np.exp(-a.distance(near) / s.reach - np.abs(a.height[:, None] - near.height[None]) / s.climb)
        kernel = s.shared * cross(near)
        kernel[np.diag_indices_from(kernel)] += np.array(s.alone)[kind] + noise / s.size**2 + 1e-6
        design = np.concatenate([np.ones((len(near), 1)), x, f], axis=1)
        solved = cho_solve(cho_factor(kernel, lower=True, overwrite_a=True, check_finite=False),
                           np.column_stack([design, left / s.size]), check_finite=False)
        self.inner, self.lean = design.T @ solved[:, :-1], design.T @ solved[:, -1]
        carry = s.shared * cross(to)
        self.plain, self.taken = carry @ solved[:, -1], carry @ solved[:, :-1]
        self.reads, self.sizes = np.concatenate([np.ones((len(to), 1)), x_to, f_to], axis=1), (x.shape[1], f.shape[1])

    def at(self, slope: float, effect: float) -> tuple[np.ndarray, np.ndarray]:
        """What to add to the national regression at each point, and the effect of each feature column."""
        some = [np.zeros(1, bool), np.full(self.sizes[0], slope > 0), np.full(self.sizes[1], effect > 0)]
        use = np.flatnonzero(np.concatenate(some))
        beta = np.zeros(len(self.lean))
        if len(use):
            use = np.concatenate([[0], use])
            pulls = np.concatenate([[1 / 0.03], np.full(self.sizes[0], 1 / max(slope * self.shares.slope, 1e-9)),
                                    np.full(self.sizes[1], 1 / max(effect, 1e-9))])[use]
            beta[use] = np.linalg.solve(self.inner[np.ix_(use, use)] + np.diag(pulls), self.lean[use])
        return (self.plain + (self.reads - self.taken) @ beta) * self.shares.size, beta[1 + self.sizes[0] :] * self.shares.size


def tune(layers: dict[str, local.Local], taught: Taught, points: Sites, trait: np.ndarray, given=None) -> Tuned:
    """``trait`` describes ``points`` as ``taught.trait`` does the training places. ``given`` is a table of features, or a
    function that takes arrays of latitude and longitude and returns one."""
    notes, names = [], []
    nearest, holds = _nearest(points, taught.sites)
    square = np.floor(taught.sites.latitude / _SQUARE) * 10_000 + np.floor(taught.sites.longitude / _SQUARE)
    blocks = np.where(holds, nearest, square)
    here, there = np.zeros((len(points), 0)), np.zeros((len(taught.sites), 0))
    if given is not None:
        if isinstance(given, Callable):
            near = _around(points, taught.sites, 4 * _AROUND)
            holds = np.zeros(len(taught.sites), bool)
            holds[near] = True
            ours = features.table(given(points.latitude, points.longitude))
            theirs = features.table(given(taught.sites.latitude[near], taught.sites.longitude[near]))
            encoder = features.Encoder.of(pl.concat([theirs, ours.select(theirs.columns)], how="vertical_relaxed"))
            there = np.zeros((len(taught.sites), len(encoder.names)))
            there[near] = encoder.matrix(theirs)
        else:
            ours = features.table(given)
            encoder = features.Encoder.of(ours)
            there = np.where(holds[:, None], encoder.matrix(ours)[nearest], 0.0)
        here, names = encoder.matrix(ours), encoder.names
        notes += [f"The feature {name!r} was not used, because {why}." for name, why in encoder.dropped.items()]
    out, effects, checks = {}, [], []
    for variable, layer in layers.items():
        lessons, surface = taught.lessons[variable], layer.surface
        base = surface.at(points, trait)
        kept = lessons.kept
        pick = _around(points, taught.sites[kept], _AROUND)
        at = kept[pick]
        near, noise = taught.sites[at], lessons.noise[pick]
        kind = local.kind_of(taught.network[at])
        x = local.columns(taught.trait[at], surface.center, surface.spread, taught.network[at] == local.AT_AIRPORTS)
        x_to = local.columns(trait, surface.center, surface.spread)
        left = lessons.value[pick] - x @ surface.slope - surface.habits(taught.network[at])
        f = there[at]
        tried = f.shape[1] > 0 and int(holds[at].sum()) >= _LEAST
        if f.shape[1] and not tried:
            notes.append(f"{_NAMES[variable]}: only {int(holds[at].sum())} training places lie within {_LENT:.0f} km of a "
                         f"location, fewer than the {_LEAST} it takes to learn from the features without observations.")
        _, block = np.unique(blocks[at], return_inverse=True)
        fold = np.random.default_rng(0).permutation(block.max() + 1)[block] % _FOLDS
        options = [(s, e) for s in _SLOPES for e in (_EFFECTS if tried else (0.0,))]
        miss = np.zeros((len(options), len(at)))
        for part in range(_FOLDS):
            test, rest = np.flatnonzero(fold == part), np.flatnonzero(fold != part)
            if len(test) == 0 or len(rest) < 50:
                continue
            made = [_Region(s, near[rest], x[rest, 2:], f[rest], kind[rest], left[rest, k], noise[rest, k], near[test], x[test, 2:],
                            f[test]) for k, s in enumerate(surface.shares)]
            for o, option in enumerate(options):
                off = left[test] - np.stack([m.at(*option)[0] for m in made], axis=1)
                miss[o, test] = np.einsum("ni,ij,nj->n", off, lessons.square, off)
        # A place whose own record is noisy says less about which option is better.
        weight = 1 / (noise @ np.diag(lessons.square) + np.median(miss[0]))
        by_block = np.stack([np.bincount(block, weight * m) for m in miss]) / weight.sum()
        gain = by_block - by_block[0]
        sure = gain.sum(1) + _SURE * gain.std(1) * np.sqrt(gain.shape[1])
        best = int(np.argmin(np.where(sure < 0, gain.sum(1), 0.0)))
        checks.append({"variable": _NAMES[variable], "places": len(at), "blocks": int(block.max()) + 1,
                       "national": float(np.sqrt(by_block[0].sum())), "chosen": float(np.sqrt(by_block[best].sum())),
                       "regional": options[best][0], "features": options[best][1]})
        out[variable] = base
        if best:
            whole = [_Region(s, near, x[:, 2:], f, kind, left[:, k], noise[:, k], points, x_to[:, 2:], here)
                     for k, s in enumerate(surface.shares)]
            held = [m.at(*options[best]) for m in whole]
            out[variable] = base + np.stack([h[0] - m.at(0.0, 0.0)[0] for h, m in zip(held, whole)], axis=1)
            if options[best][1]:
                felt = held[0][1] * (100 if variable == "wind" else 1)
                effects += [{"variable": _NAMES[variable], "learned_from": "training places", "feature": name, "level": level,
                             "effect": float(e)} for (name, level), e in zip(names, felt)]
        if tried and not options[best][1]:
            notes.append(f"{_NAMES[variable]}: the features did not help at training places left out, so they have zero weight.")
    return Tuned(out, pl.DataFrame(effects), pl.DataFrame(checks), notes)
