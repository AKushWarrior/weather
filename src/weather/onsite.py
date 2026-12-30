"""Learning how a caller's site differs from the stations around it, from readings taken there.

The model already forecasts the weather an ordinary station would have at the site. What is left is the site itself: a
sheltered courtyard, a sensor on a mast. That difference shows up in past readings without any forecast, as the site's
reading minus what the stations around it say for the same hour, so it can be learned from any years with readings.

Traits of the sites (``given``) enter as a ridge regression on those differences. Its strength is chosen by leaving
out one location at a time, and a trait that does not help at locations left out ends with a weight of zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import cases, features, learn, local, stations
from .place import Kriging, Sites

#: Stations read around each site.
_NEAR = 12
_LEAST_HOURS = 24


@dataclass
class Correction:
    """What to add to the temperature and multiply the wind by, at each location."""

    shift: np.ndarray
    ratio: np.ndarray
    notes: list[str] = field(default_factory=list)

    @classmethod
    def none(cls, n: int) -> Correction:
        return cls(np.zeros(n), np.ones(n))


def tidy(observations) -> pl.DataFrame:
    """The caller's readings as a table of ``location``, ``time``, ``variable``, and ``value``."""
    if not isinstance(observations, pl.DataFrame):
        observations = pl.DataFrame(observations, schema=["location", "time", "variable", "value"], orient="row")
    lacking = {"location", "time", "variable", "value"} - set(observations.columns)
    if lacking:
        raise ValueError(f"observations lacks the columns {sorted(lacking)}")
    unknown = set(observations["variable"].unique()) - {"temperature", "wind_speed"}
    if unknown:
        raise ValueError(f"observations holds {sorted(unknown)}. The variables it can hold are 'temperature' (degrees "
                         "Fahrenheit) and 'wind_speed' (mph).")
    return observations.with_columns(pl.col("time").cast(pl.Datetime("us")), pl.col("value").cast(pl.Float64)).filter(
        pl.col("value").is_finite())


def _expected(site: Sites, nearby: np.ndarray, table: pl.DataFrame, kernel: Kriging, hours: np.ndarray, k: int,
              ) -> np.ndarray:
    """What the stations around one site say its reading would be, at hours since 1970."""
    out = np.full(len(hours), np.nan)
    years = (np.asarray(hours).astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970).tolist()
    around = Sites.of(table)[nearby]
    for year in sorted(set(years)):
        rows = np.flatnonzero(np.array(years) == year)
        held = stations.read_year([table["id"][int(i)] for i in nearby], year).astype(float)
        held[held == stations.MISSING] = np.nan
        block = held[hours[rows] - cases.hours_since(datetime(year, 1, 1)), k] / stations.SCALE
        block = block * 1.8 + 32 if k == 0 else block * cases.MPH
        # A height difference shifts temperature by the standard 6.5 degrees Celsius a kilometer.
        lapse = (around.height - site.height[0]) * 0.0065 * 1.8 if k == 0 else np.zeros(len(nearby))
        shared = kernel._shared(site, around, kernel.reach, kernel.climb)[0]
        weight = np.where(np.isfinite(block), shared, 0)
        total = weight.sum(1)
        said = np.nansum(weight * (np.nan_to_num(block) + lapse), 1) / np.maximum(total, 1e-9)
        out[rows] = np.where(total > 1e-3, said, np.nan)
    return out


def _by_ridge(x: np.ndarray, y: np.ndarray, weight: np.ndarray, strength: float) -> np.ndarray:
    gram = x.T @ (weight[:, None] * x) + strength * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ (weight * y))


def _spread_out(difference: np.ndarray, noise: np.ndarray, known: np.ndarray, traits: np.ndarray) -> tuple:
    """The difference at every location, from those with readings: ``(values, effects or None, share explained)``."""
    n = len(known)
    x = traits - traits[known].mean(0)
    d, v = difference[known], noise[known]
    between = max(float(np.var(d, ddof=1) - v.mean()), 0.0) if len(d) > 1 else float(d[0] ** 2 / 2) if len(d) else 0.0
    weight = 1 / (between + v)
    best, miss = None, float(np.average(d**2, weights=weight)) if len(d) else 0.0
    # The mean over sites is itself a guess to be tested: a site left out may be better served by no change at all.
    for strength in [np.inf, *(10.0 ** np.arange(3, -3, -0.5))]:
        guess = np.empty(len(d))
        for i in range(len(d)):
            rest = np.arange(len(d)) != i
            if not rest.any():
                return np.where(known, difference * between / np.maximum(between + noise, 1e-12), 0.0), None, 0.0
            mean = np.average(d[rest], weights=weight[rest])
            beta = _by_ridge(x[known][rest], d[rest] - mean, weight[rest], strength) if np.isfinite(strength) else 0.0
            guess[i] = mean + (x[known][i] @ beta if np.isfinite(strength) else 0.0)
        found = float(np.average((d - guess) ** 2, weights=weight))
        if found < miss:
            best, miss = strength, found
    base, effects = np.zeros(n), None
    if best is not None:
        mean = np.average(d, weights=weight)
        base = np.full(n, mean)
        if np.isfinite(best):
            effects = _by_ridge(x[known], d - mean, weight, best)
            base += x @ effects
    # A site with readings of its own moves from the shared guess toward them, by how much they can be trusted.
    left = max(miss - float(v.mean()), 1e-6) if len(d) else 0.0
    own = np.where(known, left / (left + noise), 0.0)
    explained = 1 - miss / max(float(np.average(d**2, weights=weight)), 1e-12) if len(d) else 0.0
    return base + own * (np.where(known, difference, 0.0) - base), effects, explained


def _set_apart(said: np.ndarray, wind: np.ndarray, hours: np.ndarray, site: Sites, coefficients: np.ndarray, k: int,
               ) -> np.ndarray:
    """What the forecast already knows of how the site differs from its stations, added to what they say."""
    # The stations' own wind stands in for the forecast's, which tells calm hours from windy ones.
    calm = np.where(np.isfinite(wind), wind, np.nanmean(wind) if np.isfinite(wind).any() else 7.0)
    zero = np.zeros(len(hours), int)
    by = local.difference(learn.Batch({"init": hours, "lead": zero - 1.5, "speed": calm}, zero, zero, zero), site.longitude,
                          coefficients)
    return said + by if k == 0 else said * np.clip(1 + by, 0.25, 3.0)


def fit(points: pl.DataFrame, given: pl.DataFrame | None, observations, table: pl.DataFrame,
        kernels: dict[str, Kriging], apart: dict[str, np.ndarray] | None = None) -> tuple[Correction, pl.DataFrame]:
    """The correction, and the effect of each feature in it. ``given`` is ``features.table`` of the caller's features,
    ``kernels`` are the ones that carry a reading's error from station to station, by ``gap_t`` and ``gap_wind``, and
    ``apart`` is the local layer's coefficients at the points."""
    n = len(points)
    encoder = None if given is None else features.Encoder.of(given)
    traits, found = np.zeros((n, 0)) if encoder is None else encoder.matrix(given), []
    readings = tidy(observations)
    if not readings["location"].is_between(0, n - 1).all():
        raise ValueError(f"observations names a location outside 0 to {n - 1}")
    out = Correction.none(n)
    sites, held = Sites.of(points), Sites.of(table)
    good = np.flatnonzero(cases.usable(table))
    away = sites.distance(held[good])
    for k, (variable, kernel) in enumerate((("temperature", "gap_t"), ("wind_speed", "gap_wind"))):
        part = readings.filter(pl.col("variable") == variable)
        difference, noise, known = np.zeros(n), np.full(n, np.inf), np.zeros(n, dtype=bool)
        for i in part["location"].unique().sort().to_list():
            mine = part.filter(pl.col("location") == i)
            near = good[np.argsort(away[i])[:_NEAR]]
            hours = ((mine["time"] - cases.EPOCH) / timedelta(hours=1)).to_numpy()
            hours = np.rint(hours).astype(int)
            said = _expected(sites[np.array([i])], near, table, kernels[kernel], hours, k)
            if apart:
                wind = said if k == 1 else _expected(sites[np.array([i])], near, table, kernels["gap_wind"], hours, 1)
                name = "t" if k == 0 else "wind"
                said = _set_apart(said, wind, hours, sites[np.array([i])], apart[name][i : i + 1], k)
            seen = mine["value"].to_numpy()
            both = np.isfinite(said)
            if both.sum() < _LEAST_HOURS:
                out.notes.append(f"Location {i} has {int(both.sum())} hours of {variable} that a station nearby also "
                                 f"reported, fewer than {_LEAST_HOURS}, so they were not used.")
                continue
            day = hours[both] // 24
            _, group = np.unique(day, return_inverse=True)
            count = np.bincount(group)
            if variable == "temperature":
                daily = np.bincount(group, seen[both] - said[both]) / count
                difference[i], noise[i] = daily.mean(), daily.var(ddof=1) / len(daily) if len(daily) > 1 else np.inf
            else:
                ours, theirs = np.bincount(group, seen[both]), np.bincount(group, said[both])
                ratio = max(ours.sum() / max(theirs.sum(), 1e-6), 0.05)
                miss = (ours - ratio * theirs) / theirs.mean()
                difference[i], noise[i] = np.log(ratio), (miss / ratio).var() / len(miss) if len(miss) > 1 else np.inf
            known[i] = np.isfinite(noise[i])
        if not known.any():
            continue
        values, effects, explained = _spread_out(difference, noise, known, traits)
        if variable == "temperature":
            out.shift = values
        else:
            out.ratio = np.exp(values)
        said = f"{variable}: corrected from readings at {int(known.sum())} locations."
        if traits.shape[1]:
            if effects is None:
                said += " The features did not help at locations left out, so they have zero weight."
            else:
                felt = effects if variable == "temperature" else 100 * (np.exp(effects) - 1)
                found += [{"variable": variable, "learned_from": "observations", "feature": name, "level": level,
                           "effect": float(e)} for (name, level), e in zip(encoder.names, felt)]
        if known.sum() > 1:
            said += f" At locations left out, the shared part explains {100 * max(explained, 0):.0f} percent."
        out.notes.append(said)
    return out, pl.DataFrame(found)
