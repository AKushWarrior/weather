"""Training cases: one row for each station, forecast run, and window.

A row holds what a caller would have had when the run was issued, and what then happened. The full grid of stations,
runs, and leads is near 800 million rows and mostly repeats itself, because neighboring stations and hours share the
same weather. So each station and run gives one window from each lead band, at a random hour.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import climate, drift, files, gefs, stations, store, windows
from .place import Kriging, Sites, settle

EPOCH = datetime(1970, 1, 1)
SEASON_START = 7  # A season runs from July 1, which keeps each winter whole.
#: Hours from the start of the run to the start of the window: the first and last of each lead band.
BANDS = ((7, 23), (24, 71), (72, 167), (168, 263), (264, 381))
BAND_NAMES = ("6-24 h", "24-72 h", "72-168 h", "168-264 h", "264-384 h")
MPH = 2.23693629

FORECAST = ("t", "t_sd", "t_dx", "t_dy", "rh", "u", "v", "speed", "speed_sd", "p", "p_sd", "p_dx", "p_dy", "cloud",
            "rain", "rain_sd", "t_change", "p_change", "speed_change", "t_range")
BLEND = ("nbm_t", "nbm_t_sd", "nbm_wind", "nbm_wind_sd", "nbm_hazard")
#: The same as read at a point with no bulletin of its own: carried from the bulletins of the stations around it.
FAR = tuple(name.replace("nbm", "far") for name in BLEND)
#: What was known at each station at the issue time: how far the last reading stood from the forecast.
STATE = ("gap_t", "gap_wind")
#: A reading of no wind stands for any speed below 2.5 knots, in mph.
CALM = 2.9
#: Rain of at least 0.01 inch. Totals are kept to 0.1 mm, where 0.01 inch rounds to 0.2 or 0.3.
WET = 0.2
_IN_US_UNITS = {"t": 1.8, "t_sd": 1.8, "t_dx": 1.8, "t_dy": 1.8, "u": MPH, "v": MPH, "speed": MPH, "speed_sd": MPH}


#: A station this far from the ground, in meters, is on a platform or a tower, or its coordinates are wrong.
OFF_THE_GROUND = 50.0


def usable(table: pl.DataFrame) -> np.ndarray:
    """Which stations measure the weather near the ground where they are said to be."""
    return ((table["elevation"] - table["ground_height"]).abs() <= OFF_THE_GROUND).to_numpy()


def hours_since(when: datetime) -> int:
    return int((when - EPOCH) / timedelta(hours=1))


def season(hours: np.ndarray) -> np.ndarray:
    """The year in which the season of each time (hours since 1970) began."""
    stamps = np.asarray(hours).astype("datetime64[h]")
    year = stamps.astype("datetime64[Y]").astype(int) + 1970
    month = stamps.astype("datetime64[M]").astype(int) % 12 + 1
    return np.where(month >= SEASON_START, year, year - 1)


def to_us(values: np.ndarray) -> np.ndarray:
    """Forecast channels in degrees Fahrenheit and mph, along axis 1. Differences and spreads take no offset."""
    out = values.copy()
    for name, factor in _IN_US_UNITS.items():
        out[:, gefs.NAMES.index(name)] *= factor
    out[:, gefs.NAMES.index("t")] += 32
    return out


def weigh(weights: np.ndarray, block: np.ndarray) -> np.ndarray:
    """``weights @ block``, missing only where a row gives weight to something missing. A plain product would spread
    one missing step to every window."""
    gone = ~np.isfinite(block)
    if not gone.any():
        return weights @ block
    out = weights @ np.where(gone, 0.0, block)
    out[((np.abs(weights) > 1e-9).astype(np.float32) @ gone.astype(np.float32)) > 0] = np.nan
    return out


def forecast_windows(steps: np.ndarray, first: int, last: int, width: int) -> np.ndarray:
    """``(leads, FORECAST, points)`` for windows that start ``first`` to ``last`` hours into one run.

    ``steps`` is ``(gefs.STEPS, gefs.NAMES, points)`` in US units.
    """
    line, bucket = windows.forecast_weights(first, last, width)
    n, channels, points = steps.shape
    flat = steps.reshape(n, -1)

    values = weigh(line, flat).reshape(-1, channels, points)
    rain = [gefs.NAMES.index(c) for c in ("rain", "rain_sd", "cloud")]
    r, r_sd, cloud = (steps[:, c] for c in rain)
    values[:, rain[0]] = weigh(bucket, r)
    # The deviation belongs to 6 hours and cloud is a mean, so both are averaged rather than summed.
    share = bucket / bucket.sum(1, keepdims=True)
    values[:, rain[1]] = weigh(share, r_sd)
    values[:, rain[2]] = weigh(share, cloud)
    middle = np.clip(np.arange(first, last + 1) + width / 2, gefs.STEPS[0] + 3, gefs.STEPS[-1] - 3)
    after, before = windows.line_weights(gefs.STEPS, middle + 2.99, 0.01), windows.line_weights(gefs.STEPS, middle - 3, 0.01)
    changes = [weigh(after - before, steps[:, gefs.NAMES.index(c)]) for c in ("t", "p", "speed")]
    # The day's range: the difference between the highest and lowest step within 12 hours of the window.
    near = np.abs(gefs.STEPS[None] - middle[:, None]) <= 12
    t = steps[:, 0]
    high = np.stack([np.fmax.reduce(t[k], axis=0) - np.fmin.reduce(t[k], axis=0) for k in near])
    return np.concatenate([values, *[c[:, None] for c in changes], high[:, None]], axis=1).astype(np.float32)


def blend_windows(hours: np.ndarray, blend: np.ndarray, steps: np.ndarray, forecast: np.ndarray, first: int, last: int,
                  width: int) -> np.ndarray:
    """``(leads, BLEND, points)`` from one NBM run, with ``hours`` counted from the start of the GEFS run.

    The bulletins are 12 hours apart after day 3, which would lose the daily cycle. What is interpolated is the
    difference between NBM and GEFS, and GEFS supplies the hours between.
    """
    points = steps.shape[2]
    out = np.full((last - first + 1, len(BLEND), points), np.nan, dtype=np.float32)
    keep = (hours >= gefs.STEPS[0]) & (hours <= gefs.STEPS[-1])
    hours, blend = hours[keep], blend[keep]
    if len(hours) < 2:
        return out
    # The first bulletin time is 9 hours into the run. The windows just before it take the same difference.
    knots = np.concatenate([[first], hours]) if hours[0] > first else hours
    line = windows.line_weights(knots, np.arange(first, last + 1), width)
    at_hours = windows.line_weights(gefs.STEPS, np.minimum(hours, gefs.STEPS[-1] - 0.01), 0.01)
    pad = lambda x: np.concatenate([x[:1], x]) if len(knots) > len(hours) else x
    for k, (field, channel) in enumerate((("t", "t"), ("t_sd", None), ("wind", "speed"), ("wind_sd", None))):
        value = blend[:, ("t", "t_sd", "wind", "wind_sd").index(field)]
        if channel is None:
            out[:, k] = line @ pad(value)
        else:
            c = gefs.NAMES.index(channel)
            out[:, k] = line @ pad(value - weigh(at_hours, steps[:, c])) + forecast[:, FORECAST.index(channel)]
    # The chance of rain over 6 or 12 hours becomes a rate an hour, which reads the same for either length.
    pop, length = blend[:, 4], blend[:, 5]
    rate = -np.log(1 - np.clip(pop, 0.5, 99.5) / 100) / length
    has = np.isfinite(pop).any(1)
    if has.any():
        middle = np.arange(first, last + 1) + width / 2
        which = np.searchsorted(hours[has], middle)
        good = which < has.sum()
        out[good, 4] = np.log(rate[has][which[good]])
        # A 12-hour period can end long after a gap in the bulletins. Leave a window empty when its period starts late.
        begins = hours[has][which[good]][:, None] - np.nan_to_num(length[has][which[good]], nan=6)
        out[good, 4] = np.where(begins > middle[good][:, None] + 6, np.nan, out[good, 4])
    return out


def _above(forecast: np.ndarray) -> np.ndarray:
    """The part of ``blend_windows`` that GEFS supplies at any point: its temperature and its wind."""
    out = np.zeros((forecast.shape[0], len(BLEND), forecast.shape[2]), dtype=np.float32)
    out[:, 0], out[:, 2] = forecast[:, FORECAST.index("t")], forecast[:, FORECAST.index("speed")]
    return out


@dataclass(frozen=True)
class Bulletins:
    """The kernels that carry NBM from the stations that have a bulletin to points that have none.

    What is carried is NBM minus GEFS, because GEFS is known everywhere. One regression inside each kernel learns how
    that difference changes with the height above the model's ground, so no lapse rate is assumed.
    """

    kriging: tuple[Kriging, ...]  # one for each of BLEND
    stations: np.ndarray

    @classmethod
    def fit(cls, table: pl.DataFrame, samples: list[tuple[np.ndarray, np.ndarray]], seed: int = 0) -> Bulletins:
        """``samples`` holds ``(blend, forecast)`` windows from several runs. No observation is involved."""
        held = np.flatnonzero(usable(table))
        rng = np.random.default_rng(seed)
        drawn = []
        for blend, forecast in samples:
            left = (blend - _above(forecast))[:, :, held]
            drawn.append(left[rng.choice(len(left), 4, replace=False)])
        values = np.concatenate(drawn)  # draws, BLEND, stations
        sites, kriging = Sites.of(table)[held], []
        for k in range(len(BLEND)):
            block = values[:, k][np.isfinite(values[:, k]).mean(1) > 0.8]
            whole = np.isfinite(block).all(0)
            fitted = Kriging.fit(sites[whole], block[:, whole].T, order=1, most=700)
            blank = np.zeros((len(held), 1))
            kriging.append(replace(fitted, sites=sites, noise=np.zeros(len(held)), values=blank))
        return cls(tuple(kriging), held)

    def hidden(self) -> list[np.ndarray]:
        return [k.leave_one_out()[0] for k in self.kriging]

    def carry(self, blend: np.ndarray, forecast: np.ndarray, hidden: list[np.ndarray],
              to: tuple[list[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        """NBM at each station as its neighbors alone would give it. With ``to``, the weights for other points and
        the GEFS windows there, NBM at those points."""
        left = (blend - _above(forecast))[:, :, self.stations]
        there = forecast if to is None else to[1]
        out = np.full((len(blend), len(BLEND), there.shape[2]), np.nan, dtype=np.float32)
        for k, away in enumerate(hidden):
            known = np.isfinite(left[:, k]).mean(1) > 0.2
            if not known.any():
                continue
            values = settle(away, left[known, k].T)
            if to is None:
                out[np.ix_(known, [k], self.stations)] = (away @ values).T[:, None]
            else:
                out[known, k] = (to[0][k] @ values).T
        out += _above(there)
        # Some of the weights are negative, so a carried spread or wind can come out below what is possible.
        for name, least in (("nbm_t_sd", 0.5), ("nbm_wind_sd", 0.5), ("nbm_wind", 0.0)):
            out[:, BLEND.index(name)] = np.maximum(out[:, BLEND.index(name)], least)
        return out


def fit_bulletins(root: str | Path, runs: int = 24, width: int = 3) -> str:
    """Fit ``Bulletins`` on runs spread over the operational years and keep it beside the cases."""
    root = Path(root)
    have = [i for i in store.operational_inits() if store.path_of(root, "nbm", i).exists()]
    first, last = BANDS[0][0], BANDS[-1][1]
    samples = []
    for init in have[:: max(1, len(have) // runs)]:
        steps = read_steps(root, "operational", init)
        if steps is not None:
            forecast = forecast_windows(steps, first, last, width)[:200]
            samples.append((read_blend(root, init, steps, first, last, width)[:200], forecast))
    made = Bulletins.fit(pl.read_parquet(root / "stations.parquet"), samples)
    files.save(root / "cases" / "bulletins.npz", made)
    return "; ".join(f"{n}: reach {k.reach:.0f} km, climb {k.climb:.0f} m, own {k.own:.2f}"
                     for n, k in zip(BLEND, made.kriging))


def read_bulletins(root: str | Path, table: pl.DataFrame) -> Bulletins:
    """``Bulletins`` as positions in ``table``, which may hold only some of the stations of the store."""
    held = files.load(Path(root) / "cases" / "bulletins.npz")
    every = pl.read_parquet(Path(root) / "stations.parquet")["id"].to_list()
    place = {name: i for i, name in enumerate(table["id"].to_list())}
    return replace(held, stations=np.array([place[every[int(i)]] for i in held.stations]))


def _bulletins(root: str | Path, init: datetime) -> tuple[np.ndarray, np.ndarray] | None:
    """The NBM run stored beside a GEFS run: hours since the GEFS run began, and ``(hours, nbm.FIELDS, stations)``."""
    path = store.path_of(root, "nbm", init)
    if not path.exists():
        return None
    with np.load(path) as held:
        hours, stored = held["hours"], held["values"].astype(np.float32)
    stored[stored == gefs.MISSING] = np.nan
    return hours, stored / 100


def read_blend(root: str | Path, init: datetime, steps: np.ndarray, first: int, last: int, width: int) -> np.ndarray:
    """``blend_windows`` for one run of the store, or all missing where there is no NBM."""
    held = _bulletins(root, init)
    if held is None:
        return np.full((last - first + 1, len(BLEND), steps.shape[2]), np.nan, dtype=np.float32)
    return blend_windows(*held, steps, forecast_windows(steps, first, last, width), first, last, width)


def build_contrasts(root: str | Path, year: int) -> str:
    """Write how NBM stood against GEFS in each run of one year, which is what ``drift`` reads. No reading is involved."""
    root = Path(root)
    table = pl.read_parquet(root / "stations.parquet")
    keep = usable(table)
    longitude = table["longitude"].to_numpy()[keep]
    inits = [i for i in store.operational_inits() if i.year == year]

    def one(init: datetime) -> np.ndarray:
        steps, held = read_steps(root, "operational", init), _bulletins(root, init)
        if steps is None or held is None:
            return np.full((drift.SPANS, len(drift.TIMES), len(drift.READS)), np.nan)
        return drift.contrast(init, held[0], held[1][:, :, keep], steps[:, :, keep], longitude)

    with ThreadPoolExecutor(4) as pool:
        seen = list(pool.map(one, inits))
    np.savez(root / "cases" / f"operational_{year}_contrasts.npz", init=np.array([hours_since(i) for i in inits]),
             seen=np.array(seen))
    return f"contrasts {year}: {int(np.isfinite(np.array(seen)[:, :, [0, 2]]).all((1, 2, 3)).sum())} of {len(inits)} runs"


class Observations:
    """Hourly readings by hour since 1970, across year files."""

    def __init__(self, root: str | Path, years: list[int]):
        parts = []
        for year in years:
            path = Path(root) / "observations" / f"{year}.npz"
            with np.load(path) as held:
                parts.append(held["values"])
        stored = np.concatenate(parts)
        self.first = hours_since(datetime(years[0], 1, 1))
        self.values = np.where(stored == stations.MISSING, np.nan, stored.astype(np.float32) / stations.SCALE)
        self.values[:, 0] = self.values[:, 0] * 1.8 + 32
        self.values[:, [i for i, name in enumerate(stations.FIELDS[: self.values.shape[1]]) if name in ("wind", "gust")]] *= MPH

    def windows(self, start: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Temperature, wind, and rain for windows at hours since 1970. A window past the end is missing."""
        place = np.asarray(start) - self.first
        inside = (place >= 0) & (place + width < len(self.values))
        shape = (len(place), self.values.shape[2])
        out = tuple(np.full(shape, np.nan, dtype=np.float32) for _ in range(3))
        if inside.any():
            for whole, part in zip(out, windows.observed(self.values, place[inside], width)):
                whole[inside] = part
        return out

    def at(self, hour: int) -> np.ndarray:
        """``(fields, stations)`` at one hour."""
        place = hour - self.first
        if 0 <= place < len(self.values):
            return self.values[place]
        return np.full(self.values.shape[1:], np.nan, dtype=np.float32)


def gap_of(steps: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The last reading a caller has, minus the forecast for it: temperature now, and wind over the last 3 hours.

    ``seen`` is ``(3, fields, stations)``: the readings at hours 4, 5, and 6 of the run.
    """
    last = int((store.ISSUE_DELAY - store.OBSERVATION_DELAY) / timedelta(hours=1))
    weights = windows.line_weights(gefs.STEPS, np.arange(last - 2, last + 1) - 0.005, 0.01)
    of_t = seen[:, 0] - weigh(weights, steps[:, 0])
    of_wind = seen[:, 1] - weigh(weights, steps[:, gefs.NAMES.index("speed")])
    count = np.isfinite(of_wind).sum(0)
    wind = np.where(count >= 2, np.nansum(of_wind, 0) / np.maximum(count, 1), np.nan)
    return np.where(np.isfinite(of_t[-1]), of_t[-1], of_t[-2]), wind


def latest_gap(steps: np.ndarray, observations: Observations, start: int) -> tuple[np.ndarray, np.ndarray]:
    """``gap_of`` for the run that began ``start`` hours after 1970."""
    last = int((store.ISSUE_DELAY - store.OBSERVATION_DELAY) / timedelta(hours=1))
    return gap_of(steps, np.stack([observations.at(start + h) for h in range(last - 2, last + 1)]))


def read_steps(root: str | Path, kind: str, init: datetime) -> np.ndarray | None:
    path = store.path_of(root, kind, init)
    if not path.exists():
        return None
    with np.load(path) as held:
        return to_us(gefs.unpack(held["values"]))


def build(root: str | Path, kind: str, year: int, width: int = 3, bands: int = 5, seed: int = 20) -> str:
    """Write one year of cases, and what was known at each station when each run was issued."""
    root = Path(root)
    target = root / "cases" / f"{kind}_{year}.parquet"
    inits = [i for i in store.inits(kind) if i.year == year]
    years = [y for y in (year - 1, year, year + 1) if (root / "observations" / f"{y}.npz").exists()]
    seen = Observations(root, years)
    first, last = BANDS[0][0], BANDS[-1][1]
    if kind == "operational":
        bulletins = files.load(root / "cases" / "bulletins.npz")
        hidden = bulletins.hidden()
    frames, gaps = [], []
    for init in inits:
        start = hours_since(init)
        steps = read_steps(root, kind, init)
        n = seen.values.shape[2]
        if steps is None:
            gaps.append(np.full((2, n), np.nan))
            continue
        gaps.append(np.stack(latest_gap(steps, seen, start)))
        rng = np.random.default_rng([seed, start])
        lead = np.stack([rng.integers(low, high + 1, n) for low, high in BANDS])
        if bands < len(BANDS):
            chosen = np.argsort(rng.random((len(BANDS), n)), axis=0)[:bands]
            lead = np.take_along_axis(lead, chosen, axis=0)
        forecast = forecast_windows(steps, first, last, width)
        columns = {}
        who = np.broadcast_to(np.arange(n), lead.shape).ravel()
        flat = lead.ravel()
        for k, name in enumerate(FORECAST):
            columns[name] = forecast[flat - first, k, who]
        if kind == "operational":
            blend = read_blend(root, init, steps, first, last, width)
            far = bulletins.carry(blend, forecast, hidden)
            for k, (near_name, far_name) in enumerate(zip(BLEND, FAR)):
                columns[near_name], columns[far_name] = blend[flat - first, k, who], far[flat - first, k, who]
        t, wind, rain = seen.windows(start + np.arange(first, last + 1), width)
        y = {"y_t": t, "y_wind": wind, "y_rain": rain}
        columns |= {name: values[flat - first, who] for name, values in y.items()}
        frame = pl.DataFrame({"station": who.astype(np.int16), "init": np.full(len(who), start, np.int32),
                              "lead": flat.astype(np.int16), **columns})
        some = pl.any_horizontal(pl.col(c).is_finite() for c in y)
        frames.append(frame.filter(some, pl.col("t").is_finite(), pl.col("speed").is_finite()))
    target.parent.mkdir(parents=True, exist_ok=True)
    if frames:
        pl.concat(frames).write_parquet(target, compression="zstd")
    np.savez_compressed(root / "cases" / f"{kind}_{year}_state.npz", init=np.array([hours_since(i) for i in inits]),
                        gap=np.array(gaps, dtype=np.float32))
    return f"{kind} {year}: {sum(f.height for f in frames)} cases from {len(frames)} runs"


# Wind direction ---------------------------------------------------------------------------------------------------
#
# A direction is kept as the vector it comes from, with ``x`` toward the east and ``y`` toward the north. Two vectors can
# be averaged and drawn between, and two compass readings of 350 and 10 degrees can't.

#: The first and last hour of the readings that a run's latest gap is taken from.
_LATEST = (4, 6)


def from_vector(degrees: np.ndarray, length=1.0) -> np.ndarray:
    """``(2, ...)``: the vector of a wind from each direction."""
    turned = np.radians(degrees)
    return np.stack([np.sin(turned), np.cos(turned)]) * length


def hourly_vectors(wind: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """``(2, hours, stations)`` in mph. A calm hour is a vector of no length, and one with a speed and no direction is
    missing."""
    return np.where(wind == 0, 0.0, from_vector(direction, wind)).astype(np.float32)


def observed_vectors(hourly: np.ndarray, start: np.ndarray, width: int) -> np.ndarray:
    """``(2, windows, stations)``: the mean wind vector over windows, by the rule of ``windows.observed``. A window that is
    calm throughout has no direction and is missing."""
    weight = np.ones(width + 1)
    weight[[0, -1]] = 0.5
    place = np.asarray(start)[:, None] + np.arange(width + 1)[None]
    inside = (place[:, 0] >= 0) & (place[:, -1] < hourly.shape[1])
    out = np.full((2, len(place), hourly.shape[2]), np.nan, dtype=np.float32)
    block = hourly[:, place[inside]]  # 2, windows, readings, stations
    there = np.isfinite(block[0])
    share = np.maximum((there * weight[None, :, None]).sum(1), 1e-9)
    mean = np.nansum(block * weight[None, None, :, None], axis=2) / share
    good = (there.sum(1) >= width) & (np.hypot(*mean) > 0.05)
    out[:, inside] = np.where(good, mean, np.nan)
    return out


def _gefs_from(values: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """``(2, times, points)``: the vector the GEFS mean wind comes from, out of ``(times, names, points)``."""
    return -np.stack([values[:, names.index("u")], values[:, names.index("v")]])


def blend_vectors(hours: np.ndarray, blend: np.ndarray, steps: np.ndarray, forecast: np.ndarray, first: int, last: int,
                  width: int) -> np.ndarray:
    """``(2, leads, points)``: NBM's wind vector over windows. As in ``blend_windows``, its difference from GEFS is what is
    drawn between bulletins."""
    out = np.full((2, last - first + 1, steps.shape[2]), np.nan, dtype=np.float32)
    keep = (hours >= gefs.STEPS[0]) & (hours <= gefs.STEPS[-1])
    hours, blend = hours[keep], blend[keep]
    if len(hours) < 2:
        return out
    knots = np.concatenate([[first], hours]) if hours[0] > first else hours
    line = windows.line_weights(knots, np.arange(first, last + 1), width)
    at_hours = windows.line_weights(gefs.STEPS, np.minimum(hours, gefs.STEPS[-1] - 0.01), 0.01)
    says = hourly_vectors(blend[:, 2], blend[:, 6] * 10)
    here, over = _gefs_from(steps, gefs.NAMES), _gefs_from(forecast, FORECAST)
    for k in (0, 1):
        apart = says[k] - weigh(at_hours, here[k])
        out[k] = line @ (np.concatenate([apart[:1], apart]) if len(knots) > len(hours) else apart) + over[k]
    return out


@dataclass(frozen=True)
class Vanes:
    """The kernel that carries NBM's wind vector, less that of GEFS, from the stations with bulletins to other points."""

    kriging: Kriging
    stations: np.ndarray

    @classmethod
    def fit(cls, table: pl.DataFrame, apart: list[np.ndarray], seed: int = 0) -> Vanes:
        """``apart`` holds ``(2, leads, stations)`` differences from several runs. No observation is involved."""
        held = np.flatnonzero(usable(table))
        rng = np.random.default_rng(seed)
        block = np.concatenate([a[:, rng.choice(a.shape[1], 3, replace=False)][:, :, held].reshape(-1, len(held)) for a in apart])
        block = block[np.isfinite(block).mean(1) > 0.8]
        whole = np.isfinite(block).all(0)
        sites = Sites.of(table)[held]
        fitted = Kriging.fit(sites[whole], block[:, whole].T, order=1, most=700)
        blank = np.zeros((len(held), 1))
        return cls(replace(fitted, sites=sites, noise=np.zeros(len(held)), values=blank), held)

    def carry(self, blend: np.ndarray, forecast: np.ndarray, hidden: np.ndarray, to: tuple[np.ndarray, np.ndarray] | None = None,
              ) -> np.ndarray:
        """As ``Bulletins.carry``: ``(2, leads, stations)`` as their neighbors give it, or at the points of ``to``, which
        holds the weights for them and their GEFS windows."""
        over = _gefs_from(forecast, FORECAST)
        there = over if to is None else _gefs_from(to[1], FORECAST)
        out = np.full(there.shape, np.nan, dtype=np.float32)
        left = (blend - over)[:, :, self.stations]
        known = np.isfinite(left[0]).mean(1) > 0.2
        if known.any():
            for k in (0, 1):
                values = settle(hidden, left[k][known].T.astype(float))
                if to is None:
                    out[k][np.ix_(known, self.stations)] = (hidden @ values).T
                else:
                    out[k][known] = (to[0] @ values).T
        return out + there


def _turned(root: str | Path, init: datetime, steps: np.ndarray, first: int, last: int, width: int,
            ) -> tuple[np.ndarray, np.ndarray]:
    """``(blend_vectors, forecast_windows)`` for one run of the store."""
    forecast, held = forecast_windows(steps, first, last, width), _bulletins(root, init)
    if held is None:
        return np.full((2, last - first + 1, steps.shape[2]), np.nan, dtype=np.float32), forecast
    return blend_vectors(*held, steps, forecast, first, last, width), forecast


def fit_vanes(root: str | Path, runs: int = 40, width: int = 3) -> str:
    root = Path(root)
    have = [i for i in store.operational_inits() if store.path_of(root, "nbm", i).exists()]
    first, last = BANDS[0][0], BANDS[3][1]
    apart = []
    for init in have[:: max(1, len(have) // runs)]:
        steps = read_steps(root, "operational", init)
        if steps is not None:
            blend, forecast = _turned(root, init, steps, first, last, width)
            apart.append((blend - _gefs_from(forecast, FORECAST))[:, :200])
    made = Vanes.fit(pl.read_parquet(root / "stations.parquet"), apart)
    files.save(root / "cases" / "vanes.npz", made)
    k = made.kriging
    return f"vanes: reach {k.reach:.0f} km, climb {k.climb:.0f} m, own {k.own:.2f}"


def read_vanes(root: str | Path, table: pl.DataFrame) -> Vanes:
    """``Vanes`` as positions in ``table``, as ``read_bulletins`` gives ``Bulletins``."""
    held = files.load(Path(root) / "cases" / "vanes.npz")
    every = pl.read_parquet(Path(root) / "stations.parquet")["id"].to_list()
    place = {name: i for i, name in enumerate(table["id"].to_list())}
    return replace(held, stations=np.array([place[every[int(i)]] for i in held.stations]))


def vector_gap(steps: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """``(2, stations)``: the mean wind vector of the last three readings a caller has, less the forecast for them. ``seen`` is
    ``(2, 3, stations)``: the readings at hours 4, 5, and 6 of the run."""
    weights = windows.line_weights(gefs.STEPS, np.arange(_LATEST[0], _LATEST[1] + 1) - 0.005, 0.01)
    of = np.stack([s - weigh(weights, g) for s, g in zip(seen, _gefs_from(steps, gefs.NAMES))])
    count = np.isfinite(of).sum(1)
    return np.where(count >= 2, np.nansum(of, axis=1) / np.maximum(count, 1), np.nan)


def _direction_years(root: Path, year: int) -> tuple[Observations, np.ndarray]:
    seen = Observations(root, [y for y in (year - 1, year, year + 1) if (root / "observations" / f"{y}.npz").exists()])
    return seen, hourly_vectors(seen.values[:, 1], seen.values[:, 3])


def build_direction(root: str | Path, kind: str, year: int, width: int = 3) -> str:
    """Write the vectors that go with each row of one year of cases, in the same order, and what was known of the wind's
    direction at each station when each run was issued."""
    root = Path(root)
    held = pl.read_parquet(root / "cases" / f"{kind}_{year}.parquet", columns=["station", "init", "lead"])
    seen, hourly = _direction_years(root, year)
    first, last = BANDS[0][0], BANDS[-1][1]
    if kind == "operational":
        vanes = files.load(root / "cases" / "vanes.npz")
        hidden, _ = vanes.kriging.leave_one_out()
    with np.load(root / "cases" / f"{kind}_{year}_state.npz") as state:
        inits = state["init"]
    out = {name: np.full(held.height, np.nan, np.float32) for name in ("y_x", "y_y", *(("nbm_x", "nbm_y", "far_x", "far_y") if kind == "operational" else ()))}
    rows = {k: v for (k,), v in held.with_row_index("row").partition_by("init", as_dict=True).items()}
    gaps = np.full((len(inits), 2, hourly.shape[2]), np.nan, np.float32)
    for i, start in enumerate(inits):
        init = EPOCH + timedelta(hours=int(start))
        steps = read_steps(root, kind, init)
        if steps is None:
            continue
        place = int(start) - seen.first
        gaps[i] = vector_gap(steps, hourly[:, place + _LATEST[0] : place + _LATEST[1] + 1])
        if int(start) not in rows:
            continue
        part = rows[int(start)]
        row, who, at = part["row"].to_numpy(), part["station"].to_numpy(), part["lead"].to_numpy() - first
        truth = observed_vectors(hourly, place + np.arange(first, last + 1), width)
        out["y_x"][row], out["y_y"][row] = truth[:, at, who]
        if kind == "operational":
            near, forecast = _turned(root, init, steps, first, last, width)
            far = vanes.carry(near, forecast, hidden)
            out["nbm_x"][row], out["nbm_y"][row] = near[:, at, who]
            out["far_x"][row], out["far_y"][row] = far[:, at, who]
    held.with_columns(**{k: pl.Series(v) for k, v in out.items()}).write_parquet(
        root / "cases" / f"{kind}_{year}_direction.parquet", compression="zstd")
    np.savez_compressed(root / "cases" / f"{kind}_{year}_direction_state.npz", init=inits, gap=gaps)
    return f"{kind} {year} direction: {np.isfinite(out['y_x']).mean():.2f} of {held.height} cases have one"


def build_place_direction(root: str | Path, year: int, which: str = "places", width: int = 3) -> str:
    """``build_direction`` for the cases of ``build_places``. Their outcome is one hour's reading."""
    root = Path(root)
    path = root / "cases" / f"{which}_{year}.parquet"
    if not path.exists():
        return f"{which} {year} direction: none"
    held = pl.read_parquet(path, columns=["station", "init", "lead"]).with_row_index("row")
    places = pl.read_parquet(root / f"{which}.parquet")
    number = places.select("network", "id").with_row_index("station")
    vanes = files.load(root / "cases" / "vanes.npz")
    (hidden, _), (weights, _) = vanes.kriging.leave_one_out(), vanes.kriging.weights(Sites.of(places))
    readings = _readings(root, which, year)
    first, last = BANDS[0][0], store.PLACE_LEAD
    out = {name: np.full(held.height, np.nan, np.float32) for name in ("y_x", "y_y", "nbm_x", "nbm_y")}
    for (start,), part in held.partition_by("init", as_dict=True).items():
        init = EPOCH + timedelta(hours=int(start))
        steps, there = read_steps(root, "operational", init), read_steps(root, which, init)
        near, forecast = _turned(root, init, steps, first, last, width)
        carried = vanes.carry(near, forecast, hidden, (weights, forecast_windows(there, first, last, width)))
        for (lead,), rows in part.partition_by("lead", as_dict=True).items():
            seen = readings[init + timedelta(hours=int(lead) + (width - 1) // 2)]
            seen = seen.join(number, on=["network", "id"], how="inner").select("station", "wind", "direction").unique("station")
            both = rows.join(seen.with_columns(pl.col("station").cast(rows["station"].dtype)), on="station", how="left").sort("row")
            row, who = both["row"].to_numpy(), both["station"].to_numpy()
            speed, turned = (both[c].cast(pl.Float64).fill_null(float("nan")).to_numpy() for c in ("wind", "direction"))
            out["y_x"][row], out["y_y"][row] = from_vector(turned, np.where(speed > 0, speed, np.nan) * MPH)
            out["nbm_x"][row], out["nbm_y"][row] = carried[:, int(lead) - first, who]
    held.drop("row").with_columns(**{k: pl.Series(v) for k, v in out.items()}).write_parquet(
        root / "cases" / f"{which}_{year}_direction.parquet", compression="zstd")
    return f"{which} {year} direction: {np.isfinite(out['y_x']).mean():.2f} of {held.height} cases have one"


def build_direction_tally(root: str | Path, year: int, width: int = 3) -> str:
    """Write one year's sums of the direction's sine and cosine, and of twice the direction's, for the climatology."""
    root = Path(root)
    seen = Observations(root, [y for y in (year, year + 1) if (root / "observations" / f"{y}.npz").exists()])
    start = np.arange(hours_since(datetime(year, 1, 1)), hours_since(datetime(year + 1, 1, 1)))
    x, y = observed_vectors(hourly_vectors(seen.values[:, 1], seen.values[:, 3]), start - seen.first, width)
    long = np.hypot(x, y)
    x, y = x / long, y / long
    moments = {"x": x, "y": y, "x2": 2 * x * y, "y2": y * y - x * x}
    np.savez_compressed(root / "tally" / f"{year}_direction.npz",
                        **{k: climate.tally(start, v).astype(np.float32) for k, v in moments.items()})
    return f"direction tally {year}: {int(np.isfinite(x).sum())} windows"


def _readings(root: Path, which: str, year: int) -> dict[datetime, pl.DataFrame]:
    """The readings at one set of places by hour, for the runs of one year and the days after."""
    hours = [h for h in store.local_hours() if year <= h.year <= year + 1 and h < datetime(year + 1, 1, 15)]
    if which == "cities":
        paths = [p for y in (year, year + 1) if (p := root / "airquality" / f"{y}.parquet").exists()]
        # A site is held under one name, whichever way it averaged wind that year.
        held = pl.concat([pl.read_parquet(p) for p in paths]).drop("network") if paths else None
        names = pl.read_parquet(root / "cities.parquet").select("network", "id")
        return {} if held is None else {h: f for (h,), f in held.join(names, on="id").partition_by("hour", as_dict=True).items()}
    read = lambda h: pl.read_parquet(p) if (p := root / "mesonet" / str(h.year) / f"{h:%Y%m%d%H}.parquet").exists() else None
    # The files are many and small, and each waits on the network, not the processor.
    with ThreadPoolExecutor(24) as pool:
        return {h: held for h, held in zip(hours, pool.map(read, hours)) if held is not None}


def build_places(root: str | Path, year: int, which: str = "places", width: int = 3) -> str:
    """Write one year of cases at one of ``store.PLACE_SETS``: each reading, with every run that forecast it one to three
    days ahead. NBM is carried there from the stations with bulletins."""
    root = Path(root)
    places = pl.read_parquet(root / f"{which}.parquet")
    number = places.select("network", "id").with_row_index("station")
    bulletins = files.load(root / "cases" / "bulletins.npz")
    hidden, sites = bulletins.hidden(), Sites.of(places)
    weights = [k.weights(sites)[0] for k in bulletins.kriging]
    first, last = BANDS[0][0], store.PLACE_LEAD
    readings = _readings(root, which, year)
    frames = []
    for init in [i for i in store.operational_inits() if i.year == year]:
        steps, there = read_steps(root, "operational", init), read_steps(root, which, init)
        # A reading covers the hour that begins at its stamp, and a window is centered half its width after it starts.
        leads = {int((h - init) / timedelta(hours=1)) - (width - 1) // 2: h for h in readings}
        leads = {lead: h for lead, h in leads.items() if first <= lead <= last}
        if steps is None or there is None or not leads:
            continue
        rows = np.array(sorted(leads)) - first
        near = forecast_windows(steps, first, last, width)[rows]
        far = forecast_windows(there, first, last, width)[rows]
        blend = read_blend(root, init, steps, first, last, width)[rows]
        carried = bulletins.carry(blend, near, hidden, (weights, far))
        for i, lead in enumerate(sorted(leads)):
            seen = readings[leads[lead]].join(number, on=["network", "id"], how="inner").sort("station")
            who = seen["station"].to_numpy()
            columns = {name: far[i, k, who] for k, name in enumerate(FORECAST)}
            columns |= {name: carried[i, k, who] for k, name in enumerate(BLEND)}
            frames.append(pl.DataFrame({
                "station": who.astype(np.int16), "init": np.full(len(who), hours_since(init), np.int32),
                "lead": np.full(len(who), lead, np.int16), **columns,
                "y_t": (seen["t"].cast(pl.Float64) * 1.8 + 32).cast(pl.Float32),
                "y_wind": (seen["wind"].cast(pl.Float64) * MPH).cast(pl.Float32),
            }).with_columns(pl.col("y_t", "y_wind").fill_null(float("nan"))).filter(
                pl.col("t").is_finite(), pl.col("speed").is_finite()))
    if not frames:
        return f"{which} {year}: none"
    pl.concat(frames).write_parquet(root / "cases" / f"{which}_{year}.parquet", compression="zstd")
    return f"{which} {year}: {sum(f.height for f in frames)} cases from {len(frames)} hours"


def build_tally(root: str | Path, year: int, width: int = 3) -> str:
    """Write one year's sums for the climatology."""
    root = Path(root)
    years = [y for y in (year, year + 1) if (root / "observations" / f"{y}.npz").exists()]
    seen = Observations(root, years)
    start = np.arange(hours_since(datetime(year, 1, 1)), hours_since(datetime(year + 1, 1, 1)))
    t, wind, rain = seen.windows(start, width)
    wet = np.where(np.isfinite(rain), (rain >= WET - 0.01).astype(np.float32), np.nan)
    path = root / "tally" / f"{year}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {name: climate.tally(start, v).astype(np.float32) for name, v in (("t", t), ("wind", wind), ("wet", wet))}
    np.savez_compressed(path, **values)
    return f"tally {year}: {int(values['t'][0].sum())} windows"


def build_near(root: str | Path, init: datetime) -> int:
    """Write what HRRR's runs say of every case of one GEFS run that they reach, at the stations and at each of
    ``store.PLACE_SETS``, and return how many cases that is."""
    from . import near

    root, parts, tables = Path(root), [], []
    for kind, name in (("operational", "stations"), *((s, s) for s in store.PLACE_SETS)):
        path = root / "cases" / f"{kind}_{init.year}.parquet"
        if not path.exists():
            continue
        shift = sum(len(t) for t in tables)
        tables.append(pl.read_parquet(root / f"{name}.parquet", columns=["latitude", "longitude"]))
        held = pl.scan_parquet(path).filter(pl.col("init") == hours_since(init), pl.col("lead") <= near.LAST).select("station", "init", "lead").collect()
        parts.append(held.with_columns(pl.col("station", "init", "lead").cast(pl.Int32), kind=pl.lit(kind), at=pl.col("station").cast(pl.Int64) + shift))
    held, where = pl.concat(parts), pl.concat(tables)
    if not held.height:
        return 0
    lead, row = np.unique(held["lead"].to_numpy(), return_inverse=True)
    said, at = near.read(init, lead, where["latitude"].to_numpy(), where["longitude"].to_numpy()), held["at"].to_numpy()
    path = root / "hrrr_ahead" / f"{init:%Y%m%d%H}.parquet"
    path.parent.mkdir(exist_ok=True)
    held.drop("at").with_columns(**{k: pl.Series(v[row, at]) for k, v in said.items()}).write_parquet(path, compression="zstd")
    return held.height
