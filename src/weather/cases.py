"""Training cases: one row for each station, forecast run, and window.

A row holds what a caller would have had when the run was issued, and what then happened. The full grid of stations,
runs, and leads is near 800 million rows and mostly repeats itself, because neighboring stations and hours share the
same weather. So each station and run gives one window from each lead band, at a random hour.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import climate, files, gefs, stations, store, windows
from .place import Kriging, Sites, settle

EPOCH = datetime(1970, 1, 1)
#: Hours from the start of the run to the start of the window: the first and last of each lead band.
BANDS = ((7, 23), (24, 71), (72, 167), (168, 263), (264, 381))
BAND_NAMES = ("6-24 h", "24-72 h", "72-168 h", "168-264 h", "264-384 h")
MPH = 2.23693629

FORECAST = ("t", "t_sd", "t_dx", "t_dy", "rh", "u", "v", "speed", "speed_sd", "p", "p_sd", "p_dx", "p_dy", "cloud",
            "rain", "rain_sd", "t_change", "p_change", "speed_change", "t_range")
BLEND = ("nbm_t", "nbm_t_sd", "nbm_wind", "nbm_wind_sd", "nbm_hazard")
#: The same as read at a point with no bulletin of its own: carried from the bulletins of the stations around it.
FAR = tuple(name.replace("nbm", "far") for name in BLEND)
#: What was known at each station at the issue time: how far the last reading and the last days' readings stood from
#: the forecast. Errors of recent days are averaged with e-folding times of 5 and 20 days.
STATE = ("gap_t", "gap_wind", "recent_t_5", "recent_t_20", "recent_wind_5", "recent_wind_20")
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
    high = np.stack([np.nanmax(t[k], axis=0) - np.nanmin(t[k], axis=0) for k in near])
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


def read_blend(root: str | Path, init: datetime, steps: np.ndarray, first: int, last: int, width: int) -> np.ndarray:
    """``blend_windows`` for one run of the store, or all missing where there is no NBM."""
    path = store.path_of(root, "nbm", init)
    if not path.exists():
        return np.full((last - first + 1, len(BLEND), steps.shape[2]), np.nan, dtype=np.float32)
    with np.load(path) as held:
        hours, stored = held["hours"], held["values"].astype(np.float32)
    stored[stored == gefs.MISSING] = np.nan
    return blend_windows(hours, stored / 100, steps, forecast_windows(steps, first, last, width), first, last, width)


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
        self.values[:, 1] *= MPH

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


def first_day_error(steps: np.ndarray, observations: Observations, start: int, width: int) -> np.ndarray:
    """``(2, stations)``: the mean error of the first day's temperature and wind, reading minus forecast."""
    leads = np.arange(7, 31, width)
    line = windows.line_weights(gefs.STEPS, leads, width)
    t, wind, _ = observations.windows(start + leads, width)
    out = []
    for seen, channel in ((t, "t"), (wind, "speed")):
        error = seen - weigh(line, steps[:, gefs.NAMES.index(channel)])
        count = np.isfinite(error).sum(0)
        out.append(np.where(count >= 5, np.nansum(error, 0) / np.maximum(count, 1), np.nan))
    return np.stack(out)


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
    every = store.reforecast_inits() if kind == "reforecast" else store.operational_inits()
    inits = [i for i in every if i.year == year]
    years = [y for y in (year - 1, year, year + 1) if (root / "observations" / f"{y}.npz").exists()]
    seen = Observations(root, years)
    first, last = BANDS[0][0], BANDS[-1][1]
    if kind == "operational":
        bulletins = files.load(root / "cases" / "bulletins.npz")
        hidden = bulletins.hidden()
    frames, gaps, errors = [], [], []
    for init in inits:
        start = hours_since(init)
        steps = read_steps(root, kind, init)
        n = seen.values.shape[2]
        if steps is None:
            gaps.append(np.full((2, n), np.nan)), errors.append(np.full((2, n), np.nan))
            continue
        gaps.append(np.stack(latest_gap(steps, seen, start)))
        errors.append(first_day_error(steps, seen, start, width))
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
                        gap=np.array(gaps, dtype=np.float32), error=np.array(errors, dtype=np.float32))
    return f"{kind} {year}: {sum(f.height for f in frames)} cases from {len(frames)} runs"


def build_places(root: str | Path, year: int, width: int = 3) -> str:
    """Write one year of cases at the places of ``places.parquet``: each reading from MADIS, with every run that
    forecast it one to three days ahead. NBM is carried there from the stations with bulletins."""
    root = Path(root)
    places = pl.read_parquet(root / "places.parquet")
    number = places.select("network", "id").with_row_index("station")
    bulletins = files.load(root / "cases" / "bulletins.npz")
    hidden, sites = bulletins.hidden(), Sites.of(places)
    weights = [k.weights(sites)[0] for k in bulletins.kriging]
    first, last = BANDS[0][0], store.PLACE_LEAD
    hours = [h for h in store.local_hours() if (root / "mesonet" / str(h.year) / f"{h:%Y%m%d%H}.parquet").exists()]
    frames = []
    for init in [i for i in store.operational_inits() if i.year == year]:
        steps, there = read_steps(root, "operational", init), read_steps(root, "places", init)
        # A reading covers the hour that begins at its stamp, and a window is centered half its width after it starts.
        leads = {int((h - init) / timedelta(hours=1)) - (width - 1) // 2: h for h in hours}
        leads = {lead: h for lead, h in leads.items() if first <= lead <= last}
        if steps is None or there is None or not leads:
            continue
        rows = np.array(sorted(leads)) - first
        near = forecast_windows(steps, first, last, width)[rows]
        far = forecast_windows(there, first, last, width)[rows]
        blend = read_blend(root, init, steps, first, last, width)[rows]
        carried = bulletins.carry(blend, near, hidden, (weights, far))
        for i, lead in enumerate(sorted(leads)):
            seen = pl.read_parquet(root / "mesonet" / str(leads[lead].year) / f"{leads[lead]:%Y%m%d%H}.parquet")
            seen = seen.join(number, on=["network", "id"], how="inner").sort("station")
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
        return f"places {year}: none"
    pl.concat(frames).write_parquet(root / "cases" / f"places_{year}.parquet", compression="zstd")
    return f"places {year}: {sum(f.height for f in frames)} cases from {len(frames)} hours"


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


def recent_errors(init: np.ndarray, error: np.ndarray, days: float) -> np.ndarray:
    """``(runs, 2, stations)``: an average of first-day errors that decays over ``days``, from runs already verified.

    A run's first day ends 31 hours in, and its last reading reaches a caller an hour later. A run issued before then
    does not see it.
    """
    out = np.full(error.shape, np.nan, dtype=np.float32)
    issue = init + int(store.ISSUE_DELAY / timedelta(hours=1))
    known = init + 31 + int(store.OBSERVATION_DELAY / timedelta(hours=1))
    clean, there = np.nan_to_num(error), np.isfinite(error)
    for k in range(len(init)):
        use = np.flatnonzero((known <= issue[k]) & (known > issue[k] - 24 * 4 * days))
        if len(use) == 0:
            continue
        weight = np.exp(-(issue[k] - known[use]) / 24 / days)
        total = np.tensordot(weight, there[use].astype(np.float32), axes=1)
        out[k] = np.where(total > 0.2, np.tensordot(weight, clean[use], axes=1) / np.maximum(total, 1e-6), np.nan)
    return out
