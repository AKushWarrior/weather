"""The interface: ``train_weather_model`` and what it returns."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import cases, direction, dist, drift, files, gefs, history, learn, live, local, onsite, terrain
from . import features as traits
from .cases import BLEND, FORECAST
from .config import TrainConfig
from .grid import Sampler
from .learn import AWAY, OWN, Batch, Ground, Network, Normals, Pooled
from .onsite import Correction
from .place import Sites
from .report import Report
from .stations import LOWER_48
from .tune import Tuned, tune

#: A location this close to a station, in km, is taken to be the station.
_AT_STATION = 1.0


@dataclass(frozen=True)
class Distribution:
    """Forecast distributions, one for each valid time and location."""

    quantiles: np.ndarray  # (times, locations, dist.LEVELS)

    @property
    def mean(self) -> np.ndarray:
        return dist.mean_of(self.quantiles)

    def quantile(self, q) -> np.ndarray:
        """``(times, locations)`` for one probability, or with a last axis for several."""
        if not np.all((np.asarray(q) > 0) & (np.asarray(q) < 1)):
            raise ValueError("a quantile's probability must lie between 0 and 1")
        out = dist.at_levels(self.quantiles, q)
        return out[0] if np.isscalar(q) else np.stack(out, axis=-1)

    def cdf(self, x) -> np.ndarray:
        """The probability of a value of at most ``x``."""
        return dist.level_of(self.quantiles, x)


@dataclass(frozen=True)
class Chance:
    """The probability that at least 0.01 inch falls, with the interface of a distribution over 0 and 1."""

    mean: np.ndarray  # (times, locations)

    def quantile(self, q) -> np.ndarray:
        q = np.asarray(q)
        out = (self.mean[..., None] > 1 - q[None]) if q.ndim else self.mean > 1 - q
        return out.astype(float)

    def cdf(self, x) -> np.ndarray:
        x = np.asarray(x)
        return np.where(x >= 1, 1.0, np.where(x >= 0, 1 - self.mean, 0.0))


@dataclass(frozen=True)
class Bearing:
    """Distributions of the direction the wind comes from, in degrees clockwise from true north, one for each valid time and
    location. Each is symmetric about ``mean``. It is the distribution given that the wind has a direction at all, because
    stations report none when the air is calm or the wind is variable."""

    mean: np.ndarray  # (times, locations)
    below: np.ndarray  # (times, locations, direction.EDGES): the chance of an angle from the mean of at most each edge

    def arc(self, share: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
        """The arc about the mean that holds ``share`` of the chance: where it starts and ends, going clockwise."""
        if not 0 < share < 1:
            raise ValueError("the share of the chance in an arc must lie between 0 and 1")
        flat = self.below.reshape(-1, self.below.shape[-1])
        half = np.array([np.interp(share, row, direction.EDGES) for row in flat]).reshape(self.mean.shape)
        return (self.mean - half) % 360, (self.mean + half) % 360

    def chance(self, start, end) -> np.ndarray:
        """The probability that the wind comes from between ``start`` and ``end``, going clockwise. For a wind from the
        northern quarter, give 315 and 45."""
        turned = lambda edge: (np.asarray(edge, float) - self.mean + 180) % 360 - 180
        a, b = turned(start), turned(end)
        flat = self.below.reshape(-1, self.below.shape[-1])

        def left_of(angle: np.ndarray) -> np.ndarray:
            half = direction.chance_within(flat, np.abs(angle).ravel()).reshape(self.mean.shape) / 2
            return 0.5 + np.sign(angle) * half

        # A sector that starts clockwise of where it ends, as angles from the mean, passes the point opposite the mean.
        return left_of(b) - left_of(a) + (b < a)


@dataclass(frozen=True)
class Forecast:
    """Forecasts for windows that start at ``valid_times``: mean temperature in degrees Fahrenheit, mean wind speed in
    mph, the direction the mean wind comes from, and whether at least 0.01 inch of precipitation falls.

    ``wind_speed`` and ``wind_direction`` are the wind at the location, as its own ground, trees, and buildings leave it, 10 m
    up. ``open_wind_speed`` and ``open_wind_direction`` are the wind an airport there would measure, 10 m over open, level
    ground. Use the first pair for what people at the location feel, and the second as the input to a calculation that adds
    the surroundings itself.

    A location within 1 km of a station takes that station's own record, and there the two winds are the same. Nearly all
    of the stations are at airports. At one that is not, such as Central Park in New York, neither wind is that of open
    ground.
    """

    issue_time: datetime
    #: The start of the GEFS run used.
    run: datetime
    valid_times: list[datetime]
    temperature: Distribution
    wind_speed: Distribution
    open_wind_speed: Distribution
    wind_direction: Bearing
    open_wind_direction: Bearing
    precipitation: Chance

    def to_frame(self) -> pl.DataFrame:
        """One row for each time and location, with the mean and the central 80 percent interval. That of a direction runs
        clockwise from ``wind_direction_from`` to ``wind_direction_to``."""
        times, locations = self.precipitation.mean.shape
        out = {"valid_time": np.repeat(np.array(self.valid_times, dtype="datetime64[us]"), locations),
               "location": np.tile(np.arange(locations), times)}
        for name, held in (("temperature", self.temperature), ("wind_speed", self.wind_speed),
                           ("open_wind_speed", self.open_wind_speed)):
            low, high = held.quantile(0.1), held.quantile(0.9)
            out |= {name: held.mean.ravel(), f"{name}_p10": low.ravel(), f"{name}_p90": high.ravel()}
        for name, bearing in (("wind_direction", self.wind_direction), ("open_wind_direction", self.open_wind_direction)):
            start, end = bearing.arc(0.8)
            out |= {name: bearing.mean.ravel(), f"{name}_from": start.ravel(), f"{name}_to": end.ravel()}
        return pl.DataFrame(out | {"precipitation": self.precipitation.mean.ravel()})


@dataclass
class WeatherModel:
    """A trained model for one set of locations."""

    pooled: Pooled
    points: pl.DataFrame
    #: The position in the station table of the station each location is at, or -1.
    index: np.ndarray
    correction: Correction
    report: Report
    config: TrainConfig
    #: What sets each location apart from the airports around it, as ``local.basis`` coefficients by variable.
    apart: dict[str, np.ndarray] = field(default_factory=dict)
    #: What the ground at each location does to the wind, as ``urma.bend_at``.
    bend: np.ndarray | None = None
    #: The ground at each location, as ``local.traits``.
    trait: np.ndarray | None = None

    def predict(self, valid_times, issue_time: datetime | None = None) -> Forecast:
        """Forecast the window that starts at each of ``valid_times``, from what was known at ``issue_time``.

        Times are in UTC. One with a zone is converted, and one without is taken as UTC. ``issue_time`` defaults to the
        present, and can go back to September 24, 2020. A window must start between 7 hours and 381 hours after the run
        it is forecast from began, which is about 1 hour to 15 days after ``issue_time``.
        """
        width = self.config.window
        times = [_utc(t) for t in (valid_times if np.iterable(valid_times) else [valid_times])]
        issue = live.now() if issue_time is None else _utc(issue_time)
        run = live.newest_run(issue)
        lead = np.array([(t - run) / timedelta(hours=1) for t in times])
        first, last = cases.BANDS[0][0], cases.BANDS[-1][1]
        wrong = [t for t, h in zip(times, lead) if not first <= h <= last or h != int(h)]
        if wrong:
            begin, end = run + timedelta(hours=first), run + timedelta(hours=last)
            raise ValueError(f"can't forecast {wrong[0]:%Y-%m-%d %H:%M} from the run of {run:%Y-%m-%d %H}Z. A window must "
                             f"start on the hour from {begin:%Y-%m-%d %H}:00 to {end:%Y-%m-%d %H}:00 UTC.")
        lead = lead.astype(int)
        table, n, m = self.pooled.table, len(self.points), len(self.pooled.table)
        take = lambda name: np.concatenate([table[name].to_numpy(), self.points[name].to_numpy()])
        sampler = Sampler(take("latitude"), take("longitude"))
        live.check_version(run, sampler, take("model_height"))
        steps = cases.to_us(gefs.operational(run, sampler, live.steps_for(lead, width, run)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # leads that were not asked for have no steps
            windows = cases.forecast_windows(steps, first, last, width)[lead - first]
        ground = replace(Ground.of(self.points), bend=self.bend)
        blend, vectors = self._blend(run, steps[:, :, :m], windows, lead, m, ground.sites)
        batch = self._batch(run, lead, windows[:, :, m:], blend, vectors)
        near, gap, turned = self._gaps(run, steps[:, :, :m], ground.sites)
        network = self._network(ground, near, gap)
        known = self.pooled.compass.know(ground, self.index, self._carried(self.pooled.compass.messenger, near, turned, ground.sites))
        out = {}
        for variable in learn.VARIABLES:
            where, scale, levels = learn.answer(self.pooled, variable, batch, network)
            if variable == "wet":
                out[variable] = Chance((1 / (1 + np.exp(-where))).reshape(len(lead), n))
                continue
            shaped = lambda at, wide, levels=levels, v=variable: learn.quantiles(v, at, wide, levels).reshape(len(lead), n, -1)
            if variable == "wind":
                out["open"] = Distribution(shaped(where, scale))
            if variable in self.apart:
                where, scale = self.pooled.local[variable].move(batch, ground.sites.longitude, self.apart[variable], where, scale)
            q = shaped(where, scale)
            out[variable] = Distribution(q + self.correction.shift[None, :, None] if variable == "t"
                                         else q * self.correction.ratio[None, :, None])
        # A station's own record already holds what its place does to the wind.
        for name, trait in (("open_direction", None), ("direction", self.trait)):
            center, below = direction.answer(self.pooled.compass, batch, known, trait, self.index < 0)
            out[name] = Bearing(center.reshape(len(lead), n), below.reshape(len(lead), n, -1))
        return Forecast(issue, run, times, out["t"], out["wind"], out["open"], out["direction"], out["open_direction"], out["wet"])

    def history(self, start: datetime, end: datetime) -> pl.DataFrame:
        """Past conditions at each location for every hour from ``start`` through ``end``, in UTC.

        Temperature is in degrees Fahrenheit, wind speed in mph, and precipitation in inches over the hour before. They
        come from NOAA's 1 km analysis, corrected to the stations nearby. A year at one location reads about 200 MB.
        Precipitation is missing in years the analysis does not cover yet.
        """
        out = history.history(Sites.of(self.points), self.pooled.table, self.pooled.messenger.kriging, _utc(start), _utc(end))
        shift = pl.Series(self.correction.shift).gather(out["location"])
        ratio = pl.Series(self.correction.ratio).gather(out["location"])
        return out.with_columns(pl.col("temperature") + shift, pl.col("wind_speed") * ratio)

    def _batch(self, run: datetime, lead: np.ndarray, windows: np.ndarray, blend: np.ndarray, vectors: np.ndarray) -> Batch:
        n = windows.shape[2]
        frame = {name: windows[:, k].ravel() for k, name in enumerate(FORECAST)}
        frame |= {name: blend[:, k].ravel() for k, name in enumerate(BLEND)}
        frame |= {"nbm_x": vectors[0].ravel(), "nbm_y": vectors[1].ravel()}
        frame["nbm_direction"] = np.where(np.isfinite(frame["nbm_wind"]), direction.degrees(vectors.reshape(2, -1)), np.nan)
        frame["init"] = np.full(len(lead) * n, cases.hours_since(run), np.int32)
        frame["lead"] = np.repeat(lead, n).astype(np.int16)
        gone = [k for k in ("t", "speed", "rain") if not np.isfinite(frame[k]).all()]
        if gone:
            raise LookupError(f"the GEFS run of {run:%Y-%m-%d %H}Z lacks steps these times need. Ask with an issue_time six "
                              "hours earlier.")
        point = np.tile(np.arange(n), len(lead))
        return Batch(frame, point, np.where(self.index >= 0, OWN, AWAY).astype(np.int8)[point], np.zeros(len(point), int))

    def _blend(self, run: datetime, steps: np.ndarray, windows: np.ndarray, lead: np.ndarray, m: int,
               sites: Sites) -> tuple[np.ndarray, np.ndarray]:
        """NBM at the locations, carried from the stations with bulletins, and its wind as ``(2, leads, locations)``."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            at_stations, contrast, vectors = live.blend(run, self.pooled.table, steps, cases.BANDS[0][0], cases.BANDS[-1][1],
                                               self.config.window)
        at_stations = at_stations[lead - cases.BANDS[0][0]]
        columns = {name: at_stations[:, k] for k, name in enumerate(BLEND)} | {"lead": lead[:, None]}
        excess = self.pooled.drift.excess(np.array([cases.hours_since(run)]), contrast[None])
        drift.settle(columns, np.zeros((len(lead), 1), int), excess)
        at_stations = np.stack([columns[name] for name in BLEND], axis=1)
        held = self.pooled.bulletins
        weights = [k.weights(sites)[0] for k in held.kriging]
        out = held.carry(at_stations, windows[:, :, :m], held.hidden(), (weights, windows[:, :, m:]))
        here = np.flatnonzero(self.index >= 0)
        own = at_stations[:, :, self.index[here]]
        out[:, :, here] = np.where(np.isfinite(own), own, out[:, :, here])
        vectors, vanes = vectors[:, lead - cases.BANDS[0][0]], self.pooled.compass.vanes
        turned = vanes.carry(vectors, windows[:, :, :m], vanes.kriging.leave_one_out()[0],
                             (vanes.kriging.weights(sites)[0], windows[:, :, m:]))
        own = vectors[:, :, self.index[here]]
        turned[:, :, here] = np.where(np.isfinite(own), own, turned[:, :, here])
        return out, turned

    def _gaps(self, run: datetime, steps: np.ndarray, sites: Sites) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The stations that bear on the locations, how far the latest reading at each stood from the forecast, and the same
        for the wind as a vector."""
        near = np.union1d(self.pooled.messenger.reach(sites, ("gap_t", "gap_wind"), 16),
                          self.pooled.compass.messenger.reach(sites, direction.GAPS[:1], 16))
        read = live.readings(self.pooled.table, near, run + timedelta(hours=4), 3)
        turned = cases.vector_gap(steps, cases.hourly_vectors(read[:, 1], read[:, 2]))
        return near, np.stack(cases.gap_of(steps, read)), turned

    def _carried(self, messenger: learn.Messenger, near: np.ndarray, gap: np.ndarray, sites: Sites) -> learn.State:
        """``(2, stations)`` gaps at the stations read, carried to the locations. With too few of them there are none."""
        state = np.full((1, len(self.pooled.table), len(gap)), np.nan)
        state[0] = gap.T
        heard = near[np.isfinite(gap[:, near]).any(0)]
        heard = heard[np.isin(heard, messenger.stations)]
        if len(heard) < 5:
            return learn.State(np.zeros((2, 1, len(self.points), len(gap)), np.float32), messenger.names)
        index = np.where(np.isin(self.index, heard), self.index, -1)
        return messenger.only(heard).carry(state, sites, index)

    def _network(self, ground: Ground, near: np.ndarray, gap: np.ndarray) -> Network:
        pooled = self.pooled
        made = Network(ground, Normals.carry(pooled.climate, ground.sites, self.index),
                       self._carried(pooled.messenger, near, gap, ground.sites))
        for variable, fitted in pooled.fitted.items():
            for which, offsets in fitted.offsets.items():
                made.offsets[variable, which] = offsets.carry(ground.sites, self.index)
        return made

    def save(self, path: str | Path) -> None:
        """Write the model to one file."""
        files.save(path, self)

    @classmethod
    def load(cls, path: str | Path) -> WeatherModel:
        out = files.load(path)
        if not isinstance(out, cls):
            raise TypeError(f"{path} holds a {type(out).__name__}, not a WeatherModel")
        return out


def _utc(when) -> datetime:
    if isinstance(when, np.datetime64):
        when = when.astype("datetime64[us]").item()
    if not isinstance(when, datetime):
        raise TypeError(f"a time must be a datetime, not a {type(when).__name__}")
    if when.tzinfo is not None:
        when = when.astimezone(UTC).replace(tzinfo=None)
    return when


def describe(locations) -> pl.DataFrame:
    """The ground at each location, in the columns of the station table."""
    if isinstance(locations, pl.DataFrame):
        locations = locations.select("latitude", "longitude").to_numpy()
    at = np.asarray(locations, dtype=float)
    if at.ndim != 2 or at.shape[1] != 2 or len(at) == 0:
        raise ValueError(f"locations must be rows of latitude and longitude, not an array of shape {at.shape}")
    south, north, west, east = LOWER_48
    outside = np.flatnonzero(~((at[:, 0] > south) & (at[:, 0] < north) & (at[:, 1] > west) & (at[:, 1] < east)))
    if len(outside):
        i = int(outside[0])
        raise ValueError(f"location {i} ({at[i, 0]}, {at[i, 1]}) is outside the lower 48 states. Give latitude first, and "
                         "longitude as a negative number.")
    ground = terrain.describe_many(at[:, 0], at[:, 1])
    return pl.DataFrame({
        "latitude": at[:, 0], "longitude": at[:, 1],
        "model_height": gefs.terrain(Sampler(at[:, 0], at[:, 1])).astype(float),
        **{f"ground_{name}": ground[:, i] for i, name in enumerate(terrain.FIELDS)},
    })


def _nearest(points: pl.DataFrame, table: pl.DataFrame, most: int = 3) -> tuple[pl.DataFrame, np.ndarray]:
    """The stations nearest each location, and the one it is at, if any."""
    sites, held = Sites.of(points), Sites.of(table)
    away = sites.distance(held)
    rows, index = [], np.full(len(points), -1)
    for i in range(len(points)):
        order = np.argsort(away[i])[:most]
        if away[i, order[0]] < _AT_STATION:
            index[i] = order[0]
        rows += [{"location": i, "station": table["icao"][int(s)], "name": table["name"][int(s)],
                  "distance_km": round(float(away[i, s]), 1),
                  "height_difference_m": round(float(sites.height[i] - held.height[s]))} for s in order]
    return pl.DataFrame(rows), index


def _apart(pooled: Pooled, points: pl.DataFrame, trait: np.ndarray, index: np.ndarray, given) -> Tuned:
    """The local layer, tuned to the locations. A location at a station gets zeros, because the station's own record
    already holds its difference."""
    if not pooled.local:
        return Tuned({}, pl.DataFrame(), pl.DataFrame(), [])
    made = tune(pooled.local, pooled.taught, Sites.of(points), trait, given)
    return replace(made, coefficients={v: np.where(index[:, None] >= 0, 0.0, c) for v, c in made.coefficients.items()})


def train_weather_model(locations, features=None, *, observations=None, config: TrainConfig | None = None) -> WeatherModel:
    """Train a model that forecasts temperature, wind speed and direction, and precipitation at ``locations``.

    ``locations`` holds rows of latitude and longitude in degrees, anywhere in the lower 48 states.

    ``features`` describes the locations by traits of any types: numbers, text, and booleans, with None for what is
    missing. Whole numbers are read as amounts, so write codes that stand for categories as text. There are two ways to
    give them:

    - A table with one row for each location: a data frame, a dict of columns, an array, or a list of rows. Its effects
      are learned from the training places within 5 km of a location, which suits a trait of the area, such as a land
      use, and from ``observations``, which a trait of the site itself needs, such as the height of a sensor.
    - A function that takes arrays of latitude and longitude and returns such a table. It is read at training places
      too, so its effects are learned from thousands of them.

    A feature that does not help at places left out ends with zero weight, and the report says so.

    ``observations`` holds readings taken at the locations: rows of location index, time in UTC, variable
    (``"temperature"`` in degrees Fahrenheit or ``"wind_speed"`` in mph), and value.
    """
    from .pool import atlas, bend, pooled_model

    config = config or TrainConfig()
    points = describe(locations)
    if features is not None and not callable(features):
        features = traits.table(features)
        if features.height != points.height:
            raise ValueError(f"features holds {features.height} rows for {points.height} locations")
    pooled, scored = pooled_model(config)
    near, index = _nearest(points, pooled.table)
    trait, _ = local.traits(points, atlas(config, Sites.of(points)))
    tuned = _apart(pooled, points, trait, index, features)
    correction, effects = Correction.none(len(points)), [tuned.effects]
    if observations is not None:
        held = features(points["latitude"].to_numpy(), points["longitude"].to_numpy()) if callable(features) else features
        correction, more = onsite.fit(points, None if held is None else traits.table(held), observations, pooled.table,
                                      pooled.messenger.kriging, tuned.coefficients)
        effects.append(more)
    report = replace(scored, stations=near, notes=scored.notes + tuned.notes + correction.notes, tuning=tuned.checks,
                     features=pl.concat([e for e in effects if e.height] or [pl.DataFrame()]))
    return WeatherModel(pooled, points, index, correction, report, config, tuned.coefficients, bend(config, Sites.of(points)), trait)
