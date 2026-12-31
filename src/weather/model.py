"""The interface: ``train_weather_model`` and what it returns."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock

import numpy as np
import polars as pl

from . import (
    amount,
    cases,
    current,
    direction,
    dist,
    drift,
    files,
    gefs,
    history,
    learn,
    live,
    local,
    near,
    onsite,
    past,
    terrain,
    validate,
)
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
class Total(Distribution):
    """Distributions of the precipitation over each window, in inches. Much of the chance often lies at zero."""

    #: The probability that at least 0.01 inch falls, the least a gauge records.
    chance: np.ndarray  # (times, locations)
    #: The distribution given that some does.
    given: np.ndarray  # (times, locations, dist.LEVELS)

    @property
    def mean(self) -> np.ndarray:
        return self.expected(lambda inches: inches)

    def expected(self, function) -> np.ndarray:
        """The mean of ``function`` of the total, which must be 0 for no precipitation. ``numpy.log1p`` is one."""
        return amount.mean_of(self.chance, self.given, function)


@dataclass(frozen=True)
class Bearing:
    """Distributions of the direction the wind comes from, in degrees clockwise from true north, one for each valid time and
    location. Each is symmetric about ``mean``. It is the distribution given that the wind has a direction at all, because
    stations report none when the air is calm or the wind is variable."""

    mean: np.ndarray  # (times, locations)
    below: np.ndarray  # (times, locations, direction.EDGES): the chance of an angle from the mean of at most each edge

    @property
    def steadiness(self) -> np.ndarray:
        """The length of the mean of the direction as a unit vector: 1 for a direction that is certain, 0 for one that could
        be anything."""
        middle = np.radians((direction.EDGES[1:] + direction.EDGES[:-1]) / 2)
        return (np.diff(self.below, axis=-1) * np.cos(middle)).sum(-1)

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
    """Forecasts for windows that start at ``target_times``: mean temperature in degrees Fahrenheit, mean wind speed in
    mph, the direction the mean wind comes from, and the total precipitation in inches.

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
    target_times: list[datetime]
    temperature: Distribution
    wind_speed: Distribution
    open_wind_speed: Distribution
    wind_direction: Bearing
    open_wind_direction: Bearing
    precipitation: Total
    #: Whether the model learned from readings later than ``issue_time``. It never does for an issue time from July 2005 on.
    weights_saw_later: bool = False
    #: The same for the layer that sets a location apart from the airports around it, which ``open_wind_speed`` and
    #: ``open_wind_direction`` do not use. It was learned from 2020 on, so it has for an issue time before July 2021.
    place_saw_later: bool = False
    #: The forecast models each time and location draws on, such as ``GEFS, NBM, HRRR``, as ``(times, locations)``.
    forecast_from: np.ndarray | None = None

    def wind_vector(self, open: bool = False) -> np.ndarray:
        """``(2, times, locations)``: the mean wind toward the east and toward the north, in mph. Its length is less than the
        mean speed, by more where the direction is less sure."""
        speed, bearing = (self.open_wind_speed, self.open_wind_direction) if open else (self.wind_speed, self.wind_direction)
        return _toward(speed.mean * bearing.steadiness, bearing.mean)

    def to_frame(self, quantiles=(0.1, 0.9), of_precipitation: dict | None = None) -> pl.DataFrame:
        """One row for each time and location, with the mean and ``quantiles`` of each amount. The first and last of
        ``quantiles`` also set the share of the chance in the arc of each direction, which runs clockwise from
        ``wind_direction_from`` to ``wind_direction_to``.

        ``of_precipitation`` adds a column for the mean of each function in it, by name, as ``Total.expected`` works it out.
        The mean of a curved function of the total is not the function of its mean."""
        times, locations = self.precipitation.chance.shape
        stamp = lambda when: np.full(times * locations, when, dtype="datetime64[us]")
        out = {"location": np.tile(np.arange(locations), times), "issue_time": stamp(self.issue_time),
               "target_time": np.repeat(np.array(self.target_times, dtype="datetime64[us]"), locations), "run": stamp(self.run)}
        share = max(quantiles) - min(quantiles) if len(quantiles) > 1 else 0.0
        for name, held in (("temperature", self.temperature), ("wind_speed", self.wind_speed),
                           ("open_wind_speed", self.open_wind_speed)):
            out |= {name: held.mean.ravel(), **{f"{name}_p{100 * q:g}": held.quantile(float(q)).ravel() for q in quantiles}}
        for name, bearing, vector in (("wind", self.wind_direction, self.wind_vector()),
                                      ("open_wind", self.open_wind_direction, self.wind_vector(open=True))):
            out[f"{name}_direction"] = bearing.mean.ravel()
            if share > 0:
                start, end = bearing.arc(share)
                out |= {f"{name}_direction_from": start.ravel(), f"{name}_direction_to": end.ravel()}
            out |= {f"{name}_to_east": vector[0].ravel(), f"{name}_to_north": vector[1].ravel()}
        rain = self.precipitation
        out |= {"precipitation_chance": rain.chance.ravel(), "precipitation": rain.mean.ravel(),
                **{f"precipitation_p{100 * q:g}": rain.quantile(float(q)).ravel() for q in quantiles},
                **{name: rain.expected(function).ravel() for name, function in (of_precipitation or {}).items()}}
        return pl.DataFrame(out).with_columns(
            forecast_from=pl.Series(self.forecast_from.ravel().tolist(), dtype=pl.String), weights_saw_later=self.weights_saw_later,
            place_saw_later=self.place_saw_later)


def _toward(speed: np.ndarray, comes_from: np.ndarray) -> np.ndarray:
    angle = np.radians(comes_from)
    return -speed * np.stack([np.sin(angle), np.cos(angle)])


@dataclass
class _Served:
    """One pooled model with everything about the locations that no run changes."""

    #: Its name, as ``pool.serving`` gives it.
    first: int | None
    pooled: Pooled
    #: The locations, with the ground of the forecast model that this one was taught on.
    points: pl.DataFrame
    apart: dict[str, np.ndarray]
    #: The layer for places away from airports, which can come from another model than the rest.
    local: dict
    setting: direction.Setting | None
    ground: Ground
    network: Network
    known: direction.Known
    #: The stations whose latest readings bear on the locations.
    near: np.ndarray
    #: Whether the layer for places away from airports learned from every year.
    place_saw_later: bool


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
    #: The features the caller gave as a table. The layer of a historical forecast is tuned to them again.
    given: pl.DataFrame | None = None

    def __post_init__(self):
        self._held: dict[int | None, _Served] = {}
        self._lock = Lock()
        self._forecasts: dict[tuple, current.Expected] = {}

    def predict(self, target_times, issue_time: datetime | None = None, hrrr: bool = True) -> Forecast:
        """Forecast the 3-hour window that starts at each of ``target_times``, from what was known at ``issue_time``.

        Times are in UTC. One with a zone is converted, and one without is taken as UTC. A window must start between 7 hours
        and 381 hours after the run it is forecast from began, which is about 1 hour to 15 days after ``issue_time``.

        ``issue_time`` defaults to the present. For one in the past, the forecast comes from a model that learned only from
        readings before it, so its errors are those of a real forecast. ``issue_time`` can go back to December 1984. Before
        July 2005 there is no such model, and ``weights_saw_later`` in the result is true.

        The runs before September 24, 2020, are NOAA's reforecasts: a later model run again on the weather of the time, which
        does better than what NOAA had then. The years 2000 to 2019 have the model of 2020, and the rest that of 2012.

        Windows that start up to 45 hours after the run began also draw on NOAA's 3 km HRRR model, for issue times from July
        2022 on. It takes about 5 MB for each hour read, or up to 40 MB for one window. ``hrrr=False`` goes without it. Where a run
        of HRRR is missing, the forecast is what it would be without, and ``forecast_from`` in the result says so.
        """
        issue = live.now() if issue_time is None else _utc(issue_time)
        run, lead = self._lead(issue, times := _times(target_times))
        return self._from(self._serve(issue), issue, run, lead, times, hrrr=hrrr)

    def forecast_current(self, target_times, hrrr: bool = True) -> Forecast:
        """Forecast each of ``target_times`` from the newest run there is."""
        return self.predict(target_times, hrrr=hrrr)

    def forecast_historical(self, issue_time: datetime, target_times, hrrr: bool = True) -> Forecast:
        """Forecast each of ``target_times`` as it could have been forecast at ``issue_time``. ``predict`` says how far back
        that goes and what the model had learned from. For what the weather then was, call ``history``."""
        return self.predict(target_times, issue_time, hrrr)

    def forecast_batch(self, asks, quantiles=(0.1, 0.9), of_precipitation: dict | None = None, parallel: int = 4,
                       hrrr: bool = True) -> pl.DataFrame:
        """Forecasts for many combinations at once, each GEFS run read once.

        ``asks`` is a table with a row for each forecast: ``location``, the position of a location in the model;
        ``target_time``; and ``issue_time``, without which every forecast is current. What comes back is ``asks`` with the
        columns of ``Forecast.to_frame``, row for row. Where NOAA has lost the run of an issue time, they are null.

        ``parallel`` is the number of runs read at a time, and ``hrrr`` is as in ``predict``.
        """
        asks = asks if isinstance(asks, pl.DataFrame) else pl.DataFrame(asks)
        place = self._places(asks, "target_time")
        target = _times(asks["target_time"].to_list())
        present = live.now()
        issue = _times(asks["issue_time"].to_list()) if "issue_time" in asks.columns else [present] * len(target)
        found: dict[datetime, datetime | None] = {}
        with ThreadPoolExecutor(12) as pool:
            distinct = sorted(set(issue))
            for when, run in zip(distinct, pool.map(_run_or_none, distinct)):
                found[when] = run
        groups: dict[tuple, list[int]] = {}
        for k, when in enumerate(issue):
            if found[when] is not None:
                _check(found[when], [target[k]])
                groups.setdefault((found[when], pool_serving(self.pooled, when)), []).append(k)

        def one(group: tuple[tuple, list[int]]) -> pl.DataFrame:
            (run, first), rows = group
            where = np.unique(place[rows])
            times = sorted({target[k] for k in rows})
            made = self._from(self._serve_as(first), issue[rows[0]], run, _check(run, times), times, where, hrrr)
            at = {t: i for i, t in enumerate(times)}
            pick = np.array([at[target[k]] for k in rows]) * len(where) + np.searchsorted(where, place[rows])
            return made.to_frame(quantiles, of_precipitation)[pick].drop("location", "issue_time", "target_time").with_columns(_row=pl.Series(rows))

        # Models are read and carried to the locations one at a time, ahead of the runs that share them.
        for first in {first for _, first in groups}:
            self._serve_as(first)
        with ThreadPoolExecutor(parallel) as pool:
            parts = list(pool.map(one, sorted(groups.items(), key=lambda g: g[0][0])))
        lost = len(issue) - sum(len(rows) for rows in groups.values())
        if lost:
            warnings.warn(f"NOAA holds no run for {lost} of {len(issue)} rows, whose forecasts are null", stacklevel=2)
        out = asks.with_row_index("_row").with_columns(pl.col("_row").cast(pl.Int64), issue_time=pl.Series(issue, dtype=pl.Datetime("us")),
                                                       target_time=pl.Series(target, dtype=pl.Datetime("us")))
        if not parts:
            return out.drop("_row")
        return out.join(pl.concat(parts), on="_row", how="left", maintain_order="left").drop("_row")

    def history(self, start: datetime, end: datetime, gusts: bool = False, hrrr: bool = False) -> pl.DataFrame:
        """The weather that came at each location, for every hour from ``start`` through ``end``, back to 1979. For what was
        forecast, call ``forecast_historical``.

        Times are in UTC, temperature in degrees Fahrenheit, wind in mph, and precipitation in inches over the hour before.
        As in a forecast, ``wind_speed`` and ``wind_direction`` are the wind at the location itself, and ``open_wind_speed``
        and ``open_wind_direction`` the wind an airport there would measure. The parts toward the east and the north are
        shorter together than the speed, by more where the direction is less sure.

        The open wind is made the same way in every year, so it suits a comparison across years. The rest changes its
        source, which ``temperature_from``, ``wind_from``, and ``open_wind_from`` name. ``history`` in the package
        describes the sources, and ``docs/results.md`` their errors at stations left out.

        ``gusts`` adds ``open_wind_gust``, the highest wind an airport there would have had in the 10 minutes before its
        report. It also adds ``uncorrected_wind_gust``, the gust as its source gives it, and ``wind_gust_from``, which names
        that source.

        ``hrrr`` averages in NOAA's 3 km HRRR model from August 2014 on, which brings the wind and its direction closer to
        the truth. The wind keeps ERA5's level in every year, but it follows the weather more closely after that month than
        before it. ``uncorrected_wind_gust`` is then HRRR's.

        A year takes about 1.5 GB of transfer, however many locations there are, and each location adds about 0.2 GB. Gusts
        take another 16 GB, and HRRR takes about 50 GB, or 6 MB for each hour asked for.
        """
        first, last = _utc(start), _utc(end)
        if last < first:
            raise ValueError(f"the end ({end}) is before the start ({start})")
        first = first.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1) * (first.minute + first.second + first.microsecond > 0)
        hours = np.arange(cases.hours_since(first), cases.hours_since(last) + 1)
        return history.to_frame(self._past(hours, gusts=gusts, hrrr=hrrr), hours)

    def history_batch(self, asks, gusts: bool = False, hrrr: bool = False) -> pl.DataFrame:
        """``history`` for many combinations of location and hour, each file read once.

        ``asks`` is a table with a row for each: ``location``, the position of a location in the model, and ``time``, a whole
        hour. What comes back is ``asks`` with the columns of ``history``, row for row.
        """
        asks = asks if isinstance(asks, pl.DataFrame) else pl.DataFrame(asks)
        place, times = self._places(asks, "time"), _times(asks["time"].to_list())
        if any(t.minute or t.second or t.microsecond for t in times):
            raise ValueError("time must be a whole hour")
        hours, row = np.unique([cases.hours_since(t) for t in times], return_inverse=True)
        out = asks.with_columns(time=pl.Series(times, dtype=pl.Datetime("us")))
        if not len(hours):
            return out
        wanted = np.zeros((len(hours), len(self.points)), bool)
        wanted[row, place] = True
        found = history.to_frame(self._past(hours, wanted, gusts, hrrr), hours)[row * len(self.points) + place]
        return out.hstack(found.drop("location", "time"))

    def _past(self, hours: np.ndarray, wanted: np.ndarray | None = None, gusts: bool = False, hrrr: bool = False,
              ) -> dict[str, np.ndarray]:
        from .pool import past_weather

        if len(hours) and cases.EPOCH + timedelta(hours=int(hours[0])) < history.FIRST:
            raise ValueError(f"the record begins on {history.FIRST:%B %-d, %Y}")
        if len(hours) and cases.EPOCH + timedelta(hours=int(hours[-1])) > live.now():
            raise ValueError("history ends at the present. For a time to come, call predict")
        sites = Sites.of(self.points)
        out = history.reconstruct(past_weather(self.config), self.pooled.table, sites, self.trait, self.index, self._nudge(sites), hours,
                                  wanted, gusts, hrrr)
        out["t"] += self.correction.shift
        for name in ("wind", "vector"):
            out[name] *= self.correction.ratio
        return out

    def _nudge(self, sites: Sites) -> dict[str, np.ndarray]:
        """What the caller's features add to a place's difference in the forecasts, which holds for its weather as well."""
        return {v: np.where(self.index[:, None] >= 0, 0.0, c - self.pooled.local[v].surface.at(sites, self.trait))
                for v, c in self.apart.items()}

    def current(self) -> pl.DataFrame:
        """The weather at this moment at each location, from the airports' newest reports, one row for each.

        ``time`` is the present, in UTC. ``temperature`` is in degrees Fahrenheit and wind is in mph. ``wind_speed`` is the wind at the
        location itself, and ``open_wind_speed`` what an airport there would measure. ``open_wind_direction`` and
        ``wind_direction`` are equal, because what a place adds to the direction of ``history`` gained nothing here.

        ``falling`` is ``"rain"``, ``"snow"``, or ``"nothing"``, where snow takes in ice, and ``falling_chance`` is the chance that anything
        falls. They come from NOAA's radars and the reports nearby.

        Every location draws on many airports. ``temperature_time`` and ``wind_time`` are when the one that counts most took its
        reading, and ``temperature_station`` and ``wind_station`` name it. ``falling_time`` is the time of the radar's picture, or
        null where the radars don't reach.

        The first call in an hour reads two forecasts, about 35 MB in all, and takes about 10 seconds. Later ones take about one.
        """
        at = live.now()
        minute, hours = (at - cases.EPOCH) / timedelta(minutes=1), current.hours_for(at - timedelta(minutes=current.OLDEST), at)
        sites, everyone = Sites.of(self.points), Sites.of(self.pooled.table)
        with ThreadPoolExecutor(3) as pool:
            heard, seen = pool.submit(current.reports, self.pooled.table, at), pool.submit(current.radar, sites, at)
            said, heard, (picture, share, covered) = self._expected(at, hours), heard.result(), seen.result()
        carried = current.listen(self._learned(), everyone, sites, self.index, said, heard)
        now = {v: current.between(said.points[v], hours, minute) + c.left @ c.weights for v, c in carried.items()}
        t = now["t"] + current.between(said.warmer, hours, minute) + self.correction.shift
        open_wind = np.maximum(now["wind"], 0)
        wind = open_wind * current.between(said.ratio, hours, minute) * self.correction.ratio
        turned = np.degrees(np.arctan2(*now["vector"])) % 360
        chance, frozen = current.falling(heard, everyone, sites, (t - 32) / 1.8, minute, share, covered)
        kind = np.where(chance < current.SAID, "nothing", np.where(frozen > 0.5, "snow", "rain"))
        out = {"location": np.arange(len(sites)), "time": [at] * len(sites), "temperature": t, "open_wind_speed": open_wind,
               "open_wind_direction": turned, "wind_speed": wind, "wind_direction": turned, "falling": kind, "falling_chance": chance}
        for name, c in (("temperature", carried["t"]), ("wind", carried["wind"])):
            most = c.report[np.abs(c.weights).argmax(0)]
            out[f"{name}_time"] = [cases.EPOCH + timedelta(minutes=float(m)) for m in heard.minute[most]]
            out[f"{name}_station"] = self.pooled.table["icao"].to_numpy()[heard.station[most]].astype(str)
        out["falling_time"] = pl.Series([picture if c else None for c in covered], dtype=pl.Datetime("us"))
        return pl.DataFrame(out).with_columns(pl.col(pl.Float32, pl.Float64).cast(pl.Float64).fill_nan(None))

    def current_table(self, start: datetime, end: datetime) -> tuple[pl.DataFrame, pl.DataFrame]:
        """What ``current`` needs besides the airports' reports, for every whole hour around ``start`` to ``end``, which can lie up to
        a day ahead. A program with no Python can then work out the weather by itself:

        1. For each airport of a location in the second table, take its newest report, and subtract what the table expects at the
           minute of the report. Draw a straight line between whole hours. Leave out a report more than two hours old.
        2. Multiply each difference by the airport's weight, and add the sum to what the first table expects at the location now. That
           gives ``temperature``, ``open_wind_speed``, ``open_wind_to_east``, and ``open_wind_to_north``.
        3. Multiply ``open_wind_speed`` by ``wind_ratio`` to get ``wind_speed``.

        The first table has a row for each ``location`` and ``time``, and the second for each ``location``, ``station``, and ``time``. The
        weights suit the airports that report when the table is made. A table made 6 hours ahead has a slightly larger miss.
        """
        at, first, last = live.now(), _utc(start), _utc(end)
        if last < first:
            raise ValueError(f"the end ({end}) is before the start ({start})")
        if not at - timedelta(hours=3) <= first or last > at + timedelta(days=1):
            raise ValueError("current_table covers the present and the day ahead")
        hours = current.hours_for(first, last)
        around = current.hours_for(min(first, at - timedelta(minutes=current.OLDEST)), max(last, at))
        sites, everyone, table = Sites.of(self.points), Sites.of(self.pooled.table), self.pooled.table
        heard, said = current.reports(table, at), self._expected(at, around)
        carried, rows = current.listen(self._learned(), everyone, sites, self.index, said, heard), np.searchsorted(around, hours)
        when, n = [cases.EPOCH + timedelta(hours=int(h)) for h in hours], len(sites)
        there = lambda x: x[..., rows, :].reshape(*x.shape[:-2], -1)
        points = pl.DataFrame({
            "location": np.tile(np.arange(n), len(hours)), "time": [w for w in when for _ in range(n)],
            "temperature": there(said.points["t"] + said.warmer + self.correction.shift), "open_wind_speed": there(said.points["wind"]),
            "open_wind_to_east": -there(said.points["vector"])[0], "open_wind_to_north": -there(said.points["vector"])[1],
            "wind_ratio": there(said.ratio * self.correction.ratio)})
        weight = {v: np.zeros((len(table), n)) for v in carried}
        for v, c in carried.items():
            weight[v][heard.station[c.report]] = c.weights
        station, place = np.nonzero(sum(np.abs(w) for w in weight.values()) > 1e-4)
        airports = pl.concat([pl.DataFrame({
            "location": place, "station": table["icao"].to_numpy()[station].astype(str), "time": [w] * len(place),
            "temperature": said.airports["t"][k, station], "wind_speed": said.airports["wind"][k, station],
            "wind_to_east": -said.airports["vector"][0, k, station], "wind_to_north": -said.airports["vector"][1, k, station],
            "temperature_weight": weight["t"][station, place], "wind_speed_weight": weight["wind"][station, place],
            "wind_direction_weight": weight["vector"][station, place]}) for k, w in zip(rows, when)])
        clean = pl.col(pl.Float32, pl.Float64).cast(pl.Float64).fill_nan(None)
        return points.with_columns(clean).sort("location", "time"), airports.with_columns(clean).sort("location", "station", "time")

    def _learned(self) -> dict[str, past.Past]:
        from .pool import past_weather

        return past_weather(self.config)

    def _expected(self, at: datetime, hours: np.ndarray) -> current.Expected:
        """What the newest forecasts say at ``hours``. The last few answers are kept, because a run lasts an hour."""
        run, newest = current.runs(at)
        key = run, newest, int(hours[0]), int(hours[-1])
        with self._lock:
            if key not in self._forecasts:
                sites = Sites.of(self.points)
                made = current.expected(self._learned(), Sites.of(self.pooled.table), sites, self.trait, self.index, self._nudge(sites),
                                        hours, run, newest)
                self._forecasts = dict([*self._forecasts.items()][-3:]) | {key: made}
            return self._forecasts[key]

    def _places(self, asks: pl.DataFrame, when: str) -> np.ndarray:
        lacks = {"location", when} - set(asks.columns)
        if lacks:
            raise ValueError(f"asks needs a column named {min(lacks)}")
        place = asks["location"].to_numpy()
        if len(place) and (place.dtype.kind not in "iu" or place.min() < 0 or place.max() >= len(self.points)):
            raise ValueError(f"location must be a whole number from 0 to {len(self.points) - 1}, the position of a location in the model")
        return place

    # Which model serves an issue time ------------------------------------------------------------------------------

    def _lead(self, issue: datetime, times: list[datetime]) -> tuple[datetime, np.ndarray]:
        run = live.newest_run(issue)
        return run, _check(run, times)

    def _serve(self, issue: datetime) -> _Served:
        return self._serve_as(pool_serving(self.pooled, issue))

    def _serve_as(self, first: int | None) -> _Served:
        """The model whose first season is ``first``, or the newest for None, carried to the locations and kept."""
        with self._lock:
            if first not in self._held:
                self._held[first] = self._carry(first)
            return self._held[first]

    def _carry(self, first: int | None) -> _Served:
        from .pool import past_model

        pooled, points = self.pooled if first is None else past_model(self.config, first), self.points
        if first == validate.BEFORE:
            older = Sampler(points["latitude"].to_numpy(), points["longitude"].to_numpy())
            points = points.with_columns(model_height=pl.Series(gefs.older_terrain(older).astype(float)))
        ground = replace(Ground.of(points), bend=self.bend)
        # A model from before 2021 has no layer of its own for places away from airports, and borrows the newest.
        borrows = first is not None and not pooled.local
        source = self.pooled if borrows else pooled
        apart = self.apart if borrows or first is None else _apart(pooled, self.points, self.trait, self.index, self.given).coefficients
        network = Network(ground, Normals.carry(pooled.climate, ground.sites, self.index), None)
        for variable, fitted in pooled.fitted.items():
            for which, offsets in fitted.offsets.items():
                network.offsets[variable, which] = offsets.carry(ground.sites, self.index)
        near = np.union1d(pooled.messenger.reach(ground.sites, ("gap_t", "gap_wind"), 16),
                          pooled.compass.messenger.reach(ground.sites, direction.GAPS[:1], 16))
        corrected = bool(np.any(self.correction.shift != 0) or np.any(self.correction.ratio != 1))
        return _Served(first, pooled, points, apart, source.local, source.compass.apart, ground, network,
                       pooled.compass.know(ground, self.index, None), near, borrows or (first is not None and corrected))

    # One run ---------------------------------------------------------------------------------------------------------

    def _from(self, served: _Served, issue: datetime, run: datetime, lead: np.ndarray, times: list[datetime],
              where: np.ndarray | None = None, hrrr: bool = True) -> Forecast:
        """The forecast from one run, at the locations ``where`` or at all of them."""
        pooled, table, m, width = served.pooled, served.pooled.table, len(served.pooled.table), self.config.window
        first, last = cases.BANDS[0][0], cases.BANDS[-1][1]
        take = lambda name: np.concatenate([table[name].to_numpy(), served.points[name].to_numpy()])
        sampler = Sampler(take("latitude"), take("longitude"))
        steps = live.read_run(run, sampler, take("model_height"), live.steps_for(lead, width, run))
        windows = cases.forecast_windows(steps, first, last, width)[lead - first]
        batch = self._batch(run, lead, windows[:, :, m:])
        if pooled.fitted["t"].blend is None:
            learn.without_nbm(batch), direction.blank_nbm(batch)
        else:
            blend, vectors = self._blend(served, run, steps[:, :, :m], windows, lead, m)
            batch.frame |= {name: blend[:, k].ravel() for k, name in enumerate(BLEND)}
            batch.frame |= {"nbm_x": vectors[0].ravel(), "nbm_y": vectors[1].ravel()}
            batch.frame["nbm_direction"] = np.where(np.isfinite(batch.frame["nbm_wind"]), direction.degrees(vectors.reshape(2, -1)), np.nan)
        gap, turned = self._gaps(served, run, steps[:, :, :m])
        sites = served.ground.sites
        network = replace(served.network, state=self._carried(pooled, pooled.messenger, served.near, gap, sites))
        known = replace(served.known, state=self._carried(pooled, pooled.compass.messenger, served.near, turned, sites))
        chosen = np.arange(len(self.points)) if where is None else where
        batch = batch[np.isin(batch.point, chosen)]
        shape, out = (len(lead), len(chosen)), {}
        # A station's own record already holds what its place does to the wind.
        compass, away = replace(pooled.compass, apart=served.setting), self.index[batch.point] < 0
        said = {variable: learn.answer(pooled, variable, batch, network) for variable in learn.VARIABLES}
        way = direction.middle(compass, batch, known)
        stage, held = self._hrrr(served, run, lead, chosen) if hrrr else (None, None)
        if stage is not None:
            held |= near.table(batch.frame, sites, self.trait, batch.point, said, *way)
        used = np.zeros(len(batch), bool) if stage is None else near.reached(held)

        def kinds(at_place: bool):
            """The rows that HRRR reaches, and what they read as there."""
            for kind, some in ((near.OWN, ~away), (near.PLACE if at_place else near.OPEN, away)):
                rows = np.flatnonzero(used & some)
                if len(rows):
                    yield kind, rows, {k: v[rows] for k, v in held.items()}

        def shaped(variable: str, at: np.ndarray, scale: np.ndarray, levels: np.ndarray, at_place: bool) -> np.ndarray:
            at, scale, levels = (a.astype(float) for a in (at, scale, levels))
            for kind, rows, f in kinds(at_place):
                at[rows], scale[rows], levels[rows] = stage.amounts(
                    variable, kind, f, at[rows], scale[rows], near.mean_of(variable, at[rows], scale[rows], levels[rows]))
            return learn.quantiles(variable, at, scale, levels).reshape(*shape, -1)

        for variable, (at, scale, levels) in said.items():
            if variable == "wet":
                at, levels = at.astype(float), levels.astype(float)
                for kind, rows, f in kinds(False):
                    at[rows], levels[rows] = stage.rain(kind, f)
                chance, given = 1 / (1 + np.exp(-at)), levels / 25.4
                out[variable] = Total(amount.totals(chance, given).reshape(*shape, -1), chance.reshape(shape), given.reshape(*shape, -1))
                continue
            if variable == "wind":
                out["open"] = Distribution(shaped(variable, at, scale, levels, False))
            if variable in served.apart and variable in served.local:
                at, scale = served.local[variable].move(batch, sites.longitude, served.apart[variable], at, scale)
            q = shaped(variable, at, scale, levels, True)
            out[variable] = Distribution(q + self.correction.shift[chosen][None, :, None] if variable == "t"
                                         else q * self.correction.ratio[chosen][None, :, None])
        for name, at_place in (("open_direction", False), ("direction", True)):
            center, below = direction.answer(compass, batch, known, self.trait if at_place else None, self.index < 0, way)
            for kind, rows, f in kinds(at_place):
                ahead, sure = way[0][:, rows], way[1][rows]
                if kind == near.PLACE and compass.apart is not None:
                    ahead, sure = direction.set_down(compass, batch[rows], sites, self.trait, ahead, sure)
                center[rows], below[rows] = stage.direction(kind, f, direction.concentration(sure) * ahead)
            out[name] = Bearing(center.reshape(shape), below.reshape(*shape, -1))
        blended = np.any([learn.has_nbm(batch, v) for v in learn.VARIABLES], axis=0)
        drawn = np.array(["GEFS", "GEFS, NBM", "GEFS, HRRR", "GEFS, NBM, HRRR"])[blended + 2 * used]
        return Forecast(issue, run, times, out["t"], out["wind"], out["open"], out["direction"], out["open_direction"], out["wet"],
                        cases.hours_since(issue) < pooled.until, served.place_saw_later, drawn.reshape(shape))

    def _hrrr(self, served: _Served, run: datetime, lead: np.ndarray, chosen: np.ndarray) -> tuple[near.Near | None, dict[str, np.ndarray]]:
        """What HRRR adds to the forecasts of one model, and its columns for each lead and location."""
        from .pool import hrrr_stage

        if run < near.FIRST or lead.min() > near.LAST:
            return None, {}
        stage = hrrr_stage(self.config, served.first)
        if stage is None:
            return None, {}
        at = served.points[chosen]
        return stage, {k: v.ravel() for k, v in near.read(run, lead, at["latitude"].to_numpy(), at["longitude"].to_numpy()).items()}

    def _batch(self, run: datetime, lead: np.ndarray, windows: np.ndarray) -> Batch:
        n = windows.shape[2]
        frame = {name: windows[:, k].ravel() for k, name in enumerate(FORECAST)}
        frame["init"] = np.full(len(lead) * n, cases.hours_since(run), np.int32)
        frame["lead"] = np.repeat(lead, n).astype(np.int16)
        gone = [k for k in ("t", "speed", "rain") if not np.isfinite(frame[k]).all()]
        if gone:
            raise LookupError(f"the GEFS run of {run:%Y-%m-%d %H}Z lacks steps these times need. Ask with an issue_time six "
                              "hours earlier.")
        point = np.tile(np.arange(n), len(lead))
        return Batch(frame, point, np.where(self.index >= 0, OWN, AWAY).astype(np.int8)[point], np.zeros(len(point), int))

    def _blend(self, served: _Served, run: datetime, steps: np.ndarray, windows: np.ndarray, lead: np.ndarray, m: int,
               ) -> tuple[np.ndarray, np.ndarray]:
        """NBM at the locations, carried from the stations with bulletins, and its wind as ``(2, leads, locations)``."""
        pooled, sites = served.pooled, served.ground.sites
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            at_stations, contrast, vectors = live.blend(run, pooled.table, steps, cases.BANDS[0][0], cases.BANDS[-1][1],
                                                        self.config.window)
        at_stations = at_stations[lead - cases.BANDS[0][0]]
        columns = {name: at_stations[:, k] for k, name in enumerate(BLEND)} | {"lead": lead[:, None]}
        excess = pooled.drift.excess(np.array([cases.hours_since(run)]), contrast[None])
        drift.settle(columns, np.zeros((len(lead), 1), int), excess, run.hour, pooled.table["longitude"].to_numpy())
        at_stations = np.stack([columns[name] for name in BLEND], axis=1)
        held = pooled.bulletins
        weights = [k.weights(sites)[0] for k in held.kriging]
        out = held.carry(at_stations, windows[:, :, :m], held.hidden(), (weights, windows[:, :, m:]))
        here = np.flatnonzero(self.index >= 0)
        own = at_stations[:, :, self.index[here]]
        out[:, :, here] = np.where(np.isfinite(own), own, out[:, :, here])
        vectors, vanes = vectors[:, lead - cases.BANDS[0][0]], pooled.compass.vanes
        turned = vanes.carry(vectors, windows[:, :, :m], vanes.kriging.leave_one_out()[0],
                             (vanes.kriging.weights(sites)[0], windows[:, :, m:]))
        own = vectors[:, :, self.index[here]]
        turned[:, :, here] = np.where(np.isfinite(own), own, turned[:, :, here])
        return out, turned

    def _gaps(self, served: _Served, run: datetime, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far the latest reading at each station that bears on the locations stood from the forecast, and the same for
        the wind as a vector."""
        read = live.readings(served.pooled.table, served.near, run + timedelta(hours=4), 3)
        turned = cases.vector_gap(steps, cases.hourly_vectors(read[:, 1], read[:, 2]))
        return np.stack(cases.gap_of(steps, read)), turned

    def _carried(self, pooled: Pooled, messenger: learn.Messenger, near: np.ndarray, gap: np.ndarray, sites: Sites) -> learn.State:
        """``(2, stations)`` gaps at the stations read, carried to the locations. With too few of them there are none."""
        state = np.full((1, len(pooled.table), len(gap)), np.nan)
        state[0] = gap.T
        heard = near[np.isfinite(gap[:, near]).any(0)]
        heard = heard[np.isin(heard, messenger.stations)]
        if len(heard) < 5:
            return learn.State(np.zeros((2, 1, len(self.points), len(gap)), np.float32), messenger.names)
        index = np.where(np.isin(self.index, heard), self.index, -1)
        return messenger.only(heard).carry(state, sites, index)

    def save(self, path: str | Path) -> None:
        """Write the model to one file."""
        files.save(path, self)

    @classmethod
    def load(cls, path: str | Path) -> WeatherModel:
        out = files.load(path)
        if not isinstance(out, cls):
            raise TypeError(f"{path} holds a {type(out).__name__}, not a WeatherModel")
        return out


def pool_serving(pooled: Pooled, issue: datetime) -> int | None:
    from .pool import serving

    return serving(pooled.until, issue)


def _run_or_none(issue: datetime) -> datetime | None:
    """The newest run a caller has at ``issue``, or None where NOAA has lost it."""
    try:
        return live.newest_run(issue)
    except LookupError:
        return None


def _times(given) -> list[datetime]:
    return [_utc(t) for t in (given if np.iterable(given) else [given])]


def _check(run: datetime, times: list[datetime]) -> np.ndarray:
    """The lead of each time in hours, once every one is known to lie on the hour and within reach of ``run``."""
    lead = np.array([(t - run) / timedelta(hours=1) for t in times])
    first, last = cases.BANDS[0][0], cases.BANDS[-1][1]
    wrong = [t for t, h in zip(times, lead) if not first <= h <= last or h != int(h)]
    if wrong:
        begin, end = run + timedelta(hours=first), run + timedelta(hours=last)
        raise ValueError(f"can't forecast {wrong[0]:%Y-%m-%d %H:%M} from the run of {run:%Y-%m-%d %H}Z. A window must "
                         f"start on the hour from {begin:%Y-%m-%d %H}:00 to {end:%Y-%m-%d %H}:00 UTC.")
    return lead.astype(int)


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
    return WeatherModel(pooled, points, index, correction, report, config, tuned.coefficients, bend(config, Sites.of(points)), trait,
                        None if callable(features) else features)
