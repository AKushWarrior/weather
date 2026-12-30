"""What HRRR adds to a forecast for the next two days.

The rest of the model reads GEFS, whose grid is about 50 km, and NBM at airports. HRRR's grid is 3 km. Its runs at 00, 06, 12,
and 18 UTC reach 48 hours, and those at the hours between reach 18. A forecast reads two of them. The long run started with
the GEFS run. The fresh one started 4 hours later and is out by the issue time, and it reaches windows that start up to 19
hours after the GEFS run.

``Near`` works in two steps:

1. ``Alone`` is a forecast from HRRR alone. Trees learn from readings what HRRR gets wrong by hour, season, and ground.
2. A weighted sum moves the finished forecast of the rest of the model toward it. For temperature and wind the sum has no
   constant and no term for the hour of its own, only shares of the distance between the two forecasts.

HRRR errs much the same way every year, and the rest of the model does not: its errors drift with GEFS and with the seasons it
learned from. A sum with constants of its own learned to undo an error of the first training year, and went on undoing it after
the error had shrunk.

The sum learns from forecasts by models that had not seen the weather they forecast, and from forecasts by ``Alone`` that had not
seen the station or the week. A model's fit to its own training cases looks better than its forecasts are.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
from scipy.ndimage import uniform_filter

from . import amount, direction, dist, hrrr, learn, local, parent
from .cases import CALM, MPH, WET, season
from .direction import clockwise, unit
from .place import Sites

#: The last window HRRR reaches, by the hours from the start of the GEFS run to the start of the window.
LAST = 45
#: For each run read: the hours it starts after the GEFS run, and the last window it reaches.
RUNS = {"long": (0, LAST), "fresh": (4, 19)}
#: The first run of the version that reaches 48 hours. The training cases start there.
FIRST = hrrr.VERSIONS[-1]
#: How a point is read: by the station's own record, over open ground as an airport there would be, or as the place it is.
OWN, OPEN, PLACE = "own", "open", "place"
KINDS = (OWN, OPEN, PLACE)

#: Half the width, in cells, of the boxes that each field is averaged over. The fresh run is read over fewer.
_BOXES = {"long": (0, 2, 10), "fresh": (0, 2)}
_RAIN_BOXES = (0, 2, 7, 20)
_ALWAYS = (":TMP:2 m above ground:", ":UGRD:10 m above ground:", ":VGRD:10 m above ground:")
_EXTRA = (":GUST:surface:", ":DPT:2 m above ground:", ":TCDC:entire atmosphere:")


def _named(name: str, box: int) -> str:
    return f"{name}_{box}" if box else name


_RAINS = (*(_named("rain", b) for b in _RAIN_BOXES), *(_named("wet", b) for b in _RAIN_BOXES if b))
#: What is read of each run: degrees Fahrenheit, mph, mm, and percent. ``x`` and ``y`` are the wind as a vector toward where it
#: comes from, east and north. ``wet`` is the share of a box that gets at least 0.01 inch.
CHANNELS = {run: (*(_named(c, b) for b in _BOXES[run] for c in ("t", "speed", "x", "y")), *(("gust", "dew", "cloud") if run == "long" else ()),
                  *_RAINS) for run in RUNS}
COLUMNS = tuple(f"{run}_{c}" for run in RUNS for c in CHANNELS[run])
#: The ground at a point, as the first traits of ``local.traits`` describe it.
GROUND = tuple(f"ground_{n}" for n in ("height", "lift", "lift_squared", "rough", "shore", *local.LAY))
#: What trees read of the rest of the model besides.
_PLAIN = ("t", "t_scale", "wind", "wind_scale", "chance", "amount", "gefs_speed", "gefs_rh", "gefs_rain")


# Reading the runs ---------------------------------------------------------------------------------------------------


def read(run: datetime, lead: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, parallel: int = 5) -> dict[str, np.ndarray]:
    """``COLUMNS`` for the 3-hour windows that start ``lead`` hours after the GEFS run at ``run``, as ``(leads, points)``. A
    window or a point that a run does not reach, or that the archive lacks, is NaN."""
    lead, latitude, longitude = np.asarray(lead), np.asarray(latitude, float), np.asarray(longitude, float)
    row, column = hrrr.GRID.cell(latitude, longitude)
    away = (row < 0) | (column < 0) | (row > hrrr.GRID.rows - 1) | (column > hrrr.GRID.columns - 1)
    # The grid's north leans from true north by this angle.
    lean = np.sin(np.radians(hrrr.GRID.cone)) * np.radians(longitude - hrrr.GRID.center)
    at = lambda f, box: hrrr.GRID.at(uniform_filter(f, 2 * box + 1, mode="nearest") if box else f, latitude, longitude)
    weight = np.array([0.5, 1, 1, 0.5]) / 3
    out = {name: np.full((len(lead), len(latitude)), np.nan, np.float32) for name in COLUMNS}
    if run < FIRST:
        return out

    for which, (late, last) in RUNS.items():
        def hour(step: int, which=which, start=run + timedelta(hours=late)) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
            wanted = (*_ALWAYS, f":APCP:surface:{step - 1}-{step} hour acc", *(_EXTRA if which == "long" else ()))
            found = hrrr.read(start, step, wanted)
            if found is None:
                return None
            t, x, y, rain, *extra = found
            made, speed = {}, np.hypot(x, y)
            for box in _BOXES[which]:
                a, b = at(x, box), at(y, box)
                made |= {_named("t", box): (at(t, box) - 273.15) * 1.8 + 32, _named("speed", box): at(speed, box) * MPH,
                         _named("x", box): -(np.cos(lean) * a + np.sin(lean) * b) * MPH,
                         _named("y", box): -(np.cos(lean) * b - np.sin(lean) * a) * MPH}
            if extra:
                made |= {"gust": at(extra[0], 0) * MPH, "dew": (at(extra[1], 0) - 273.15) * 1.8 + 32, "cloud": at(extra[2], 0)}
            return made, rain.astype(np.float32)

        some = np.flatnonzero((lead <= last) & (lead > late))
        steps = sorted({int(h) - late + k for h in lead[some] for k in range(4)})
        with ThreadPoolExecutor(parallel) as pool:
            held = dict(zip(steps, pool.map(hour, steps)))
        for i in some:
            four = [held[int(lead[i]) - late + k] for k in range(4)]
            if any(f is None for f in four):
                continue
            made = {name: sum(w * f[0][name] for w, f in zip(weight, four)) for name in four[0][0]}
            # Each total is that of the hour before, so the first hour read has none of the window's rain.
            rain = np.maximum(sum(f[1] for f in four[1:]), 0)
            wet = (rain >= amount.LEAST).astype(np.float32)
            made |= {_named("rain", b): at(rain, b) for b in _RAIN_BOXES} | {_named("wet", b): at(wet, b) for b in _RAIN_BOXES if b}
            for name, value in made.items():
                out[f"{which}_{name}"][i] = np.where(away, np.nan, value)
    return out


def table(frame: dict[str, np.ndarray], sites: Sites, trait: np.ndarray, point: np.ndarray, said: dict[str, tuple], center: np.ndarray,
          sure: np.ndarray) -> dict[str, np.ndarray]:
    """What ``Near`` reads of the rest of the model for a set of cases. ``frame`` holds the columns of ``Batch.frame``, and
    ``point`` the position of each case in ``sites`` and in ``trait``, which ``local.traits`` gives. ``said`` has the answers
    of ``learn.answer``, and ``center`` and ``sure`` those of ``direction.middle``. All of them are for open ground."""
    eta = direction.concentration(sure) * center
    return {"init": frame["init"], "lead": frame["lead"], "latitude": sites.latitude[point], "longitude": sites.longitude[point],
            **{name: trait[point, i] for i, name in enumerate(GROUND)}, "t": said["t"][0], "t_scale": said["t"][1],
            "wind": said["wind"][0], "wind_scale": said["wind"][1], "chance": said["wet"][0], "amount": dist.mean_of(said["wet"][2]),
            "x": eta[0], "y": eta[1], "gefs_speed": frame["speed"], "gefs_rh": frame["rh"], "gefs_rain": frame["rain"]}


def mean_of(variable: str, where: np.ndarray, scale: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """The mean of each forecast of temperature or wind, from what ``learn.answer`` gives."""
    return dist.mean_of(learn.quantiles(variable, where.astype(float), scale.astype(float), levels))


# The fit ------------------------------------------------------------------------------------------------------------

_RIDGE = 1e-6
#: The most cases that teach one piece, and the parts they are cut into for forecasts by trees that had not seen a case.
_MOST, _PARTS = 2_000_000, 4
#: How many trees ``Alone`` grows for each variable: at airports, and at places. More made no difference, except to temperature
#: and wind at airports the trees have seen.
_TREES = {"t": (1200, 1200), "wind": (1200, 400), "wet": (400, 400), "rain": (400, 400), "ahead": (400, 400), "aside": (400, 400)}


def _cut(f: dict[str, np.ndarray], rows) -> dict[str, np.ndarray]:
    return {k: v[rows] for k, v in f.items()}


def _columns(held) -> np.ndarray:
    return np.stack([h.astype(np.float32) for h in held], axis=1)


def reached(f: dict[str, np.ndarray], run: str = "long") -> np.ndarray:
    """Which cases a run of HRRR reaches."""
    return np.isfinite(f[f"{run}_t"])


def _angles(f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The local hour of the middle of the window and the day of the year, as angles."""
    middle = f["init"].astype(float) + f["lead"] + 1.5
    return 2 * np.pi * ((middle + f["longitude"] / 15) % 24) / 24, 2 * np.pi * ((middle / 24) % 365.25) / 365.25


def _clock(f: dict[str, np.ndarray]) -> list[np.ndarray]:
    return [f["lead"], *(wave(a) for a in _angles(f) for wave in (np.cos, np.sin))]


def _way(f: dict[str, np.ndarray]) -> np.ndarray:
    return unit(np.stack([f["long_x"], f["long_y"]]).astype(float))


def _settings(threads: int, seed: int) -> dict:
    return {"learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 600, "feature_fraction": 0.6, "bagging_fraction": 0.6,
            "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 127, "verbose": -1, "seed": seed, "num_threads": threads,
            "deterministic": True, "force_row_wise": True, "boost_from_average": False}


@dataclass
class Alone:
    """The forecast from HRRR alone, at airports or at other places.

    ``trees`` has a set for ``t`` and ``wind``, as distances from HRRR's own; for ``wet``, as log odds; for ``rain``, the log of
    the total when some falls; and for ``ahead`` and ``aside``, the mean cosine and sine of the wind's angle from HRRR's."""

    trees: dict[str, lgb.Booster] = field(default_factory=dict)

    @staticmethod
    def features(f: dict[str, np.ndarray]) -> np.ndarray:
        return _columns([*(f[c] for c in COLUMNS), *_clock(f), *(f[c] for c in GROUND), f["latitude"], f["longitude"], f["gefs_speed"], f["gefs_rh"],
                         f["gefs_rain"], *_way(f)])

    @staticmethod
    def _start(name: str, f: dict[str, np.ndarray]) -> np.ndarray:
        return f["long_t"].astype(float) if name == "t" else 0.8 * f["long_speed"].astype(float) if name == "wind" else np.zeros(len(f["lead"]))

    @staticmethod
    def _outcome(name: str, f: dict[str, np.ndarray]) -> np.ndarray:
        """What each set of trees learns, or NaN where a case doesn't show it."""
        if name == "t":
            return f["y_t"].astype(float)
        if name == "wind":  # A calm reading stands for any speed below ``CALM``.
            return np.where(f["y_wind"] == 0, CALM / 2, f["y_wind"].astype(float))
        if name in ("wet", "rain"):
            if "y_rain" not in f:
                return np.full(len(f["lead"]), np.nan)
            there, wet = np.isfinite(f["y_rain"]), f["y_rain"] >= WET - 0.01
            return np.where(there, wet, np.nan) if name == "wet" else np.where(wet, amount.spread_out(np.nan_to_num(f["y_rain"]).astype(float), 0), np.nan)
        truth = unit(np.stack([f["y_x"], f["y_y"]]).astype(float))
        return (truth * (_way(f) if name == "ahead" else clockwise(_way(f)))).sum(0)

    @classmethod
    def fit(cls, f: dict[str, np.ndarray], tells: dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]], place: bool, settings: dict,
            most: int = _MOST, log=lambda *_: None) -> tuple[Alone, dict[str, dict[str, np.ndarray]]]:
        """Learn from ``f``. Each entry of ``tells`` is a set of cases to forecast without having seen them: the cases, the part
        that each belongs to, and the part that each case of ``f`` belongs to. The second result has those forecasts by name."""
        made, out, rng = cls(), {name: {} for name in tells}, np.random.default_rng(settings["seed"])
        reads, x = {name: cls.features(g) for name, (g, _, _) in tells.items()}, cls.features(f)
        for name, counts in _TREES.items():
            y = cls._outcome(name, f) - cls._start(name, f)
            rows = np.flatnonzero(np.isfinite(y) & reached(f))
            if not len(rows):
                continue
            rows = rows[learn.subset(len(rows), most, rng)]
            kind = {"wet": {"objective": "binary"}, "rain": {"objective": "gamma", "min_data_in_leaf": 300, "boost_from_average": True}}.get(name, {"objective": "l2"})
            grown, count = settings | {"num_leaves": 63, "learning_rate": 0.06} | kind, counts[place]
            data = lgb.Dataset(x[rows], y[rows], params={"max_bin": settings["max_bin"], "verbose": -1}, free_raw_data=False).construct()
            made.trees[name] = lgb.train(grown, data, count)
            for told, (g, mine, part) in tells.items():
                held = np.empty(len(mine))
                for k in range(_PARTS):
                    apart = lgb.train(grown, data.subset(np.flatnonzero(part[rows] != k)), count)
                    held[mine == k] = apart.predict(reads[told][mine == k], raw_score=True)
                out[told][name] = held + cls._start(name, g)
            log(f"{name} from HRRR alone")
        return made, out

    def tell(self, name: str, f: dict[str, np.ndarray]) -> np.ndarray:
        return self._start(name, f) + self.trees[name].predict(self.features(f), raw_score=True)


def _bearing(f: dict[str, np.ndarray], ahead: np.ndarray, aside: np.ndarray) -> np.ndarray:
    """The wind's direction by ``Alone`` as evidence, like the forecast of the rest of the model."""
    way = _way(f)
    vector = ahead * way + aside * clockwise(way)
    return direction.concentration(np.clip(np.hypot(*vector), 1e-3, 0.97)) * unit(vector)


def _blend(variable: str, f: dict[str, np.ndarray], where: np.ndarray, scale: np.ndarray, mean: np.ndarray, alone: np.ndarray) -> parent.Terms:
    """What moves a forecast at ``where``, with a mean of ``mean``, toward ``alone``."""
    fresh, (hour, day) = reached(f, "fresh").astype(float), _angles(f)
    if variable == "wet":
        alone = np.clip(alone, -7, 7)
        smooth, spread = {"one": np.ones(len(where)), "chance": where, "alone": alone, "alone_fresh": alone * fresh}, {}
    else:
        away = alone - mean
        smooth = {"away": away, "away_fresh": away * fresh, "away_cos": away * np.cos(hour), "away_sin": away * np.sin(hour), "away_day": away * np.cos(day)}
        spread = {"one": np.ones(len(where)), "scale": np.log(scale), "away": np.log(np.abs(away) + 0.5), "fresh": fresh}
        if variable == "wind":
            spread["size"] = np.log(np.maximum(where, 0) + 2)
    small = lambda held: {k: v.astype(np.float32) for k, v in held.items()}
    return parent.Terms(f["lead"], where.astype(float), small(smooth), small(spread))


def _drift(f: dict[str, np.ndarray], mean: np.ndarray, y: np.ndarray, settings: dict) -> np.ndarray:
    """How far the rest of the model stood from the readings in each test year, by the hour, the season, and the ground. It is
    taken out before the sum learns, because the next year's will differ."""
    out, x, year = np.zeros(len(y)), _columns([*_clock(f), *(f[c] for c in GROUND)]), season(f["init"])
    few = {**settings, "objective": "l2", "learning_rate": 0.1, "num_leaves": 15, "min_data_in_leaf": min(5000, len(y) // 20), "feature_fraction": 0.7,
           "bagging_fraction": 0.5, "lambda_l2": 50.0, "max_bin": 63}
    for one in np.unique(year):
        rows = np.flatnonzero(year == one)
        out[rows] = lgb.train(few, lgb.Dataset(x[rows], (mean - y)[rows]), 120).predict(x[rows])
    return out


@dataclass
class Step:
    """One variable at one kind of point."""

    variable: str
    blend: parent.Parent
    trees: lgb.Booster | None = None
    shape: learn.Shape | None = None

    @staticmethod
    def _features(f: dict[str, np.ndarray], where: np.ndarray, scale: np.ndarray, at: np.ndarray, alone: np.ndarray) -> np.ndarray:
        """What the trees read: the forecast before HRRR (``where`` and ``scale``) and after the weighted sum (``at``), the one from
        HRRR alone, HRRR as it is, and its temperature as a distance from the first."""
        return _columns([*_clock(f), at, where, scale, alone, alone - where, *(f[c] for c in _PLAIN), *(f[c] for c in COLUMNS), *(f[c] for c in GROUND),
                         *(f[f"{r}_{_named('t', b)}"] - f["t"] for r in RUNS for b in _BOXES[r])])

    @classmethod
    def fit(cls, variable: str, f: dict[str, np.ndarray], where: np.ndarray, scale: np.ndarray, mean: np.ndarray, alone: np.ndarray,
            y: np.ndarray, late: np.ndarray, settings: dict, trees: bool = False, log=lambda *_: None) -> Step:
        """``late`` marks the newest cases. They set the number of trees and the scatter about the forecast.

        The scatter of temperature comes from every case instead, where no trees learn from them, and each year's own error stays in
        it. A new year has such an error too, and without it the middle 80 percent held only 72 to 78 percent of outcomes at
        airports left out."""
        given = f, where, mean
        if variable == "t":
            drift = _drift(f, mean, y, settings)
            where, mean, f = where - drift, mean - drift, f | {"t": f["t"] - drift}
        made = cls(variable, parent.fit(variable, _blend(variable, f, where, scale, mean, alone), y, ridge=_RIDGE))
        if variable == "wet":
            return made
        trial, held = made, np.flatnonzero(late)
        if trees:
            at, wide = made.predict(f, where, scale, mean, alone)
            x, left, grown = cls._features(f, where, scale, at, alone), np.clip((y - at) / wide, -6, 6), settings | {"objective": "l2"}
            early = lgb.train(grown, lgb.Dataset(x[~late], left[~late]), 700, valid_sets=[lgb.Dataset(x[late], left[late])],
                              callbacks=[lgb.early_stopping(700, verbose=False)])
            made.trees = lgb.train(grown, lgb.Dataset(x, left), max(early.best_iteration, 1))
            trial = cls(variable, made.blend, early)
            log(f"{variable}: {made.trees.num_trees()} trees")
        elif variable == "t":
            (f, where, mean), held = given, np.arange(len(y))
        at, wide = trial.predict(_cut(f, held), where[held], scale[held], mean[held], alone[held])
        made.shape = learn.Shape.fit(variable, learn.as_range(variable, y[held]), at, wide, f["lead"][held], np.zeros(len(held), np.int8))
        return made

    def predict(self, f: dict[str, np.ndarray], where: np.ndarray, scale: np.ndarray, mean: np.ndarray, alone: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray]:
        """Location and scale, as ``learn.answer`` gives them."""
        at, wide = self.blend.predict(_blend(self.variable, f, where, scale, mean, alone))
        if self.trees is not None:
            at = at + wide * self.trees.predict(self._features(f, where, scale, at, alone), raw_score=True)
        return at, wide


@dataclass
class Fall:
    """How much precipitation falls when some does."""

    weight: np.ndarray
    scatter: amount.Scatter

    @staticmethod
    def _basis(f: dict[str, np.ndarray], chance: np.ndarray, alone: np.ndarray) -> np.ndarray:
        return np.stack([np.ones(len(chance)), np.log(f["amount"]), alone, np.clip(chance, -6, 6), f["lead"] / 24, alone * reached(f, "fresh")], axis=1)

    @classmethod
    def fit(cls, f: dict[str, np.ndarray], chance: np.ndarray, alone: np.ndarray, total: np.ndarray) -> Fall:
        """Learn from windows that got some. ``chance`` is the new one, on its log-odds scale."""
        x, y = cls._basis(f, chance, alone), amount.spread_out(total.astype(float), 0)
        weight = amount.regress(x, y)
        return cls(weight, amount.Scatter.fit(y, np.exp(amount.bounded(x @ weight)), learn.band(f["lead"])))

    def given(self, f: dict[str, np.ndarray], chance: np.ndarray, alone: np.ndarray) -> np.ndarray:
        """``(cases, LEVELS)`` totals in mm."""
        return self.scatter.at(np.exp(amount.bounded(self._basis(f, chance, alone) @ self.weight)), learn.band(f["lead"]))


@dataclass
class Turn:
    """Wind direction. Its sum also reads HRRR's wind over each box, for windows that only the long run reaches and for those that
    both do."""

    long: direction.Needle
    both: direction.Needle
    spread: direction.Spread | None

    @staticmethod
    def _evidence(f: dict[str, np.ndarray], eta: np.ndarray, alone: np.ndarray, which: str) -> direction.Evidence:
        noon = np.cos(_angles(f)[0])
        smooth = {"said": eta, "said_way": unit(eta), "alone": alone, "alone_way": unit(alone), "alone_noon": alone * noon, "alone_turn": clockwise(alone)}
        for r in ("long",) if which == "long" else ("long", "fresh"):
            for box in _BOXES[r]:
                wind = np.stack([f[f"{r}_{_named(c, box)}"] for c in "xy"]).astype(float)
                way, name = unit(wind), f"{r}_{box}"
                fast = way * np.log1p(np.hypot(*wind))
                smooth |= {name: way, f"{name}_fast": fast, f"{name}_turn": clockwise(way), f"{name}_turn_fast": clockwise(fast),
                           f"{name}_noon": way * noon, f"{name}_noon_fast": fast * noon}
        return direction.Evidence(f["lead"], {k: v.astype(np.float32) for k, v in smooth.items()})

    @classmethod
    def fit(cls, f: dict[str, np.ndarray], eta: np.ndarray, alone: np.ndarray, truth: np.ndarray) -> Turn:
        """``eta`` and ``alone`` are the forecasts of the rest of the model and of HRRR as evidence, and ``truth`` the outcomes as
        unit vectors."""
        some, one = np.flatnonzero(reached(f, "fresh")), np.ones(len(f["lead"]))
        made = cls(direction.fit(cls._evidence(f, eta, alone, "long"), truth, one),
                   direction.fit(cls._evidence(_cut(f, some), eta[:, some], alone[:, some], "both"), truth[:, some], one[some]), None)
        center, sure = made.middle(f, eta, alone)
        # The newest cases alone, as ``Step`` takes them, scored the same and covered less.
        made.spread = direction.Spread.fit(sure, direction.off(center, truth), f["lead"], np.zeros(len(one), np.int8))
        return made

    def middle(self, f: dict[str, np.ndarray], eta: np.ndarray, alone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The center as unit vectors and the mean cosine about it, as ``direction.middle``."""
        out, both = np.empty(eta.shape), reached(f, "fresh")
        for which, rows in (("long", np.flatnonzero(~both)), ("both", np.flatnonzero(both))):
            if len(rows):
                out[:, rows] = getattr(self, which).predict(self._evidence(_cut(f, rows), eta[:, rows], alone[:, rows], which))
        return unit(out), direction.sureness(out)

    def families(self, lead: np.ndarray):
        """Rows, with the family that gives the distribution there from the mean cosine."""
        for rows, family in self.spread.groups(lead, np.zeros(len(lead), np.int8)):
            yield rows, family or direction.by_cosine()


@dataclass
class Near:
    """Every fitted piece, by kind of point."""

    #: At airports, which are read by their record or as open ground, and at places.
    airport: Alone | None = None
    place: Alone | None = None
    #: By variable (``t``, ``wind``, and ``wet``) and kind. Precipitation at a place is read as over open ground.
    steps: dict[tuple[str, str], Step] = field(default_factory=dict)
    falls: dict[str, Fall] = field(default_factory=dict)
    turns: dict[str, Turn] = field(default_factory=dict)

    def _alone(self, kind: str) -> Alone:
        return self.place if kind == PLACE else self.airport

    def amounts(self, variable: str, kind: str, f: dict[str, np.ndarray], where: np.ndarray, scale: np.ndarray, mean: np.ndarray,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Location, scale, and levels of temperature or wind, as ``learn.answer`` gives them, from its own and their ``mean_of``."""
        step = self.steps[variable, kind]
        at, wide = step.predict(f, where, scale, mean, self._alone(kind).tell(variable, f))
        return at, wide, step.shape.levels(variable, at, wide, f["lead"], np.zeros(len(at), np.int8))

    def rain(self, kind: str, f: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """The log odds of at least 0.01 inch, and ``(cases, LEVELS)`` of the total when some falls, in mm."""
        one, alone = np.ones(len(f["lead"])), self._alone(kind)
        chance = self.steps["wet", kind].predict(f, f["chance"], one, one, alone.tell("wet", f))[0]
        return chance, self.falls[kind].given(f, chance, alone.tell("rain", f))

    def middle(self, kind: str, f: dict[str, np.ndarray], eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The center of the direction as unit vectors and the mean cosine about it, from the forecast ``eta`` as evidence."""
        alone = self._alone(kind)
        return self.turns[kind].middle(f, eta, _bearing(f, alone.tell("ahead", f), alone.tell("aside", f)))

    def direction(self, kind: str, f: dict[str, np.ndarray], eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The center in degrees, and the chances of an angle from it, as ``direction.answer``."""
        center, sure = self.middle(kind, f, eta)
        below = np.empty((len(sure), len(direction.EDGES)))
        for rows, family in self.turns[kind].families(f["lead"]):
            below[rows] = family.cumulative(sure[rows])
        return direction.degrees(center), below


def fit(cases: dict[str, dict[str, np.ndarray]], threads: int = 0, seed: int = 0, most: int = _MOST, log=lambda *_: None) -> Near:
    """Learn from the cases of each kind: the columns of ``table`` and ``COLUMNS``; ``t_mean`` and ``wind_mean``, the means of those
    forecasts; ``y_t``, ``y_wind``, ``y_rain``, ``y_x``, and ``y_y`` for what came; and for places the forecast there as
    ``there_t``, ``there_t_scale``, ``there_t_mean``, and so on. ``block`` numbers clusters of stations, and ``unseen`` marks the
    points around which the rest of the model had seen no station."""
    made, settings = Near(), _settings(threads, seed)
    cases = {kind: _cut(f, np.flatnonzero(reached(f))) for kind, f in cases.items()}
    weeks = lambda f: f["init"] // 168 % _PARTS
    told = {}
    for place, base in ((False, OPEN), (True, PLACE)):
        if base not in cases:
            continue
        f, honest = cases[base], np.flatnonzero(cases[base]["unseen"])
        part = np.unique(f["block"], return_inverse=True)[1] % _PARTS
        # At open ground and at places, the forecasts that teach the sum are for stations that neither side had seen. At an airport
        # with a record, both sides know the station, and neither had seen the week.
        tells = {base: (_cut(f, honest), part[honest], part)}
        if not place and OWN in cases:
            tells[OWN] = (cases[OWN], weeks(cases[OWN]), weeks(f))
        alone, said = Alone.fit(f, tells, place, settings, most, log)
        setattr(made, "place" if place else "airport", alone)
        told |= {kind: tells[kind][0] | {f"alone_{k}": v for k, v in held.items()} for kind, held in said.items()}
    rng = np.random.default_rng(seed)
    for kind, f in told.items():
        there = "there_" if kind == PLACE else ""

        def pick(*names: str, f=f) -> dict[str, np.ndarray]:
            good = np.flatnonzero(np.all([np.isfinite(f[n]) for n in names], axis=0))
            return _cut(f, good[learn.subset(len(good), most, rng)])

        late = lambda g: g["init"] > np.quantile(g["init"], 0.75)
        for v in ("t", "wind"):
            g = pick(f"y_{v}", f"{there}{v}")
            # What the sum leaves at an airport with a record is partly the station's own. Trees learned it for temperature. Elsewhere
            # they learned the stations they saw.
            made.steps[v, kind] = Step.fit(v, g, g[f"{there}{v}"], g[f"{there}{v}_scale"], g[f"{there}{v}_mean"], g[f"alone_{v}"], g[f"y_{v}"], late(g),
                                           settings, trees=(v, kind) == ("t", OWN), log=log)
        if kind != PLACE:
            g = pick("y_rain")
            wet, one = (g["y_rain"] >= WET - 0.01).astype(float), np.ones(len(g["init"]))
            made.steps["wet", kind] = step = Step.fit("wet", g, g["chance"], one, one, g["alone_wet"], wet, late(g), settings)
            chance, some = step.predict(g, g["chance"], one, one, g["alone_wet"])[0], np.flatnonzero(wet)
            g = _cut(g, some)
            made.falls[kind] = Fall.fit(g, chance[some], g["alone_rain"], g["y_rain"])
        g = pick("y_x", f"{there}x")
        made.turns[kind] = Turn.fit(g, np.stack([g[f"{there}x"], g[f"{there}y"]]), _bearing(g, g["alone_ahead"], g["alone_aside"]),
                                    unit(np.stack([g["y_x"], g["y_y"]]).astype(float)))
        log(f"{kind}: fitted")
    return made
