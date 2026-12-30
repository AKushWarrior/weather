"""Fitting the four stages, and forecasting with them.

Each stage starts from the one before it:

1. ``parent``: a base of the station's own climate, plus GEFS and NBM weighted by lead time.
2. ``place``: each station's persistent error and its latest reading, carried to points between.
3. ``trees``: what is left after that, by the state of the air and the ground. ``amount`` says how much rain falls when some does.
4. ``shape``: the distribution of what is left after everything.

Half of the training cases are read as if their station were not in the network, with everything about the place
carried from its neighbors. A point the caller asks about is nearly always in that position, and a model trained only
at stations would trust its knowledge of the place too much.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from . import cases, climate, dist, parent, terrain, urma
from .amount import Amount
from .cases import BANDS
from .climate import Climate
from .config import TrainConfig
from .drift import Drift
from .parent import Parent, Terms
from .place import Kriging, Sites, settle
from .sun import cos_zenith, day_of_year

VARIABLES = ("t", "wind", "wet")
OWN, AWAY = 0, 1


def band(lead: np.ndarray) -> np.ndarray:
    return np.searchsorted([low for low, _ in BANDS], lead, side="right") - 1


@dataclass(frozen=True)
class Carried:
    """Station values, as known at the station (``OWN``) and as carried there from the others (``AWAY``)."""

    values: np.ndarray  # (2, points, coefficients)
    left: np.ndarray  # (2, points): the variance not explained, in units of the kernel's scale


def carry(kriging: Kriging, to: Sites, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(2, points, stations)`` weights and ``(2, points)`` leftover variance. ``index[i]`` is the station that point
    ``i`` is, or -1. A point that is no station reads the same both ways."""
    own, own_left = kriging.weights(to, same=index)
    away, away_left = own.copy(), own_left.copy()
    hidden, hidden_left = kriging.leave_one_out()
    here = np.flatnonzero(index >= 0)
    away[here], away_left[here] = hidden[index[here]], hidden_left[index[here]]
    return np.stack([own, away]), np.stack([own_left, away_left])


def positions(held: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Where each of ``index`` stands in ``held``, or -1."""
    place = np.full(int(max(held.max(), index.max(initial=0))) + 2, -1)
    place[held] = np.arange(len(held))
    return np.where(index >= 0, place[index], -1)


@dataclass
class Batch:
    """Cases as columns, with the point and the mode of each."""

    frame: dict[str, np.ndarray]
    point: np.ndarray
    mode: np.ndarray
    run: np.ndarray  # index into the runs of the state arrays

    def __len__(self) -> int:
        return len(self.point)

    def __getitem__(self, keep) -> Batch:
        return Batch({k: v[keep] for k, v in self.frame.items()}, self.point[keep], self.mode[keep], self.run[keep])

    @property
    def middle(self) -> np.ndarray:
        """The middle of each window, in hours since 1970."""
        return self.frame["init"].astype(np.int64) + self.frame["lead"] + 1.5


@dataclass
class Ground:
    """Everything about a set of points that does not change from hour to hour."""

    sites: Sites
    model_height: np.ndarray
    fields: np.ndarray  # terrain.FIELDS
    #: ``urma.bend_at``, which wind direction alone reads.
    bend: np.ndarray | None = None

    @classmethod
    def of(cls, table: pl.DataFrame, bend: np.ndarray | None = None) -> Ground:
        """``bend`` is the map of ``urma.solve_bend``."""
        fields = np.stack([table[f"ground_{f}"].to_numpy() for f in terrain.FIELDS], axis=1).astype(float)
        sites = Sites.of(table)
        return cls(sites, table["model_height"].to_numpy().astype(float), fields,
                   None if bend is None else urma.bend_at(bend, sites.latitude, sites.longitude))


@dataclass
class Normals:
    """Climate coefficients at each point, both ways: ``(2, points, coefficients)``."""

    mean: dict[str, np.ndarray]
    spread: dict[str, np.ndarray]

    @classmethod
    def carry(cls, fitted: Climate, to: Sites, index: np.ndarray) -> Normals:
        """``index`` gives each point's station in the training table, or -1."""

        def one(held: dict[str, Kriging]) -> dict[str, np.ndarray]:
            return {v: carry(k, to, positions(fitted.kept[v], index))[0] @ k.values for v, k in held.items()}

        return cls(one(fitted.mean), one(fitted.spread))

    def at(self, batch: Batch, variable: str) -> tuple[np.ndarray, np.ndarray]:
        """The normal value and its deviation for each case. For rain, the value is the log odds."""
        when = np.floor(batch.middle)
        mean = np.zeros(len(batch), np.float32)
        spread = np.zeros(len(batch), np.float32)
        slow = [0, 3, 6, 1, 2]
        for at in range(0, len(batch), 500_000):
            cut = slice(at, at + 500_000)
            who = batch.mode[cut], batch.point[cut]
            mean[cut] = (climate.basis(when[cut], variable) * self.mean[variable][who]).sum(-1)
            spread[cut] = (climate.basis(when[cut], "wet")[:, slow] * self.spread[variable][who]).sum(-1)
        if variable == "wet":
            chance = np.clip(mean, 0.004, 0.6)
            return np.log(chance / (1 - chance)), np.exp(spread)
        return (np.maximum(mean, 1.0) if variable == "wind" else mean), np.exp(np.clip(spread, -1, 4))


def terms(batch: Batch, normals: Normals, ground: Ground, variable: str, which: str) -> Terms:
    """What a stage 1 parent reads: ``gefs`` alone, or the ``blend`` of GEFS and NBM.

    Two more choices are NBM on its own, corrected and given a spread: ``nbm`` as the point can read it, and
    ``bulletin`` as the station's own bulletin has it. The second is the benchmark.
    """
    f, lead = batch.frame, batch.frame["lead"]
    normal, usual = normals.at(batch, variable)
    where = ground.sites
    sun = cos_zenith(batch.middle, where.latitude[batch.point], where.longitude[batch.point]).astype(np.float32)
    season = day_of_year(batch.middle)
    one = np.ones(len(batch), np.float32)
    shared = {"one": one, "sun": sun, "cos": np.cos(season).astype(np.float32), "sin": np.sin(season).astype(np.float32)}
    lift = ((where.height - ground.model_height)[batch.point] / 300).astype(np.float32)
    fixed: dict[str, np.ndarray] = {}
    alone, source = which in ("nbm", "bulletin"), "own" if which == "bulletin" else "nbm"
    if variable == "wet":
        scale: dict[str, np.ndarray] = {}
        rain = np.log(f["rain"] + 0.05), np.log(f["rain_sd"] + 0.05)
        smooth = shared | {"normal": normal, "rain": rain[0], "rain_sd": rain[1], "rh": f["rh"] / 25 - 3,
                           "cloud": f["cloud"] / 40 - 1.5}
        if which != "gefs":
            smooth["nbm"] = f[f"{source}_hazard"]
        if alone:
            smooth = shared | {"nbm": f[f"{source}_hazard"], "normal": normal}
        base = np.zeros(len(batch), np.float32)
    else:
        value, sd = ("t", "t_sd") if variable == "t" else ("speed", "speed_sd")
        blend, blend_sd = f"{source}_{variable}", f"{source}_{variable}_sd"
        smooth = shared | {"gefs": f[value] - normal}
        fixed = {"lift": lift, "lift_sun": lift * sun}
        scale = {"one": one, "sd": np.log(f[sd] + 0.3), "usual": np.log(usual), "sun": sun, "cos": shared["cos"]}
        if variable == "wind":
            scale["speed"] = np.log(f["speed"] + 2)
        if which != "gefs":
            smooth["nbm"] = f[blend] - normal
            scale["nbm_sd"] = np.log(np.maximum(np.nan_to_num(f[blend_sd], nan=2.0), 0) + 0.5)
            if variable == "wind":
                scale["nbm_speed"] = np.log(np.maximum(f[blend], 0) + 2)
        if alone:
            smooth = shared | {"nbm": f[blend] - normal}
            scale = {k: v for k, v in scale.items() if k not in ("sd", "speed")}
            fixed = {}
        base = normal
    return Terms(lead, base, smooth, scale, fixed)


def read_by_mode(batch: Batch) -> Batch:
    """Give each case the NBM its point can read: a station's own bulletin, or what the stations around it say. The
    station's own is kept as ``own_*`` for the benchmark."""
    f = batch.frame
    for near, far in zip(cases.BLEND, cases.FAR):
        f[near.replace("nbm", "own")] = f[near]
        f[near] = np.where(batch.mode == AWAY, f.pop(far), f[near])
    return batch


def without_nbm(batch: Batch) -> Batch:
    """The same for runs that no NBM went with, as before September 2020: its columns are there and empty."""
    empty = np.full(len(batch), np.nan, np.float32)
    for name in cases.BLEND:
        batch.frame[name] = batch.frame[name.replace("nbm", "own")] = empty
    return batch


def has_nbm(batch: Batch, variable: str, source: str = "nbm") -> np.ndarray:
    name = "hazard" if variable == "wet" else variable
    return np.isfinite(batch.frame[f"{source}_{name}"])


#: The columns a station's persistent error is written on: a constant, the time of day, and the season.
OFFSET = 5


def _offset_basis(batch: Batch, longitude: np.ndarray) -> np.ndarray:
    clock = 2 * np.pi * ((batch.middle + longitude[batch.point] / 15) % 24) / 24
    season = day_of_year(batch.middle)
    return np.stack([np.ones(len(batch)), np.cos(clock), np.sin(clock), np.cos(season), np.sin(season)], axis=1)


@dataclass
class Offsets:
    """Each station's persistent error as coefficients of ``_offset_basis``, and the kernel that carries them."""

    kriging: Kriging
    stations: np.ndarray  # the position in the training table of each station held

    @classmethod
    def fit(cls, batch: Batch, left: np.ndarray, weight: np.ndarray, ground: Ground) -> Offsets:
        """``left`` is what the parent leaves of each reading, and ``weight`` one over its variance.

        Windows of one run share their weather, so a station's sampling error is measured from how much its runs
        disagree. Counting rows would make it look several times smaller.
        """
        x = _offset_basis(batch, ground.sites.longitude)
        n = len(ground.sites)
        gram = np.zeros((n, OFFSET, OFFSET))
        lean = np.zeros((n, OFFSET))
        for i in range(OFFSET):
            lean[:, i] = np.bincount(batch.point, weight * x[:, i] * left, n)
            for j in range(OFFSET):
                gram[:, i, j] = np.bincount(batch.point, weight * x[:, i] * x[:, j], n)
        rows = np.bincount(batch.point, minlength=n)
        kept = np.flatnonzero(rows > 60)
        solid = gram[kept] + np.eye(OFFSET) * (gram[kept, 0, 0][:, None, None] * 1e-3)
        value = np.linalg.solve(solid, lean[kept][..., None])[..., 0]
        full = np.zeros((n, OFFSET))
        full[kept] = value
        rest = left - (x * full[batch.point]).sum(1)
        together = batch.point.astype(np.int64) * (int(batch.run.max()) + 1) + batch.run
        _, group = np.unique(together, return_inverse=True)
        pushes = np.stack([np.bincount(group, weight * x[:, i] * rest) for i in range(OFFSET)], axis=1)
        owner = np.zeros(len(pushes), dtype=int)
        owner[group] = batch.point
        meat = np.zeros((n, OFFSET, OFFSET))
        for i in range(OFFSET):
            for j in range(OFFSET):
                meat[:, i, j] = np.bincount(owner, pushes[:, i] * pushes[:, j], n)
        inverse = np.linalg.inv(solid)
        noise = np.einsum("nij,njk,nki->ni", inverse, meat[kept], inverse)
        return cls(Kriging.fit(ground.sites[kept], value, noise, order=1), kept)

    def carry(self, to: Sites, index: np.ndarray) -> Carried:
        """``index`` gives each point's station in the training table, or -1."""
        weights, left = carry(self.kriging, to, positions(self.stations, index))
        return Carried(weights @ self.kriging.values, left * self.kriging.scale[0])


@dataclass
class State:
    """What was known at each point when each run was issued: ``(2, runs, points, names)``."""

    values: np.ndarray
    names: tuple[str, ...] = cases.STATE

    def at(self, batch: Batch) -> dict[str, np.ndarray]:
        held = self.values[batch.mode, batch.run, batch.point]
        return {name: held[:, k] for k, name in enumerate(self.names)}


@dataclass
class Messenger:
    """The kernels that carry the latest errors between points, one for each of ``cases.STATE``."""

    kriging: dict[str, Kriging]
    stations: np.ndarray
    names: tuple[str, ...] = cases.STATE

    @classmethod
    def fit(cls, state: np.ndarray, ground: Ground, stations: np.ndarray, seed: int, names: tuple[str, ...] = cases.STATE) -> Messenger:
        """``state`` is ``(runs, stations, STATE)``. Each kernel is fitted on 40 runs drawn at random."""
        rng = np.random.default_rng(seed)
        sites = ground.sites[stations]
        held = {}
        for k, name in enumerate(names):
            values = state[:, stations, k]
            good = np.flatnonzero(np.isfinite(values).mean(1) > 0.6)
            some = np.sort(rng.choice(good, min(40, len(good)), replace=False))
            block = values[some].T
            block = np.where(np.isfinite(block), block, np.nanmean(block, axis=0))
            held[name] = Kriging.fit(sites, block, order=0, most=700)
        return cls(held, stations, names)

    def reach(self, to: Sites, names: tuple[str, ...], most: int) -> np.ndarray:
        """The stations, in the training table, whose readings bear on any point in ``to``: the ``most`` with the
        largest weights for each point."""
        out = set()
        for name in names:
            weights, _ = self.kriging[name].weights(to)
            out |= set(np.argsort(-np.abs(weights), axis=1)[:, :most].ravel().tolist())
        return self.stations[np.array(sorted(out))]

    def only(self, stations: np.ndarray) -> Messenger:
        """The same kernels over some of the stations. A live forecast reads the stations nearby and no others."""
        keep = np.flatnonzero(np.isin(self.stations, stations))
        return Messenger({k: v.only(keep) for k, v in self.kriging.items()}, self.stations[keep], self.names)

    def carry(self, state: np.ndarray, to: Sites, index: np.ndarray) -> State:
        """``state`` is ``(runs, stations, STATE)`` over the training table."""
        index = positions(self.stations, index)
        out = np.zeros((2, state.shape[0], len(to), len(self.names)), dtype=np.float32)
        for k, name in enumerate(self.names):
            kriging = self.kriging[name]
            weights, _ = carry(kriging, to, index)
            hidden, _ = kriging.leave_one_out()
            values = settle(hidden, state[:, self.stations, k].T.astype(float))
            out[0, :, :, k], out[1, :, :, k] = (weights[0] @ values).T, (weights[1] @ values).T
            # A station that reported uses its own reading as it is. Smoothing it would throw away what is known.
            here = np.flatnonzero(index >= 0)
            raw = state[:, self.stations[index[here]], k]
            out[0][:, here, k] = np.where(np.isfinite(raw), raw, out[0][:, here, k])
        return State(out, self.names)


@dataclass
class Network:
    """What the training stations know, carried to a set of points."""

    ground: Ground
    normals: Normals
    state: State
    offsets: dict[tuple[str, str], Carried] = field(default_factory=dict)


FEATURES = (
    "lead", "sun", "clock_cos", "clock_sin", "season_cos", "season_sin", "normal", "usual", "anomaly", "t_sd", "t_dx",
    "t_dy", "rh", "u", "v", "speed", "speed_sd", "p", "p_sd", "p_dx", "p_dy", "cloud", "rain", "rain_sd", "t_change",
    "p_change", "speed_change", "t_range", "nbm_minus_t", "nbm_t_sd", "nbm_minus_wind", "nbm_wind_sd", "nbm_hazard",
    *cases.STATE, "offset", "offset_sd", "location", "log_scale", "lift", "rise_near", "rise_far", "relief", "upslope",
    "water_km", "water", "upwind_rough", "upwind_lake", "near_rough", "latitude", "longitude",
)


def features(batch: Batch, network: Network, variable: str, offset: np.ndarray, offset_sd: np.ndarray,
             location: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """``(cases, FEATURES)`` for the trees. Missing values stay NaN, which the trees split on."""
    f, who, ground = batch.frame, batch.point, network.ground
    where, land = ground.sites, ground.fields
    normal, usual = network.normals.at(batch, "wind" if variable == "wind" else "t")
    clock = 2 * np.pi * ((batch.middle + where.longitude[who] / 15) % 24) / 24
    season = day_of_year(batch.middle)
    column = lambda name: land[who, terrain.FIELDS.index(name)]
    u, v = f["u"], f["v"]
    value = f["speed"] if variable == "wind" else f["t"]
    rough = terrain.FIELDS.index("rough_0")
    made = {
        "lead": f["lead"], "sun": cos_zenith(batch.middle, where.latitude[who], where.longitude[who]),
        "clock_cos": np.cos(clock), "clock_sin": np.sin(clock), "season_cos": np.cos(season),
        "season_sin": np.sin(season), "normal": normal, "usual": usual, "anomaly": value - normal,
        "nbm_minus_t": f["nbm_t"] - f["t"], "nbm_minus_wind": f["nbm_wind"] - f["speed"], "offset": offset,
        "offset_sd": offset_sd, "location": location, "log_scale": np.log(scale),
        "lift": where.height[who] - ground.model_height[who], "upslope": u * column("slope_east") + v * column("slope_north"),
        "upwind_rough": _upwind(land, who, u, v, "rough"), "upwind_lake": _upwind(land, who, u, v, "lake"),
        "near_rough": land[:, rough : rough + terrain.SECTORS].mean(1)[who],
        "latitude": where.latitude[who], "longitude": where.longitude[who],
        **{k: column(k) for k in ("rise_near", "rise_far", "relief", "water_km", "water")},
        **network.state.at(batch),
    }
    out = np.empty((len(batch), len(FEATURES)), dtype=np.float32)
    for k, name in enumerate(FEATURES):
        out[:, k] = made[name] if name in made else f[name]
    return out


def _upwind(land: np.ndarray, who: np.ndarray, u: np.ndarray, v: np.ndarray, prefix: str) -> np.ndarray:
    first = terrain.FIELDS.index(f"{prefix}_0")
    bearing = (np.degrees(np.arctan2(-u, -v)) % 360) / (360 / terrain.SECTORS)
    low = np.floor(bearing).astype(int)
    share = bearing - low
    n = terrain.SECTORS
    return (1 - share) * land[who, first + low % n] + share * land[who, first + (low + 1) % n]


#: The lowest and highest probability a shape gives. For wind the lowest stands for a calm reading, of exactly zero.
_FLOOR = 1e-6


def _form(variable: str, where: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """What the shape of a forecast goes by: how far its middle stands from calm, or for temperature how wide it is."""
    return np.minimum(where / scale, 8.0) if variable == "wind" else np.log(scale)


@dataclass(frozen=True)
class Shape:
    """Stage 4: the share of a forecast distribution that lies below the outcome, at each of ``dist.LEVELS``. Where the
    forecast is right, the share equals the level.

    It is worked out for each mode and lead band, for forecasts of each form, and read between forms. A forecast near
    calm and one far from it miss in different ways. One table for both would give a windy forecast the calm one's share
    of zeros.
    """

    middle: np.ndarray  # (modes, bands, forms): the form each table was made at
    table: np.ndarray  # (modes, bands, forms, LEVELS)

    @classmethod
    def fit(cls, variable: str, y: np.ndarray, where: np.ndarray, scale: np.ndarray, lead: np.ndarray, mode: np.ndarray,
            forms: int = 8, least: int = 1000) -> Shape:
        share, form, b = dist.CDF[variable](y, where, scale), _form(variable, where, scale), band(lead)
        middle = np.tile(np.arange(forms, dtype=float), (2, len(BANDS), 1))
        table = np.tile(dist.LEVELS, (2, len(BANDS), forms, 1))
        for m in (OWN, AWAY):
            for i in range(len(BANDS)):
                rows = np.flatnonzero((mode == m) & (b == i))
                if len(rows) < forms * least:
                    continue
                for j, part in enumerate(np.array_split(rows[np.argsort(form[rows], kind="stable")], forms)):
                    middle[m, i, j], table[m, i, j] = np.median(form[part]), np.quantile(share[part], dist.LEVELS)
        return cls(middle, np.clip(table, _FLOOR, 1 - _FLOOR))

    def levels(self, variable: str, where: np.ndarray, scale: np.ndarray, lead: np.ndarray, mode: np.ndarray) -> np.ndarray:
        """``(cases, LEVELS)`` probabilities at which to read each forecast's distribution."""
        form, group = _form(variable, where, scale), mode * len(BANDS) + band(lead)
        out = np.empty((len(form), len(dist.LEVELS)))
        for g in np.unique(group):
            rows, (m, i) = np.flatnonzero(group == g), divmod(int(g), len(BANDS))
            at = np.interp(form[rows], self.middle[m, i], np.arange(self.middle.shape[2]))
            low = np.minimum(at.astype(int), self.middle.shape[2] - 2)
            share = (at - low)[:, None]
            out[rows] = (1 - share) * self.table[m, i, low] + share * self.table[m, i, low + 1]
        return out


@dataclass
class Fitted:
    """Every fitted piece for one variable."""

    variable: str
    gefs: Parent
    #: These three read NBM. They are None in a model learned from the years before it was archived.
    blend: Parent | None
    nbm: Parent | None
    bulletin: Parent | None
    placed: dict[str, Parent]  # stage 2, over ``gefs`` and over ``blend``
    offsets: dict[str, Offsets]
    trees: lgb.Booster | None = None
    scale_trees: lgb.Booster | None = None
    #: The share of the trees' correction to the location that is kept in each lead band.
    kept: np.ndarray = field(default_factory=lambda: np.ones(len(BANDS)))
    shape: Shape | None = None
    #: How much falls when some does. Only the chance of precipitation has it.
    amount: Amount | None = None


def subset(n: int, most: int, rng: np.random.Generator) -> np.ndarray:
    return np.arange(n) if n <= most else np.sort(rng.choice(n, most, replace=False))


def target(batch: Batch, variable: str) -> np.ndarray:
    if variable == "wet":
        rain = batch.frame["y_rain"]
        return np.where(np.isfinite(rain), (rain >= cases.WET - 0.01).astype(np.float32), np.nan)
    return batch.frame[f"y_{variable}"]


def as_range(variable: str, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """The readings with each calm one drawn from the speeds it stands for. An airport reports any wind below 3 knots as
    zero, and a twelfth of all wind readings are zeros. Left as they are, they would teach a forecast to put a lump of
    probability on exactly zero, which is a habit of the instrument, and would leave no way to tell whether an interval
    covers them. The score is worked out from the readings as they are."""
    if variable != "wind":
        return y
    return np.where(y == 0, np.random.default_rng(seed).uniform(0, cases.CALM, len(y)), y)


def _evenly(lead: np.ndarray) -> np.ndarray:
    """Weights that give each lead band the same say."""
    b = band(lead)
    return (1 / np.maximum(np.bincount(b, minlength=len(BANDS)), 1))[b]


def stage_two(fitted: Fitted, batch: Batch, network: Network, which: str) -> tuple[Terms, np.ndarray, np.ndarray]:
    """The terms of the second stage over one parent, with the offset and its deviation."""
    variable = fitted.variable
    held = network.offsets[variable, which]
    first = terms(batch, network.normals, network.ground, variable, which)
    trust = _trust(getattr(fitted, which), first)
    basis = _offset_basis(batch, network.ground.sites.longitude)
    offset = ((basis * held.values[batch.mode, batch.point]).sum(1) * trust).astype(np.float32)
    sd = np.sqrt(held.left[batch.mode, batch.point]).astype(np.float32)
    known = network.state.at(batch)
    names = {"t": ("gap_t",), "wind": ("gap_wind",), "wet": ()}[variable]
    smooth = first.smooth | {"offset": offset} | {n: known[n] for n in names}
    scale = first.scale if variable == "wet" else first.scale | {"offset_sd": np.log(sd + 0.1)}
    return Terms(first.lead, first.base, smooth, scale, first.fixed), offset, sd


def _trust(fitted: Parent, read: Terms) -> np.ndarray:
    """How much weight the parent gives its forecasts at each lead. A forecast's persistent error reaches the location
    in the same proportion, so a station's offset is multiplied by this."""
    if fitted.variable == "wet":
        return np.ones(len(read), np.float32)
    total = fitted.weight("gefs", read.lead) if "gefs" in fitted.location else 0
    if "nbm" in fitted.location and "nbm" in read.smooth:
        total = total + fitted.weight("nbm", read.lead)
    return np.clip(total, 0.05, 1.5).astype(np.float32)


def _residual(fitted: Parent, read: Terms, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What a parent leaves of each reading, and its weight. For rain these are the working values of a logistic fit."""
    where, scale = fitted.predict(read)
    if fitted.variable == "wet":
        chance = np.clip(1 / (1 + np.exp(-where)), 1e-4, 1 - 1e-4)
        return (y - chance) / (chance * (1 - chance)), chance * (1 - chance)
    return y - where, 1 / scale**2


def _score(fitted: Parent, read: Terms, y: np.ndarray) -> np.ndarray:
    where, scale = fitted.predict(read)
    if fitted.variable == "wet":
        return dist.log_loss(y, 1 / (1 + np.exp(-where)))
    return dist.CRPS[fitted.variable](y, where, scale)[0]


def _pulled(variable: str, read: Terms, y: np.ndarray, late: np.ndarray, prior: Parent) -> Parent:
    """Fit over ``prior``, with the strength of the pull toward it chosen on the last season of training."""
    weight = _evenly(read.lead)
    early = np.flatnonzero(~late)
    trial = subset(len(early), 400_000, np.random.default_rng(1))
    held = np.flatnonzero(late)[:: max(1, int(late.sum()) // 400_000)]
    best = (np.inf, 1e-4)
    for ridge in 10.0 ** np.arange(-6, 1):
        made = parent.fit(variable, read[early[trial]], y[early[trial]], weight[early[trial]], prior, ridge, steps=60)
        best = min(best, (float(np.average(_score(made, read[held], y[held]), weights=weight[held])), ridge))
    return parent.fit(variable, read, y, weight, prior, best[1])


def fit_parents(variable: str, past: Batch | None, recent: Batch, late: np.ndarray, network: Network,
                config: TrainConfig) -> Fitted:
    """Stages 1 and 2. ``past`` holds reforecast cases and ``recent`` operational ones, and ``late`` marks the last
    season of ``recent``. The offsets are added to ``network``. Where ``recent`` holds no NBM, the parents that read it are
    None."""
    rng = np.random.default_rng(config.seed)
    y = target(recent, variable)
    good = np.flatnonzero(np.isfinite(y))
    ground, normals = network.ground, network.normals
    rows = good[subset(len(good), config.parent_cases, rng)]
    read = terms(recent[rows], normals, ground, variable, "gefs")
    old = None
    if past is not None:
        # Five members make a noisier mean than thirty-one, so weights fitted on the reforecast come out too small for
        # the operational runs. They serve as the prior there.
        y_past = target(past, variable)
        some = np.flatnonzero(np.isfinite(y_past))
        some = some[subset(len(some), config.parent_cases, rng)]
        read_past = terms(past[some], normals, ground, variable, "gefs")
        old = parent.fit(variable, read_past, y_past[some], _evenly(read_past.lead))
        gefs = _pulled(variable, read, y[rows], late[rows], old)
    else:
        gefs = parent.fit(variable, read, y[rows], _evenly(read.lead))
    blend = nbm = bulletin = None
    both = np.flatnonzero(np.isfinite(y) & has_nbm(recent, variable))
    if len(both):
        both = both[subset(len(both), config.parent_cases, rng)]
        part = recent[both]
        blend = _pulled(variable, terms(part, normals, ground, variable, "blend"), y[both], late[both], gefs)
        read = terms(part, normals, ground, variable, "nbm")
        nbm = parent.fit(variable, read, y[both], _evenly(read.lead))
        own = np.flatnonzero(np.isfinite(y) & has_nbm(recent, variable, "own"))
        own = own[subset(len(own), config.parent_cases, rng)]
        read = terms(recent[own], normals, ground, variable, "bulletin")
        bulletin = parent.fit(variable, read, y[own], _evenly(read.lead))
    out = Fitted(variable, gefs, blend, nbm, bulletin, {}, {})

    index = np.arange(len(ground.sites))
    for which, fitted in (("gefs", gefs), ("blend", blend)):
        if fitted is None:
            continue
        rows = good if which == "gefs" else np.flatnonzero(np.isfinite(y) & has_nbm(recent, variable))
        pieces = []
        for block, truth, by, keep in ((recent, y, fitted, rows), (past, None, old, None)):
            if block is None or (which == "blend" and block is past):
                continue
            if truth is None:
                truth = target(past, variable)
                keep = np.flatnonzero(np.isfinite(truth))
            for at in range(0, len(keep), 1_000_000):
                some = keep[at : at + 1_000_000]
                read = terms(block[some], normals, ground, variable, which)
                left, weight = _residual(by, read, truth[some])
                trust = _trust(by, read)
                pieces.append((block.point[some], block.run[some], left / trust,
                               weight * trust**2, {k: block.frame[k][some] for k in ("init", "lead")}))
        point, run, left, weight = (np.concatenate([p[k] for p in pieces]) for k in range(4))
        frame = {k: np.concatenate([p[4][k] for p in pieces]) for k in ("init", "lead")}
        # The offsets take a station's cases whichever way they were read, because both describe the same errors.
        gathered = Batch(frame, point, np.zeros(len(point), np.int8), run)
        out.offsets[which] = Offsets.fit(gathered, left, weight, ground)
        network.offsets[variable, which] = out.offsets[which].carry(ground.sites, index)
        rows = rows[subset(len(rows), config.parent_cases, rng)]
        read, _, _ = stage_two(out, recent[rows], network, which)
        start = replace(fitted, location=fitted.location | {"offset": np.ones(parent.SPLINES)})
        out.placed[which] = _pulled(variable, read, y[rows], late[rows], start)
    return out


def place(fitted: Fitted, batch: Batch, network: Network) -> dict[str, np.ndarray]:
    """Stage 2 for every case: the blend where NBM reaches, and GEFS alone past it."""
    n = len(batch)
    out = {k: np.zeros(n, np.float32) for k in ("location", "scale", "offset", "offset_sd")}
    reach = has_nbm(batch, fitted.variable)
    for which, rows in (("blend", np.flatnonzero(reach)), ("gefs", np.flatnonzero(~reach))):
        for at in range(0, len(rows), 1_000_000):
            some = rows[at : at + 1_000_000]
            read, offset, sd = stage_two(fitted, batch[some], network, which)
            out["location"][some], out["scale"][some] = fitted.placed[which].predict(read)
            out["offset"][some], out["offset_sd"][some] = offset, sd
    return out


def _widen(variable: str, y: np.ndarray, where: np.ndarray, scale: np.ndarray, size: np.ndarray):
    """The objective of the scale trees: CRPS as a function of the log of a multiplier on the scale. ``size`` puts
    cases with wide and narrow distributions on one footing."""

    def objective(raw: np.ndarray, _data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        sd = scale * np.exp(np.clip(raw, -3, 3))
        _, _, by_sd = dist.CRPS[variable](y, where, sd)
        # The curvature is that of a normal at its true scale. The exact one can be negative.
        return by_sd * sd / size, 0.28 * sd / size

    return objective


def fit_trees(fitted: Fitted, batch: Batch, late: np.ndarray, network: Network, config: TrainConfig,
              log=lambda *_: None) -> None:
    """Stages 3 and 4. The number of trees and the shape both come from the last season of training, forecast by trees
    that never saw it. The trees are then grown again on every season."""
    variable = fitted.variable
    y = target(batch, variable)
    rows = np.flatnonzero(np.isfinite(y))
    rows = rows[subset(len(rows), config.most_cases, np.random.default_rng(config.seed + 1))]
    batch, y, late = batch[rows], y[rows].astype(np.float64), late[rows]
    second = place(fitted, batch, network)
    x = features(batch, network, variable, second["offset"], second["offset_sd"], second["location"], second["scale"])
    settings = {"learning_rate": config.learning_rate, "num_leaves": config.leaves, "min_data_in_leaf": config.leaf_cases,
                "feature_fraction": 0.6, "bagging_fraction": 0.6, "bagging_freq": 1, "max_bin": 127, "verbose": -1,
                "seed": config.seed, "num_threads": config.threads, "deterministic": True, "force_row_wise": True,
                "lambda_l2": 10.0}
    early = np.flatnonzero(~late)
    held = np.flatnonzero(late)
    where, scale = second["location"].astype(np.float64), second["scale"].astype(np.float64)
    if variable == "wet":
        settings |= {"objective": "binary", "metric": "binary_logloss"}
        labels, start = y, where
    else:
        settings |= {"objective": "l2", "metric": "l2"}
        labels, start = (y - where) / scale, np.zeros(len(y))
        # A few readings are wrong by tens of degrees, and squared error would chase them.
        labels = np.clip(labels, -6, 6)

    def grow(rows: np.ndarray, objective, rounds: int, check: np.ndarray | None = None, labels=labels, start=start,
             feval=None):
        data = lgb.Dataset(x[rows], labels[rows], init_score=start[rows], free_raw_data=True)
        how = settings if objective is None else {**settings, "objective": objective, "metric": "None"}
        if check is None:
            return lgb.train(how, data, rounds)
        against = lgb.Dataset(x[check], labels[check], init_score=start[check], reference=data)
        # The best count over all rounds. After one or two seasons of training the error is nearly flat, and a rule that stops at
        # the first pause picked anything from 18 to 655 trees for the same cases on different machines.
        return lgb.train(how, data, rounds, valid_sets=[against], feval=feval,
                         callbacks=[lgb.early_stopping(rounds, verbose=False)])

    trial = grow(early, None, config.most_trees, held)
    count = max(trial.best_iteration, 1)
    moved = trial.predict(x[held], num_iteration=count, raw_score=True)
    fitted.kept = keep(variable, y[held], where[held], scale[held], moved, batch.frame["lead"][held])
    share = fitted.kept[band(batch.frame["lead"])]
    log(f"{variable}: {count} trees, kept by lead {np.round(fitted.kept, 2).tolist()}")
    fitted.trees = grow(np.arange(len(rows)), None, count)
    if variable == "wet":
        some = np.flatnonzero(y == 1)
        part = batch[some]
        fitted.amount = Amount.fit(part.frame["y_rain"], x[some], part.frame, where[some], day_of_year(part.middle),
                                   band(part.frame["lead"]), late[some], settings, config.most_trees, config.seed, log)
        return
    # The scale trees learn from errors of trees that did not see the case: each half of training forecasts the other.
    away = np.empty(len(rows))
    away[held] = moved
    runs = batch.run[early]
    side = (runs // 20) % 2 == 0  # blocks of 20 runs, about 5 weeks
    for one in (True, False):
        half = grow(early[side == one], None, count)
        away[early[side != one]] = half.predict(x[early[side != one]])
    where = where + scale * away * share
    if variable == "wind":
        where = np.maximum(where, -scale)
    zero = np.zeros(len(rows))

    def check(raw: np.ndarray, _data) -> tuple[str, float, bool]:
        sd = scale[held] * np.exp(np.clip(raw, -3, 3))
        return "crps", float((dist.CRPS[variable](y[held], where[held], sd)[0] / scale[held]).mean()), False

    size = scale
    trial = grow(early, _widen(variable, y[early], where[early], scale[early], size[early]), config.most_trees, held,
                 zero, zero, check)
    count = max(trial.best_iteration, 1)
    log(f"{variable}: {count} scale trees")
    wide = scale[held] * np.exp(np.clip(trial.predict(x[held], num_iteration=count), -3, 3))
    fitted.scale_trees = grow(np.arange(len(rows)), _widen(variable, y, where, scale, size), count, None, zero, zero)
    fitted.shape = Shape.fit(variable, as_range(variable, y[held], config.seed), where[held], wide, batch.frame["lead"][held], batch.mode[held])


def keep(variable: str, y: np.ndarray, where: np.ndarray, scale: np.ndarray, moved: np.ndarray, lead: np.ndarray,
         ) -> np.ndarray:
    """How much of ``moved``, the trees' correction, to keep in each lead band: the share from 0 to 1 that scores best
    on cases the trees never saw.

    The trees stop at one count for all leads. Past a week there is little left to learn, and there the count that is
    right for tomorrow adds noise.
    """
    b, out = band(lead), np.ones(len(BANDS))
    for k in range(len(BANDS)):
        some = np.flatnonzero(b == k)
        if len(some) <= 5000:
            continue

        def miss(share: float, some=some) -> float:
            if variable == "wet":
                return float(dist.log_loss(y[some], 1 / (1 + np.exp(-where[some] - share * moved[some]))).mean())
            at = where[some] + share * scale[some] * moved[some]
            return float(dist.CRPS[variable](y[some], at, scale[some])[0].mean())

        out[k] = minimize_scalar(miss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 0.01}).x
    return out


def quantiles(variable: str, where: np.ndarray, scale: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """``(cases, LEVELS)``: the forecast distribution with the shape of stage 4, from ``Shape.levels``."""
    q = dist.QUANTILE[variable](levels, where[:, None], scale[:, None])
    return np.where(levels <= 2 * _FLOOR, 0.0, q) if variable == "wind" else q


def grown(fitted: Fitted, batch: Batch, network: Network) -> dict[str, np.ndarray]:
    """Stage 3 for every case, with stage 2 beside it."""
    second = place(fitted, batch, network)
    n = len(batch)
    where, scale = second["location"].copy(), second["scale"].copy()
    first, amount = np.full((2, n), np.nan)
    for at in range(0, n, 500_000):
        cut = slice(at, at + 500_000)
        x = features(batch[cut], network, fitted.variable, second["offset"][cut], second["offset_sd"][cut],
                     second["location"][cut], second["scale"][cut])
        moved = fitted.trees.predict(x, raw_score=True) * fitted.kept[band(batch.frame["lead"][cut])]
        if fitted.variable == "wet":
            if fitted.amount is not None:
                first[cut] = fitted.amount.start(batch[cut].frame, second["location"][cut], day_of_year(batch[cut].middle))
                amount[cut] = fitted.amount.grown(first[cut], x, band(batch.frame["lead"][cut]))
            where[cut] += moved
            continue
        where[cut] += scale[cut] * moved
        if fitted.variable == "wind":
            where[cut] = np.maximum(where[cut], -scale[cut])
        scale[cut] *= np.exp(np.clip(fitted.scale_trees.predict(x), -3, 3))
    return {"location": where, "scale": scale, "second": second["location"], "second_scale": second["scale"],
            "amount_first": np.exp(first), "amount": np.exp(amount)}


@dataclass
class Pooled:
    """The model every location shares, with the station table it learned from."""

    table: pl.DataFrame
    climate: Climate
    messenger: Messenger
    fitted: dict[str, Fitted]
    version: str
    bulletins: cases.Bulletins | None = None
    #: What tells a revision of NBM from the weather.
    drift: Drift | None = None
    #: The last stage that earned its place, by variable: ``stage_1`` to ``stage_4``.
    stage: dict[str, str] = field(default_factory=dict)
    #: What sets a place apart from the airports around it (``local.Local``), by variable.
    local: dict = field(default_factory=dict)
    #: What each training place taught (``tune.Taught``), from which the local layer is tuned to a caller's points.
    taught: object = None
    #: The lead bands where NBM on its own did better, by variable.
    nbm_bands: dict[str, tuple[int, ...]] = field(default_factory=dict)
    #: The model of wind direction (``direction.Compass``).
    compass: object = None
    #: No reading from this hour or later was learned from, in hours since 1970. The layer for places away from airports has
    #: its own hour, and has none where it comes from another model.
    until: int = 0

    def network(self, ground: Ground, index: np.ndarray, state: np.ndarray) -> Network:
        """What the stations know, carried to new points. ``state`` is ``(runs, stations, STATE)`` over ``table``."""
        made = Network(ground, Normals.carry(self.climate, ground.sites, index),
                       self.messenger.carry(state, ground.sites, index))
        for variable, fitted in self.fitted.items():
            for which, held in fitted.offsets.items():
                made.offsets[variable, which] = held.carry(ground.sites, index)
        return made


def train(table: pl.DataFrame, stations: np.ndarray, past: Batch | None, recent: Batch, state: np.ndarray,
          tallies: dict[str, np.ndarray], late: np.ndarray, config: TrainConfig, variables=VARIABLES,
          log=lambda *_: None) -> tuple[Pooled, Network]:
    """Fit every stage. ``stations`` are the rows of ``table`` that may be learned from. The cases must come from them
    alone. The network returned covers every row of ``table``."""
    from .gefs import VERSION

    ground = Ground.of(table)
    everyone = np.arange(len(table))
    fitted_climate = Climate.fit(ground.sites, tallies, stations)
    log("climate fitted")
    messenger = Messenger.fit(state, ground, stations, config.seed)
    index = np.where(np.isin(everyone, stations), everyone, -1)
    network = Network(ground, Normals.carry(fitted_climate, ground.sites, index),
                      messenger.carry(state, ground.sites, index))
    log("network carried")
    fitted = {}
    for variable in variables:
        fitted[variable] = fit_parents(variable, past, recent, late, network, config)
        log(f"{variable}: parents fitted")
        fit_trees(fitted[variable], recent, late, network, config, log)
        log(f"{variable}: trees fitted")
    return Pooled(table, fitted_climate, messenger, fitted, VERSION), network


def amounts(pooled: Pooled, batch: Batch, network: Network, made: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """``(cases, LEVELS)``: how much falls when some does, in mm. ``made`` is what ``grown`` gave for the chance of it."""
    fitted, b = pooled.fitted["wet"], band(batch.frame["lead"])
    if pooled.stage.get("rain", "stage_3") == "stage_1":
        start = fitted.amount.start(batch.frame, place(fitted, batch, network)["location"], day_of_year(batch.middle))
        return fitted.amount.first.at(np.exp(start), b)
    made = grown(fitted, batch, network) if made is None else made
    return fitted.amount.scatter.at(made["amount"], b)


def answer(pooled: Pooled, variable: str, batch: Batch, network: Network) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The forecast to give a caller: location, scale, and ``(cases, LEVELS)`` probabilities for its shape. For the chance of
    precipitation, the last is how much falls when some does, in mm at ``dist.LEVELS``."""
    fitted, stage = pooled.fitted[variable], pooled.stage.get(variable, "stage_4")
    reach, b = has_nbm(batch, variable), band(batch.frame["lead"])
    where, scale = np.empty(len(batch)), np.empty(len(batch))
    levels = np.tile(dist.LEVELS, (len(batch), 1))
    if stage == "stage_1":
        for which, rows in (("blend", np.flatnonzero(reach)), ("gefs", np.flatnonzero(~reach))):
            if len(rows):
                read = terms(batch[rows], network.normals, network.ground, variable, which)
                where[rows], scale[rows] = getattr(fitted, which).predict(read)
    else:
        made = grown(fitted, batch, network) if stage != "stage_2" else None
        if made is None:
            second = place(fitted, batch, network)
            where, scale = second["location"].astype(float), second["scale"].astype(float)
        else:
            where, scale = made["location"].astype(float), made["scale"].astype(float)
        if stage == "stage_4" and variable != "wet":
            levels = fitted.shape.levels(variable, where, scale, batch.frame["lead"], batch.mode)
    if variable == "wet":
        levels = amounts(pooled, batch, network, made if stage in ("stage_3", "stage_4") else None)
    rows = np.flatnonzero(np.isin(b, pooled.nbm_bands.get(variable, ())) & reach)
    if len(rows):
        read = terms(batch[rows], network.normals, network.ground, variable, "nbm")
        where[rows], scale[rows] = fitted.nbm.predict(read)
        levels[rows] = dist.LEVELS
    return where, scale, levels
