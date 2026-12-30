"""The Global Ensemble Forecast System, version 12, read at points from NOAA's open archives.

Two archives hold the same model version:

* the reforecast (2000 to 2019), one run a day with 5 members, where each file is one variable from one member;
* the operational runs (since September 23, 2020), four a day with 31 members, where NOAA also publishes the ensemble
  mean and standard deviation. Those two files stand in for all 31 members.

Both are reduced to the same channels, so a model fitted on one can be read against the other. Wind speed is the
square root of the mean squared speed, because the operational mean and deviation files hold exactly what it needs.
The speed of the mean vector is biased low at long leads, where members disagree and their components cancel.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import lru_cache, partial

import numpy as np

from . import net
from .grid import Sampler, decode

REFORECAST = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
OPERATIONAL = "https://noaa-gefs-pds.s3.amazonaws.com"

#: The model version both archives hold. A run from another version must not reach a model trained on this one.
VERSION = "GEFSv12"
OPERATIONAL_START = datetime(2020, 9, 23)

#: Forecast steps in hours: every 3 to day 10 on the 0.25 degree grid, then every 6 on the 0.5 degree grid.
FINE = tuple(range(3, 241, 3))
COARSE = tuple(range(246, 385, 6))
STEPS = np.array(FINE + COARSE)
#: Pressure, humidity, and cloud change slowly between steps, so they are read every 6 hours and interpolated. That
#: takes a fifth off the transfer.
SLOW = tuple(s for s in STEPS.tolist() if s == 3 or s % 6 == 0)

#: Channel: (units, scale). Values are stored as 16-bit integers of ``value * scale``.
CHANNELS = {
    "t": ("deg C at 2 m", 100), "t_sd": ("deg C", 100), "t_dx": ("deg C, east minus west", 100),
    "t_dy": ("deg C, north minus south", 100), "rh": ("percent at 2 m", 100),
    "u": ("m/s eastward at 10 m", 100), "v": ("m/s northward at 10 m", 100),
    "speed": ("m/s at 10 m, root mean square", 100), "speed_sd": ("m/s", 100),
    "p": ("hPa above 1000, mean sea level", 100), "p_sd": ("hPa", 100), "p_dx": ("hPa, east minus west", 100),
    "p_dy": ("hPa, north minus south", 100), "cloud": ("percent, 6-hour mean", 100),
    "rain": ("mm in the bucket that ends at the step", 100), "rain_sd": ("mm, 6-hour total", 100),
}
NAMES = tuple(CHANNELS)
MISSING = -32768

_MEMBERS = ("c00", "p01", "p02", "p03", "p04")
_ALL_MEMBERS = _MEMBERS + tuple(f"p{i:02d}" for i in range(5, 11))


def pack(values: np.ndarray) -> np.ndarray:
    """``(steps, channels, points)`` as 16-bit integers."""
    scale = np.array([CHANNELS[c][1] for c in NAMES], dtype=np.float32)[None, :, None]
    whole = np.rint(np.clip(np.nan_to_num(values * scale, nan=MISSING), MISSING, 32767))
    return whole.astype(np.int16)


def unpack(stored: np.ndarray) -> np.ndarray:
    """The inverse of ``pack``, with missing values as NaN."""
    scale = np.array([CHANNELS[c][1] for c in NAMES], dtype=np.float32)[:, None]
    values = stored.astype(np.float32)
    values[stored == MISSING] = np.nan
    return values / scale


def _speed_sd(u: np.ndarray, v: np.ndarray, u_sd: np.ndarray, v_sd: np.ndarray, rms: np.ndarray) -> np.ndarray:
    """The spread of wind speed from the spread of its components, taking them as normal and independent. It works
    from the squared speed, whose variance is exact, because the usual expansion divides by a mean that can be zero."""
    of_square = 2 * (u_sd**4 + v_sd**4) + 4 * (u**2 * u_sd**2 + v**2 * v_sd**2)
    return np.sqrt(of_square) / (2 * np.maximum(rms, 0.1))


def _fill_slow(out: np.ndarray, channels: tuple[str, ...]) -> None:
    """Interpolate channels read only at ``SLOW`` steps onto the steps between."""
    read = np.isin(STEPS, SLOW)
    for name in channels:
        c = NAMES.index(name)
        kept = out[read, c]
        place = np.interp(STEPS, STEPS[read], np.arange(read.sum()))
        low = np.floor(place).astype(int)
        high = np.minimum(low + 1, len(kept) - 1)
        share = (place - low)[:, None]
        # A step read directly takes nothing from the next one, which may be missing.
        out[:, c] = np.where(share > 0, (1 - share) * kept[low] + share * kept[high], kept[low])


def _hold_six(out: np.ndarray, name: str) -> None:
    """Give a 3-hour step the value of the 6-hour bucket that contains it."""
    c = NAMES.index(name)
    for i, step in enumerate(FINE):
        if step % 6:
            out[i, c] = out[i + 1, c]


def _buckets(total: np.ndarray) -> np.ndarray:
    """Precipitation by bucket. The archive accumulates 0 to 3 and then 0 to 6 hours, so every second 3-hour amount is
    a difference. Packing error can leave it slightly below zero."""
    out = total.copy()
    for i, step in enumerate(FINE):
        if step % 6 == 0:
            out[i] = total[i] - total[i - 1]
    return np.maximum(out, 0.0)


# The reforecast ---------------------------------------------------------------------------------------------------


def _reforecast_url(init: datetime, member: str, variable: str, late: bool) -> str:
    stamp = f"{init:%Y%m%d%H}"
    # A Wednesday run goes to day 35, and its second folder is named for that.
    span = ("Days:10-35" if init.weekday() == 2 else "Days:10-16") if late else "Days:1-10"
    return f"{REFORECAST}/{init.year}/{stamp}/{member}/{span}/{variable}_{stamp}_{member}.grib2"


def _reforecast_fields(init: datetime, member: str, variable: str, steps, level: str = ""):
    """Yield ``(step, field)`` for one member and variable, a few messages at a time."""
    for late in (False, True):
        wanted = [s for s in steps if (s > 240) == late]
        if not wanted:
            continue
        url = _reforecast_url(init, member, variable, late)
        index = net.get(url + ".idx").decode()
        patterns = [rf"{level}:(?:\d+-)?{s} hour (?:acc |ave )?fcst" for s in wanted]
        ranges = net.spans(index, patterns)
        with ThreadPoolExecutor(8) as pool:
            for step, body in zip(wanted, pool.map(partial(net.get, url), ranges)):
                yield step, decode(body)


def terrain(sampler: Sampler) -> np.ndarray:
    """The model's own ground height in meters at each point. It is the same in every run of this version."""
    init = datetime(2019, 12, 31)
    url = _reforecast_url(init, "c00", "hgt_sfc", late=False)
    span = net.spans(net.get(url + ".idx").decode(), [":HGT:surface:"])[0]
    return sampler.at(decode(net.get(url, span)))


def _humidity(q: np.ndarray, t: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Relative humidity from specific humidity, with pressure from the standard atmosphere at the model's ground."""
    pressure = 1013.25 * (1 - 2.25577e-5 * height) ** 5.25588
    vapor = q * pressure / (0.622 + 0.378 * q)
    saturated = 6.112 * np.exp(17.67 * t / (t + 243.5))
    return np.clip(100 * vapor / saturated, 0, 100)


#: The fewest members of a run to go on with.
_LEAST_MEMBERS = 3


def holds_reforecast(init: datetime) -> bool:
    """Whether the archive holds enough members of a run. It has lost most of three runs in late 2019."""

    def held(member: str) -> bool:
        try:
            net.get(_reforecast_url(init, member, "tmp_2m", late=False) + ".idx")
            return True
        except net.NotFound:
            return False

    with ThreadPoolExecutor(len(_MEMBERS)) as pool:
        return sum(pool.map(held, _MEMBERS)) >= _LEAST_MEMBERS


def reforecast(init: datetime, sampler: Sampler, height: np.ndarray, members: tuple[str, ...] = _MEMBERS, steps=None,
               parallel: int = 1) -> np.ndarray:
    """One reforecast run as ``(steps, channels, points)``. ``height`` is ``terrain(sampler)``. With ``steps``, only those are
    read and the rest are NaN, as for ``operational``. ``parallel`` is the number of members read at a time."""
    place = {s: i for i, s in enumerate(STEPS.tolist())}
    every, slow = ([s for s in held if steps is None or s in set(steps)] for held in (STEPS.tolist(), SLOW))
    n, points = len(STEPS), len(height)

    def one(member: str) -> np.ndarray | None:
        t, dx, dy, u, v, rh, p, px, py, cloud, rain = out = np.full((11, n, points), np.nan, dtype=np.float32)
        try:
            for step, f in _reforecast_fields(init, member, "tmp_2m", every):
                t[place[step]], dx[place[step]], dy[place[step]] = sampler.around(f)
            t -= 273.15
            for step, f in _reforecast_fields(init, member, "ugrd_hgt", every, ":10 m above ground"):
                u[place[step]] = sampler.at(f)
            for step, f in _reforecast_fields(init, member, "vgrd_hgt", every, ":10 m above ground"):
                v[place[step]] = sampler.at(f)
            for step, f in _reforecast_fields(init, member, "spfh_2m", slow):
                rh[place[step]] = _humidity(sampler.at(f), t[place[step]], height)
            for step, f in _reforecast_fields(init, member, "pres_msl", slow):
                p[place[step]], px[place[step]], py[place[step]] = (x / 100 for x in sampler.around(f))
            six, *later = [s for s in slow if s != SLOW[0]]
            for step, f in _reforecast_fields(init, member, "tcdc_eatm", later):
                cloud[place[step]] = sampler.at(f)
            try:
                for step, f in _reforecast_fields(init, member, "tcdc_eatm", [six]):
                    cloud[place[step]] = sampler.at(f)
            except net.NotFound:
                # At least three runs of late 2019 lack the cloud of their first 6 hours. The next 6 hours stand in for it.
                cloud[place[six]] = cloud[place[later[0]]]
            for step, f in _reforecast_fields(init, member, "apcp_sfc", every):
                rain[place[step]] = sampler.at(f)
        except net.NotFound:
            return None
        return out

    with ThreadPoolExecutor(parallel) as pool:
        held = [made for made in pool.map(one, members) if made is not None]
    # The archive has lost a file of one member in about one run of 300. The rest still make an ensemble.
    if len(held) < min(len(members), _LEAST_MEMBERS):
        raise net.NotFound(f"the reforecast of {init:%Y-%m-%d} is missing files of {len(members) - len(held)} of {len(members)} members")
    t, dx, dy, u, v, rh, p, px, py, cloud, rain = np.stack(held, axis=1)
    sixes = rain.std(0, ddof=1)
    rain = np.stack([_buckets(r) for r in rain])
    rms = np.sqrt((u**2 + v**2).mean(0))
    # The spread comes from the components here too, though members are at hand, so that it means the same in the
    # operational years.
    spread = _speed_sd(u.mean(0), v.mean(0), u.std(0, ddof=1), v.std(0, ddof=1), rms)
    return _assemble(
        t=t.mean(0), t_sd=t.std(0, ddof=1), t_dx=dx.mean(0), t_dy=dy.mean(0), rh=rh.mean(0), u=u.mean(0),
        v=v.mean(0), speed=rms, speed_sd=spread, p=p.mean(0) - 1000, p_sd=p.std(0, ddof=1), p_dx=px.mean(0),
        p_dy=py.mean(0), cloud=cloud.mean(0), rain=rain.mean(0), rain_sd=sixes,
    )


def _assemble(**channels: np.ndarray) -> np.ndarray:
    out = np.stack([channels[c] for c in NAMES], axis=1).astype(np.float32)
    _fill_slow(out, ("rh", "p", "p_sd", "p_dx", "p_dy"))
    _hold_six(out, "cloud")
    _hold_six(out, "rain_sd")
    return out


# The older reforecast -----------------------------------------------------------------------------------------------

#: The model of 2012, run each midnight from December 1984 to September 2020 with 11 members. It fills the years that the
#: reforecast above does not cover.
OLDER = "ftp.cdc.noaa.gov"
#: The steps in its two files of each field: every 3 hours to 72, then every 6.
_OLD_STEPS = {"": (*range(0, 73, 3), *range(78, 193, 6)), "_t190": tuple(range(186, 385, 6))}
_OLD_FIELDS = {"t": "tmp_2m", "u": "ugrd_10m", "v": "vgrd_10m", "q": "spfh_2m", "p": "pres_msl", "cloud": "tcdc_eatm", "total": "apcp_sfc"}


def _old_path(init: datetime, what: str, field: str, late: str) -> str:
    stamp = f"{init:%Y%m%d%H}"
    return f"Projects/Reforecast2/{init:%Y}/{init:%Y%m}/{stamp}/{what}/latlon/{field}_{stamp}_{what}{late}.grib2"


@lru_cache(maxsize=4096)
def holds_older(init: datetime) -> bool:
    """Whether the archive holds a run. A few of its folders are empty."""
    folder = _old_path(init, "mean", "", "").rsplit("/", 1)[0]
    names = net.ftp_names(OLDER, folder)
    return all(any(n.startswith(f"{field}_") and n.endswith(f"_mean{late}.grib2") for n in names)
               for field in _OLD_FIELDS.values() for late in _OLD_STEPS)


def _messages(body: bytes) -> list[bytes]:
    out, at = [], 0
    while at < len(body):
        if body[at : at + 4] != b"GRIB":
            raise ValueError("a file of the older reforecast is cut short")
        size = int.from_bytes(body[at + 8 : at + 16], "big")
        out.append(body[at : at + size])
        at += size
    return out


def older_terrain(sampler: Sampler) -> np.ndarray:
    """The older model's ground height at each point in meters, plus a few tens that are the same everywhere: the height of
    its lowest level."""
    (body,) = net.ftp(OLDER, [_old_path(datetime(2012, 7, 1), "c00", "hgt_hybr", "")])
    return sampler.at(decode(_messages(body)[0]))


def older(init: datetime, sampler: Sampler, height: np.ndarray, parallel: int = 4, latest: int = int(STEPS[-1])) -> np.ndarray:
    """One run of the older reforecast as ``(steps, channels, points)``, from its ensemble means and deviations. ``height`` is
    the ground of the model. A run is about 100 MB, or 55 when ``latest`` is at most 192 hours."""
    n, points = len(STEPS), len(sampler.latitude)
    ends = [""] + ["_t190"] * (latest > 192)
    asks = [(what, name, late) for what in ("mean", "sprd") for name in _OLD_FIELDS for late in ends if not (what == "sprd" and name in ("q", "cloud"))]
    held = {c: np.full((n, points), np.nan, np.float32) for c in (*NAMES, "u_sd", "v_sd", "total", "q")}
    place = {s: i for i, s in enumerate(STEPS.tolist())}
    for (what, name, late), body in zip(asks, net.ftp(OLDER, [_old_path(init, w, _OLD_FIELDS[c], late) for w, c, late in asks], parallel)):
        parts = _messages(body)
        steps = _OLD_STEPS[late]
        if len(parts) != len(steps):
            raise net.NotFound(f"{_OLD_FIELDS[name]} of the older run of {init:%Y-%m-%d} holds {len(parts)} steps of {len(steps)}")
        for step, part in zip(steps, parts):
            # Both files hold hours 186 and 192, and the second is the coarser model's.
            if step not in place or (late and step <= 192):
                continue
            i, field = place[step], decode(part)
            if what == "sprd":
                held["rain_sd" if name == "total" else f"{name}_sd"][i] = sampler.at(field) / (100 if name == "p" else 1)
            elif name in ("t", "p"):
                here, dx, dy = sampler.around(field)
                if name == "t":
                    held["t"][i], held["t_dx"][i], held["t_dy"][i] = here - 273.15, dx, dy
                else:
                    held["p"][i], held["p_dx"][i], held["p_dy"][i] = here / 100 - 1000, dx / 100, dy / 100
            else:
                # Cloud is a share of the sky here and a percentage in the newer files.
                held[name][i] = sampler.at(field) * (100 if name == "cloud" else 1)
    held["rh"] = np.stack([_humidity(q, t, height) for q, t in zip(held["q"], held["t"])])
    _between(held, ("t", "t_sd", "t_dx", "t_dy", "u", "v", "u_sd", "v_sd", "rh", "cloud", "p", "p_sd", "p_dx", "p_dy"))
    for i, step in enumerate(FINE):
        if step > 72 and step % 6:
            held["total"][i], held["rain_sd"][i] = held["total"][i + 1] / 2, held["rain_sd"][i + 1]
    held["speed"] = np.sqrt(held["u"] ** 2 + held["v"] ** 2 + (10 / 11) * (held["u_sd"] ** 2 + held["v_sd"] ** 2))
    held["speed_sd"] = _speed_sd(held["u"], held["v"], held["u_sd"], held["v_sd"], held["speed"])
    held["rain"] = _buckets(held["total"])
    return _assemble(**{c: held[c] for c in NAMES})


def _between(held: dict[str, np.ndarray], names: tuple[str, ...]) -> None:
    """Fill the 3-hour steps that the older runs lack past hour 72 with the mean of the steps on either side."""
    for name in names:
        for i, step in enumerate(FINE):
            if step > 72 and step % 6:
                held[name][i] = (held[name][i - 1] + held[name][i + 1]) / 2


# The operational runs ---------------------------------------------------------------------------------------------

_T, _RH, _U, _V, _GUST = ":TMP:2 m above", ":RH:2 m above", ":UGRD:10 m above", ":VGRD:10 m above", ":GUST:surface"
_RAIN, _CLOUD, _P = ":APCP:surface", ":TCDC:entire atmosphere", ":PRMSL:mean sea"


def operational_url(init: datetime, step: int, what: str) -> str:
    """The file with the ensemble mean (``geavg``) or standard deviation (``gespr``) at one step."""
    folder, name = ("pgrb2sp25", "pgrb2s.0p25") if step <= 240 else ("pgrb2ap5", "pgrb2a.0p50")
    return f"{OPERATIONAL}/gefs.{init:%Y%m%d}/{init:%H}/atmos/{folder}/{what}.t{init:%H}z.{name}.f{step:03d}"


#: A run missing more steps than this is refused. The archive lost a file here and there in 2020 and 2021.
_MOST_MISSING = 12


def _operational_step(init: datetime, step: int, what: str) -> dict[str, bytes]:
    """The messages of one step, or none when the archive does not hold the file."""
    slow = step in SLOW
    wanted = [_T, _U, _V, _RAIN]
    if what == "geavg":
        wanted += [_RH, _P] if slow else []
        wanted += [_CLOUD] if step % 6 == 0 else []
    else:
        wanted += [_P] if slow else []
    url = operational_url(init, step, what)
    try:
        ranges = net.spans(net.get(url + ".idx").decode(), wanted)
        return {name: net.get(url, span) for name, span in zip(wanted, ranges)}
    except net.NotFound:
        return {}


def operational(init: datetime, sampler: Sampler, steps=None, parallel: int = 12) -> np.ndarray:
    """One operational run as ``(steps, channels, points)``. With ``steps``, only those are read and the rest are NaN.

    Give ``steps`` in whole 6-hour pairs (3 and 6, 9 and 12) where precipitation or cloud matters, because each 6-hour
    file's bucket contains the 3-hour one before it.
    """
    place = {s: i for i, s in enumerate(STEPS.tolist())}
    wanted = [s for s in STEPS.tolist() if steps is None or s in set(steps)]
    n, points = len(STEPS), len(sampler.latitude)
    got = {c: np.full((n, points), np.nan, dtype=np.float32) for c in (*NAMES, "u_sd", "v_sd", "total")}
    asks = [(s, what) for s in wanted for what in ("geavg", "gespr")]
    lost = 0
    with ThreadPoolExecutor(parallel) as pool:
        for (step, what), bodies in zip(asks, pool.map(lambda a: _operational_step(init, *a), asks)):
            if not bodies:
                lost += 1
                if lost > _MOST_MISSING:
                    raise net.NotFound(f"the run of {init:%Y-%m-%d %H}Z is missing more than {_MOST_MISSING} files")
                continue
            i = place[step]
            f = {name: decode(body) for name, body in bodies.items()}
            if what == "geavg":
                here, dx, dy = sampler.around(f[_T])
                got["t"][i], got["t_dx"][i], got["t_dy"][i] = here - 273.15, dx, dy
                got["u"][i], got["v"][i] = sampler.at(f[_U]), sampler.at(f[_V])
                got["total"][i] = sampler.at(f[_RAIN])
                if _RH in f:
                    got["rh"][i] = sampler.at(f[_RH])
                if _P in f:
                    here, dx, dy = sampler.around(f[_P])
                    got["p"][i], got["p_dx"][i], got["p_dy"][i] = here / 100 - 1000, dx / 100, dy / 100
                if _CLOUD in f:
                    got["cloud"][i] = sampler.at(f[_CLOUD])
            else:
                got["t_sd"][i] = sampler.at(f[_T])
                got["u_sd"][i], got["v_sd"][i] = sampler.at(f[_U]), sampler.at(f[_V])
                got["rain_sd"][i] = sampler.at(f[_RAIN])
                if _P in f:
                    got["p_sd"][i] = sampler.at(f[_P]) / 100
    # NOAA's deviation is the sample one, over the 30 perturbed members. The mean square needs the population one.
    got["speed"] = np.sqrt(got["u"] ** 2 + got["v"] ** 2 + (29 / 30) * (got["u_sd"] ** 2 + got["v_sd"] ** 2))
    got["speed_sd"] = _speed_sd(got["u"], got["v"], got["u_sd"], got["v_sd"], got["speed"])
    got["rain"] = _buckets(got["total"])
    return _assemble(**{c: got[c] for c in NAMES})


def first_hours(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, newest: datetime | None = None,
                parallel: int = 12) -> np.ndarray:
    """``(hours, 4, points)`` at ``hours`` since 1970: the ensemble mean of temperature in degrees Celsius, and of the wind
    eastward, the wind northward, and the gust in m/s, from the newest run at least 3 hours old by then. ``newest`` is the
    last run there is. An hour before the operational runs, or whose run NOAA has lost, is NaN.

    A run's first hours are close to an analysis of the weather, and they are out the same day.
    """
    sampler, out = Sampler(latitude, longitude), np.full((len(hours), 4, len(latitude)), np.nan, np.float32)
    plan = []
    for hour in hours:
        when = datetime(1970, 1, 1) + timedelta(hours=int(hour))
        run = when - timedelta(hours=3)
        run = min(run.replace(hour=run.hour // 6 * 6), newest or run)
        lead = int((when - run) / timedelta(hours=1))
        plan.append((run, lead // 3 * 3, -(-lead // 3) * 3, lead % 3 / 3))
    asks = sorted({(run, step) for run, low, high, _ in plan for step in (low, high) if run >= OPERATIONAL_START})

    def read(ask: tuple[datetime, int]) -> np.ndarray | None:
        url = operational_url(*ask, "geavg")
        try:
            ranges = net.spans(net.get(url + ".idx").decode(), [_T, _U, _V, _GUST])
            t, u, v, gust = (sampler.at(decode(net.get(url, span))) for span in ranges)
        except net.NotFound:
            return None
        return np.stack([t - 273.15, u, v, gust])

    with ThreadPoolExecutor(parallel) as pool:
        held = dict(zip(asks, pool.map(read, asks)))
    for i, (run, low, high, share) in enumerate(plan):
        a, b = held.get((run, low)), held.get((run, high))
        if a is not None and b is not None:
            out[i] = (1 - share) * a + share * b
    return out
