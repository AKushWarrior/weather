"""What a forecast needs at the moment it is made: the newest GEFS run, NBM, and the latest readings nearby.

Everything here is read as the training store was, so that the model meets the same inputs. A run counts as available
seven hours after it starts, and the latest reading is the one from its sixth hour, whatever the time of the request.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np

from . import cases, drift, gefs, nbm, net, stations, store
from .grid import Sampler, decode

NWS = "https://api.weather.gov"
#: How far back the NWS service holds readings. Older ones come from the GHCNh archive.
NWS_DAYS = 5
_REJECTED = ("X", "Q", "B")
#: The first operational run of the model version that training covers.
_FIRST = datetime(2020, 9, 24)


def now() -> datetime:
    """The time in UTC, without a zone, which is how every time in this package is kept."""
    return datetime.now(UTC).replace(tzinfo=None)


#: The days whose midnight run NOAA made over again with the model of 2020, and those it made with the model of 2012.
_AGAIN = datetime(2000, 1, 1), datetime(2019, 12, 31)
_OLDER = datetime(1984, 12, 2), datetime(2020, 9, 23)


def _source(run: datetime) -> str:
    """The archive that holds a run: ``operational``, ``reforecast``, or ``older``."""
    return "operational" if run >= _FIRST else "reforecast" if _AGAIN[0] <= run < _AGAIN[1] + timedelta(days=1) else "older"


def is_older(issue: datetime) -> bool:
    """Whether a forecast issued at ``issue`` comes from the older reforecast."""
    return _source(issue - store.ISSUE_DELAY) == "older"


def newest_run(issue: datetime, last_step: int = int(gefs.STEPS[-1])) -> datetime:
    """The newest GEFS run a caller has at ``issue``. A run that lacks ``last_step`` is passed over for the one before.

    Before September 24, 2020, it is the newest midnight run of a reforecast, as if NOAA had run that model then.
    """
    ready = issue - store.ISSUE_DELAY
    kind = _source(ready)
    if kind != "operational":
        midnight = ready.replace(hour=0, minute=0, second=0, microsecond=0)
        if midnight < _OLDER[0]:
            raise ValueError(f"no archive holds a run for an issue_time of {issue:%Y-%m-%d %H:%M}. The first is for "
                             f"{_OLDER[0] + store.ISSUE_DELAY:%Y-%m-%d %H:%M}.")
        for days in range(5):
            run = midnight - timedelta(days=days)
            if _source(run) != kind or (gefs.holds_older if kind == "older" else gefs.holds_reforecast)(run):
                return run
        raise LookupError(f"NOAA holds no complete reforecast from the 5 days before {issue:%Y-%m-%d %H:%M} UTC")
    run = ready.replace(hour=ready.hour // 6 * 6, minute=0, second=0, microsecond=0)
    for _ in range(5):
        if run < _FIRST:
            break
        try:
            net.get(gefs.operational_url(run, last_step, "gespr") + ".idx")
            return run
        except net.NotFound:
            run -= timedelta(hours=6)
    raise LookupError(f"NOAA holds no complete GEFS run from the 30 hours before {issue:%Y-%m-%d %H:%M} UTC")


def steps_for(leads: np.ndarray, width: int, run: datetime) -> list[int]:
    """The steps that windows at ``leads`` read, with the first three, which the latest reading is compared with, and
    those that tell a revision of NBM."""
    wanted = {3, 6, 9, 12, *(int(h) for h in drift.hours_read(run).ravel() if h > 0)}
    slow = np.array(gefs.SLOW)
    for lead in np.unique(leads):
        middle = min(max(lead + width / 2, gefs.STEPS[0] + 3), gefs.STEPS[-1] - 3)
        low, high = middle - 13, middle + 13
        # Humidity and pressure are drawn between slow steps, and a 6-hour bucket needs the 3-hour one inside it.
        low = max([s for s in slow if s <= low], default=slow[0])
        high = min([s for s in slow if s >= high], default=slow[-1])
        wanted |= {int(s) for s in gefs.STEPS if low - 3 <= s <= high}
    return sorted(wanted)


def read_run(run: datetime, sampler: Sampler, height: np.ndarray, steps: list[int]) -> np.ndarray:
    """``(gefs.STEPS, gefs.NAMES, points)`` in US units. ``height`` is the ground of the model at each point."""
    kind = _source(run)
    if kind == "older":
        return cases.to_us(gefs.older(run, sampler, height, latest=max(steps)))
    if kind == "reforecast":
        return cases.to_us(gefs.reforecast(run, sampler, height, steps=steps, parallel=5))
    check_version(run, sampler, height)
    return cases.to_us(gefs.operational(run, sampler, steps))


def check_version(run: datetime, sampler: Sampler, trained: np.ndarray) -> None:
    """Refuse a run whose ground is not the one the model was trained over. NOAA's files carry no version number, and
    a new version comes with a new grid and new terrain."""
    url = f"{gefs.OPERATIONAL}/gefs.{run:%Y%m%d}/{run:%H}/atmos/pgrb2sp25/gec00.t{run:%H}z.pgrb2s.0p25.f000"
    span = net.spans(net.get(url + ".idx").decode(), [":HGT:surface"])[0]
    moved = np.abs(sampler.at(decode(net.get(url, span))) - trained)
    if np.quantile(moved, 0.9) > 15:
        raise RuntimeError(f"the GEFS run of {run:%Y-%m-%d %H}Z has a different ground from {gefs.VERSION}, so NOAA has "
                           "changed the model. These corrections were learned from the old one. Install a version of "
                           "weather trained on the new model.")


def _from_nws(icao: str, start: datetime, end: datetime) -> list[tuple[datetime, int, float, float, float, float]]:
    """``(time, rank, temperature, wind, direction, gust)`` for each report, in degrees Celsius, m/s, and degrees."""
    url = f"{NWS}/stations/{icao}/observations?start={start:%Y-%m-%dT%H:%M:%SZ}&end={end:%Y-%m-%dT%H:%M:%SZ}"
    try:
        body = json.loads(net.get(url, headers={"Accept": "application/geo+json"}))
    except (net.NotFound, OSError, ValueError):
        return []
    out = []
    for feature in body.get("features", []):
        p = feature["properties"]

        def value(name: str, factor: float, p=p) -> float:
            held = p.get(name) or {}
            bad = held.get("value") is None or held.get("qualityControl") in _REJECTED
            return float("nan") if bad else float(held["value"]) * factor

        at = datetime.fromisoformat(p["timestamp"]).astimezone(UTC).replace(tzinfo=None)
        raw = p.get("rawMessage") or ""
        rank = 0 if raw.startswith("METAR") else 2 if raw.startswith("SPECI") else 1
        speed, turned, gust = value("windSpeed", 1 / 3.6), value("windDirection", 1.0), value("windGust", 1 / 3.6)
        # A calm wind is reported as coming from 0 degrees, and north as 360.
        out.append((at, rank, value("temperature", 1.0), speed, turned if 0 < turned <= 360 else float("nan"), gust if gust > speed else float("nan")))
    return out


def readings(table, which: np.ndarray, first: datetime, hours: int) -> np.ndarray:
    """``(hours, 4, stations)`` of temperature (degrees Fahrenheit), wind (mph), direction, and gust (mph) at whole hours from
    ``first``.

    Only the stations at the positions ``which`` are read, and the rest are missing. A report belongs to an hour by the
    rule of ``stations.hourly``.
    """
    out = np.full((hours, 4, len(table)), np.nan, dtype=np.float32)
    if now() - first < timedelta(days=NWS_DAYS):
        ends = first + timedelta(hours=hours - 1, minutes=10)
        names = [table["icao"][int(i)] for i in which]
        with ThreadPoolExecutor(12) as pool:
            found = pool.map(lambda n: _from_nws(n, first - timedelta(minutes=20), ends), names)
            for i, reports in zip(which, found):
                for h in range(hours):
                    at = first + timedelta(hours=h)
                    near = [(rank, abs(t - at), *values) for t, rank, *values in reports
                            if -timedelta(minutes=20) <= t - at <= timedelta(minutes=10)]
                    # The direction and the gust come from the report that gave the speed.
                    for k, fields in ((0, (0,)), (1, (1, 2, 3))):
                        good = [r for r in sorted(near, key=lambda r: r[:2]) if np.isfinite(r[2 + k])]
                        for field in fields if good else ():
                            out[h, field, i] = good[0][2 + field]
    else:
        held = stations.read_year([table["id"][int(i)] for i in which], first.year).astype(np.float32)
        held[held == stations.MISSING] = np.nan
        at = int((first - datetime(first.year, 1, 1)) / timedelta(hours=1))
        block = held[at : at + hours, [0, 1, 3, 4]] / stations.SCALE
        out[np.ix_(range(len(block)), (0, 1, 2, 3), which)] = block
    out[:, 0] = out[:, 0] * 1.8 + 32
    out[:, [1, 3]] *= cases.MPH
    return out


def blend(run: datetime, table, steps: np.ndarray, first: int, last: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``cases.blend_windows`` at every station for the newest NBM run a caller has, that run's ``drift.contrast``, and its
    ``cases.blend_vectors``. All are missing without a run."""
    try:
        used, hours, values = nbm.newest(store.nbm_run(run), table["icao"].to_list())
    except net.NotFound:
        return (np.full((last - first + 1, len(cases.BLEND), len(table)), np.nan, dtype=np.float32),
                np.full((drift.SPANS, len(drift.TIMES), len(drift.READS)), np.nan),
                np.full((2, last - first + 1, len(table)), np.nan, dtype=np.float32))
    hours, values = hours + int((used - run) / timedelta(hours=1)), values.astype(np.float32)
    forecast = cases.forecast_windows(steps, first, last, width)
    keep = cases.usable(table)
    return (cases.blend_windows(hours, values, steps, forecast, first, last, width),
            drift.contrast(run, hours, values[:, :, keep], steps[:, :, keep], table["longitude"].to_numpy()[keep]),
            cases.blend_vectors(hours, values, steps, forecast, first, last, width))
