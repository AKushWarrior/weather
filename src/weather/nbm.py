"""The National Blend of Models (NBM), read from its station text bulletins.

NOAA writes three bulletins every hour for about 9,600 stations: ``NBS`` (every 3 hours to about 72), ``NBE`` (00Z and
12Z to about 192), and ``NBX`` (the same to about 264). They are joined into one series for each station, with the
shorter bulletin kept where two overlap. Temperature is in whole degrees Fahrenheit and wind in whole knots.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np

from . import net

BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
#: The first run with every bulletin in the public archive.
START = datetime(2020, 5, 18)
KNOT = 1.15077945

#: ``t`` and ``t_sd`` in degrees Fahrenheit, ``wind`` and ``wind_sd`` in mph, and ``pop``, the chance in percent of at
#: least 0.01 inch in the ``hours`` that end at the valid time. ``direction`` is where the wind comes from, in tens of
#: degrees clockwise from north, as the bulletins give it.
FIELDS = ("t", "t_sd", "wind", "wind_sd", "pop", "hours", "direction")
_ROWS = {"TMP": "t", "TSD": "t_sd", "WSP": "wind", "WSD": "wind_sd", "P06": "p06", "P12": "p12", "WDR": "direction"}
_HEADER = re.compile(r"^ ?(\w+)\s+NBM\s+(?:V[\d.]+\s+)?(NB\w)\s+GUIDANCE\s+(\d+)/(\d+)/(\d{4})\s+(\d{2})00\s+UTC", re.MULTILINE)


def url(run: datetime, product: str) -> str:
    return f"{BUCKET}/blend.{run:%Y%m%d}/{run:%H}/text/blend_{product}tx.t{run:%H}z"


def _cells(line: str) -> list[tuple[int, int]]:
    """``(position of the last digit, value)`` for every number in a row. The extended bulletins put a bar between
    days and pad the climate columns with 99s."""
    return [(m.end(), int(m.group())) for m in re.finditer(r"-?\d+", line[4:].replace("|", " "))]


def parse(text: str, wanted: set[str]) -> dict[str, dict[int, dict[str, int]]]:
    """``{station: {hours since the run: {row: value}}}`` for the stations in ``wanted``.

    Columns are matched to the ``FHR`` row by where each number ends. Counting columns would fail on rows that leave
    blanks, as the 6-hour rows do.
    """
    heads = list(_HEADER.finditer(text))
    out: dict[str, dict[int, dict[str, int]]] = {}
    for head, after in zip(heads, [*heads[1:], None]):
        station = head.group(1)
        if station not in wanted:
            continue
        rows = {}
        for line in text[head.end() : after.start() if after else None].splitlines():
            label = line[:5].strip()
            if label == "FHR" or label in _ROWS:
                rows[label] = _cells(line)
        if "FHR" not in rows:
            continue
        ends = {end: hour for end, hour in rows.pop("FHR")}
        table: dict[int, dict[str, int]] = {}
        for label, cells in rows.items():
            for end, value in cells:
                hour = ends.get(end)
                if hour is not None and value not in (-99, 999):
                    table.setdefault(hour, {})[_ROWS[label]] = value
        out[station] = table
    return out


def read(run: datetime, stations: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """``(hours, values)`` for one run: valid times in hours since ``run``, and ``(times, FIELDS, stations)``."""
    wanted = {s: i for i, s in enumerate(stations)}
    with ThreadPoolExecutor(3) as pool:
        bodies = list(pool.map(lambda p: net.get(url(run, p)).decode("latin-1"), ("nbs", "nbe", "nbx")))
    products = [parse(body, set(wanted)) for body in bodies]
    hours: list[int] = []
    owner: dict[int, int] = {}
    for k, product in enumerate(products):
        # Every station in a bulletin shares its valid times, so one station with a full table gives them.
        seen = sorted({h for table in list(product.values())[:20] for h in table})
        for h in seen:
            if not hours or h > max(hours):
                owner[h] = k
                hours.append(h)
    values = np.full((len(hours), len(FIELDS), len(stations)), np.nan, dtype=np.float32)
    for i, h in enumerate(hours):
        for station, table in products[owner[h]].items():
            cell, s = table.get(h), wanted[station]
            if not cell:
                continue
            values[i, 0, s] = cell.get("t", np.nan)
            values[i, 1, s] = cell.get("t_sd", np.nan)
            values[i, 2, s] = cell.get("wind", np.nan) * KNOT
            values[i, 3, s] = cell.get("wind_sd", np.nan) * KNOT
            values[i, 6, s] = cell.get("direction") or np.nan
            if "p06" in cell:
                values[i, 4, s], values[i, 5, s] = cell["p06"], 6
            elif "p12" in cell and owner[h] > 0:
                values[i, 4, s], values[i, 5, s] = cell["p12"], 12
    return np.array(hours), values


def run_for(issue: datetime, delay: timedelta) -> datetime:
    """The newest run published by ``issue``."""
    return (issue - delay).replace(minute=0, second=0, microsecond=0)


def newest(run: datetime, stations: list[str], back: int = 6) -> tuple[datetime, np.ndarray, np.ndarray]:
    """``read``, from ``run`` or the latest run before it that the archive holds, up to ``back`` hours earlier. The
    run read comes first in what is returned."""
    for k in range(back + 1):
        earlier = run - timedelta(hours=k)
        try:
            return earlier, *read(earlier, stations)
        except net.NotFound:
            continue
    raise net.NotFound(f"no NBM bulletins in the {back} hours to {run:%Y-%m-%d %H}Z")


def headers(text: str) -> list[str]:
    """Every station in a bulletin, in file order."""
    return [m.group(1) for m in _HEADER.finditer(text)]
