"""The training store: every forecast and observation the model learns from, at every station.

Layout, under one root:

* ``stations.parquet``: one row for each station, with its terrain and the forecast model's own ground height.
* ``reforecast/2004/2004010500.npz`` and ``operational/...``: ``steps`` by ``gefs.NAMES`` by station.
* ``nbm/2024/2024010100.npz``: the NBM run a caller would have had when that GEFS run was issued.
* ``observations/2024.npz``: hours of the year by ``stations.FIELDS`` by station.

The station axis has the same order in every file.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import gefs, nbm, net, stations, terrain
from .grid import Sampler

#: Hours from a run's start until its last step is published. The step for day 16 reached AWS between 6 h 28 min and
#: 6 h 35 min after the start on the four days I checked, from 2020 to 2026.
ISSUE_DELAY = timedelta(hours=7)
#: Hours from an NBM run's start until its bulletins are published: 35 to 70 minutes, and up to 1 h 44 min in 2026.
NBM_DELAY = timedelta(hours=2)
#: Hours until a station's routine report reaches a caller.
OBSERVATION_DELAY = timedelta(hours=1)

YEARS = tuple(range(2000, 2027))
END = datetime(2026, 12, 27)
#: The reforecast has one run a day. Every fourth day covers each weekday and keeps the transfer near 3 TB.
REFORECAST_EVERY = timedelta(days=4)
#: Every 42 hours takes each of the four daily runs in turn, because a live forecast can start from any of them.
OPERATIONAL_EVERY = timedelta(hours=42)


def reforecast_inits() -> list[datetime]:
    first, last = datetime(2000, 1, 1), datetime(2019, 12, 31)
    return [first + k * REFORECAST_EVERY for k in range(int((last - first) / REFORECAST_EVERY) + 1)]


def operational_inits() -> list[datetime]:
    first = datetime(2020, 9, 24)
    return [first + k * OPERATIONAL_EVERY for k in range(int((END - first) / OPERATIONAL_EVERY) + 1)]


def nbm_run(init: datetime) -> datetime:
    """The newest NBM run a caller has when the GEFS run from ``init`` is complete."""
    return nbm.run_for(init + ISSUE_DELAY, NBM_DELAY)


def _save(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
    np.savez_compressed(scratch, **arrays)
    scratch.replace(path)


def path_of(root: str | Path, kind: str, init: datetime) -> Path:
    return Path(root) / kind / str(init.year) / f"{init:%Y%m%d%H}.npz"


def choose_stations(root: str | Path, least: int = 150_000) -> pl.DataFrame:
    """Every station in the lower 48 with substantial hourly files in at least two of 2021, 2023, and 2025 and an NBM
    bulletin of its own."""
    path = Path(root) / "stations.parquet"
    if path.exists():
        return pl.read_parquet(path)
    sizes = [stations.file_sizes(y) for y in (2021, 2023, 2025)]
    text = net.get(nbm.url(END, "nbs")).decode("latin-1")
    bulletins = set(nbm.headers(text))
    seen, kept = set(), []
    for s in stations.catalog():
        if s.icao in bulletins and s.icao not in seen and sum(z.get(s.id, 0) > least for z in sizes) >= 2:
            seen.add(s.icao)
            kept.append(s)
    latitude = np.array([s.latitude for s in kept])
    longitude = np.array([s.longitude for s in kept])
    ground = terrain.describe_many(latitude, longitude, parallel=12)
    table = pl.DataFrame({
        "id": [s.id for s in kept], "icao": [s.icao for s in kept], "name": [s.name for s in kept],
        "latitude": latitude, "longitude": longitude, "elevation": [s.elevation for s in kept],
        "model_height": gefs.terrain(Sampler(latitude, longitude)).astype(float),
        **{f"ground_{name}": ground[:, i] for i, name in enumerate(terrain.FIELDS)},
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(path)
    return table


def write_forecast(root: str | Path, kind: str, init: datetime) -> str:
    path = path_of(root, kind, init)
    if path.exists():
        return "kept"
    table = pl.read_parquet(Path(root) / "stations.parquet")
    sampler = Sampler(table["latitude"].to_numpy(), table["longitude"].to_numpy())
    if kind == "nbm":
        run, hours, values = nbm.newest(nbm_run(init), table["icao"].to_list())
        # Kept as hours since the GEFS run, the clock every other file uses.
        shift = int((run - init) / timedelta(hours=1))
        whole = np.where(np.isnan(values), gefs.MISSING, np.rint(values * 100)).astype(np.int16)
        _save(path, hours=hours + shift, values=whole)
        return "written"
    if kind == "reforecast":
        values = gefs.reforecast(init, sampler, table["model_height"].to_numpy().astype(np.float32))
    else:
        values = gefs.operational(init, sampler)
    _save(path, values=gefs.pack(values))
    return "written"


def write_observations(root: str | Path, year: int) -> str:
    path = Path(root) / "observations" / f"{year}.npz"
    if path.exists():
        return "kept"
    table = pl.read_parquet(Path(root) / "stations.parquet")
    _save(path, values=stations.read_year(table["id"].to_list(), year, parallel=8))
    return "written"
