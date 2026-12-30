"""The training store: every forecast and observation the model learns from, at every station.

Layout, under one root:

* ``stations.parquet``: one row for each station, with its terrain and the forecast model's own ground height.
* ``reforecast/2004/2004010500.npz`` and ``operational/...``: ``steps`` by ``gefs.NAMES`` by station.
* ``nbm/2024/2024010100.npz``: the NBM run a caller would have had when that GEFS run was issued.
* ``observations/2024.npz``: hours of the year by ``stations.FIELDS`` by station.
* ``mesonet/2024/2024010112.parquet``: the readings of one hour from MADIS, a row for each station.
* ``places.parquet``: the stations of MADIS that are learned from, with the same columns as ``stations.parquet``.
* ``places/2024/2024010100.npz``: the first three days of a GEFS run at each of them.
* ``airquality/2024.parquet``, ``cities.parquet``, and ``cities/...``: the same for the air monitors of EPA.
* ``atlas/2024_1.npz``: sums over some of a season's hours for the atlas of ``urma``, and ``atlas.npz``, the atlas.

The station axis has the same order in every ``.npz`` file.
"""

from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import airquality, gefs, mesonet, nbm, net, stations, terrain, urma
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


#: Between hours read from MADIS and URMA. Every 35th hour takes each hour of the day in turn, and the readings only
#: have to show what a place is like on average.
LOCAL_EVERY = timedelta(hours=35)


def local_hours() -> list[datetime]:
    first = datetime(2020, 9, 24, 12)
    return [first + k * LOCAL_EVERY for k in range(int((END - first) / LOCAL_EVERY) + 1)]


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


#: The sets of places away from airports. Each has a table, forecasts, and cases under its name.
PLACE_SETS = ("places", "cities")
#: The last lead read at them. How a place differs from its surroundings shows best while the
#: forecast itself is good.
PLACE_LEAD = 72


def _mesonet(root: str | Path) -> pl.DataFrame:
    """Every station of the MADIS files with where it stands and how many readings it has."""
    paths = sorted((Path(root) / "mesonet").glob("*/*.parquet"))
    # Whole files read at once. A lazy scan reads each in small pieces, which over a network disk took minutes.
    with ThreadPoolExecutor(32) as pool:
        held = pl.concat(pool.map(lambda p: pl.read_parquet(io.BytesIO(p.read_bytes())), paths))
    return (
        held.group_by("network", "id")
        .agg(pl.col("latitude", "longitude", "elevation").median(), t=pl.col("t").count(), wind=pl.col("wind").count(),
             moved=pl.max_horizontal(pl.col("latitude").max() - pl.col("latitude").min(),
                                     pl.col("longitude").max() - pl.col("longitude").min()))
        .sort("network", "id")
    )


def pick_places(root: str | Path, least: int = 300, apart: float = 0.15) -> pl.DataFrame:
    """The MADIS stations to learn from, before their ground is known.

    A station needs ``least`` readings and a fixed address. One within a kilometer of an airport's station is likely the
    same instruments under another name. Of the networks without a standard for siting, the longest record is kept in
    each box of ``apart`` degrees.
    """
    held = _mesonet(root).filter(pl.max_horizontal("t", "wind") >= least, pl.col("moved") < 0.01)
    known = pl.read_parquet(Path(root) / "stations.parquet")
    a, b = known["latitude"].to_numpy(), known["longitude"].to_numpy()
    x, y = held["latitude"].to_numpy(), held["longitude"].to_numpy()
    near = np.array([np.hypot((a - p) * 111.2, (b - q) * 111.2 * np.cos(np.radians(p))).min() for p, q in zip(x, y)])
    held = held.filter(pl.Series(near > 1.0)).with_columns(sited=pl.col("network").is_in(list(mesonet.SITED)))
    # Two networks can carry one station. The copy from a network with a standard is kept.
    held = held.sort(["sited", "t", "network", "id"], descending=[True, True, False, False]).unique(
        [pl.col("latitude").round(2), pl.col("longitude").round(2)], keep="first", maintain_order=True)
    box = [(pl.col("latitude") / apart).floor(), (pl.col("longitude") / apart).floor()]
    rest = held.filter(~pl.col("sited")).unique(box, keep="first", maintain_order=True)
    return pl.concat([held.filter("sited"), rest]).sort("network", "id").drop("moved")


def pick_cities(root: str | Path, least: int = 300) -> pl.DataFrame:
    """The air monitors to learn from, by the rules of ``pick_places``."""
    held = pl.concat([pl.read_parquet(p) for p in sorted((Path(root) / "airquality").glob("*.parquet"))])
    # A site that changed the way it averages wind keeps the way it used longest.
    held = held.with_columns(network=pl.col("network").mode().first().over("id"))
    held = held.group_by("network", "id").agg(
        pl.col("latitude", "longitude").median(), t=pl.col("t").count(), wind=pl.col("wind").count(),
        moved=pl.max_horizontal(pl.col("latitude").max() - pl.col("latitude").min(),
                                pl.col("longitude").max() - pl.col("longitude").min()))
    held = held.filter(pl.max_horizontal("t", "wind") >= least, pl.col("moved") < 0.01)
    known = pl.read_parquet(Path(root) / "stations.parquet")
    a, b = known["latitude"].to_numpy(), known["longitude"].to_numpy()
    near = np.array([np.hypot((a - p) * 111.2, (b - q) * 111.2 * np.cos(np.radians(p))).min()
                     for p, q in zip(held["latitude"].to_numpy(), held["longitude"].to_numpy())])
    return held.filter(pl.Series(near > 1.0)).with_columns(
        sited=pl.lit(True), elevation=pl.lit(None, pl.Float64)).sort("network", "id").drop("moved")


def write_places(root: str | Path, picked: pl.DataFrame, ground: np.ndarray, which: str = "places", off: float = 40.0,
                 ) -> pl.DataFrame:
    """Keep the places whose stated elevation, if they state one, agrees with the ground at their coordinates."""
    table = picked.with_columns(**{f"ground_{f}": pl.Series(ground[:, i]) for i, f in enumerate(terrain.FIELDS)},
                                name=pl.col("id"), icao=pl.lit(""))
    table = table.with_columns(pl.col("elevation").fill_null(pl.col("ground_height")))
    table = table.filter((pl.col("elevation") - pl.col("ground_height")).abs() <= off)
    sampler = Sampler(table["latitude"].to_numpy(), table["longitude"].to_numpy())
    table = table.with_columns(model_height=pl.Series(gefs.terrain(sampler).astype(float)))
    table.write_parquet(Path(root) / f"{which}.parquet")
    return table


def write_forecast(root: str | Path, kind: str, init: datetime) -> str:
    path = path_of(root, kind, init)
    if path.exists():
        return "kept"
    table = pl.read_parquet(Path(root) / f"{kind if kind in PLACE_SETS else 'stations'}.parquet")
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
    elif kind in PLACE_SETS:
        values = gefs.operational(init, sampler, [int(k) for k in gefs.STEPS if k <= PLACE_LEAD + 24])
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


def write_mesonet(root: str | Path, hour: datetime) -> str:
    path = Path(root) / "mesonet" / str(hour.year) / f"{hour:%Y%m%d%H}.parquet"
    if path.exists():
        return "kept"
    frame = mesonet.read(hour)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(f".{os.getpid()}.part")
    frame.write_parquet(scratch, compression="zstd")
    scratch.replace(path)
    return "written"


def write_airquality(root: str | Path, year: int) -> str:
    path = Path(root) / "airquality" / f"{year}.parquet"
    if path.exists():
        return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    airquality.read(year, [h for h in local_hours() if h.year == year]).write_parquet(path, compression="zstd")
    return "written"


def write_atlas(root: str | Path, season: int, part: int, hours: list[datetime]) -> str:
    path = Path(root) / "atlas" / f"{season}_{part}.npz"
    if path.exists():
        return "kept"
    gram, sums, lost = urma.accumulate(hours)
    _save(path, gram=gram, lost=np.array(lost), **sums)
    return "written"


def merge_atlas(root: str | Path) -> str:
    """Solve for the atlas from every part."""
    gram, sums = 0.0, {}
    paths = sorted((Path(root) / "atlas").glob("*.npz"))
    for path in paths:
        with np.load(path) as held:
            gram = gram + held["gram"]
            for name in urma.VARIABLES:
                sums[name] = sums.get(name, 0) + held[name]
    made = urma.solve(gram, sums)
    np.savez(Path(root) / "atlas.npz", **made)
    return f"{len(paths)} parts, {int(gram[0, 0, 0])} hours"
