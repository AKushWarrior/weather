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

from . import airquality, aorc, gefs, mesonet, nbm, net, stations, terrain, urma
from .grid import Sampler
from .place import Sites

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
#: The older reforecast fills in for less than a year, and its server takes few connections.
OLDER_EVERY = timedelta(days=8)
#: Every 42 hours takes each of the four daily runs in turn, because a live forecast can start from any of them.
OPERATIONAL_EVERY = timedelta(hours=42)


def reforecast_inits() -> list[datetime]:
    first, last = datetime(2000, 1, 1), datetime(2019, 12, 31)
    return [first + k * REFORECAST_EVERY for k in range(int((last - first) / REFORECAST_EVERY) + 1)]


def older_inits() -> list[datetime]:
    """The runs of the older reforecast. It serves the days that the newer one lacks, on either side of its 20 years."""
    first, last = datetime(1999, 1, 1), datetime(2020, 9, 23)
    return [first + k * OLDER_EVERY for k in range(int((last - first) / OLDER_EVERY) + 1)]


def inits(kind: str) -> list[datetime]:
    return {"reforecast": reforecast_inits, "older": older_inits}.get(kind, operational_inits)()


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


def _fields(path: Path) -> int:
    """How many fields a file of the store holds, or none if it is not there. A file written before a field was added is
    read again, and the values it held stay as they were, so that what was trained on them can be repeated."""
    if not path.exists():
        return 0
    with np.load(path) as held:
        return held["values"].shape[1]


def older_heights(root: str | Path) -> np.ndarray:
    """The ground of the older reforecast's model at each station of the store."""
    path = Path(root) / "older_height.npy"
    if not path.exists():
        table = pl.read_parquet(Path(root) / "stations.parquet")
        scratch = path.with_name(f"{path.stem}.{os.getpid()}.npy")
        np.save(scratch, gefs.older_terrain(Sampler(table["latitude"].to_numpy(), table["longitude"].to_numpy())))
        scratch.replace(path)
    return np.load(path)


def write_forecast(root: str | Path, kind: str, init: datetime) -> str:
    path = path_of(root, kind, init)
    if path.exists() and (kind != "nbm" or _fields(path) == len(nbm.FIELDS)):
        return "kept"
    table = pl.read_parquet(Path(root) / f"{kind if kind in PLACE_SETS else 'stations'}.parquet")
    sampler = Sampler(table["latitude"].to_numpy(), table["longitude"].to_numpy())
    if kind == "nbm":
        run, hours, values = nbm.newest(nbm_run(init), table["icao"].to_list())
        # Kept as hours since the GEFS run, the clock every other file uses.
        shift = int((run - init) / timedelta(hours=1))
        whole = np.where(np.isnan(values), gefs.MISSING, np.rint(values * 100)).astype(np.int16)
        if path.exists():
            with np.load(path) as held:
                if not np.array_equal(held["hours"], hours + shift):
                    raise ValueError(f"the NBM run of {run:%Y-%m-%d %H}Z has other hours than the ones in {path.name}")
                whole[:, : held["values"].shape[1]] = held["values"]
        _save(path, hours=hours + shift, values=whole)
        return "written"
    if kind == "reforecast":
        values = gefs.reforecast(init, sampler, table["model_height"].to_numpy().astype(np.float32))
    elif kind == "older":
        values = gefs.older(init, sampler, older_heights(root).astype(np.float32), parallel=5)
    elif kind in PLACE_SETS:
        values = gefs.operational(init, sampler, [int(k) for k in gefs.STEPS if k <= PLACE_LEAD + 24])
    else:
        values = gefs.operational(init, sampler)
    _save(path, values=gefs.pack(values))
    return "written"


def write_observations(root: str | Path, year: int) -> str:
    path = Path(root) / "observations" / f"{year}.npz"
    if _fields(path) == len(stations.FIELDS):
        return "kept"
    table = pl.read_parquet(Path(root) / "stations.parquet")
    values = stations.read_year(table["id"].to_list(), year, parallel=8)
    if path.exists():
        with np.load(path) as held:
            values[:, : held["values"].shape[1]] = held["values"]
    _save(path, values=values)
    return "written"


def _directions_added(path: Path, frame: pl.DataFrame, on: list[str]) -> pl.DataFrame:
    """``frame``, or the readings already at ``path`` with the directions of ``frame``."""
    if not path.exists():
        return frame
    return pl.read_parquet(path).join(frame.select(*on, "direction"), on=on, how="left")


def write_mesonet(root: str | Path, hour: datetime) -> str:
    path = Path(root) / "mesonet" / str(hour.year) / f"{hour:%Y%m%d%H}.parquet"
    if path.exists() and "direction" in pl.read_parquet_schema(path):
        return "kept"
    frame = _directions_added(path, mesonet.read(hour), ["network", "id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(f".{os.getpid()}.part")
    frame.write_parquet(scratch, compression="zstd")
    scratch.replace(path)
    return "written"


def write_airquality(root: str | Path, year: int) -> str:
    path = Path(root) / "airquality" / f"{year}.parquet"
    if path.exists() and "direction" in pl.read_parquet_schema(path):
        return "kept"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = airquality.read(year, [h for h in local_hours() if h.year == year])
    _directions_added(path, frame, ["id", "hour"]).write_parquet(path, compression="zstd")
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


def bend_hours() -> list[datetime]:
    """The hours the bend of ``urma`` is learned from. They end before the seasons a finished model is scored on."""
    return [h for h in local_hours() if h < datetime(2024, 7, 1)]


def write_bend(root: str | Path, part: int, hours: list[datetime]) -> str:
    path = Path(root) / "bend" / f"{part}.npz"
    if path.exists():
        return "kept"
    gram, sums, lost = urma.accumulate_bend(hours)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(path, gram=gram, sums=sums, lost=np.array(lost))
    return "written"


def merge_bend(root: str | Path) -> str:
    """Solve for the bend from every part."""
    gram, sums, lost, paths = 0.0, 0.0, 0, sorted((Path(root) / "bend").glob("*.npz"))
    for path in paths:
        with np.load(path) as held:
            gram, sums, lost = gram + held["gram"].astype(float), sums + held["sums"], lost + int(held["lost"])
    np.save(Path(root) / "bend.npy", urma.solve_bend(gram, sums))
    return f"{len(paths)} parts, {int(gram[2, 2, 0, 0])} hours, {lost} absent"


def analysis_parts() -> list[tuple[int, int, list[int]]]:
    """The hours of ``local_hours`` by the block of the 1 km archive that holds them: the year, the block, and the hours,
    counted from the start of the year."""
    out: dict[tuple[int, int], list[int]] = {}
    for hour in local_hours():
        if hour.year <= max(aorc.years()):
            h = int((hour - datetime(hour.year, 1, 1)) / timedelta(hours=1))
            out.setdefault((hour.year, h // 144), []).append(h)
    return [(year, block, hours) for (year, block), hours in sorted(out.items())]


def early_parts(first: int = 1999, last: int = 2019) -> list[tuple[int, int, list[int]]]:
    """Hours from the years before GEFS version 12 ran, as ``analysis_parts``: every sixth block, at every eleventh hour, so
    that the sample walks through the seasons and the clock. The sources of the analysis changed over those years."""
    return [(year, block, list(range(block * 144 + year % 11, block * 144 + 144, 11)))
            for year in range(first, last + 1) for block in range(year % 6, 60, 6)]


def write_analysis(root: str | Path, year: int, block: int, hours: list[int], folder: str = "analysis") -> str:
    """NOAA's 1 km analysis at every station and then every place of each set, at some hours. A reading at a place is one
    hour's, so this is what a history of the place would start from."""
    path = Path(root) / folder / f"{year}_{block}.npz"
    if path.exists():
        return "kept"
    tables = [pl.read_parquet(Path(root) / f"{name}.parquet") for name in ("stations", *PLACE_SETS)]
    sites = Sites(*(np.concatenate([getattr(Sites.of(t), f) for t in tables]) for f in Sites.__dataclass_fields__))
    values = aorc.analysis(year, np.array(hours), sites, ("t", "u", "v"), parallel=24)
    _save(path, hours=np.array([int((datetime(year, 1, 1) - datetime(1970, 1, 1)) / timedelta(hours=1)) + h for h in hours]),
          values=values, first=np.cumsum([0, *(t.height for t in tables)]))
    return "written"


def write_level(root: str | Path, year: int, month: int) -> str:
    """The summed wind of HRRR and of ERA5 over every 29th hour of a month, by version of HRRR."""
    from . import era5, hrrr

    path = Path(root) / "hrrr_level" / f"{year}_{month}.npz"
    if path.exists():
        return "kept"
    begin, end = (int((datetime(year + m // 12, m % 12 + 1, 1) - datetime(1970, 1, 1)) / timedelta(hours=1)) for m in (month - 1, month))
    hours = np.arange(begin + begin % 29, end, 29)
    south, west = np.meshgrid(np.arange(20, 54, 0.25), np.arange(-136, -59, 0.25), indexing="ij")
    ours, theirs, many = (np.zeros((len(hrrr.VERSIONS) + 1, *shape), np.float32) for shape in ((hrrr.GRID.rows, hrrr.GRID.columns), south.shape, ()))
    coarse = era5.fields(hours, south.ravel(), west.ravel(), ("u", "v"))
    for v in np.unique(hrrr.version(hours)):
        some = np.flatnonzero(hrrr.version(hours) == v)
        ours[v], there = hrrr.speeds(hours[some])
        theirs[v] = np.hypot(coarse[some[there], 0], coarse[some[there], 1]).sum(0).reshape(south.shape)
        many[v] = there.sum()
    _save(path, ours=ours, theirs=theirs, many=many)
    return "written"


def merge_level(root: str | Path) -> list[int]:
    """Write ``hrrr_level.npz``, from every month, and give the hours behind each version."""
    from . import hrrr

    ours = theirs = many = 0
    for path in sorted((Path(root) / "hrrr_level").glob("*.npz")):
        with np.load(path) as held:
            ours, theirs, many = ours + held["ours"].astype(float), theirs + held["theirs"].astype(float), many + held["many"]
    latitude, longitude = hrrr.GRID.points()
    down, along = (latitude - 20) * 4, (longitude + 136) * 4
    i, j = np.floor(down).astype(int), np.floor(along).astype(int)
    a, b = down - i, along - j
    at = ((1 - a) * (1 - b) * theirs[:, i, j] + (1 - a) * b * theirs[:, i, j + 1] + a * (1 - b) * theirs[:, i + 1, j]
          + a * b * theirs[:, i + 1, j + 1])
    _save(Path(root) / "hrrr_level.npz", ratio=hrrr.Level.of(at, ours).ratio)
    return many.astype(int).tolist()


def read_level(root: str | Path):
    from .hrrr import Level

    with np.load(Path(root) / "hrrr_level.npz") as held:
        return Level(held["ratio"])


def write_guess(root: str | Path, base: str, path: str) -> str:
    """ERA5, HRRR, or the first hours of GEFS runs at the hours and points of a file of the 1 km analysis, which ``path`` names
    under ``root``. The later sample is ``analysis``, and the earlier one, which GEFS does not cover, ``early``."""
    from . import era5, hrrr

    root, given = Path(root), Path(path)
    out = root / "first_hours" / given.name if base == "GEFS" else root / base.lower() / f"{given.parent.name}_{given.name}"
    if out.exists():
        return "kept"
    with np.load(root / given) as held:
        hours = held["hours"]
    if base == "HRRR" and hours.min() < (hrrr.FIRST - datetime(1970, 1, 1)) / timedelta(hours=1):
        return "too early"
    tables = [pl.read_parquet(root / f"{name}.parquet") for name in ("stations", *PLACE_SETS)]
    latitude, longitude = (np.concatenate([t[c].to_numpy() for t in tables]) for c in ("latitude", "longitude"))
    read = {"ERA5": era5.fields, "HRRR": lambda *at: hrrr.fields(*at, read_level(root)), "GEFS": gefs.first_hours}[base]
    values = read(hours, latitude, longitude)
    if base == "ERA5":
        values = np.concatenate([values, era5.gusts(hours, latitude, longitude)[:, None]], axis=1)
    _save(out, hours=hours, values=values)
    return "written"
