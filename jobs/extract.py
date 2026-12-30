"""Extracts the training store on Modal, beside the archives.

Reading one point costs the same transfer as reading every station, because a GRIB message covers the globe. So this
job runs once, for every station, and everything else trains from what it writes.

    modal run jobs/extract.py::prepare            # stations, terrain, and what is to be read
    modal run --detach jobs/extract.py::extract   # forecasts, bulletins, and observations

Each piece is a file of its own, and a run skips the files that exist. Run it again to fill what failed.
"""

import modal

app = modal.App("weather-extract")
volume = modal.Volume.from_name("weather-store", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("eccodes>=2.40", "eccodeslib>=2.40", "lightgbm>=4.5", "numpy>=2", "polars>=1.30", "rasterio>=1.4",
                 "scipy", "urllib3>=2.2", "zstandard")
    .add_local_python_source("weather")
)
ROOT = "/store"
MOUNT = {ROOT: volume}


def _inits(kind: str) -> list:
    from weather import store

    return store.inits(kind)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=8192, timeout=3600)
def describe_ground():
    """The station table: every matched station, its terrain, and the forecast model's own ground height there."""
    from weather import store

    table = store.choose_stations(ROOT)
    volume.commit()
    return table.height


def _timed(work, *args) -> dict:
    """What the piece did, with the processor and wall time it took, to price the rest from a few."""
    import time

    wall, cpu = time.time(), time.process_time()
    done = work(ROOT, *args)
    volume.commit()
    return {"piece": args, "done": done, "wall": time.time() - wall, "cpu": time.process_time() - cpu}


@app.function(image=image, volumes=MOUNT, cpu=1, memory=2048, timeout=1800, retries=2, max_containers=200,
              region="us-east")
def forecast(kind: str, init):
    from weather import store

    return _timed(store.write_forecast, kind, init)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=3072, timeout=1800, retries=2, max_containers=4, region="us-east")
def older(init):
    """A run of the older reforecast. Four of these make 20 connections to its server, which is enough."""
    from weather import store

    return _timed(store.write_forecast, "older", init)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=6144, timeout=3600, retries=2, max_containers=30,
              region="us-east")
def observed(year: int):
    from weather import store

    return _timed(store.write_observations, year)


# One NOAA web server holds the MADIS archive, so few connections are opened to it.
@app.function(image=image, volumes=MOUNT, cpu=1, memory=4096, timeout=3600, retries=2, max_containers=8)
def local_readings(hours: list):
    from weather import net, store

    out = []
    for hour in hours:
        try:
            out.append(_timed(store.write_mesonet, hour))
        except net.NotFound as lacking:
            out.append({"piece": hour, "done": str(lacking), "wall": 0.0, "cpu": 0.0})
    return out


@app.function(image=image, volumes=MOUNT, cpu=2, memory=6144, timeout=3600, retries=2, max_containers=60, region="us-east")
def atlas_part(season: int, part: int, hours: list):
    from weather import store

    return _timed(store.write_atlas, season, part, hours)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=12288, timeout=3600, retries=2, max_containers=60, region="us-east")
def bend_part(part: int, hours: list):
    from weather import store

    return _timed(store.write_bend, part, hours)


@app.function(image=image, volumes=MOUNT, cpu=8, memory=32768, timeout=3600)
def merge_bend():
    from weather import store

    volume.reload()
    done = store.merge_bend(ROOT)
    volume.commit()
    return done


@app.function(image=image, volumes=MOUNT, cpu=4, memory=8192, timeout=3600, retries=2, max_containers=60, region="us-east")
def analysis_part(year: int, block: int, hours: list, folder: str = "analysis"):
    from weather import store

    return _timed(store.write_analysis, year, block, hours, folder)


@app.local_entrypoint()
def analysis(limit: int = 0, early: bool = False):
    """NOAA's 1 km analysis at every station and place, at the hours the places are read, or at hours from 1999 to 2019."""
    import time

    from weather import store

    start = time.time()
    asks = [(*part, "early") for part in store.early_parts()] if early else store.analysis_parts()
    done, failed = [], 0
    for r in analysis_part.starmap(asks[: limit or None], return_exceptions=True, order_outputs=False):
        if isinstance(r, Exception):
            failed += 1
            print(f"analysis failed: {str(r)[:300]}", flush=True)
        else:
            done.append(r)
    print(f"{len(done)} of {len(asks)} parts, {failed} failed, {sum(d['wall'] for d in done) / max(len(done), 1):.0f} s and "
          f"{sum(d['cpu'] for d in done) / max(len(done), 1):.0f} processor s each, {time.time() - start:.0f} s in all", flush=True)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=8192, timeout=3600, retries=2, max_containers=60, region="us-east")
def level_part(year: int, month: int):
    from weather import store

    return _timed(store.write_level, year, month)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=16384, timeout=3600)
def merge_level():
    from weather import store

    volume.reload()
    done = store.merge_level(ROOT)
    volume.commit()
    return done


@app.local_entrypoint()
def levels(last: str = "2026-08"):
    """What brings the mean wind of each version of HRRR to ERA5's, from August 2014 through the month ``last``."""
    year, month = (int(x) for x in last.split("-"))
    asks = [(y, m) for y in range(2014, year + 1) for m in range(1, 13) if (2014, 8) <= (y, m) <= (year, month)]
    failed = [str(d)[:300] for d in level_part.starmap(asks, return_exceptions=True, order_outputs=False) if isinstance(d, Exception)]
    print(f"{len(asks) - len(failed)} of {len(asks)} months", *failed[:3], flush=True)
    print("hours by version", merge_level.remote(), flush=True)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=16384, timeout=2400, retries=2, max_containers=150, region="us-east")
def near_part(init):
    from weather import cases

    return _timed(cases.build_near, init)


@app.local_entrypoint()
def near(limit: int = 0):
    """What HRRR's runs say of the cases of the first two days. ``jobs/train.py::cases`` and ``directions`` go first."""
    from weather import near as stage

    asks = [i for i in _inits("operational") if i >= stage.FIRST][: limit or None]
    done = list(near_part.map(asks, return_exceptions=True, order_outputs=False))
    failed = [str(d)[:300] for d in done if isinstance(d, Exception)]
    print(f"{len(done) - len(failed)} of {len(asks)} runs, {len(failed)} failed", *failed[:3], flush=True)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=6144, timeout=3600, retries=2, max_containers=60, region="us-east")
def guess_part(base: str, path: str):
    from weather import store

    return _timed(store.write_guess, base, path)


@app.function(image=image, volumes=MOUNT)
def analysis_files(folder: str) -> list[str]:
    from pathlib import Path

    volume.reload()
    return [f"{folder}/{p.name}" for p in sorted((Path(ROOT) / folder).glob("*.npz"))]


@app.local_entrypoint()
def guesses(limit: int = 0):
    """ERA5, HRRR, and the first hours of GEFS runs, at the hours and points of both samples of the 1 km analysis. Run
    ``analysis`` first, with and without ``--early``, and ``levels``."""
    later = analysis_files.remote("analysis")
    asks = [(base, p) for base in ("ERA5", "HRRR") for p in analysis_files.remote("early") + later] + [("GEFS", p) for p in later]
    done = list(guess_part.starmap(asks[: limit or None], return_exceptions=True, order_outputs=False))
    failed = [str(d)[:300] for d in done if isinstance(d, Exception)]
    print(f"{len(done) - len(failed)} of {len(asks)} parts, {len(failed)} failed", *failed[:3], flush=True)


@app.local_entrypoint()
def bend():
    """What the ground does to the wind at each cell of URMA."""
    import time

    from weather import store

    start, hours = time.time(), store.bend_hours()
    asks = [(k, hours[i : i + 24]) for k, i in enumerate(range(0, len(hours), 24))]
    for done in bend_part.starmap(asks, return_exceptions=True, order_outputs=False):
        if isinstance(done, Exception):
            print(f"bend failed: {str(done)[:300]}", flush=True)
    print(merge_bend.remote(), f"{time.time() - start:.0f} s", flush=True)


# EPA serves each year as one file, slowly, so few are asked for at once.
@app.function(image=image, volumes=MOUNT, cpu=2, memory=32768, timeout=3600, retries=2, max_containers=4)
def monitors(year: int):
    from weather import store

    return _timed(store.write_airquality, year)


@app.local_entrypoint()
def local(only: str = "", limit: int = 0):
    """Readings from MADIS and EPA, and sums for the atlas. ``--only`` takes ``mesonet``, ``airquality``, or ``atlas``."""
    import time

    from weather import store

    start, hours, calls = time.time(), store.local_hours(), []
    if only in ("", "mesonet"):
        parts = [hours[i : i + 10] for i in range(0, len(hours), 10)][: limit or None]
        calls.append(("mesonet", local_readings.map(parts, return_exceptions=True, order_outputs=False)))
    if only in ("", "airquality"):
        calls.append(("airquality", monitors.map(range(2020, 2027), return_exceptions=True, order_outputs=False)))
    if only in ("", "atlas"):
        seasons = {}
        for h in hours:
            seasons.setdefault(h.year if h.month >= 7 else h.year - 1, []).append(h)
        asks = [(s, k, of[i : i + 32]) for s, of in seasons.items() for k, i in enumerate(range(0, len(of), 32))]
        calls.append(("atlas", atlas_part.starmap(asks[: limit or None], return_exceptions=True, order_outputs=False)))
    for kind, results in calls:
        done, failed = [], 0
        for r in results:
            if isinstance(r, Exception):
                failed += 1
                print(f"{kind} failed: {str(r)[:300]}", flush=True)
                continue
            done += r if isinstance(r, list) else [r]
        written = [d for d in done if d["done"] == "written"]
        odd = [d for d in done if d["done"] not in ("written", "kept")]
        n = max(len(written), 1)
        print(f"{kind}: {len(written)} written, {failed} failed, {len(odd)} absent, {sum(d['wall'] for d in written) / n:.0f} s and "
              f"{sum(d['cpu'] for d in written) / n:.0f} processor s each, {time.time() - start:.0f} s in all", flush=True)
        for d in odd[:5]:
            print("  ", d["piece"], d["done"][:160], flush=True)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=4096, timeout=3600, retries=1, max_containers=4)
def ground(latitude: list, longitude: list):
    import numpy as np

    from weather import terrain

    return terrain.describe_many(np.array(latitude), np.array(longitude), parallel=8)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=32768, timeout=3600)
def settle_places(step: str, table=None, described=None, which: str = "places"):
    from pathlib import Path

    import polars as pl

    from weather import store, terrain

    volume.reload()
    if step == "atlas":
        done = store.merge_atlas(ROOT)
    elif step == "pick":
        return store.pick_cities(ROOT) if which == "cities" else store.pick_places(ROOT)
    elif step == "places":
        done = store.write_places(ROOT, table, described, which)
    else:
        path = Path(ROOT) / "stations.parquet"
        held = pl.read_parquet(path).with_columns(
            **{f"ground_{f}": pl.Series(described[:, i]) for i, f in enumerate(terrain.FIELDS)})
        held.write_parquet(path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
        done = held
    volume.commit()
    return done


def _described(table):
    """The ground at every row, in blocks that a failed request does not throw away together."""
    import numpy as np

    n = 150
    asks = [(table["latitude"][i : i + n].to_list(), table["longitude"][i : i + n].to_list()) for i in range(0, table.height, n)]
    return np.concatenate(list(ground.starmap(asks)))


@app.local_entrypoint()
def places(steps: str = "atlas,stations,pick,forecast", which: str = "places"):
    """Choose the places to learn from, describe their ground, and read GEFS there. ``--which`` takes ``places`` (MADIS)
    or ``cities`` (EPA)."""
    import io
    import time

    import polars as pl

    from weather import store

    start = time.time()
    if "atlas" in steps:
        print(settle_places.remote("atlas"), f"{time.time() - start:.0f} s", flush=True)
    if "stations" in steps:
        held = pl.read_parquet(io.BytesIO(b"".join(volume.read_file("stations.parquet"))))
        done = settle_places.remote("stations", None, _described(held))
        print(f"{done.height} stations described again, {time.time() - start:.0f} s", flush=True)
    if "pick" in steps:
        picked = settle_places.remote("pick", which=which)
        print(f"{picked.height} places picked", flush=True)
        done = settle_places.remote("places", picked, _described(picked), which)
        print(f"{done.height} kept, {time.time() - start:.0f} s", flush=True)
        print(done.group_by("network").len().sort("len", descending=True).head(14), flush=True)
    if "forecast" in steps:
        wall = cpu = lost = 0.0
        asks = [(which, i) for i in store.operational_inits()]
        for r in forecast.starmap(asks, return_exceptions=True, order_outputs=False):
            if isinstance(r, Exception):
                lost += 1
                print(f"{which} failed: {str(r)[:200]}", flush=True)
            else:
                wall, cpu = wall + r["wall"], cpu + r["cpu"]
        print(f"{len(asks)} runs, {lost:.0f} failed, {wall / len(asks):.0f} s and {cpu / len(asks):.0f} processor s each, "
              f"{time.time() - start:.0f} s in all", flush=True)


@app.local_entrypoint()
def prepare():
    print("stations:", describe_ground.remote())


@app.local_entrypoint()
def extract(only: str = "", limit: int = 0):
    """``--only`` takes one of the five kinds, and ``--limit`` that many pieces of each."""
    import time

    from weather import store

    start, calls = time.time(), []
    if only in ("", "observations"):
        calls.append(("observations", observed.map(store.YEARS[-limit:], return_exceptions=True, order_outputs=False)))
    for kind in ("operational", "nbm", "reforecast"):
        if only in ("", kind):
            args = [(kind, i) for i in _inits(kind)[-limit:]]
            calls.append((kind, forecast.starmap(args, return_exceptions=True, order_outputs=False)))
    if only in ("", "older"):
        calls.append(("older", older.map(_inits("older")[-limit:], return_exceptions=True, order_outputs=False)))
    for kind, results in calls:
        wall, cpu, failed = [], [], 0
        for r in results:
            if isinstance(r, Exception):
                failed += 1
                print(f"{kind} failed: {str(r)[:300]}", flush=True)
            elif r["done"] == "written":
                wall.append(r["wall"]), cpu.append(r["cpu"])
        n = max(len(wall), 1)
        print(f"{kind}: {len(wall)} written, {failed} failed, {sum(wall) / n:.0f} s and {sum(cpu) / n:.0f} processor s "
              f"each, {time.time() - start:.0f} s in all", flush=True)
