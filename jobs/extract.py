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
    .pip_install("eccodes>=2.40", "eccodeslib>=2.40", "numpy>=2", "polars>=1.30", "rasterio>=1.4", "scipy", "urllib3>=2.2")
    .add_local_python_source("weather")
)
ROOT = "/store"
MOUNT = {ROOT: volume}


def _inits(kind: str) -> list:
    from weather import store

    return store.reforecast_inits() if kind == "reforecast" else store.operational_inits()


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


@app.function(image=image, volumes=MOUNT, cpu=2, memory=6144, timeout=3600, retries=2, max_containers=30,
              region="us-east")
def observed(year: int):
    from weather import store

    return _timed(store.write_observations, year)


@app.local_entrypoint()
def prepare():
    print("stations:", describe_ground.remote())


@app.local_entrypoint()
def extract(only: str = "", limit: int = 0):
    """``--only`` takes one of the four kinds, and ``--limit`` that many pieces of each."""
    import time

    from weather import store

    start, calls = time.time(), []
    if only in ("", "observations"):
        calls.append(("observations", observed.map(store.YEARS[-limit:], return_exceptions=True, order_outputs=False)))
    for kind in ("operational", "nbm", "reforecast"):
        if only in ("", kind):
            args = [(kind, i) for i in _inits(kind)[-limit:]]
            calls.append((kind, forecast.starmap(args, return_exceptions=True, order_outputs=False)))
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
