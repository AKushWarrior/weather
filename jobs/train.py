"""Builds the training cases from the store, and trains and scores on them, on Modal.

    modal run jobs/train.py::cases
    modal run jobs/train.py::score --name dev --seasons 2021,2022,2023
"""

import modal

app = modal.App("weather-train")
volume = modal.Volume.from_name("weather-store")
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("eccodes>=2.40", "eccodeslib>=2.40", "lightgbm>=4.5", "numpy>=2", "polars>=1.30", "rasterio>=1.4",
                 "scipy", "urllib3>=2.2", "zstandard")
    .add_local_python_source("weather")
)
ROOT = "/store"
MOUNT = {ROOT: volume}


@app.function(image=image, volumes=MOUNT, cpu=4, memory=16384, timeout=3600, max_containers=60)
def build(kind: str, year: int):
    from weather import cases

    if kind == "bulletins":
        done = cases.fit_bulletins(ROOT)
    elif kind == "places":
        done = cases.build_places(ROOT, year)
    elif kind == "tally":
        done = cases.build_tally(ROOT, year)
    else:
        done = cases.build(ROOT, kind, year, bands=5 if kind == "operational" else 2)
    volume.commit()
    return done


@app.local_entrypoint()
def cases(only: str = ""):
    from weather import store

    if only in ("", "operational"):
        print(build.remote("bulletins", 0), flush=True)
    asks = [("tally", y) for y in store.YEARS]
    asks += [("operational", y) for y in range(2020, 2027)] + [("reforecast", y) for y in range(2000, 2020)]
    asks += [("places", y) for y in range(2020, 2027)]
    asks = [a for a in asks if only in ("", a[0])]
    for done in build.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=16, memory=65536, timeout=4 * 3600)
def fold(name: str, first: int, last: int, share: float, changes: dict):
    """Train before one season and score on it. The sums and the model go to ``runs/{name}``."""
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {first}:", *said, flush=True)

    pooled, sums = validate.experiment(ROOT, TrainConfig(threads=16, **changes), (first, last), share=share,
                                       past_share=0.5 * share, log=log)
    folder = Path(ROOT) / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    sums.write_parquet(folder / f"{first}.parquet")
    (folder / f"{first}.pickle").write_bytes(pickle.dumps(pooled))
    volume.commit()
    return first, time.time() - start


@app.local_entrypoint()
def score(name: str, seasons: str = "2021,2022,2023", share: float = 1.0, changes: str = "{}"):
    import json

    asks = [(name, int(y), int(y), share, json.loads(changes)) for y in seasons.split(",")]
    for done in fold.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=16, memory=65536, timeout=2 * 3600)
def local_fold(name: str, first: int, last: int, share: float, changes: dict):
    """Fit the local layer on top of the model ``fold`` saved, and score it on the same season."""
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {first} local:", *said, flush=True)

    folder = Path(ROOT) / "runs" / name
    pooled = pickle.loads((folder / f"{first}.pickle").read_bytes())
    made, sums = validate.local_experiment(ROOT, pooled, TrainConfig(threads=16, **changes), (first, last), share, log)
    sums.write_parquet(folder / f"{first}_local.parquet")
    (folder / f"{first}_local.pickle").write_bytes(pickle.dumps(made))
    volume.commit()
    return first, time.time() - start


@app.local_entrypoint()
def local(name: str, seasons: str = "2021,2022,2023", share: float = 0.3, changes: str = "{}"):
    import json

    asks = [(name, int(y), int(y), share, json.loads(changes)) for y in seasons.split(",")]
    for done in local_fold.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)
