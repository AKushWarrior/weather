"""Builds the training cases from the store, and trains and scores on them, on Modal.

    modal run jobs/train.py::cases
    modal run jobs/train.py::score --name dev --seasons 2021,2022,2023
    modal run jobs/train.py::local --name dev --seasons 2021,2022,2023
    modal run jobs/train.py::release --development dev --final final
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
    from weather import cases, store

    if kind == "bulletins":
        done = cases.fit_bulletins(ROOT)
    elif kind in store.PLACE_SETS:
        done = cases.build_places(ROOT, year, kind)
    elif kind == "contrasts":
        done = cases.build_contrasts(ROOT, year)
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
    asks += [(k, y) for k in ("operational", "contrasts") for y in range(2020, 2027)] + [("reforecast", y) for y in range(2000, 2020)]
    asks += [(k, y) for k in store.PLACE_SETS for y in range(2020, 2027)]
    asks = [a for a in asks if only in ("", a[0])]
    for done in build.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=16, memory=65536, timeout=4 * 3600)
def fold(name: str, first: int, last: int, variable: str, share: float, changes: dict):
    """Train one variable before a season and score it there. The sums and the model go to ``runs/{name}/parts``."""
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {first}:", *said, flush=True)

    pooled, sums = validate.experiment(ROOT, TrainConfig(threads=16, **changes), (first, last), (variable,), share=share,
                                       past_share=0.5 * share, log=log)
    folder = Path(ROOT) / "runs" / name / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    sums.write_parquet(folder / f"{first}_{variable}.parquet")
    (folder / f"{first}_{variable}.pickle").write_bytes(pickle.dumps(pooled))
    volume.commit()
    return first, variable, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=2, memory=16384, timeout=1800)
def gather(name: str, first: int):
    """One model and one table of sums from the variables' own. Everything but ``fitted`` is the same in each."""
    import pickle
    from pathlib import Path

    import polars as pl

    volume.reload()
    folder = Path(ROOT) / "runs" / name
    paths = sorted((folder / "parts").glob(f"{first}_*.pickle"))
    held = [pickle.loads(p.read_bytes()) for p in paths]
    whole = held[0]
    for part in held[1:]:
        whole.fitted |= part.fitted
    (folder / f"{first}.pickle").write_bytes(pickle.dumps(whole))
    pl.concat([pl.read_parquet(p.with_suffix(".parquet")) for p in paths]).write_parquet(folder / f"{first}.parquet")
    volume.commit()
    return name, first, sorted(whole.fitted)


@app.local_entrypoint()
def score(name: str, seasons: str = "2021,2022,2023", variables: str = "t,wind,wet", share: float = 1.0, changes: str = "{}"):
    import json

    years = [int(y) for y in seasons.split(",")]
    asks = [(name, y, y, v, share, json.loads(changes)) for y in years for v in variables.split(",")]
    for done in fold.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)
    for done in gather.starmap([(name, y) for y in years], return_exceptions=True):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=16, memory=98304, timeout=2 * 3600)
def local_fold(name: str, first: int, last: int, share: float, changes: dict):
    """Fit the local layer on top of the model ``fold`` saved, and score it on the same season."""
    import pickle
    import time
    from pathlib import Path

    import numpy as np

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {first} local:", *said, flush=True)

    folder = Path(ROOT) / "runs" / name
    pooled = pickle.loads((folder / f"{first}.pickle").read_bytes())
    made, sums, studied = validate.local_experiment(ROOT, pooled, TrainConfig(threads=16, **changes), (first, last), share, log)
    sums.write_parquet(folder / f"{first}_local.parquet")
    np.savez(folder / f"{first}_lessons.npz", **studied)
    (folder / f"{first}_local.pickle").write_bytes(pickle.dumps(made))
    volume.commit()
    return first, time.time() - start


@app.local_entrypoint()
def local(name: str, seasons: str = "2021,2022,2023", share: float = 1.0, changes: str = "{}"):
    import json

    asks = [(name, int(y), int(y), share, json.loads(changes)) for y in seasons.split(",")]
    for done in local_fold.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=4, memory=32768, timeout=1800)
def relief():
    """How each point of the country stands out in URMA, as the file a caller downloads."""
    import lzma
    from pathlib import Path

    import numpy as np
    import polars as pl

    from weather import pool, urma

    with np.load(Path(ROOT) / "atlas.npz") as held:
        whole = urma.relief({k: held[k] for k in urma.VARIABLES})
    small = urma.pack(whole)
    path = Path(ROOT) / "release" / pool.RELIEF
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, relief=small)
    volume.commit()
    table = pl.read_parquet(Path(ROOT) / "places.parquet")
    at = lambda field: urma.GRID.at(field, table["latitude"].to_numpy(), table["longitude"].to_numpy())
    return {"file": path.name, "megabytes": path.stat().st_size / 1e6, "as xz": len(lzma.compress(small.tobytes(), preset=3)) / 1e6,
            "largest error at a place": float(np.abs(at(urma.unpack(small)) - at(whole)).max()), "typical size": float(np.nanstd(whole))}


@app.function(image=image, volumes=MOUNT, cpu=16, memory=98304, timeout=4 * 3600)
def whole(name: str, variable: str):
    """Train one variable on every season and station."""
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name}:", *said, flush=True)

    pooled = validate.fit_all(ROOT, TrainConfig(threads=16), (variable,), log=log)
    path = Path(ROOT) / "runs" / name / f"{variable}.pickle"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(pooled))
    volume.commit()
    return variable, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=16, memory=98304, timeout=2 * 3600)
def finish(name: str, development: str, final: str):
    """Join the variables, add the local layer, the stages, and the scores, and write the file a caller downloads."""
    import pickle
    from pathlib import Path

    import polars as pl

    from weather import files, pool, validate
    from weather.config import TrainConfig

    volume.reload()
    runs = Path(ROOT) / "runs"
    parts = [pickle.loads((runs / name / f"{v}.pickle").read_bytes()) for v in ("t", "wind", "wet")]
    pooled = parts[0]
    for part in parts[1:]:
        pooled.fitted |= part.fitted
    validate.add_local(ROOT, pooled, TrainConfig(threads=16), log=lambda *said: print(*said, flush=True))
    read = lambda end: {which: pl.concat(pl.read_parquet(runs / run / f"{y}{end}.parquet") for y in seasons) for which, run, seasons
                        in (("development", development, pool.DEVELOPMENT), ("final", final, pool.FINAL))}
    made = pool.finish(pooled, read(""), read("_local"), Path(ROOT))
    path = Path(ROOT) / "release" / pool.FITTED
    files.save(path, made)
    volume.commit()
    return {"file": path.name, "megabytes": path.stat().st_size / 1e6, "stages": pooled.stage, "bands": pooled.nbm_bands,
            "local": sorted(pooled.local)}


@app.local_entrypoint()
def release(development: str = "", final: str = "", only: str = ""):
    if only in ("", "relief"):
        print(relief.remote(), flush=True)
    if only in ("", "fit", "whole"):
        for done in whole.starmap([("whole", v) for v in ("t", "wind", "wet")]):
            print(done, flush=True)
    if only in ("", "fit", "finish"):
        print(finish.remote("whole", development, final), flush=True)
