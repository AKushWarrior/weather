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
#: The layers for places away from airports, beside the fits they were learned on.
LAYERS = "layers.pickle"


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
    elif kind == "vanes":
        done = cases.fit_vanes(ROOT)
    elif kind == "direction_tally":
        done = cases.build_direction_tally(ROOT, year)
    elif kind.endswith("_direction"):
        of = kind.removesuffix("_direction")
        done = cases.build_place_direction(ROOT, year, of) if of in store.PLACE_SETS else cases.build_direction(ROOT, of, year)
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
    asks += [("older", y) for y in range(1999, 2021)] + [(k, y) for k in store.PLACE_SETS for y in range(2020, 2027)]
    asks = [a for a in asks if only in ("", a[0])]
    for done in build.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.local_entrypoint()
def directions(only: str = ""):
    """The cases of wind direction, which are built on the rows that ``cases`` wrote."""
    from weather import store

    if only in ("", "vanes"):
        print(build.remote("vanes", 0), flush=True)
    asks = [("operational_direction", y) for y in range(2020, 2027)] + [("reforecast_direction", y) for y in range(2000, 2020)]
    asks += [("older_direction", y) for y in range(1999, 2021)]
    asks += [("direction_tally", y) for y in store.YEARS] + [(f"{k}_direction", y) for k in store.PLACE_SETS for y in range(2020, 2027)]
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

    config = TrainConfig(threads=16, **changes)
    if variable == "direction":
        pooled, sums = validate.direction_experiment(ROOT, config, (first, last), share, 0.5 * share, log)
    else:
        pooled, sums = validate.experiment(ROOT, config, (first, last), (variable,), share=share, past_share=0.5 * share, log=log)
    folder = Path(ROOT) / "runs" / name / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    sums.write_parquet(folder / f"{first}_{variable}.parquet")
    (folder / f"{first}_{variable}.pickle").write_bytes(pickle.dumps(pooled))
    volume.commit()
    return first, variable, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=16, memory=65536, timeout=2 * 3600)
def edition(name: str, first: int, variable: str, hide: bool):
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {first}:", *said, flush=True)

    made, sums = validate.edition(ROOT, TrainConfig(threads=16), first, variable, hide, log)
    folder = Path(ROOT) / "runs" / name / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    sums.write_parquet(folder / f"{first}_{variable}.parquet")
    (folder / f"{first}_{variable}.pickle").write_bytes(pickle.dumps(made))
    volume.commit()
    return first, variable, time.time() - start


@app.local_entrypoint()
def editions(name: str = "editions", only: str = "", variables: str = "t,wind,wet,direction", hide: bool = False):
    """The models for issue times before July 2021. ``only`` names some by the first season they serve, and ``hide`` leaves
    stations out, to score places the models never saw."""
    from weather import validate

    asks = [(name, y, v, hide) for y in (*validate.EDITIONS, validate.BEFORE) if not only or str(y) in only.split(",")
            for v in variables.split(",")]
    for done in edition.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=16384, timeout=1800)
def gather(name: str, first: int):
    """One model and one table of sums from the variables' own. Everything but ``fitted`` is the same in each."""
    import pickle
    from pathlib import Path

    import polars as pl

    volume.reload()
    folder = Path(ROOT) / "runs" / name
    paths = [folder / "parts" / f"{first}_{v}.pickle" for v in ("t", "wind", "wet")]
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
    if {"t", "wind", "wet"} & set(variables.split(",")):  # the others' parts may be there from an earlier run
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


@app.function(image=image, volumes=MOUNT, cpu=16, memory=98304, timeout=2 * 3600)
def local_direction(name: str, first: int, last: int, share: float, changes: dict):
    """``local_fold`` for wind direction, on the model that ``fold`` saved."""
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

    folder = Path(ROOT) / "runs" / name / "parts"
    fitted = pickle.loads((folder / f"{first}_direction.pickle").read_bytes())
    made, sums, studied = validate.local_direction_experiment(ROOT, fitted, TrainConfig(threads=16, **changes), (first, last), share, log)
    sums.write_parquet(folder / f"{first}_direction_local.parquet")
    np.savez(folder / f"{first}_direction_lessons.npz", **studied)
    (folder / f"{first}_direction_local.pickle").write_bytes(pickle.dumps(made))
    volume.commit()
    return "direction", first, time.time() - start


@app.local_entrypoint()
def local_directions(name: str, seasons: str = "2021,2022,2023", share: float = 1.0, changes: str = "{}"):
    import json

    asks = [(name, int(y), int(y), share, json.loads(changes)) for y in seasons.split(",")]
    for done in local_direction.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=16, memory=196608, timeout=2 * 3600, retries=1)
def past_weather(name: str, base: str, test: int | None, nearest: int):
    """Learn to correct one analysis of past weather, and score it over the year from July of ``test`` where one is given.
    ``nearest`` airports correct each hour."""
    import pickle
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start = time.time()

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {name} {test or 'whole'}:", *said, flush=True)

    fitted, sums = validate.learn_past(ROOT, TrainConfig(threads=16), base, test, log, nearest)
    folder = Path(ROOT) / "runs" / name / "parts"
    folder.mkdir(parents=True, exist_ok=True)
    if sums is not None:
        sums.write_parquet(folder / f"{test}_{base}.parquet")
    (folder / f"{test or 'whole'}_{base}.pickle").write_bytes(pickle.dumps(fitted))
    volume.commit()
    return base, test, time.time() - start


@app.local_entrypoint()
def history(name: str = "history", seasons: str = "2021,2022,2023", bases: str = "ERA5,AORC,GEFS,HRRR", whole: bool = False,
            nearest: int = 16):
    """Score the corrections of past weather, or with ``whole`` fit the ones a caller gets on every hour and station."""
    tests = [None] if whole else [int(y) for y in seasons.split(",")]
    asks = [(name, base, y, nearest) for base in bases.split(",") for y in tests if whole or (base, y) != ("GEFS", 2020)]
    for done in past_weather.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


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
    bend = np.load(Path(ROOT) / "bend.npy")
    path = Path(ROOT) / "release" / pool.RELIEF
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, relief=small, bend=urma.pack_bend(bend))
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

    if variable == "direction":
        pooled = validate.fit_direction(ROOT, TrainConfig(threads=16), log=log)
    else:
        pooled = validate.fit_all(ROOT, TrainConfig(threads=16), (variable,), log=log)
    path = Path(ROOT) / "runs" / name / f"{variable}.pickle"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(pooled))
    if variable != "wet":
        path.with_name(LAYERS).unlink(missing_ok=True)
    volume.commit()
    return variable, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=16, memory=98304, timeout=2 * 3600)
def finish(name: str, development: str, final: str, turning: str, history: str):
    """Join the variables, add the local layer, the stages, and the scores, and write the file a caller downloads.
    ``turning`` is the development run that holds direction, or is empty where ``development`` does. ``history`` is the run
    that scored the corrections of past weather."""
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
    pooled.compass = pickle.loads((runs / name / "direction.pickle").read_bytes())
    log = lambda *said: print(*said, flush=True)
    # The layers take half an hour and don't read the fit of precipitation. ``whole`` removes them when what they do read changes.
    layers = runs / name / LAYERS
    if layers.exists():
        pooled.local, pooled.taught, pooled.compass.apart = pickle.loads(layers.read_bytes())
    else:
        validate.add_local(ROOT, pooled, TrainConfig(threads=16), log=log)
        validate.add_local_direction(ROOT, pooled.compass, TrainConfig(threads=16), log=log)
        layers.write_bytes(pickle.dumps((pooled.local, pooled.taught, pooled.compass.apart)))
        volume.commit()

    def read(end: str) -> dict[str, pl.DataFrame]:
        held = {}
        for which, run, other, seasons in (("development", development, turning or development, pool.DEVELOPMENT),
                                           ("final", final, final, pool.FINAL)):
            paths = [p for y in seasons for p in (runs / run / f"{y}{end}.parquet", runs / other / "parts" / f"{y}_direction{end}.parquet")]
            held[which] = pl.concat([pl.read_parquet(p) for p in paths], how="diagonal_relaxed")
        return held

    past = [pl.read_parquet(p) for p in sorted((runs / history / "parts").glob("*.parquet"))] if history else []
    made = pool.finish(pooled, read(""), read("_local"), Path(ROOT), pl.concat(past) if past else None)
    pooled.until = validate.taught_until(ROOT)
    path = Path(ROOT) / "release" / pool.FITTED
    files.save(path, made)
    volume.commit()
    return {"file": path.name, "megabytes": path.stat().st_size / 1e6, "stages": pooled.stage, "bands": pooled.nbm_bands,
            "local": sorted(pooled.local), "direction at a place": pooled.compass.apart is not None}


@app.function(image=image, volumes=MOUNT, cpu=4, memory=65536, timeout=3600)
def past(first: int, development: str, final: str, turning: str, editions: str):
    """Write the file that serves historical forecasts from July of ``first``, from fits that ``score`` or ``editions`` made."""
    import pickle
    from pathlib import Path

    import numpy as np
    import polars as pl

    from weather import files, local, pool, tune, validate
    from weather.place import Sites

    volume.reload()
    root = Path(ROOT)
    read = lambda *names: pickle.loads(root.joinpath("runs", *names).read_bytes())
    if first in (*pool.DEVELOPMENT, *pool.FINAL):
        run, pooled = final if first in pool.FINAL else development, _season(root, first, development, final, turning)
        with np.load(root / "runs" / run / f"{first}_lessons.npz") as held:
            sites = Sites(*(held[f"site_{f}"] for f in Sites.__dataclass_fields__))
            lessons = {v: local.Lessons(**{f: held[f"{v}_train_{f}"] for f in local.Lessons.__dataclass_fields__}) for v in pooled.local}
            pooled.taught = tune.Taught(sites, held["trait"], held["network"], lessons)
        pool.attach_carriers(pooled, root)
    else:
        parts = [read(editions, "parts", f"{first}_{v}.pickle") for v in ("t", "wind", "wet")]
        pooled = parts[0]
        for part in parts[1:]:
            pooled.fitted |= part.fitted
        pooled.compass = read(editions, "parts", f"{first}_direction.pickle")
        # These have no NBM to lean on, so their stages are chosen on their own scores, one choice for all of them.
        made = [root / "runs" / editions / "parts" / f"{y}_{v}.parquet" for y in validate.EDITIONS for v in ("t", "wind", "wet", "direction")]
        pooled.stage, _ = validate.choose(pl.concat([pl.read_parquet(p) for p in made], how="diagonal_relaxed"))
        pooled.nbm_bands = {v: () for v in pooled.stage}
    pooled.compass.stage, pooled.compass.nbm_bands = pooled.stage["direction"], pooled.nbm_bands["direction"]
    pooled.until = validate.season_start(first) if first in (*pool.DEVELOPMENT, *pool.FINAL) else validate.spans(first)[0][1]
    path = root / "release" / pool.past_name(first)
    files.save(path, pooled)
    volume.commit()
    return {"file": path.name, "megabytes": path.stat().st_size / 1e6, "stages": pooled.stage}


@app.local_entrypoint()
def pasts(development: str, final: str, turning: str = "", editions: str = "editions", only: str = ""):
    """The files for historical forecasts. They take their stages from the file that ``release`` writes, so run that first.
    ``development`` and ``final`` name the runs to pack: the scored ones, or a run that left no airport out."""
    from weather import pool, validate

    asks = [(y, development, final, turning, editions) for y in (*pool.PAST, validate.BEFORE) if not only or str(y) in only.split(",")]
    for done in past.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)


@app.function(image=image, volumes=MOUNT, cpu=2, memory=16384, timeout=1800)
def past_corrections(name: str):
    """Write the file behind ``WeatherModel.history``, from the fits that ``history --whole`` made."""
    import pickle
    from dataclasses import replace
    from pathlib import Path

    from weather import files, pool, store

    volume.reload()
    parts, path = Path(ROOT) / "runs" / name / "parts", Path(ROOT) / "release" / pool.PAST_WEATHER
    made = {base: pickle.loads((parts / f"whole_{base}.pickle").read_bytes()) for base in ("ERA5", "AORC", "GEFS", "HRRR")}
    files.save(path, made | {"HRRR": replace(made["HRRR"], level=store.read_level(ROOT))})
    volume.commit()
    return {"file": path.name, "megabytes": path.stat().st_size / 1e6}


def _season(root, first: int, development: str, final: str, turning: str):
    """The model that serves the season ``first``, with its layers for places."""
    import pickle

    from weather import files, pool

    read = lambda *names: pickle.loads(root.joinpath("runs", *names).read_bytes())
    run, turned = (final, final) if first in pool.FINAL else (development, turning or development)
    pooled = read(run, f"{first}.pickle")
    pooled.compass = read(turned, "parts", f"{first}_direction.pickle")
    pooled.compass.apart = read(turned, "parts", f"{first}_direction_local.pickle")
    pooled.local = read(run, f"{first}_local.pickle")
    newest = files.load(root / "release" / pool.FITTED)[0]
    pooled.stage, pooled.nbm_bands = newest.stage, newest.nbm_bands
    pooled.compass.stage, pooled.compass.nbm_bands = pooled.stage["direction"], pooled.nbm_bands["direction"]
    return pooled


@app.function(image=image, volumes=MOUNT, cpu=16, memory=131072, timeout=2 * 3600)
def near_table(name: str, first: int, development: str, final: str, turning: str):
    """What the model of one season said of the cases that HRRR reaches."""
    import time
    from pathlib import Path

    from weather import validate
    from weather.config import TrainConfig

    volume.reload()
    start, path = time.time(), Path(ROOT) / "runs" / name / f"{first}_cases.parquet"
    pooled = _season(Path(ROOT), first, development, final, turning)
    made = validate.near_cases(ROOT, pooled, TrainConfig(threads=16), first, lambda *said: print(f"[{time.time() - start:6.0f} s] {first}:", *said, flush=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    made.write_parquet(path, compression="zstd")
    volume.commit()
    return first, made.shape, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=16, memory=196608, timeout=2 * 3600, retries=2)
def near_fold(name: str, first: int | None, hide: bool):
    """Learn what HRRR adds from the seasons before ``first``, or from all of them. With ``hide``, leave stations out and score it
    on ``first``."""
    import pickle
    import time
    from pathlib import Path

    import polars as pl

    from weather import pool, validate
    from weather.config import TrainConfig

    volume.reload()
    start, folder = time.time(), Path(ROOT) / "runs" / name

    def log(*said):
        print(f"[{time.time() - start:6.0f} s] {first or 'whole'}{' hidden' if hide else ''}:", *said, flush=True)

    seasons = [y for y in (*pool.DEVELOPMENT, *pool.FINAL) if first is None or y < first]
    made = validate.near_fit(pl.concat([pl.read_parquet(folder / f"{y}_cases.parquet") for y in seasons], how="diagonal_relaxed"), TrainConfig(threads=16), hide, log)
    if hide:
        validate.near_scores(made, pl.read_parquet(folder / f"{first}_cases.parquet")).write_parquet(folder / f"{first}_scores.parquet")
    else:
        (folder / f"{first or 'whole'}.pickle").write_bytes(pickle.dumps(made))
    volume.commit()
    return first, hide, time.time() - start


@app.function(image=image, volumes=MOUNT, cpu=2, memory=16384, timeout=1800)
def near_release(name: str):
    """Write the files that a forecast with HRRR reads: one for each season it serves, and one for the newest model."""
    import pickle
    from pathlib import Path

    from weather import files, pool

    volume.reload()
    folder, release, sizes = Path(ROOT) / "runs" / name, Path(ROOT) / "release", {}
    for first in (*pool.NEAR_FROM, None):
        path = release / pool.near_name(first)
        files.save(path, pickle.loads((folder / f"{first or 'whole'}.pickle").read_bytes()))
        sizes[path.name] = path.stat().st_size / 1e6
    volume.commit()
    return sizes


@app.local_entrypoint()
def near(name: str = "near", development: str = "dev", final: str = "final", turning: str = "", only: str = "", score: str = "2022,2023"):
    """What HRRR adds to the first two days. Run ``jobs/extract.py::near`` first. ``score`` names the seasons to score it on."""
    from weather import pool

    if only in ("", "cases"):
        asks = [(name, y, development, final, turning) for y in (*pool.DEVELOPMENT, *pool.FINAL)]
        for done in near_table.starmap(asks, return_exceptions=True, order_outputs=False):
            print(done, flush=True)
    asks = [(name, int(y), True) for y in score.split(",") if y] if only in ("", "score") else []
    asks += [(name, y, False) for y in (*pool.NEAR_FROM, None)] if only in ("", "fit") else []
    for done in near_fold.starmap(asks, return_exceptions=True, order_outputs=False):
        print(done, flush=True)
    if only in ("", "fit", "release"):
        print(near_release.remote(name), flush=True)


@app.local_entrypoint()
def release(development: str = "", final: str = "", only: str = "", variables: str = "t,wind,wet,direction", turning: str = "",
            history: str = "", name: str = "whole"):
    if only in ("", "relief"):
        print(relief.remote(), flush=True)
    if only in ("", "fit", "whole"):
        for done in whole.starmap([(name, v) for v in variables.split(",")]):
            print(done, flush=True)
    if only in ("", "fit", "finish"):
        print(finish.remote(name, development, final, turning, history), flush=True)
    if history and only in ("", "history"):
        print(past_corrections.remote(history), flush=True)
