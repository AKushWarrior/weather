"""Learns what a gust was in the hours when no airport reported one, and scores corrected gusts, on Modal.

    modal run --detach jobs/gusts.py::peaks       # the peak wind of every minute, from NOAA
    modal run jobs/gusts.py::fit                  # the numbers that weather.past holds
    modal run jobs/gusts.py::score --name history
"""

import modal

app = modal.App("weather-gusts")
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
#: One month of each season, from the years that choices are made on.
MONTHS = "2021-07,2021-10,2022-01,2022-04,2022-07,2022-10,2023-01,2023-04,2023-07,2023-10,2024-01,2024-04"


@app.function(image=image, cpu=1, memory=1024, timeout=1800, retries=2, max_containers=20)
def read(asks: list[tuple[str, int, int, list[int]]]) -> list[tuple[str, int, float]]:
    from concurrent.futures import ThreadPoolExecutor

    from weather import minutes

    with ThreadPoolExecutor(2) as pool:
        return [(ask[0], *found) for ask, held in zip(asks, pool.map(lambda a: minutes.peaks(*a), asks)) for found in held]


@app.function(image=image, volumes=MOUNT, cpu=2, memory=8192, timeout=2 * 3600)
def collect(months: str) -> tuple[int, int]:
    from datetime import timedelta
    from pathlib import Path

    import numpy as np
    import polars as pl

    from weather import cases

    root = Path(ROOT)
    held = np.concatenate([np.load(p)["hours"] for p in sorted((root / "analysis").glob("*.npz"))])
    by: dict[tuple[int, int], list[int]] = {}
    for hour in sorted({int(h) for h in held}):
        # An hour's minutes lie in the month of the hour before it.
        when = cases.EPOCH + timedelta(hours=hour - 1)
        by.setdefault((when.year, when.month), []).append(hour)
    names = [n for n in pl.read_parquet(root / "stations.parquet")["icao"].to_list() if n and n.startswith("K")]
    asks = [(n, *month, by[month]) for month in (tuple(map(int, m.split("-"))) for m in months.split(",")) if month in by for n in names]
    rows = [row for part in read.map([asks[i : i + 24] for i in range(0, len(asks), 24)], order_outputs=False) for row in part]
    made = pl.DataFrame(rows, schema={"icao": pl.String, "hour": pl.Int64, "peak": pl.Float64}, orient="row")
    made.write_parquet(root / "peaks.parquet")
    volume.commit()
    return made.height, made["icao"].n_unique()


@app.function(image=image, volumes=MOUNT, cpu=4, memory=49152, timeout=1800)
def learn(base: str) -> tuple[list[float], float, int]:
    from weather import minutes
    from weather.config import TrainConfig

    return minutes.fit(ROOT, TrainConfig(), base)


@app.function(image=image, volumes=MOUNT, cpu=8, memory=49152, timeout=1800)
def compare(name: str, base: str, test: int) -> bytes:
    import io
    import pickle
    from pathlib import Path

    from weather import minutes
    from weather.config import TrainConfig

    learned = pickle.loads((Path(ROOT) / "runs" / name / "parts" / f"{test}_{base}.pickle").read_bytes())
    out = io.BytesIO()
    minutes.score(ROOT, TrainConfig(), base, learned, test).write_parquet(out)
    return out.getvalue()


@app.local_entrypoint()
def peaks(months: str = MONTHS):
    print(collect.remote(months))


@app.local_entrypoint()
def fit(bases: str = "ERA5,GEFS"):
    names = bases.split(",")
    for base, (found, miss, many) in zip(names, learn.map(names)):
        print(base, [round(x, 3) for x in found], f"miss {miss:.2f} mph at airports left out, learned at {many}")


@app.local_entrypoint()
def score(name: str, seasons: str = "2021,2022,2023", bases: str = "ERA5,GEFS", out: str = ""):
    import io

    import polars as pl

    asks = [(name, base, int(y)) for base in bases.split(",") for y in seasons.split(",")]
    d = pl.concat([pl.read_parquet(io.BytesIO(part)) for part in compare.starmap(asks)])
    if out:
        d.write_parquet(out)
    for column in ("published", "corrected"):
        miss = pl.col(column) - pl.col("peak")
        print(column, d.group_by("base").agg(
            pl.len(), pl.col("icao").n_unique().alias("airports"), miss.abs().mean().round(2).alias("miss"), miss.mean().round(2).alias("lean"),
            pl.corr(column, "peak").round(3).alias("correlation"),
            miss.filter(pl.col("peak") >= 25).mean().round(2).alias("lean at 25 mph or more")).sort("base"))
