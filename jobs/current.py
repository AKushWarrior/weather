"""Scores the weather of the moment, which `current` gives, at stations left out.

    modal run jobs/current.py::read                    # what was known at a sample of hours, July 2021 to June 2024
    modal run jobs/current.py::score --name history    # the errors in docs/results.md

It needs the store of jobs/extract.py and the development fits of jobs/train.py::history.
"""

import modal

app = modal.App("weather-current")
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
YEARS = (2021, 2022, 2023)
#: The hours that are read before each hour of the sample and after it.
AROUND = -4, 2
#: The least age in minutes of the reports used.
AGES = (5, 30, 60, 120)


def _tables():
    """The airports, and then every place."""
    from pathlib import Path

    import polars as pl

    from weather import cases, local, store

    root = Path(ROOT)
    every = pl.read_parquet(root / "stations.parquet")
    airports = every.filter(pl.Series(cases.usable(every)))
    places = [pl.read_parquet(root / f"{s}.parquet") for s in store.PLACE_SETS]
    return airports, pl.concat([airports.with_columns(network=pl.lit(local.AT_AIRPORTS)), *places], how="diagonal")


@app.function(image=image, volumes=MOUNT, cpu=2, memory=8192, timeout=600)
def plan(each: int = 160) -> tuple[list[int], int]:
    from pathlib import Path

    import numpy as np

    from weather import validate

    (Path(ROOT) / "current").mkdir(exist_ok=True)
    rng = np.random.default_rng(11)
    held = np.unique(np.concatenate([np.load(p)["hours"] for p in (Path(ROOT) / "analysis").glob("*.npz")]))
    out = []
    for year in YEARS:
        some = held[(held >= validate.season_start(year)) & (held < validate.season_start(year + 1))]
        out += np.sort(rng.choice(some, each, replace=False)).tolist()
    volume.commit()
    return [int(h) for h in out], len(_tables()[0])


@app.function(image=image, volumes=MOUNT, cpu=2, memory=4096, timeout=900, max_containers=50, retries=2, region="us-east")
def reports(year: int, first: int, many: int, hours: list[int]) -> int:
    """Every report near the sample, with its minute and its weather."""
    import io
    from concurrent.futures import ThreadPoolExecutor

    import polars as pl

    from weather import current, net, stations

    airports = _tables()[0]
    near = pl.Series([h * 60 + k for h in hours for k in range(AROUND[0] * 60 - 5, 71)]).unique()
    said = [f"pres_wx_{kind}{k}" for kind in ("AU", "MW", "AW") for k in (1, 2, 3)]
    values = ("temperature", "wind_speed", "wind_direction")

    def one(k: int) -> pl.DataFrame | None:
        name = airports["id"][k]
        try:
            body = net.get(f"https://{stations.BUCKET}.s3.amazonaws.com/hourly/access/by-year/{year}/parquet/GHCNh_{name}_{year}.parquet")
        except net.NotFound:
            return None
        columns = ["DATE", *said, *(f"{v}{part}" for v in values for part in ("", "_Quality_Code", "_Source_Code"))]
        frame = pl.read_parquet(io.BytesIO(body), columns=columns)
        minute = (pl.col("DATE").str.to_datetime("%Y-%m-%dT%H:%M:%S", strict=False) - pl.datetime(1970, 1, 1)).dt.total_minutes()
        words = [pl.col(c).cast(pl.String).str.split(":").list.first().fill_null("") for c in said]
        has = lambda look: pl.any_horizontal(*[w.str.contains(look) & ~w.str.contains("VC|BL|DR") for w in words])
        t, wind, turned = (stations._clean(v) for v in values)
        return frame.select(
            station=pl.lit(k, pl.Int32), minute=minute, t=pl.when(t.is_between(-60, 57)).then(t),
            wind=pl.when(wind.is_between(0, 60)).then(wind), direction=pl.when(turned.is_between(1, 360) & (wind > 0)).then(turned),
            wet=has(current.WET.pattern), ice=has("SN|SG|PL|GS|GR|IC|PE"),
        ).filter(pl.col("minute").is_in(near.implode()), pl.col("t").is_not_null() | pl.col("wind").is_not_null())

    with ThreadPoolExecutor(8) as pool:
        got = pl.concat([f for f in pool.map(one, range(first, min(first + many, len(airports)))) if f is not None])
    got.unique(["station", "minute"], keep="any").write_parquet(f"{ROOT}/current/reports_{year}_{first}.parquet")
    volume.commit()
    return got.height


@app.function(image=image, volumes=MOUNT, cpu=2, memory=6144, timeout=900, max_containers=50, retries=2, region="us-east")
def forecasts(hour: int, behind: int = 0) -> float:
    """What the runs that were out ``behind`` hours before ``hour`` said about the hours around it, at every airport and place."""
    from datetime import datetime, timedelta

    import numpy as np

    from weather import gefs, hrrr

    both = _tables()[1]
    at = both["latitude"].to_numpy(), both["longitude"].to_numpy()
    hours, ready = np.arange(hour + AROUND[0], hour + AROUND[1]), datetime(1970, 1, 1) + timedelta(hours=hour - behind - 7)
    coarse = gefs.first_hours(hours, *at, newest=ready.replace(hour=ready.hour // 6 * 6))[:, :3]
    fine = hrrr.fields(hours, *at, None, lead=2 + behind)[:, :3]
    np.savez(f"{ROOT}/current/forecasts_{hour}_{behind}.npz", hours=hours, GEFS=coarse, HRRR=fine)
    volume.commit()
    return float(np.isfinite(fine).mean())


@app.function(image=image, volumes={ROOT: volume.read_only()}, cpu=2, memory=16384, timeout=900, max_containers=50, retries=1)
def errors(year: int, name: str, behind: int, hours: list[int]) -> list[dict]:
    """Misses at airports and places in the clusters left out: ``current`` and the nearest airport's own report."""
    import pickle
    from pathlib import Path

    import numpy as np
    import polars as pl

    from weather import cases, current, local, past, store, validate
    from weather.config import TrainConfig
    from weather.place import Sites

    root, config, rng = Path(ROOT), TrainConfig(), np.random.default_rng(5)
    airports, both = _tables()
    sites, m = Sites.of(both), len(airports)
    hidden = validate.clusters(airports, config.unseen, config.seed)
    near = np.concatenate([np.arange(m), validate._nearest(sites[np.arange(m, len(both))], Sites.of(airports))])
    unseen, open_ = np.flatnonzero(hidden[near]), np.flatnonzero(~hidden)
    chosen = np.concatenate([unseen[unseen < m], np.sort(rng.choice(unseen[unseen >= m], 400, replace=False))])
    learned = {b: pickle.loads((root / f"runs/{name}/parts/{year}_{b}.pickle").read_bytes()) for b in current.SHARES}
    level = store.read_level(ROOT)
    trait, _ = local.traits(both, validate._stands_out(root, sites))
    names = np.array(local.KINDS)[local.kind_of(np.array(both["network"].to_list(), dtype=object))]
    everyone, points = sites[open_], sites[chosen]
    some = pl.concat([pl.scan_parquet(p) for p in sorted((root / "current").glob("reports_*.parquet"))])
    every = pl.read_parquet(root / "stations.parquet")
    truths = validate._seen_at(root, np.array(hours), cases.usable(every), [pl.read_parquet(root / f"{s}.parquet") for s in store.PLACE_SETS])
    spot = np.full(m, -1)
    spot[open_] = np.arange(len(open_))
    rows = []
    for k, hour in enumerate(hours):
        with np.load(root / f"current/forecasts_{hour}_{behind}.npz") as held:
            around, given = held["hours"], {b: held[b][:, :, np.concatenate([chosen, open_])] for b in current.SHARES}
        given["HRRR"][:, 1:] *= level.at(around, *(np.concatenate([getattr(points, f), getattr(everyone, f)]) for f in ("latitude", "longitude")))[:, None]
        said = current.corrected(learned, everyone, points, trait[chosen], np.full(len(chosen), -1), {}, around, given)
        frame = some.filter(pl.col("minute").is_between(hour * 60 - 245, hour * 60 + 50)).sort("minute").collect()
        station, minute = frame["station"].to_numpy(), frame["minute"].to_numpy()
        seen = past.readings(frame["t"].to_numpy() * 1.8 + 32, frame["wind"].to_numpy() * cases.MPH, frame["direction"].to_numpy(),
                             np.full(frame.height, np.nan))
        # An airport is judged by one of its reports, whatever its minute, and a place by its reading on the hour.
        when = np.full(len(chosen), hour * 60)
        truth = {v: truths[v][..., k, chosen].astype(float) for v in current.VARIABLES}
        for j in np.flatnonzero(chosen < m):
            own = np.flatnonzero((station == chosen[j]) & (minute >= hour * 60 - 9))
            for v in current.VARIABLES:
                truth[v][..., j] = np.nan
            if len(own):
                i = rng.choice(own)
                when[j] = minute[i]
                for v in current.VARIABLES:
                    truth[v][..., j] = seen[v][..., i]
        for at in np.unique(when):
            who = np.flatnonzero(when == at)
            here = current.Expected(around, {v: x[..., who] for v, x in said.points.items()}, said.warmer[:, who], said.ratio[:, who], said.airports)
            for age in AGES:
                fresh = np.flatnonzero((minute <= at - age) & (minute > at - age - 125) & (spot[station] >= 0))
                last = fresh[len(fresh) - 1 - np.unique(station[fresh][::-1], return_index=True)[1]]
                heard = current.Reports(spot[station[last]], minute[last].astype(float), {v: seen[v][..., last] for v in current.VARIABLES},
                                        *(np.zeros(len(last), bool),) * 3)
                carried = current.listen(learned, everyone, points[who], np.full(len(who), -1), here, heard)
                now = {v: current.between(here.points[v], around, at) + c.left @ c.weights for v, c in carried.items()}
                place = chosen[who] >= m
                now["t"] = now["t"] + np.where(place, current.between(here.warmer, around, at), 0)
                now["wind"] = np.maximum(now["wind"], 0) * np.where(place, current.between(here.ratio, around, at), 1)
                away = points[who].distance(everyone[heard.station])
                for v in current.VARIABLES:
                    there = np.isfinite(heard.seen[v]).reshape(-1, len(last)).all(0)
                    nearest = np.where(there, away, np.inf).argmin(1)
                    raw, y = heard.seen[v][..., nearest], truth[v][..., who]
                    if v == "vector":
                        turn = lambda x, y=y: np.degrees(np.abs((np.arctan2(*x) - np.arctan2(*y) + np.pi) % (2 * np.pi) - np.pi))
                        ours, theirs = turn(now[v]), turn(raw)
                        fine = np.isfinite(ours + theirs) & (np.hypot(*y) >= validate.WINDY) & (np.hypot(*raw) > 0)
                    else:
                        ours, theirs = np.abs(now[v] - y), np.abs(raw - y)
                        fine = np.isfinite(ours + theirs)
                    rows += [{"variable": v, "age": age, "hour": hour, "kind": names[chosen[who[j]]], "place": int(chosen[who[j]]),
                              "km": float(away[j, nearest[j]]), "minutes": float(at - heard.minute[nearest[j]]),
                              "current": float(ours[j]), "nearest": float(theirs[j])} for j in np.flatnonzero(fine)]
    out = pl.DataFrame(rows).with_columns(close=pl.col("km") < 50)
    return out.group_by("variable", "age", "hour", "kind", "place", "close").agg(
        pl.len().alias("n"), pl.col("km", "minutes", "current", "nearest").sum()).to_dicts()


@app.function(image=image, volumes={ROOT: volume.read_only()}, cpu=2, memory=12288, timeout=900, max_containers=50, retries=1)
def fallen(hours: list[int]) -> list[dict]:
    """Whether something fell, by ``current.falling``, by the radar alone, and by the nearest airport. The airports are judged a
    tenth at a time, from the reports of the rest."""
    import gzip
    from datetime import datetime, timedelta
    from pathlib import Path

    import numpy as np
    import polars as pl

    from weather import current, net
    from weather.grid import decode_mosaic
    from weather.place import Sites

    sites, rows = Sites.of(_tables()[0]), []
    some = pl.concat([pl.scan_parquet(p) for p in sorted((Path(ROOT) / "current").glob("reports_*.parquet"))])
    # A station that hardly ever reports weather has no sensor for it.
    share = some.group_by("station").agg(pl.len().alias("n"), (pl.col("wet") | pl.col("ice")).mean().alias("share")).collect()
    able = share.filter(pl.col("n") > 200, pl.col("share") > 0.015)["station"].to_numpy()
    fold = np.random.default_rng(2).integers(0, 10, len(sites))
    for hour in hours:
        frame = some.filter(pl.col("minute").is_between(hour * 60 - 100, hour * 60 + 50), pl.col("t").is_not_null()).sort("minute").collect()
        frame = frame.filter(pl.col("station").is_in(able.tolist()))
        station, minute, wet, ice, t = (frame[c].to_numpy() for c in ("station", "minute", "wet", "ice", "t"))
        marks, many = np.unique(minute[minute >= hour * 60 - 9], return_counts=True)
        for mark in marks[np.argsort(-many)[:6]]:
            when = datetime(1970, 1, 1) + timedelta(minutes=int(mark) - 3)
            when -= timedelta(minutes=when.minute % 2)
            try:
                body = net.get(f"https://{current.RADAR}.s3.amazonaws.com/CONUS/{current.FLAG}/{when:%Y%m%d}/MRMS_{current.FLAG}_{when:%Y%m%d-%H%M%S}.grib2.gz")
            except net.NotFound:
                continue
            grid = decode_mosaic(gzip.decompress(body))
            fresh = np.flatnonzero(minute <= mark - 5)
            last = fresh[len(fresh) - 1 - np.unique(station[fresh][::-1], return_index=True)[1]]
            for part in range(10):
                asked = np.flatnonzero((minute == mark) & (fold[station] == part))
                rest = last[fold[station[last]] != part]
                if not len(asked):
                    continue
                to = sites[station[asked]]
                heard = current.Reports(station[rest], minute[rest].astype(float), {}, wet[rest], ice[rest], np.ones(len(rest), bool))
                shown, covered = current.around(grid, to)
                chance, frozen = current.falling(heard, sites, to, t[asked], float(mark), shown, covered)
                nearest = rest[to.distance(sites[station[rest]]).argmin(1)]
                rows.append(pl.DataFrame({"hour": hour, "y": (wet | ice)[asked], "current": chance >= current.SAID, "chance": chance, "radar": shown >= 0.5,
                                          "nearest": (wet | ice)[nearest], "kind": (frozen > 0.5) == ice[asked]}))
    out = pl.concat(rows)
    sums = [{"what": who, "hour": h, "n": g.height, "fell": int(g["y"].sum()), "said": int(g[who].sum()), "both": int((g["y"] & g[who]).sum()),
             "kind": int((g["kind"] & g["y"]).sum())} for (h,), g in out.group_by("hour") for who in ("current", "radar", "nearest")]
    return sums


@app.local_entrypoint()
def read(step: int = 60, behind: int = 0):
    """``behind`` is for ``current_table``, which is made ahead of time. The reports are then taken to be there."""
    hours, many = plan.remote()
    if not behind:
        asks = [(year, first, step, hours) for year in range(YEARS[0], YEARS[-1] + 2) for first in range(0, many, step)]
        print(sum(reports.starmap(asks)), "reports")
    print(sum(forecasts.starmap([(h, behind) for h in hours])) / len(hours), "of HRRR is there")


@app.local_entrypoint()
def score(name: str = "history", years: str = "2022,2023", parts: int = 24, behind: int = 0):
    import numpy as np
    import polars as pl

    hours, _ = plan.remote()
    each, rng = len(hours) // len(YEARS), np.random.default_rng(0)
    # The rule for what falls was fitted on the first two thirds of the hours.
    late = hours[2 * each :]
    falls = [] if behind else fallen.map([late[k::parts] for k in range(parts)], order_outputs=False)
    asks = [(int(y), name, behind, hours[YEARS.index(int(y)) * each :][:each][k::parts]) for y in years.split(",") for k in range(parts)]
    got = pl.DataFrame([row for part in errors.starmap(asks, order_outputs=False) for row in part])
    for close in (False, True):
        table = got.filter(pl.col("close")) if close else got
        for (variable, kind, age), g in sorted(table.group_by("variable", "kind", "age"), key=lambda x: x[0]):
            n, weeks = g["n"].sum(), g.with_columns(week=pl.col("hour") // 168).group_by("week").agg(pl.col("n", "current", "nearest").sum())
            pick = rng.integers(0, weeks.height, (1000, weeks.height))
            gap = (weeks["current"] - weeks["nearest"]).to_numpy()[pick].sum(1) / weeks["n"].to_numpy()[pick].sum(1)
            print("within 50 km" if close else "all", variable, kind, f"age {age}: {n} readings at {g['place'].n_unique()} places, "
                  f"{g['minutes'].sum() / n:.0f} minutes and {g['km'].sum() / n:.0f} km, nearest {g['nearest'].sum() / n:.2f}, "
                  f"current {g['current'].sum() / n:.2f}, difference [{np.quantile(gap, 0.025):.2f}, {np.quantile(gap, 0.975):.2f}]")
    if behind:
        return
    for (what,), g in pl.DataFrame([row for part in falls for row in part]).group_by("what"):
        n, fell, said, both, kind = (g[c].sum() for c in ("n", "fell", "said", "both", "kind"))
        print(f"falling, {what}: {n} reports, fell in {fell / n:.4f}, said in {said / n:.4f}, caught {both / fell:.3f}, "
              f"false {1 - both / said:.3f}, wrong in 100 {100 * (fell + said - 2 * both) / n:.2f}, right kind {kind / fell:.3f}")
