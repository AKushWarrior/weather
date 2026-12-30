"""Scoring on seasons and stations the model never saw, against every simpler forecast.

Cases are averaged by the week of the forecast run. Intervals come from resampling those weeks, because every station
in one week shares the same weather, and an interval that counted cases would be far too narrow.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import amount, cases, direction, dist, drift, learn, local, near, past, store, tune, urma
from .cases import BAND_NAMES, SEASON_START, season, usable
from .config import TrainConfig
from .learn import AWAY, OWN, Batch, Network
from .place import Sites
from .store import PLACE_LEAD

#: The speed, in mph, from which a forecast wind counts as windy.
WINDY = 10.0
#: The seasons that each model of the reforecast's years is taught on, by the first season it serves. The reforecast starts in
#: January 2000, so all but the first are taught before they serve. The first can't be, and what it says of 2000 to 2005
#: comes from a model that knows the years after.
EDITIONS = {1999: (2005, 2018), 2005: (1999, 2004), 2008: (1999, 2007), 2011: (1999, 2010), 2014: (1999, 2013), 2017: (1999, 2016),
            2020: (1999, 2019)}
#: The year the older reforecast starts names the model taught on it, which serves the days that the newer one lacks.
BEFORE = 1984
UNITS = {"t": "deg F", "wind": "mph", "wet": "nats", "direction": "degrees"}
#: In order: each is one step richer than the one before it, except that NBM stands beside the ladder. ``nbm`` is the
#: station's own bulletin, corrected. ``nbm_carried`` is what a point without a bulletin gets from those around it.
METHODS = ("climatology", "gefs_raw", "nbm", "nbm_carried", "stage_1", "stage_2", "stage_3", "stage_4", "model")


def season_start(year: int) -> int:
    return cases.hours_since(datetime(year, SEASON_START, 1))


def cluster_numbers(table: pl.DataFrame, seed: int) -> np.ndarray:
    """Which of 120 clusters of neighbors each station is in."""
    from scipy.cluster.vq import kmeans2

    latitude, longitude = table["latitude"].to_numpy(), table["longitude"].to_numpy()
    flat = np.stack([longitude * np.cos(np.radians(38.0)), latitude], axis=1)
    return kmeans2(flat, 120, minit="++", seed=seed)[1]


def clusters(table: pl.DataFrame, share: float, seed: int) -> np.ndarray:
    """Which stations to leave out: whole clusters of neighbors, up to ``share`` of all stations. A station left out on
    its own would still have its weather in training, at the airport across town."""
    label = cluster_numbers(table, seed)
    out = np.zeros(len(table), dtype=bool)
    for k in np.random.default_rng(seed).permutation(120):
        if out.sum() >= share * len(table):
            break
        out |= label == k
    return out


def load(root: str | Path, kind: str, years: list[int], keep: np.ndarray, runs: np.ndarray, first: int, last: int,
         share: float = 1.0, seed: int = 0, vectors: bool = False) -> Batch:
    """Cases whose run started in ``[first, last)``. ``keep`` marks the stations wanted, and ``runs`` is the sorted
    run times that ``Batch.run`` points into. With ``vectors``, the columns of ``cases.build_direction`` come too."""
    place = np.full(len(keep), -1, np.int32)
    place[keep] = np.arange(keep.sum())
    parts = []
    for year in years:
        path = Path(root) / "cases" / f"{kind}_{year}.parquet"
        if not path.exists():
            continue
        frame = pl.scan_parquet(path)
        if vectors:
            # Both files hold the same rows in the same order.
            beside = pl.scan_parquet(path.with_name(f"{kind}_{year}_direction.parquet")).drop("station", "init", "lead")
            frame = pl.concat([frame, beside], how="horizontal")
        frame = frame.filter(pl.col("init") >= first, pl.col("init") < last).collect()
        frame = frame.filter(pl.Series(place[frame["station"].to_numpy()] >= 0))
        if share < 1:
            frame = frame.filter(pl.Series(np.random.default_rng([seed, year]).random(frame.height) < share))
        parts.append(frame)
    frame = pl.concat(parts)
    point = place[frame["station"].to_numpy()]
    columns = {c: frame[c].to_numpy() for c in frame.columns if c != "station"}
    return Batch(columns, point, np.zeros(len(point), np.int8), np.searchsorted(runs, columns["init"]))


def load_state(root: str | Path, kinds: dict[str, list[int]], keep: np.ndarray, end: str = "state") -> tuple[np.ndarray, np.ndarray]:
    """``(runs, state)``: sorted run times and ``(runs, stations, cases.STATE)``, or ``direction.GAPS`` where ``end`` is
    ``direction_state``."""
    times, out = [], []
    for kind, years in kinds.items():
        parts = []
        for year in years:
            path = Path(root) / "cases" / f"{kind}_{year}_{end}.npz"
            if path.exists():
                with np.load(path) as held:
                    parts.append((held["init"], held["gap"]))
        init, gap = (np.concatenate([p[k] for p in parts]) for k in range(2))
        times.append(init), out.append(gap.transpose(0, 2, 1)[:, keep])
    times, out = np.concatenate(times), np.concatenate(out)
    order = np.argsort(times)
    return times[order], out[order].astype(np.float32)


def load_contrasts(root: str | Path, years: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(runs, contrasts)`` for ``drift``, in order of time."""
    init, seen = [], []
    for year in years:
        path = Path(root) / "cases" / f"operational_{year}_contrasts.npz"
        if path.exists():
            with np.load(path) as held:
                init.append(held["init"]), seen.append(held["seen"])
    return np.concatenate(init), np.concatenate(seen)


def settled(batch: Batch, found: drift.Drift, contrasts: tuple[np.ndarray, np.ndarray], longitude: np.ndarray) -> Batch:
    """The cases with every revision of NBM brought to the reference. ``longitude`` is that of each point of ``batch``."""
    (init, seen), f = contrasts, batch.frame
    drift.settle(f, np.searchsorted(init, f["init"]), found.excess(init, seen), f["init"] % 24, longitude[batch.point])
    return batch


def load_tallies(root: str | Path, years: list[int], keep: np.ndarray, end: str = "") -> dict[str, np.ndarray]:
    total: dict[str, np.ndarray] = {}
    for year in years:
        with np.load(Path(root) / "tally" / f"{year}{end}.npz") as held:
            for name in held.files:
                total[name] = total.get(name, 0) + held[name][:, :, keep].astype(float)
    return total


def load_bend(root: str | Path) -> np.ndarray:
    return np.load(Path(root) / "bend.npy", mmap_mode="r")


def assign(batch: Batch, seed: int) -> Batch:
    """Read half the cases as if their station were absent from the network."""
    batch.mode = (np.random.default_rng(seed).random(len(batch)) < 0.5).astype(np.int8)
    return learn.read_by_mode(batch) if "far_t" in batch.frame else batch


def split_late(init: np.ndarray, end: int, gap_days: int) -> tuple[np.ndarray, np.ndarray]:
    """``(keep, late)``: the last season of training, on which the counts and strengths are chosen, and which cases to
    keep. The runs just before it are dropped, as they are before a test.

    A first season on its own gives every third block of six weeks, with the same gap on both sides. Its last third
    would judge a model of the winter by the spring."""
    begins = season_start(int(season(np.array([end - 1]))[0]))
    if (init < begins).mean() < 0.3:
        block, gap = 24 * 42, 24 * gap_days
        into = (init - init.min()) % (3 * block)
        late = (into >= block) & (into < 2 * block)
        return late | (into < block - gap) | (into >= 2 * block + gap), late
    late = init >= begins
    return late | (init < begins - 24 * gap_days), late


def forecasts(pooled: learn.Pooled, variable: str, batch: Batch, network: Network) -> dict[str, dict]:
    """Every method's score, point error, and coverage for each case."""
    fitted = pooled.fitted[variable]
    y = learn.target(batch, variable).astype(float)
    normal, usual = (x.astype(float) for x in network.normals.at(batch, variable))
    reach = learn.has_nbm(batch, variable)
    lead, frame = batch.frame["lead"], batch.frame
    stages = learn.grown(fitted, batch, network)
    parts = {}
    benchmark = learn.has_nbm(batch, variable, "own")
    for which, rows in (("gefs", np.arange(len(batch))), ("blend", np.flatnonzero(reach)), ("nbm", np.flatnonzero(reach)),
                        ("bulletin", np.flatnonzero(benchmark))):
        where, scale = np.full(len(batch), np.nan), np.full(len(batch), np.nan)
        for at in range(0, len(rows), 1_000_000):
            some = rows[at : at + 1_000_000]
            read = learn.terms(batch[some], network.normals, network.ground, variable, which)
            where[some], scale[some] = getattr(fitted, which).predict(read)
        parts[which] = where, scale
    first = tuple(np.where(reach, parts["blend"][k], parts["gefs"][k]) for k in (0, 1))
    if variable == "wet":
        chance = lambda x: 1 / (1 + np.exp(-x))
        rain = frame["rain"].astype(float)
        # The mean and deviation files hold no count of wet members. The chance that a gamma variable with the
        # ensemble's mean and spread passes the threshold is the plainest reading of them.
        from scipy.stats import gamma

        k = np.clip((rain / np.maximum(frame["rain_sd"] / 2, 1e-3)) ** 2, 0.02, 50)
        raw = np.clip(gamma.sf(0.254, k, scale=np.maximum(rain, 1e-3) / k), 0.01, 0.99)
        held = {"climatology": chance(normal), "gefs_raw": raw, "nbm": chance(parts["bulletin"][0]), "nbm_carried": chance(parts["nbm"][0]),
                "stage_1": chance(first[0]), "stage_2": chance(stages["second"]), "stage_3": chance(stages["location"])}
        return {name: {"score": dist.log_loss(y, p), "error": dist.brier(y, p), "chance": p} for name, p in held.items()}
    raw = {"t": ("t", "t_sd"), "wind": ("speed", "speed_sd")}[variable]
    held = {"climatology": (normal, usual),
            "gefs_raw": (frame[raw[0]].astype(float), np.maximum(frame[raw[1]].astype(float), 0.3)),
            "nbm": parts["bulletin"], "nbm_carried": parts["nbm"], "stage_1": first,
            "stage_2": (stages["second"].astype(float), stages["second_scale"].astype(float)),
            "stage_3": (stages["location"].astype(float), stages["scale"].astype(float))}
    out = {}
    felt = learn.as_range(variable, y)
    for name, (where, scale) in held.items():
        middle = dist.QUANTILE[variable](0.5, where, scale)
        share = dist.CDF[variable](felt, where, scale)
        out[name] = {"score": dist.CRPS[variable](y, where, scale)[0], "error": np.abs(y - middle),
                     "inside": ((share >= 0.1) & (share <= 0.9)).astype(float)}
    score, error, inside = (np.empty(len(y)) for _ in range(3))
    where, scale = held["stage_3"]
    for at in range(0, len(y), 200_000):
        cut = slice(at, at + 200_000)
        levels = fitted.shape.levels(variable, where[cut], scale[cut], lead[cut], batch.mode[cut])
        q = learn.quantiles(variable, where[cut], scale[cut], levels)
        low, middle, high = dist.at_levels(q, (0.1, 0.5, 0.9))
        score[cut] = dist.quantile_crps(y[cut], q)
        error[cut] = np.abs(y[cut] - middle)
        inside[cut] = (felt[cut] >= low) & (felt[cut] <= high)
    out["stage_4"] = {"score": score, "error": error, "inside": inside}
    return out


def scored(pooled: learn.Pooled, variable: str, batch: Batch, group: np.ndarray, network: Network) -> pl.DataFrame:
    """The sums for one variable. Those of the chance of precipitation are followed by those of its amount, as ``rain``."""
    sums = tabulate(variable, batch, group, forecasts(pooled, variable, batch, network))
    if variable != "wet" or pooled.fitted[variable].amount is None:
        return sums
    batch = batch[there := np.isfinite(batch.frame["y_rain"])]
    more = tabulate(variable, batch, group[there], rain_forecasts(pooled, batch, network)).with_columns(variable=pl.lit("rain"))
    return pl.concat([sums, more])


def rain_forecasts(pooled: learn.Pooled, batch: Batch, network: Network) -> dict[str, dict]:
    """Every method's score for the precipitation total of each case, in hundredths of an inch, the step a gauge records."""
    from scipy.stats import gamma

    fitted, amounts = pooled.fitted["wet"], pooled.fitted["wet"].amount
    out = {name: {k: np.empty(len(batch)) for k in ("score", "error", "inside")} for name in ("climatology", "gefs_raw", "stage_1", "stage_3")}
    chance = lambda x: 1 / (1 + np.exp(-np.asarray(x, float)))
    rng = np.random.default_rng(0)
    for at in range(0, len(batch), 200_000):
        cut = slice(at, at + 200_000)
        part = batch[cut]
        b, wet = learn.band(part.frame["lead"]), learn.target(part, "wet") > 0.5
        y = np.where(wet, amount.recorded(part.frame["y_rain"].astype(float)), 0.0)
        felt = np.where(wet, y + rng.uniform(-amount.HALF, amount.HALF, len(y)), 0.0)
        made, reach = learn.grown(fitted, part, network), learn.has_nbm(part, "wet")
        first = np.empty(len(part))
        for which, rows in (("blend", np.flatnonzero(reach)), ("gefs", np.flatnonzero(~reach))):
            if len(rows):
                first[rows] = getattr(fitted, which).predict(learn.terms(part[rows], network.normals, network.ground, "wet", which))[0]
        rain, sd = part.frame["rain"].astype(float), part.frame["rain_sd"].astype(float)
        k = np.clip((rain / np.maximum(sd / 2, 1e-3)) ** 2, 0.02, 50)
        members = gamma.ppf(dist.LEVELS[None], k[:, None], scale=(np.maximum(rain, 1e-3) / k)[:, None])
        held = {"climatology": (chance(network.normals.at(part, "wet")[0]), np.tile(amounts.usual, (len(part), 1))),
                "stage_1": (chance(first), amounts.first.at(made["amount_first"], b)),
                "stage_3": (chance(made["location"]), amounts.scatter.at(made["amount"], b))}
        for name in out:
            if name == "gefs_raw":
                q, share = members, np.where(wet, dist.level_of(members, felt), 0.0)
            else:
                p, given = held[name]
                q = amount.totals(p, given)
                share = np.where(wet, 1 - p + p * dist.level_of(given, felt), rng.uniform(size=len(p)) * (1 - p))
            out[name]["score"][cut] = dist.quantile_crps(y, q) / amount.LEAST
            out[name]["error"][cut] = np.abs(y - dist.at_levels(q, 0.5)[0]) / amount.LEAST
            out[name]["inside"][cut] = (share >= 0.1) & (share <= 0.9)
    return out


def tabulate(variable: str, batch: Batch, group: np.ndarray, methods: dict[str, dict]) -> pl.DataFrame:
    """Sums by week, lead band, group, and method. Everything the report says is worked out from these."""
    y = learn.target(batch, variable)
    base = pl.DataFrame({"week": batch.frame["init"] // 168, "season": season(batch.frame["init"]),
                         "band": learn.band(batch.frame["lead"]), "group": group, "blend": learn.has_nbm(batch, variable) & learn.has_nbm(batch, variable, "own")})
    good = np.isfinite(y)
    out = []
    for name, held in methods.items():
        columns = {k: np.asarray(held.get(k, np.full(len(y), np.nan)), dtype=float) for k in ("score", "error", "inside")}
        frame = base.with_columns(**{k: pl.Series(v) for k, v in columns.items()})
        frame = frame.filter(pl.Series(good & np.isfinite(held["score"])))
        out.append(frame.group_by("week", "season", "band", "group", "blend").agg(
            pl.len().alias("n"), pl.col("score", "error", "inside").sum()).with_columns(method=pl.lit(name)))
    return pl.concat(out).with_columns(variable=pl.lit(variable))


def compare(sums: pl.DataFrame, better: str, than: str, draws: int = 2000, seed: int = 0) -> dict[str, float]:
    """The mean of ``better`` minus ``than`` over the cases both forecast, with a 95 percent interval over weeks."""
    both = sums.filter(pl.col("method").is_in([better, than]))
    if "nbm" in better + than:
        both = both.filter("blend")
    wide = both.group_by("week", "method").agg(pl.col("n", "score").sum()).pivot("method", index="week",
                                                                                 values=["n", "score"]).drop_nulls()
    # NBM has no amount of precipitation here, and no model for the years before it was archived was scored against it.
    if wide.height < 8 or both["method"].n_unique() < 2:
        return {"difference": float("nan"), "low": float("nan"), "high": float("nan"), "weeks": 0}
    a, b = wide[f"score_{better}"].to_numpy(), wide[f"score_{than}"].to_numpy()
    n = wide[f"n_{better}"].to_numpy().astype(float)
    pick = np.random.default_rng(seed).integers(0, len(n), (draws, len(n)))
    drawn = (a - b)[pick].sum(1) / n[pick].sum(1)
    low, high = np.quantile(drawn, [0.025, 0.975])
    return {"difference": float((a - b).sum() / n.sum()), "low": float(low), "high": float(high), "weeks": len(n)}


def summary(sums: pl.DataFrame) -> pl.DataFrame:
    """Mean score, point error, and coverage by variable, group, band, and method."""
    return (
        sums.group_by("variable", "group", "band", "method")
        .agg(pl.col("n", "score", "error", "inside").sum())
        .with_columns(pl.col("score", "error", "inside") / pl.col("n"))
        .sort("variable", "group", "band", "method")
        .with_columns(lead=pl.col("band").replace_strict(dict(enumerate(BAND_NAMES)), return_dtype=pl.String))
    )


def direction_experiment(root: str | Path, config: TrainConfig, test: tuple[int, int], share: float = 1.0,
                         past_share: float = 0.5, log=print) -> tuple[direction.Compass, pl.DataFrame]:
    """``experiment`` for wind direction, with the same stations left out and the same seasons."""
    table = pl.read_parquet(Path(root) / "stations.parquet")
    keep = usable(table)
    table = table.filter(pl.Series(keep))
    hidden = clusters(table, config.unseen, config.seed)
    begin, end = season_start(test[0]), season_start(test[1] + 1)
    cutoff, last = begin - 24 * config.gap_days, datetime.fromtimestamp(begin * 3600).year
    kinds = {"reforecast": list(range(2000, 2020)), "operational": list(range(2020, test[1] + 2))}
    runs, state = load_state(root, kinds, keep, "direction_state")
    contrasts, longitude = load_contrasts(root, kinds["operational"]), table["longitude"].to_numpy()
    before = contrasts[0] < cutoff
    revised = drift.Drift.fit(contrasts[0][before], contrasts[1][before])
    trained = lambda b: b[~hidden[b.point]]
    past = trained(load(root, "reforecast", kinds["reforecast"], keep, runs, 0, cutoff, past_share, 1, True))
    past = direction.name_outcome(assign(past, 3))
    recent = trained(load(root, "operational", list(range(2020, last + 1)), keep, runs, 0, cutoff, share, 2, True))
    recent = direction.read_by_mode(assign(settled(recent, revised, contrasts, longitude), 4))
    near, late = split_late(recent.frame["init"], cutoff, config.gap_days)
    recent, late = recent[near], late[near]
    log(f"direction: {len(past):,} reforecast and {len(recent):,} operational cases")
    tallies = load_tallies(root, list(range(2000, last)), keep, "_direction")
    fitted, known = direction.train(learn.Ground.of(table, load_bend(root)), np.flatnonzero(~hidden), past, recent, state, tallies, late, config, log)
    checked = settled(load(root, "operational", list(range(last, test[1] + 2)), keep, runs, begin, end, 1.0, vectors=True), revised, contrasts, longitude)
    checked.mode = np.where(hidden[checked.point], AWAY, OWN).astype(np.int8)
    checked = direction.read_by_mode(learn.read_by_mode(checked))
    checked = checked[np.isfinite(checked.frame["y_direction"])]
    group = np.where(hidden[checked.point], "unseen", "seen")
    made = direction.forecasts(fitted, checked, known)
    log(f"direction: scored {len(checked):,} cases")
    return fitted, by_strength(checked, group, made)


def by_strength(batch: Batch, group: np.ndarray, made: dict[str, dict]) -> pl.DataFrame:
    """The sums of direction, and again as ``windy_direction`` for the cases GEFS forecast a wind of at least ``WINDY`` for.
    A light wind has no steady direction, and hides what the forecasts are worth when direction matters. The split is by the
    forecast, because one by the outcome would favor whoever forecast it."""
    windy = batch.frame["speed"] >= WINDY
    some = {name: {k: np.where(windy, v, np.nan) for k, v in held.items()} for name, held in made.items()}
    return pl.concat([tabulate("direction", batch, group, made),
                      tabulate("direction", batch, group, some).with_columns(variable=pl.lit("windy_direction"))])


def experiment(root: str | Path, config: TrainConfig, test: tuple[int, int], variables=learn.VARIABLES,
               share: float = 1.0, past_share: float = 0.5, log=print) -> tuple[learn.Pooled, pl.DataFrame]:
    """Train on every season before the first of ``test`` and score through the last of them.

    A share of the station clusters is hidden from training. They are scored as ``unseen`` and the rest as ``seen``,
    on the same later seasons.
    """
    table = pl.read_parquet(Path(root) / "stations.parquet")
    keep = usable(table)
    table = table.filter(pl.Series(keep))
    hidden = clusters(table, config.unseen, config.seed)
    stations = np.flatnonzero(~hidden)
    begin, end = season_start(test[0]), season_start(test[1] + 1)
    cutoff = begin - 24 * config.gap_days
    last = datetime.fromtimestamp(begin * 3600).year
    kinds = {"reforecast": list(range(2000, 2020)), "operational": list(range(2020, test[1] + 2))}
    runs, state = load_state(root, kinds, keep)
    # A window can start 16 days after its run. The gap keeps the last training window ahead of the first test run.
    past = load(root, "reforecast", kinds["reforecast"], keep, runs, 0, cutoff, past_share, 1)
    recent = load(root, "operational", list(range(2020, last + 1)), keep, runs, 0, cutoff, share, 2)
    contrasts, longitude = load_contrasts(root, kinds["operational"]), table["longitude"].to_numpy()
    before = contrasts[0] < cutoff
    revised = drift.Drift.fit(contrasts[0][before], contrasts[1][before])
    trained = lambda b: b[~hidden[b.point]]
    past, recent = assign(trained(past), 3), assign(settled(trained(recent), revised, contrasts, longitude), 4)
    near, late = split_late(recent.frame["init"], cutoff, config.gap_days)
    recent, late = recent[near], late[near]
    tallies = load_tallies(root, list(range(2000, last)), keep)
    log(f"{len(past):,} reforecast and {len(recent):,} operational cases, {len(stations)} stations")
    pooled, network = learn.train(table, stations, past, recent, state, tallies, late, config, variables, log)
    pooled.drift = revised
    checked = settled(load(root, "operational", list(range(last, test[1] + 2)), keep, runs, begin, end, 1.0), revised, contrasts, longitude)
    checked.mode = np.where(hidden[checked.point], AWAY, OWN).astype(np.int8)
    checked = learn.read_by_mode(checked)
    group = np.where(hidden[checked.point], "unseen", "seen")
    sums = []
    for variable in variables:
        sums.append(scored(pooled, variable, checked, group, network))
        log(f"{variable}: scored {len(checked):,} cases")
    return pooled, pl.concat(sums)


def spans(first: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """The hours that the model named ``first`` in ``EDITIONS``, or ``BEFORE``, is taught on, and those it is scored on."""
    if first == BEFORE:
        return tuple(tuple(cases.hours_since(datetime(*day)) for day in span) for span in (((2000, 1, 1), (2020, 1, 1)), ((2020, 1, 1), (2020, 9, 24))))
    taught = EDITIONS[first]
    after = min((s for s in EDITIONS if s > first), default=first + 1)
    return (season_start(taught[0]), season_start(taught[1] + 1)), (season_start(first), season_start(after))


def edition(root: str | Path, config: TrainConfig, first: int, variable: str, hide: bool = False, log=print,
            ) -> tuple[learn.Pooled | direction.Compass, pl.DataFrame]:
    """A model for issue times before a year of NBM was archived, learned from a reforecast alone, and its scores on the
    years it serves. Those from September 2020 come from the runs made on the day.

    With ``hide``, the stations that ``experiment`` leaves out are left out here."""
    root, turned = Path(root), variable == "direction"
    kind, years = ("older", list(range(1999, 2021))) if first == BEFORE else ("reforecast", list(range(2000, 2020)))
    table = pl.read_parquet(root / "stations.parquet")
    if kind == "older":
        table = table.with_columns(model_height=pl.Series(store.older_heights(root)))
    keep = usable(table)
    table = table.filter(pl.Series(keep))
    hidden = clusters(table, config.unseen, config.seed) & hide
    stations, gap = np.flatnonzero(~hidden), 24 * config.gap_days
    (start, stop), (begin, end) = spans(first)
    whole = list(range(max((cases.EPOCH + timedelta(hours=start)).year + (first != BEFORE), 2000), (cases.EPOCH + timedelta(hours=stop)).year))
    # Forecasts reach 16 days past their run, so the runs next to the test are dropped on whichever side it lies.
    start, stop = start + gap * (first in (1999, BEFORE)), stop - gap * (stop == begin)
    runs, state = load_state(root, {kind: years}, keep, "direction_state" if turned else "state")
    blank = direction.without_nbm if turned else learn.without_nbm
    read = lambda a, b: load(root, kind, years, keep, runs, a, b, 1.0, 1, turned)
    mine = read(start, stop)
    mine = blank(assign(mine[~hidden[mine.point]], 3))
    near, late = split_late(mine.frame["init"], stop, config.gap_days)
    mine, late = mine[near], late[near]
    tallies = load_tallies(root, whole, keep, "_direction" if turned else "")
    log(f"{variable}: {len(mine):,} cases, climate of {whole[0]} to {whole[-1]}, {len(stations)} stations")
    if first == 2020:
        later, seen = load_state(root, {"operational": [2020, 2021]}, keep, "direction_state" if turned else "state")
        checked = load(root, "operational", [2020, 2021], keep, later, begin, end, 0.25, 2, turned)
        checked.run, state = checked.run + len(state), np.concatenate([state, seen])
    else:
        checked = read(begin, end)
    checked.mode = np.where(hidden[checked.point], AWAY, OWN).astype(np.int8)
    checked = blank(checked)
    group = np.where(hidden[checked.point], "unseen", "seen")
    if turned:
        made, known = direction.train(learn.Ground.of(table, load_bend(root)), stations, None, mine, state, tallies, late, config, log)
        there = np.isfinite(checked.frame["y_direction"])
        checked = checked[there]
        sums = by_strength(checked, group[there], direction.forecasts(made, checked, known))
    else:
        made, network = learn.train(table, stations, None, mine, state, tallies, late, config, (variable,), log)
        sums = scored(made, variable, checked, group, network)
    log(f"{variable}: scored {len(checked):,} cases")
    return made, sums


def taught_until(root: str | Path) -> int:
    """The end of the last window that a model fitted on everything learned from, in hours since 1970. The last runs of the
    store reach past its last reading, and the windows that lie there taught nothing."""
    newest = max((Path(root) / "cases").glob("operational_????.parquet"))
    there = pl.any_horizontal(pl.col("y_t", "y_wind", "y_rain").is_finite())
    return pl.scan_parquet(newest).filter(there).select((pl.col("init").cast(pl.Int64) + pl.col("lead")).max()).collect().item() + 3


def _nearest(to: Sites, held: Sites) -> np.ndarray:
    return np.concatenate([to[i : i + 1000].distance(held).argmin(1) for i in range(0, len(to), 1000)])


def _joined(parts: list[Batch], shifts: list[int], names: tuple[str, ...] = ("init", "lead", "speed", "y_t", "y_wind")) -> Batch:
    """Several batches as one, where the points of each are numbered from its shift."""
    return Batch({k: np.concatenate([b.frame[k] for b in parts]) for k in names},
                 np.concatenate([b.point + shift for b, shift in zip(parts, shifts)]),
                 np.concatenate([b.mode for b in parts]), np.concatenate([b.run for b in parts]))


@dataclass
class Apart:
    """What ``local`` learns from: the airports and the places of every set in ``store.PLACE_SETS``, one after another.

    Airports take part as places too. Their readings are forecast as if the airport were not in the network, and what
    remains is what an ordinary airport leaves.
    """

    root: Path
    pooled: learn.Pooled
    keep: np.ndarray
    #: The sets held, airports first, and the position of the first place of each.
    sets: list[str]
    first: list[int]
    sites: Sites
    trait: np.ndarray
    #: The network of each place, and the cluster of airports it is nearest to.
    network: np.ndarray
    block: np.ndarray
    unseen: np.ndarray
    years: list[int]
    runs: np.ndarray
    contrasts: tuple[np.ndarray, np.ndarray]
    networks: list[learn.Network]

    @classmethod
    def of(cls, root: str | Path, pooled: learn.Pooled, config: TrainConfig, last: int, share: float) -> Apart:
        """``share`` of the clusters of airports, and the places nearest them, are marked unseen. They have to be the
        clusters ``pooled`` never saw."""
        root = Path(root)
        every = pl.read_parquet(root / "stations.parquet")
        keep = usable(every)
        table = every.filter(pl.Series(keep))
        hidden, number = clusters(table, share, config.seed), cluster_numbers(table, config.seed)
        sets = ["airports", *(s for s in store.PLACE_SETS if (root / f"{s}.parquet").exists())]
        tables = [table.with_columns(network=pl.lit(local.AT_AIRPORTS)), *(pl.read_parquet(root / f"{s}.parquet") for s in sets[1:])]
        both = pl.concat(tables, how="diagonal")
        sites, m = Sites.of(both), len(table)
        near = np.concatenate([np.arange(m), _nearest(sites[np.arange(m, len(both))], Sites.of(table))])
        years = list(range(2020, last + 1))
        runs, state = load_state(root, {"operational": years}, keep)
        with np.load(root / "atlas.npz") as atlas:
            trait, _ = local.traits(both, urma.stands_out({k: atlas[k] for k in urma.VARIABLES}, sites.latitude,
                                                          sites.longitude))
        index = [np.where(hidden, -1, np.arange(m)), *(np.full(len(t), -1) for t in tables[1:])]
        networks = [pooled.network(learn.Ground.of(t), i, state) for t, i in zip(tables, index)]
        first = np.cumsum([0, *(len(t) for t in tables[:-1])]).tolist()
        return cls(root, pooled, keep, sets, first, sites, trait, np.array(both["network"].to_list(), dtype=object), number[near],
                   hidden[near], years, runs, load_contrasts(root, years), networks)

    def read(self, begin: int, end: int, share: float) -> tuple[Batch, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """Cases one to three days ahead, and what the pooled model says of each."""
        parts = []
        for k, name in enumerate(self.sets):
            if k == 0:
                batch = load(self.root, "operational", self.years, self.keep, self.runs, begin, end, share, 5)
                batch = batch[batch.frame["lead"] <= PLACE_LEAD]
                for near_name, far_name in zip(cases.BLEND, cases.FAR):
                    batch.frame[near_name] = batch.frame.pop(far_name)
            else:
                size = (self.first + [len(self.sites)])[k + 1] - self.first[k]
                batch = load(self.root, name, self.years, np.ones(size, bool), self.runs, begin, end, share, 5 + k)
            batch.mode[:] = AWAY
            parts.append(settled(batch, self.pooled.drift, self.contrasts, self.sites.longitude[self.first[k]:]))
        said = {}
        for variable in local.VARIABLES:
            held = [learn.answer(self.pooled, variable, b, n)[:2] for b, n in zip(parts, self.networks)]
            said[variable] = tuple(np.concatenate(p).astype(float) for p in zip(*held))
        return _joined(parts, self.first), said

    def fit(self, end: int, share: float, log=print) -> tuple[dict[str, local.Local], dict[str, local.Lessons]]:
        batch, said = self.read(0, end, share)
        log(f"{len(batch):,} cases at {', '.join(f'{b - a} {s}' for s, a, b in zip(self.sets, self.first, [*self.first[1:], len(self.sites)]))}")
        some = ~self.unseen[batch.point]
        made, taught = {}, {}
        for v in local.VARIABLES:
            held = (batch[some], batch.frame[f"y_{v}"][some], said[v][0][some], said[v][1][some])
            taught[v] = local.Lessons.of(v, *held, self.sites.longitude)
            made[v] = local.fit(v, taught[v], *held, self.sites, self.trait, self.network, self.block, log)
        return made, taught


def habits_alone(lessons: local.Lessons, network: np.ndarray) -> np.ndarray:
    """The average coefficients of each network's places, for every place. The layer has to beat this to have learned
    anything about places."""
    out = np.zeros((len(network), local.BASIS))
    for name in set(network[lessons.kept]) - {local.AT_AIRPORTS}:
        out[network == name] = lessons.value[network[lessons.kept] == name].mean(0)
    return out


def local_experiment(root: str | Path, pooled: learn.Pooled, config: TrainConfig, test: tuple[int, int], share: float = 1.0,
                     log=print) -> tuple[dict[str, local.Local], pl.DataFrame, dict]:
    """Fit ``local`` on the seasons before the first of ``test`` and score it through the last of them.

    ``pooled`` has to come from ``experiment`` for the same seasons. Besides the layer and the sums, this returns the
    lessons of both spans with what describes the places, so the surface can be studied without the cases.

    A reading holds the instrument too, so the layer is scored with its network's habit added (``local``) and against
    the pooled model with the network's average difference (``habit``). ``bare`` is the layer without the habit.
    """
    held = Apart.of(root, pooled, config, test[1] + 1, config.unseen)
    log("network carried")
    begin, end = season_start(test[0]), season_start(test[1] + 1)
    made, taught = held.fit(begin - 24 * config.gap_days, share, log)
    checked, said = held.read(begin, end, 1.0)
    studied = {"network": held.network.astype(str), "unseen": held.unseen, "block": held.block, "trait": held.trait,
               **{f"site_{f}": getattr(held.sites, f) for f in Sites.__dataclass_fields__}}
    names = np.array(local.KINDS)[local.kind_of(held.network)]
    out = []
    for variable, layer in made.items():
        where, scale = said[variable]
        y = checked.frame[f"y_{variable}"].astype(float)
        later = local.Lessons.of(variable, checked, y, where, scale, held.sites.longitude)
        for span, lessons in (("train", taught[variable]), ("test", later)):
            studied |= {f"{variable}_{span}_{f}": getattr(lessons, f) for f in ("kept", "value", "noise", "square")}
        place = layer.surface.at(held.sites, held.trait, held.network == local.AT_AIRPORTS)
        ways = {"habit": habits_alone(taught[variable], held.network), "bare": place,
                "local": place + layer.surface.habits(held.network)}
        for method in ("pooled", *ways):
            a, b = (where, scale) if method == "pooled" else layer.move(checked, held.sites.longitude, ways[method], where, scale)
            cdf, middle = dist.CDF[variable](learn.as_range(variable, y), a, b), dist.QUANTILE[variable](0.5, a, b)
            frame = pl.DataFrame({
                "week": checked.frame["init"] // 168, "place": checked.point,
                "score": dist.CRPS[variable](y, a, b)[0], "error": np.abs(y - middle), "lean": y - middle,
                "inside": ((cdf >= 0.1) & (cdf <= 0.9)).astype(float)})
            out.append(frame.filter(pl.col("score").is_finite()).group_by("week", "place").agg(
                pl.len().alias("n"), pl.col("score", "error", "lean", "inside").sum(),
            ).with_columns(method=pl.lit(method), variable=pl.lit(variable)))
    describe = pl.DataFrame({"place": np.arange(len(names)), "kind": names, "network": held.network.astype(str),
                             "group": np.where(held.unseen, "unseen", "seen")})
    return made, pl.concat(out).join(describe.with_columns(pl.col("place").cast(out[0]["place"].dtype)), on="place"), studied


@dataclass
class Vaned:
    """``Apart`` for wind direction: the airports and every place, each forecast as if it had no vane."""

    root: Path
    fitted: direction.Compass
    keep: np.ndarray
    sets: list[str]
    first: list[int]
    ground: learn.Ground
    trait: np.ndarray
    network: np.ndarray
    block: np.ndarray
    unseen: np.ndarray
    years: list[int]
    runs: np.ndarray
    contrasts: tuple[np.ndarray, np.ndarray]
    revised: drift.Drift
    known: direction.Known

    @classmethod
    def of(cls, root: str | Path, fitted: direction.Compass, config: TrainConfig, last: int, share: float, before: int) -> Vaned:
        """``share`` of the clusters are marked unseen, as in ``Apart.of``. NBM's drift is learned from runs before ``before``."""
        root = Path(root)
        every = pl.read_parquet(root / "stations.parquet")
        keep = usable(every)
        table = every.filter(pl.Series(keep))
        hidden, number = clusters(table, share, config.seed), cluster_numbers(table, config.seed)
        sets = ["airports", *(s for s in store.PLACE_SETS if (root / f"{s}.parquet").exists())]
        tables = [table.with_columns(network=pl.lit(local.AT_AIRPORTS)), *(pl.read_parquet(root / f"{s}.parquet") for s in sets[1:])]
        both = pl.concat(tables, how="diagonal")
        ground, m = learn.Ground.of(both, load_bend(root)), len(table)
        near = np.concatenate([np.arange(m), _nearest(ground.sites[np.arange(m, len(both))], Sites.of(table))])
        years = list(range(2020, last + 1))
        runs, state = load_state(root, {"operational": years}, keep, "direction_state")
        index = np.concatenate([np.where(hidden, -1, np.arange(m)), np.full(len(both) - m, -1)])
        known = fitted.know(ground, index, fitted.messenger.carry(state, ground.sites, index))
        contrasts = load_contrasts(root, years)
        revised = drift.Drift.fit(*(c[contrasts[0] < before] for c in contrasts))
        return cls(root, fitted, keep, sets, np.cumsum([0, *(len(t) for t in tables[:-1])]).tolist(), ground,
                   local.traits(both, _stands_out(root, ground.sites))[0], np.array(both["network"].to_list(), dtype=object),
                   number[near], hidden[near], years, runs, contrasts, revised, known)

    def read(self, begin: int, end: int, share: float) -> tuple[Batch, np.ndarray, np.ndarray]:
        """Cases one to three days ahead, with the center and the certainty of the forecast for each."""
        parts, ends = [], [*self.first[1:], len(self.ground.sites)]
        for k, name in enumerate(self.sets):
            batch = load(self.root, "operational" if k == 0 else name, self.years,
                         self.keep if k == 0 else np.ones(ends[k] - self.first[k], bool), self.runs, begin, end, share, 5 + k, True)
            batch = batch[(batch.frame["lead"] <= PLACE_LEAD) & np.isfinite(batch.frame["y_x"])]
            f = batch.frame
            if k == 0:
                for near_name, far_name in (*zip(cases.BLEND, cases.FAR), ("nbm_x", "far_x"), ("nbm_y", "far_y")):
                    f[near_name] = f.pop(far_name)
            batch = settled(batch, self.revised, self.contrasts, self.ground.sites.longitude[self.first[k]:])
            f["nbm_direction"] = np.where(np.isfinite(f["nbm_wind"] + f["nbm_wind_sd"]),
                                          direction.degrees(np.stack([f["nbm_x"], f["nbm_y"]])), np.nan)
            batch.mode[:] = AWAY
            parts.append(direction.name_outcome(batch))
        whole = _joined(parts, self.first, tuple(n for n in parts[0].frame if all(n in p.frame for p in parts)))
        return whole, *direction.middle(self.fitted, whole, self.known)

    def fit(self, end: int, share: float, log=print) -> direction.Setting:
        batch, center, sure = self.read(0, end, share)
        some = np.flatnonzero(~self.unseen[batch.point])
        log(f"direction: {len(some):,} cases to learn places from")
        return direction.Setting.fit(batch[some], (direction.concentration(sure) * center)[:, some], direction.outcome(batch, some),
                                     self.ground.sites, self.trait, self.block, log)


def local_direction_experiment(root: str | Path, fitted: direction.Compass, config: TrainConfig, test: tuple[int, int],
                               share: float = 1.0, log=print) -> tuple[direction.Setting, pl.DataFrame, dict]:
    """``local_experiment`` for wind direction. What a place does to the wind is learned from the airports and every place
    with a vane, and carried between them."""
    begin, end = season_start(test[0]), season_start(test[1] + 1)
    held = Vaned.of(root, fitted, config, test[1] + 1, config.unseen, begin - 24 * config.gap_days)
    fitted.apart = made = held.fit(begin - 24 * config.gap_days, share, log)
    checked, center, sure = held.read(begin, end, 1.0)
    truth = direction.outcome(checked, np.arange(len(checked)))
    names, lead = np.array(local.KINDS)[local.kind_of(held.network)], checked.frame["lead"]
    out = []
    there = direction.set_down(fitted, checked, held.ground.sites, held.trait, center, sure)
    for method, (at, wide), families in (("pooled", (center, sure), direction.families(fitted, lead, checked.mode)),
                                         ("bare", there, direction.near_by(fitted, lead))):
        said = {k: np.empty(len(checked)) for k in ("score", "error", "inside", "lean")}
        miss = direction.off(at, truth)
        for rows, family in families:
            for part in np.array_split(rows, max(1, len(rows) // 200_000)):
                said["score"][part] = family.score(wide[part], miss[part])
                said["inside"][part] = family.share(wide[part], miss[part]) <= 0.8
        said["error"], said["lean"] = np.degrees(np.abs(miss)), np.sin(miss)
        frame = pl.DataFrame({"week": checked.frame["init"] // 168, "place": checked.point, **said})
        out.append(frame.group_by("week", "place").agg(pl.len().alias("n"), pl.col("score", "error", "lean", "inside").sum())
                   .with_columns(method=pl.lit(method), variable=pl.lit("direction")))
    describe = pl.DataFrame({"place": np.arange(len(names)), "kind": names, "network": held.network.astype(str),
                             "group": np.where(held.unseen, "unseen", "seen")})
    studied = {"stations": made.effects.stations, "axes": made.effects.axes.values, "pushes": made.effects.pushes.values,
               "network": held.network.astype(str)}
    return made, pl.concat(out).join(describe.with_columns(pl.col("place").cast(out[0]["place"].dtype)), on="place"), studied


def _in_parts(n: int, work, most: int = 200_000) -> dict[str, np.ndarray]:
    """What ``work`` gives for slices of ``n`` cases, joined."""
    parts = [work(slice(at, at + most)) for at in range(0, n, most)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _judge(variable: str, y: np.ndarray, where: np.ndarray, scale: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """The score, the error of the median, whether the middle 80 percent held the outcome, and the outcome minus the mean."""
    felt = learn.as_range(variable, y)

    def part(cut: slice) -> dict[str, np.ndarray]:
        q = learn.quantiles(variable, where[cut].astype(float), scale[cut].astype(float), levels[cut])
        low, middle, high = dist.at_levels(q, (0.1, 0.5, 0.9))
        return {"score": dist.quantile_crps(y[cut], q), "error": np.abs(y[cut] - middle),
                "inside": np.where(np.isfinite(y[cut]), (felt[cut] >= low) & (felt[cut] <= high), np.nan), "lean": y[cut] - dist.mean_of(q)}

    return _in_parts(len(y), part)


def _judge_rain(total: np.ndarray, log_odds: np.ndarray, given: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """The chance of precipitation by its log loss and Brier score, the total in hundredths of an inch, and the mean of
    ``log(1 + mm)`` by its squared error."""
    chance, there = 1 / (1 + np.exp(-log_odds.astype(float))), np.isfinite(total)
    wet = np.where(there, total >= cases.WET - 0.01, np.nan)
    y = np.where(there, np.where(wet == 1, amount.recorded(np.nan_to_num(total).astype(float)), 0.0), np.nan)

    def part(cut: slice) -> dict[str, np.ndarray]:
        q, mean = amount.totals(chance[cut], given[cut]), amount.mean_of(chance[cut], given[cut], np.log1p)
        return {"score": dist.quantile_crps(y[cut], q) / amount.LEAST, "error": np.abs(y[cut] - dist.at_levels(q, 0.5)[0]) / amount.LEAST,
                "lean": (y[cut] - amount.mean_of(chance[cut], given[cut])) / amount.LEAST, "log_score": (np.log1p(y[cut]) - mean) ** 2,
                "log_lean": np.log1p(y[cut]) - mean}

    held = _in_parts(len(total), part)
    return {"wet": {"score": np.where(there, dist.log_loss(np.nan_to_num(wet), chance), np.nan), "error": (wet - chance) ** 2, "lean": wet - chance},
            "rain": {k: held[k] for k in ("score", "error", "lean")}, "log_rain": {k: held[f"log_{k}"] for k in ("score", "lean")}}


def _judge_turn(outcome: np.ndarray, center: np.ndarray, sure: np.ndarray, families) -> dict[str, np.ndarray]:
    truth, n = direction.unit(np.nan_to_num(outcome.astype(float))), len(sure)
    there, miss = np.isfinite(outcome).all(0), direction.off(center, truth)
    out = {k: np.full(n, np.nan) for k in ("score", "inside")}
    for rows, family in families:
        rows = rows[there[rows]]
        for part in np.array_split(rows, max(1, len(rows) // 200_000)):
            out["score"][part] = family.score(sure[part], miss[part])
            out["inside"][part] = family.share(sure[part], miss[part]) <= 0.8
    return out | {"error": np.where(there, np.degrees(np.abs(miss)), np.nan)}


def _means(variable: str, where: np.ndarray, scale: np.ndarray, levels: np.ndarray) -> np.ndarray:
    return _in_parts(len(where), lambda cut: {"mean": near.mean_of(variable, where[cut], scale[cut], levels[cut])})["mean"]


def near_cases(root: str | Path, pooled: learn.Pooled, config: TrainConfig, test: int, log=print) -> pl.DataFrame:
    """Every case of the season ``test`` that HRRR reaches, with its columns, those of ``near.table``, and what came.

    ``pooled`` holds the model for that season with its layers for places. Each case at an airport is forecast as if the airport
    had no record (``near.OPEN``), and once more by its record where the model learned it (``near.OWN``). At a place
    (``near.PLACE``) the forecast there comes beside the one over open ground. ``group`` says whether the model saw the
    airports around the point, and ``block`` numbers clusters of them.
    """
    root, begin, end = Path(root), season_start(test), season_start(test + 1)
    held = pl.concat([pl.read_parquet(p) for p in sorted((root / "hrrr_ahead").glob("*.parquet"))
                      if begin <= cases.hours_since(datetime.strptime(p.stem, "%Y%m%d%H")) < end])
    apart = Apart.of(root, pooled, config, test + 1, config.unseen)
    vaned = Vaned.of(root, pooled.compass, config, test + 1, config.unseen, begin - 24 * config.gap_days)
    log("networks carried")
    ends, out = [*apart.first[1:], len(apart.sites)], []
    names = np.array(local.KINDS)[local.kind_of(apart.network)]
    for k, name in enumerate(apart.sets):
        kind, keep = ("operational", apart.keep) if k == 0 else (name, np.ones(ends[k] - apart.first[k], bool))
        whole = load(root, kind, apart.years, keep, apart.runs, begin, end, vectors=True)
        whole = whole[whole.frame["lead"] <= near.LAST]
        for mode in (AWAY, OWN)[: 2 if k == 0 else 1]:
            batch = Batch(dict(whole.frame), whole.point, np.full(len(whole), mode, np.int8), whole.run)
            batch = batch[~apart.unseen[batch.point]] if mode == OWN else batch
            f = batch.frame
            if k == 0 and mode == AWAY:
                for near_name, far_name in (*zip(cases.BLEND, cases.FAR), ("nbm_x", "far_x"), ("nbm_y", "far_y")):
                    f[near_name] = f[far_name]
            settled(batch, pooled.drift, apart.contrasts, apart.sites.longitude[apart.first[k]:])
            f["nbm_direction"] = np.where(np.isfinite(f["nbm_wind"] + f["nbm_wind_sd"]), direction.degrees(np.stack([f["nbm_x"], f["nbm_y"]])), np.nan)
            point = batch.point + apart.first[k]
            said = {v: learn.answer(pooled, v, batch, apart.networks[k]) for v in learn.VARIABLES}
            moved = replace(batch, point=point)
            center, sure = direction.middle(pooled.compass, moved, vaned.known)
            columns = near.table(f, apart.sites, apart.trait, point, said, center, sure)
            columns |= {f"{v}_mean": _means(v, *said[v]) for v in local.VARIABLES}
            columns |= {"station": np.flatnonzero(keep)[batch.point], "kind_of_station": names[point], "point": point, "unseen": apart.unseen[point],
                        "block": apart.block[point], **{y: f[y] for y in ("y_t", "y_wind", "y_rain", "y_x", "y_y") if y in f}}
            if k:
                for v in local.VARIABLES:
                    layer = pooled.local[v]
                    where, scale = layer.move(moved, apart.sites.longitude, layer.surface.at(apart.sites, apart.trait), *(a.astype(float) for a in said[v][:2]))
                    columns |= {f"there_{v}": where, f"there_{v}_scale": scale, f"there_{v}_mean": _means(v, where, scale, said[v][2])}
                there, moved_sure = direction.set_down(pooled.compass, moved, vaned.ground.sites, vaned.trait, center, sure)
                eta = direction.concentration(moved_sure) * there
                columns |= {"there_x": eta[0], "there_y": eta[1]}
                turn, families = (there, moved_sure), direction.near_by(pooled.compass, f["lead"])
            else:
                turn, families = (center, sure), direction.families(pooled.compass, f["lead"], batch.mode)
            now = {v: _judge(v, f[f"y_{v}"], *((columns[f"there_{v}"], columns[f"there_{v}_scale"]) if k else said[v][:2]), said[v][2])
                   for v in local.VARIABLES}
            now["direction"] = _judge_turn(np.stack([f["y_x"], f["y_y"]]), *turn, families)
            if not k:
                now |= _judge_rain(f["y_rain"], said["wet"][0], said["wet"][2])
            columns |= {f"now_{v}_{of}": value for v, held_ in now.items() for of, value in held_.items()}
            made = pl.DataFrame({c: a.astype(np.float32) if a.dtype.kind == "f" else a for c, a in columns.items()}).with_columns(
                pl.col("station", "init", "lead").cast(pl.Int32), kind=pl.lit(near.PLACE if k else near.OWN if mode == OWN else near.OPEN))
            out.append(made.join(held.filter(pl.col("kind") == kind).drop("kind"), on=["station", "init", "lead"], how="inner"))
            log(f"{name}: {out[-1].height:,} cases")
    return pl.concat(out, how="diagonal_relaxed")


#: The hours after the start of the GEFS run that scores of HRRR are reported for. The fresh run reaches the first two.
NEAR_BANDS = ((7, 12), (13, 19), (20, 23), (24, 35), (36, near.LAST))


def _by_kind(table: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    return {kind: {c: part[c].to_numpy() for c, held in zip(part.columns, part.dtypes) if held.is_numeric() or held == pl.Boolean}
            for (kind,), part in table.partition_by("kind", as_dict=True).items()}


#: Of the clusters of stations left out of the model, the half that scores what HRRR adds. The other half teaches it.
_HIDDEN = pl.col("unseen") & (pl.col("block") % 2 == 1)


def near_fit(table: pl.DataFrame, config: TrainConfig, hide: bool, log=print) -> near.Near:
    """Learn what HRRR adds, from the ``near_cases`` of the seasons in ``table``. With ``hide``, half of the stations left out of the
    model are left out here as well."""
    return near.fit(_by_kind(table.filter(~_HIDDEN) if hide else table), config.threads, config.seed, log=log)


def near_scores(fitted: near.Near, table: pl.DataFrame) -> pl.DataFrame:
    """Sums by week for the forecasts ``with`` HRRR and ``without`` it, on the cases that ``near_fit`` with ``hide`` left out. Airports
    of the kind ``near.OWN`` are those the model knows."""
    table = table.filter((pl.col("kind") == near.OWN) | _HIDDEN)
    out = []
    for (kind,), part in table.partition_by("kind", as_dict=True).items():
        f, there, lead = _by_kind(part)[kind], "there_" if kind == near.PLACE else "", part["lead"].to_numpy()
        made = {v: _judge(v, f[f"y_{v}"], *fitted.amounts(v, kind, f, f[f"{there}{v}"], f[f"{there}{v}_scale"], f[f"{there}{v}_mean"])) for v in local.VARIABLES}
        made["direction"] = _judge_turn(np.stack([f["y_x"], f["y_y"]]), *fitted.middle(kind, f, np.stack([f[f"{there}x"], f[f"{there}y"]])),
                                        fitted.turns[kind].families(lead))
        if kind != near.PLACE:
            made |= _judge_rain(f["y_rain"], *fitted.rain(kind, f))
        about = pl.DataFrame({"week": f["init"] // 168, "season": season(f["init"]), "kind": part["kind"], "station": part["kind_of_station"],
                              "band": np.searchsorted([a for a, _ in NEAR_BANDS], lead, side="right") - 1, "windy": f["y_wind"] >= WINDY})
        for variable, held in made.items():
            for method, value in (("with", held), ("without", {k: f[f"now_{variable}_{k}"] for k in held})):
                frame = about.with_columns(**{k: pl.Series(value.get(k, np.full(len(lead), np.nan)), dtype=pl.Float64) for k in ("score", "error", "inside", "lean")})
                out.append(frame.filter(pl.col("score").is_finite()).group_by(about.columns).agg(
                    pl.len().alias("n"), pl.col("score", "error", "inside", "lean").sum()).with_columns(method=pl.lit(method), variable=pl.lit(variable)))
    return pl.concat(out)


def _hours_of(root: Path, base: str, folder: str, begin: float, end: float, gap: int, keep: np.ndarray, places: bool,
              ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The hours of a sample that lie before ``begin`` or from there to ``end``, less ``gap`` days ahead of ``begin``, and one
    analysis at them, at the airports kept and then at every place."""
    parts = sorted((root / folder).glob("*.npz"), key=lambda p: tuple(int(x) for x in p.stem.split("_")))
    if base == "GEFS":
        parts = [root / "first_hours" / p.name for p in parts]
    elif base != "AORC":
        parts = [root / base.lower() / f"{folder}_{p.name}" for p in parts]
    if base == "HRRR":  # It begins partway through the earlier sample.
        parts = [p for p in parts if p.exists()]

    def read(path: Path) -> tuple[np.ndarray, np.ndarray]:
        with np.load(path) as part:
            hours, values = part["hours"], part["values"]
        some = (hours < begin - 24 * gap) | ((hours >= begin) & (hours < end))
        some &= np.isfinite(values[:, 0, : len(keep)]).any(1)
        wide = np.concatenate([keep, np.full(values.shape[2] - len(keep), places)])
        return hours[some], values[some][:, :, wide]

    with ThreadPoolExecutor(16) as pool:
        hours, values = (np.concatenate(p) for p in zip(*pool.map(read, parts)))
    return hours, past.plain(values)


def learn_past(root: str | Path, config: TrainConfig, base: str, test: int | None = None, log=print, nearest: int = past.NEAREST,
               ) -> tuple[past.Past, pl.DataFrame | None]:
    """Learn to correct one analysis: ``"ERA5"``, ``"HRRR"``, ``"AORC"``, or ``"GEFS"``.

    With ``test``, only hours before July 1 of that year teach, and the result is compared with readings from then through
    the next June. A fifth of the clusters of airports, and the places nearest them, are then unseen: none of their readings
    enters. Every other airport is read as if it were not there.
    """
    root = Path(root)
    every = pl.read_parquet(root / "stations.parquet")
    keep = usable(every)
    table = every.filter(pl.Series(keep))
    hidden, number = clusters(table, config.unseen, config.seed), cluster_numbers(table, config.seed)
    hidden &= test is not None
    tables = [table.with_columns(network=pl.lit(local.AT_AIRPORTS)), *(pl.read_parquet(root / f"{s}.parquet") for s in store.PLACE_SETS)]
    both = pl.concat(tables, how="diagonal")
    sites, m = Sites.of(both), len(table)
    near = np.concatenate([np.arange(m), _nearest(sites[np.arange(m, len(both))], Sites.of(table))])
    unseen, block, network = hidden[near], number[near], np.array(both["network"].to_list(), dtype=object)
    begin, end = (np.inf, np.inf) if test is None else (season_start(test), season_start(test + 1))
    hours, guess = _hours_of(root, base, "analysis", begin, end, config.gap_days, keep, True)
    seen = _seen_at(root, hours, keep, tables[1:])
    if "gust" in guess:
        seen = past.with_gusts(base, seen, guess["gust"])
    early, late = np.flatnonzero(hours < begin), np.flatnonzero(hours >= begin)
    log(f"{base}: {len(early)} hours to learn from and {len(late)} to score, at {m} airports and {len(both) - m} places")
    trait, _ = local.traits(both, _stands_out(root, sites))
    airports, open_, said = None, np.flatnonzero(~hidden), guess
    if base != "AORC":
        learn = {v: guess[v][..., early, :][..., open_] for v in guess}
        came, when = {v: seen[v][..., early, :][..., open_] for v in guess}, hours[early]
        if base != "GEFS":
            when_first, first = _hours_of(root, base, "early", np.inf, np.inf, 0, keep, False)
            seen_first = past.with_gusts(base, _seen_at(root, when_first, keep, []), first["gust"])
            learn, came = ({v: np.concatenate([a[v][..., open_], b[v]], axis=-2) for v in guess}
                           for a, b in ((first, learn), (seen_first, came)))
            when = np.concatenate([when_first, when])
        airports = past.Airports.fit(sites[open_], learn, came, when, log)
        said = {}
        for v in guess:
            # Only airports have gusts to compare with.
            others = np.setdiff1d(np.arange(m if v == "gust" else len(both)), open_)
            given = guess[v][..., open_], guess["wind"][:, open_], seen[v][..., open_]
            said[v] = np.full_like(guess[v], np.nan, dtype=np.float32)
            said[v][..., open_] = airports.as_if_absent(v, sites[open_], *given, hours, nearest)
            if len(others):
                said[v][..., others] = airports.at(v, sites[others], guess[v][..., others], guess["wind"][:, others], hours,
                                                   np.arange(len(open_)), *given, nearest=nearest)
        log(f"{base}: airports carried")
    made = past.Past.fit(airports, sites, trait, network, block, {v: x[..., early, :] for v, x in said.items()},
                         guess["vector"][..., early, :], {v: np.where(unseen, np.nan, x[..., early, :]) for v, x in seen.items()}, hours[early], log)
    if test is None:
        return made, None

    names, rows = np.array(local.KINDS)[local.kind_of(network)], []

    def add(v: str, name: str, value: np.ndarray) -> None:
        y = seen[v][..., late, :]
        if v == "vector":
            miss = np.degrees(np.abs((np.arctan2(value[0], value[1]) - np.arctan2(y[0], y[1]) + np.pi) % (2 * np.pi) - np.pi))
            lean, there, windy = np.hypot(*(value - y)) ** 2, np.isfinite(miss) & (np.hypot(*y) > 0), np.hypot(*y) >= WINDY
        else:
            lean, windy = value - y, np.zeros(y.shape, bool)
            miss, there = np.abs(lean), np.isfinite(lean)
        at, who = np.nonzero(there)
        rows.append(pl.DataFrame({"week": hours[late][at] // 168, "place": who, "score": miss[there].astype(float),
                                  "lean": lean[there].astype(float), "windy": windy[there]})
                    .group_by("week", "place", "windy").agg(pl.len().alias("n"), pl.col("score", "lean").sum())
                    .with_columns(method=pl.lit(name), variable=pl.lit(v)))

    last, speed = {v: x[..., late, :] for v, x in said.items()}, said["wind"][late]
    for v in guess:
        add(v, "analysis", guess[v][..., late, :])
        if airports is not None:
            add(v, "airports", last[v])
    for v in local.VARIABLES:
        coefficients = made.local[v].surface.at(sites, trait, network == local.AT_AIRPORTS)
        value = made.place(v, last[v], speed, hours[late], sites.longitude, coefficients)
        add(v, "place", value)
        if v == "wind":
            add("vector", "place", made.turned(guess["vector"][..., late, :]) * value)
    describe = pl.DataFrame({"place": np.arange(len(both)), "kind": names, "group": np.where(unseen, "unseen", "seen")})
    return made, pl.concat(rows).join(describe, on="place").with_columns(base=pl.lit(base), season=pl.lit(test))


def _stands_out(root: Path, sites: Sites) -> np.ndarray:
    with np.load(root / "atlas.npz") as held:
        return urma.stands_out({k: held[k] for k in urma.VARIABLES}, sites.latitude, sites.longitude)


def _seen_at(root: Path, hours: np.ndarray, keep: np.ndarray, places: list[pl.DataFrame]) -> dict[str, np.ndarray]:
    """The readings at some hours at the airports kept and then at each table of places, by ``past.VARIABLES``."""
    when = [cases.EPOCH + timedelta(hours=int(h)) for h in hours]
    years = sorted({w.year for w in when})
    airports = cases.Observations(root, years)
    parts = [np.stack([airports.at(int(h))[[0, 1, 3, 4]] for h in hours])[:, :, keep]]
    for which, table in zip(store.PLACE_SETS, places):
        number = table.select("network", "id").with_row_index("station")
        out = np.full((len(hours), 4, len(table)), np.nan, np.float32)
        held = {}
        for year in years:
            held |= {h: f for h, f in cases._readings(root, which, year).items() if h.year == year}
        for i, w in enumerate(when):
            if w in held:
                got = held[w].join(number, on=["network", "id"], how="inner")
                at = got["station"].to_numpy()
                for k, name in enumerate(("t", "wind", "direction")):
                    out[i, k, at] = got[name].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        out[:, 0], out[:, 1] = out[:, 0] * 1.8 + 32, out[:, 1] * cases.MPH
        parts.append(out)
    seen = past.readings(*np.moveaxis(np.concatenate(parts, axis=2), 1, 0))
    seen["gust"][:, int(keep.sum()) :] = np.nan
    return seen


def choose(sums: pl.DataFrame) -> tuple[dict[str, str], dict[str, tuple[int, ...]]]:
    """The last stage that earned its place for each variable, and the lead bands where NBM on its own did better.

    A stage that does not beat the one kept so far is dropped. NBM is read as a new point reads it, at the stations
    left out of training, because that is the choice a caller faces.
    """
    stage, bands = {}, {}
    for variable in sums["variable"].unique().sort().to_list():
        if variable == "windy_direction":
            continue  # It is the same forecast as ``direction``, so it takes the same choice.
        part = sums.filter(pl.col("variable") == variable)
        kept = "stage_1"
        for later in ("stage_2", "stage_3", "stage_4"):
            if (part["method"] == later).any() and compare(part, later, kept)["difference"] < 0:
                kept = later
        stage[variable] = kept
        lost = []
        for b in range(len(cases.BANDS)):
            here = part.filter(pl.col("band") == b, pl.col("group") == "unseen")
            against = compare(here, kept, "nbm_carried")
            if against["weeks"] >= 8 and not against["difference"] < 0:
                lost.append(b)
        bands[variable] = tuple(lost)
    if "direction" in stage:
        stage["windy_direction"], bands["windy_direction"] = stage["direction"], bands["direction"]
    return stage, bands


def with_model(sums: pl.DataFrame, stage: dict[str, str], bands: dict[str, tuple[int, ...]]) -> pl.DataFrame:
    """``sums`` with one more method, ``model``: what a caller gets, which is the stage kept for each variable, and
    calibrated NBM in the lead bands given to it."""
    out = [sums]
    for variable, kept in stage.items():
        part = sums.filter(pl.col("variable") == variable)
        lent = pl.col("band").is_in(list(bands.get(variable, ()))) & pl.col("blend")
        own = pl.when(pl.col("group") == "seen").then(pl.lit("nbm")).otherwise(pl.lit("nbm_carried"))
        out.append(part.filter(pl.col("method") == pl.when(lent).then(own).otherwise(pl.lit(kept))).with_columns(method=pl.lit("model")))
    return pl.concat(out)


def comparisons(sums: pl.DataFrame) -> pl.DataFrame:
    """``model`` against each simpler forecast, over all leads and in each band."""
    rows = []
    for (variable, group), part in sums.group_by("variable", "group", maintain_order=True):
        for than in ("climatology", "gefs_raw", "nbm", "nbm_carried", "stage_1"):
            for b, name in [(None, "all"), *enumerate(BAND_NAMES)]:
                found = compare(part if b is None else part.filter(pl.col("band") == b), "model", than)
                if found["weeks"] >= 8:
                    rows.append({"variable": variable, "group": group, "than": than, "lead": name, **found})
    return pl.DataFrame(rows).sort("variable", "group", maintain_order=True)


def fit_all(root: str | Path, config: TrainConfig, variables=learn.VARIABLES, share: float = 1.0, past_share: float = 0.5,
            log=print) -> learn.Pooled:
    """Train on every season and every station. This is the model a caller gets, after ``experiment`` has scored its
    twin on what the twin never saw."""
    table = pl.read_parquet(Path(root) / "stations.parquet")
    keep = usable(table)
    table = table.filter(pl.Series(keep))
    kinds = {"reforecast": list(range(2000, 2020)), "operational": list(range(2020, 2027))}
    runs, state = load_state(root, kinds, keep)
    end = int(runs.max()) + 1
    past = assign(load(root, "reforecast", kinds["reforecast"], keep, runs, 0, end, past_share, 1), 3)
    contrasts, longitude = load_contrasts(root, kinds["operational"]), table["longitude"].to_numpy()
    revised = drift.Drift.fit(*contrasts)
    recent = assign(settled(load(root, "operational", kinds["operational"], keep, runs, 0, end, share, 2), revised, contrasts, longitude), 4)
    near, late = split_late(recent.frame["init"], end, config.gap_days)
    recent, late = recent[near], late[near]
    everyone = np.arange(len(table))
    pooled, _ = learn.train(table, everyone, past, recent, state, load_tallies(root, list(store.YEARS), keep), late, config,
                            variables, log)
    pooled.drift = revised
    return pooled


def fit_direction(root: str | Path, config: TrainConfig, share: float = 1.0, past_share: float = 0.5, log=print) -> direction.Compass:
    """``fit_all`` for wind direction."""
    table = pl.read_parquet(Path(root) / "stations.parquet")
    keep = usable(table)
    table = table.filter(pl.Series(keep))
    kinds = {"reforecast": list(range(2000, 2020)), "operational": list(range(2020, 2027))}
    runs, state = load_state(root, kinds, keep, "direction_state")
    end = int(runs.max()) + 1
    contrasts, longitude = load_contrasts(root, kinds["operational"]), table["longitude"].to_numpy()
    past = direction.name_outcome(assign(load(root, "reforecast", kinds["reforecast"], keep, runs, 0, end, past_share, 1, True), 3))
    recent = load(root, "operational", kinds["operational"], keep, runs, 0, end, share, 2, True)
    recent = direction.read_by_mode(assign(settled(recent, drift.Drift.fit(*contrasts), contrasts, longitude), 4))
    near, late = split_late(recent.frame["init"], end, config.gap_days)
    recent, late = recent[near], late[near]
    fitted, _ = direction.train(learn.Ground.of(table, load_bend(root)), np.arange(len(table)), past, recent, state,
                                load_tallies(root, list(store.YEARS), keep, "_direction"), late, config, log)
    return fitted


def add_local(root: str | Path, pooled: learn.Pooled, config: TrainConfig, share: float = 0.5, log=print) -> None:
    """Fit the local layer on every season and place, and attach it with the lessons it came from."""
    held = Apart.of(root, pooled, config, 2026, 0.0)
    pooled.local, lessons = held.fit(int(held.runs.max()) + 1, share, log)
    pooled.taught = tune.Taught(held.sites, held.trait, held.network.astype(str), lessons)


def add_local_direction(root: str | Path, fitted: direction.Compass, config: TrainConfig, share: float = 0.5, log=print) -> None:
    """``add_local`` for wind direction."""
    held = Vaned.of(root, fitted, config, 2026, 0.0, 2**31 - 1)
    fitted.apart = held.fit(int(held.runs.max()) + 1, share, log)


def places(sums: pl.DataFrame) -> pl.DataFrame:
    """The local layer against the airport model at stations of each kind, from the sums of ``local_experiment``.

    ``difference`` compares what a caller gets with and without the layer. A station's reading holds its instrument as
    well as its place, so ``beyond_network`` compares them again with the average of the station's network known to both.
    """
    rows = []
    for (variable, group, kind), part in sums.group_by("variable", "group", "kind", maintain_order=True):
        found, beyond = compare(part, "bare", "pooled"), compare(part, "local", "habit")
        if found["weeks"] < 8:
            continue
        of = {m: held for m, *held in part.group_by("method").agg(
            pl.col("score").sum() / pl.col("n").sum(), pl.col("inside").sum() / pl.col("n").sum()).rows()}
        rows.append({"variable": variable, "group": group, "kind": kind, "stations": part["place"].n_unique(),
                     "without": of["pooled"][0], "with_layer": of["bare"][0], **found,
                     **{f"beyond_network{end}": beyond[k] for end, k in (("", "difference"), ("_low", "low"), ("_high", "high"))},
                     "inside": of["bare"][1]})
    return pl.DataFrame(rows).sort("variable", "group", maintain_order=True) if rows else pl.DataFrame()


def past_errors(sums: pl.DataFrame) -> pl.DataFrame:
    """How far corrected past weather is from the readings at stations of each kind, from the sums of ``learn_past``.

    ``miss`` is the mean absolute error: degrees Fahrenheit, mph, or degrees of direction where the wind blew at 10 mph or
    more. ``analysis_miss`` is the same for the analysis as published, and ``difference`` what the corrections changed.
    ``open`` rows describe the wind over open ground, which only airports measure, and their gusts.
    """
    windy = sums.filter((pl.col("variable") != "vector") | pl.col("windy"))
    found = windy.select("base", "variable", "group", "kind").unique(maintain_order=True).rows()
    asks = [(b, v, "place", g, k) for b, v, g, k in found if v != "gust"]
    asks += [(b, v, "airports", g, k) for b, v, g, k in found if v != "t" and k == "airport"]
    rows = []
    for base, variable, method, group, kind in asks:
        part = windy.filter(pl.col("base") == base, pl.col("variable") == variable, pl.col("group") == group, pl.col("kind") == kind)
        of = dict(part.group_by("method").agg(pl.col("score").sum() / pl.col("n").sum()).rows())
        if method in of:
            rows.append({"variable": ("open_" if method == "airports" else "") + {"vector": "direction"}.get(variable, variable),
                         "source": base, "group": group, "kind": kind, "stations": part["place"].n_unique(), "miss": of[method],
                         "analysis_miss": of["analysis"], **compare(part, method, "analysis")})
    return pl.DataFrame(rows).sort("variable", "group", "kind", "source")


def choose_local(sums: pl.DataFrame) -> tuple[str, ...]:
    """The variables whose local layer beat the airport model at places away from airports that it never saw. A network has
    no habit of direction, so there the layer is compared as a caller gets it."""
    away = sums.filter(pl.col("kind") != "airport", pl.col("group") == "unseen")
    ways = {**dict.fromkeys(local.VARIABLES, ("local", "habit")), "direction": ("bare", "pooled")}
    return tuple(v for v, way in ways.items() if compare(away.filter(pl.col("variable") == v), *way)["high"] < 0)
