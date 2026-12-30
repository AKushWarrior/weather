"""Scoring on seasons and stations the model never saw, against every simpler forecast.

Cases are averaged by the week of the forecast run. Intervals come from resampling those weeks, because every station
in one week shares the same weather, and an interval that counted cases would be far too narrow.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from . import cases, climate, dist, learn
from .cases import BAND_NAMES, usable
from .config import TrainConfig
from .learn import AWAY, OWN, Batch, Network

SEASON_START = 7  # A season runs from July 1, which keeps each winter whole.
UNITS = {"t": "deg F", "wind": "mph", "wet": "nats"}
#: In order: each is one step richer than the one before it, except that NBM stands beside the ladder. ``nbm`` is the
#: station's own bulletin, corrected. ``nbm_carried`` is what a point without a bulletin gets from those around it.
METHODS = ("climatology", "gefs_raw", "nbm", "nbm_carried", "stage_1", "stage_2", "stage_3", "stage_4")


def season(hours: np.ndarray) -> np.ndarray:
    """The year in which the season of each time (hours since 1970) began."""
    stamps = np.asarray(hours).astype("datetime64[h]")
    year = stamps.astype("datetime64[Y]").astype(int) + 1970
    month = stamps.astype("datetime64[M]").astype(int) % 12 + 1
    return np.where(month >= SEASON_START, year, year - 1)


def season_start(year: int) -> int:
    return cases.hours_since(datetime(year, SEASON_START, 1))


def clusters(table: pl.DataFrame, share: float, seed: int) -> np.ndarray:
    """Which stations to leave out: whole clusters of neighbors, up to ``share`` of all stations. A station left out on
    its own would still have its weather in training, at the airport across town."""
    from scipy.cluster.vq import kmeans2

    latitude, longitude = table["latitude"].to_numpy(), table["longitude"].to_numpy()
    flat = np.stack([longitude * np.cos(np.radians(38.0)), latitude], axis=1)
    _, label = kmeans2(flat, 120, minit="++", seed=seed)
    out = np.zeros(len(table), dtype=bool)
    for k in np.random.default_rng(seed).permutation(120):
        if out.sum() >= share * len(table):
            break
        out |= label == k
    return out


def load(root: str | Path, kind: str, years: list[int], keep: np.ndarray, runs: np.ndarray, first: int, last: int,
         share: float = 1.0, seed: int = 0) -> Batch:
    """Cases whose run started in ``[first, last)``. ``keep`` marks the stations wanted, and ``runs`` is the sorted
    run times that ``Batch.run`` points into."""
    place = np.full(len(keep), -1, np.int32)
    place[keep] = np.arange(keep.sum())
    parts = []
    for year in years:
        path = Path(root) / "cases" / f"{kind}_{year}.parquet"
        if not path.exists():
            continue
        frame = pl.scan_parquet(path).filter(pl.col("init") >= first, pl.col("init") < last).collect()
        frame = frame.filter(pl.Series(place[frame["station"].to_numpy()] >= 0))
        if share < 1:
            frame = frame.filter(pl.Series(np.random.default_rng([seed, year]).random(frame.height) < share))
        parts.append(frame)
    frame = pl.concat(parts)
    point = place[frame["station"].to_numpy()]
    columns = {c: frame[c].to_numpy() for c in frame.columns if c != "station"}
    return Batch(columns, point, np.zeros(len(point), np.int8), np.searchsorted(runs, columns["init"]))


def load_state(root: str | Path, kinds: dict[str, list[int]], keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(runs, state)``: sorted run times and ``(runs, stations, cases.STATE)``."""
    times, out = [], []
    for kind, years in kinds.items():
        parts = []
        for year in years:
            path = Path(root) / "cases" / f"{kind}_{year}_state.npz"
            if path.exists():
                with np.load(path) as held:
                    parts.append((held["init"], held["gap"], held["error"]))
        init, gap, error = (np.concatenate([p[k] for p in parts]) for k in range(3))
        near, far = cases.recent_errors(init, error, 5.0), cases.recent_errors(init, error, 20.0)
        columns = [gap[:, 0], gap[:, 1], near[:, 0], far[:, 0], near[:, 1], far[:, 1]]
        times.append(init), out.append(np.stack(columns, axis=-1)[:, keep])
    times, out = np.concatenate(times), np.concatenate(out)
    order = np.argsort(times)
    return times[order], out[order].astype(np.float32)


def load_tallies(root: str | Path, years: list[int], keep: np.ndarray) -> dict[str, np.ndarray]:
    total: dict[str, np.ndarray] = {}
    for year in years:
        with np.load(Path(root) / "tally" / f"{year}.npz") as held:
            for name in climate.VARIABLES:
                total[name] = total.get(name, 0) + held[name][:, :, keep].astype(float)
    return total


def assign(batch: Batch, seed: int) -> Batch:
    """Read half the cases as if their station were absent from the network."""
    batch.mode = (np.random.default_rng(seed).random(len(batch)) < 0.5).astype(np.int8)
    return learn.read_by_mode(batch) if "far_t" in batch.frame else batch


def split_late(init: np.ndarray, end: int, gap_days: int) -> tuple[np.ndarray, np.ndarray]:
    """``(keep, late)``: the last season of training, on which the counts and strengths are chosen, and which cases to
    keep. The runs just before it are dropped, as they are before a test. A first season on its own gives its last
    third instead."""
    begins = season_start(int(season(np.array([end - 1]))[0]))
    if (init < begins).mean() < 0.3:
        begins = int(np.quantile(init, 2 / 3))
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
    for name, (where, scale) in held.items():
        middle = dist.QUANTILE[variable](0.5, where, scale)
        share = dist.CDF[variable](y, where, scale)
        out[name] = {"score": dist.CRPS[variable](y, where, scale)[0], "error": np.abs(y - middle),
                     "inside": ((share >= 0.1) & (share <= 0.9)).astype(float)}
    score, error, inside = (np.empty(len(y)) for _ in range(3))
    where, scale = held["stage_3"]
    for at in range(0, len(y), 200_000):
        cut = slice(at, at + 200_000)
        q = learn.quantiles(variable, where[cut], scale[cut], lead[cut], fitted.shape["trees"])
        low, middle, high = dist.at_levels(q, (0.1, 0.5, 0.9))
        score[cut] = dist.quantile_crps(y[cut], q)
        error[cut] = np.abs(y[cut] - middle)
        inside[cut] = (y[cut] >= low) & (y[cut] <= high)
    out["stage_4"] = {"score": score, "error": error, "inside": inside}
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
    if wide.height < 8:
        return {"difference": float("nan"), "low": float("nan"), "high": float("nan"), "weeks": wide.height}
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
    trained = lambda b: b[~hidden[b.point]]
    past, recent = assign(trained(past), 3), assign(trained(recent), 4)
    near, late = split_late(recent.frame["init"], cutoff, config.gap_days)
    recent, late = recent[near], late[near]
    tallies = load_tallies(root, list(range(2000, last)), keep)
    log(f"{len(past):,} reforecast and {len(recent):,} operational cases, {len(stations)} stations")
    pooled, network = learn.train(table, stations, past, recent, state, tallies, late, config, variables, log)
    checked = load(root, "operational", list(range(last, test[1] + 2)), keep, runs, begin, end, 1.0)
    checked.mode = np.where(hidden[checked.point], AWAY, OWN).astype(np.int8)
    checked = learn.read_by_mode(checked)
    group = np.where(hidden[checked.point], "unseen", "seen")
    sums = []
    for variable in variables:
        sums.append(tabulate(variable, checked, group, forecasts(pooled, variable, checked, network)))
        log(f"{variable}: scored {len(checked):,} cases")
    return pooled, pl.concat(sums)
