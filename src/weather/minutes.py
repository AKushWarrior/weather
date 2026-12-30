"""The peak wind of every minute at about 850 airports, which shows what a gust was in an hour when none was reported.

An airport reports a gust only when the wind rises and falls by enough, in about 15 percent of hours. NOAA's one-minute file
has the peak in every minute, whether or not a gust was reported. ``fit`` learns from it what ``past.with_gusts`` puts in the
other hours, and ``score`` compares corrected gusts with it at airports left out of training. Neither is needed to forecast.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import cases, net, past, validate
from .config import TrainConfig
from .place import Sites

URL = "https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg1/access"
#: A routine report goes out about 6 minutes before the hour. Its gust is the peak of the 10 minutes before that.
_LAST = range(6, 16)
#: The winds of a line: direction, speed, direction of the peak, and speed of the peak, in knots.
_WINDS = slice(70, 90)
_KNOT = 1.15078


def peaks(icao: str, year: int, month: int, hours: list[int]) -> list[tuple[int, float]]:
    """The peak wind before each hour, in mph, that the airport would name if it reported every gust."""
    try:
        text = net.get(f"{URL}/{year}/{month:02d}/asos-1min-pg1-{icao}-{year}{month:02d}.dat").decode("latin1")
    except net.NotFound:
        return []
    wanted = {cases.EPOCH + timedelta(hours=h) - timedelta(minutes=back): h for h in hours for back in _LAST}
    held: dict[int, list[int]] = {}
    for line in text.splitlines():
        stamp, winds = line[13:29], line[_WINDS].split()
        if len(stamp) < 16 or not stamp.isdigit() or len(winds) != 4 or not all(w.isdigit() for w in winds):
            continue
        # A line has the local date and time, and then the time of day in UTC, which is later in the lower 48.
        local = datetime.strptime(stamp[:12], "%Y%m%d%H%M")
        ahead = (int(stamp[12:14]) * 60 + int(stamp[14:]) - local.hour * 60 - local.minute) % 1440
        hour = wanted.get(local + timedelta(minutes=ahead))
        if hour is not None and int(winds[1]) <= int(winds[3]) <= 120:
            held.setdefault(hour, []).append(int(winds[3]))
    return [(h, max(found) * _KNOT) for h, found in held.items() if len(found) >= 8]


def _pairs(root: Path, config: TrainConfig, base: str) -> tuple[pl.DataFrame, np.ndarray, dict, dict, Sites, np.ndarray]:
    """The true peaks by position in the hours and airports of the analysis, and those with their readings."""
    every = pl.read_parquet(root / "stations.parquet")
    keep = validate.usable(every)
    table = every.filter(pl.Series(keep))
    hours, guess = validate._hours_of(root, base, "analysis", np.inf, np.inf, 0, keep, True)
    seen = validate._seen_at(root, hours, keep, [])
    guess = {v: x[..., : len(table)] for v, x in guess.items()}
    true = (pl.read_parquet(root / "peaks.parquet")
            .join(table.select("icao").with_row_index("station"), on="icao")
            .join(pl.DataFrame({"hour": hours}, schema={"hour": pl.Int64}).with_row_index("row"), on="hour"))
    at = true["row"].to_numpy(), true["station"].to_numpy()
    good = np.isfinite(seen["wind"][at]) & np.isfinite(guess["gust"][at])
    return true.filter(pl.Series(good)), hours, guess, seen, Sites.of(table), validate.clusters(table, config.unseen, config.seed)


def fit(root: str | Path, config: TrainConfig, base: str) -> tuple[list[float], float, int]:
    """The coefficients of ``past.with_gusts`` for one analysis, learned at the airports not left out, their mean miss in mph
    at the ones left out, and the number of airports they come from."""
    true, _, guess, seen, _, hidden = _pairs(Path(root), config, base)
    at = true["row"].to_numpy(), true["station"].to_numpy()
    wind, gust = seen["wind"][at].astype(float), seen["gust"][at]
    none = gust <= wind
    rows = np.stack([np.ones(len(wind)), wind < 1, wind, guess["gust"][at]], axis=1)[none]
    above, away = true["peak"].to_numpy()[none] - wind[none], hidden[at[1]][none]
    found = np.linalg.lstsq(rows[~away], above[~away], rcond=None)[0]
    return found.tolist(), float(np.abs(rows[away] @ found - above[away]).mean()), len(np.unique(at[1][none][~away]))


def score(root: str | Path, config: TrainConfig, base: str, learned: past.Past, test: int) -> pl.DataFrame:
    """Gusts at the airports left out, against the true peaks, for the year from July of ``test``. ``learned`` is what
    ``validate.learn_past`` learned from the years before."""
    true, hours, guess, seen, sites, hidden = _pairs(Path(root), config, base)
    begin, end = (validate.season_start(y) for y in (test, test + 1))
    late, open_, away = np.flatnonzero((hours >= begin) & (hours < end)), np.flatnonzero(~hidden), np.flatnonzero(hidden)
    seen = past.with_gusts(base, seen, guess["gust"])
    speed, gust = guess["wind"][late], guess["gust"][late]
    made = {v: learned.airports.at(v, sites[away], guess[v][late][:, away], speed[:, away], hours[late], np.arange(len(open_)),
                                   guess[v][late][:, open_], speed[:, open_], seen[v][late][:, open_]) for v in ("wind", "gust")}
    row, spot = np.full(len(hours), -1), np.full(len(hidden), -1)
    row[late], spot[away] = np.arange(len(late)), np.arange(len(away))
    true = true.with_columns(row=row[true["row"].to_numpy()], spot=spot[true["station"].to_numpy()]).filter(pl.col("row") >= 0, pl.col("spot") >= 0)
    at = true["row"].to_numpy(), true["spot"].to_numpy()
    return true.select("icao", "hour", "peak").with_columns(
        published=gust[:, away][at], corrected=np.maximum(made["gust"], made["wind"])[at], wind=made["wind"][at],
        base=pl.lit(base), test=pl.lit(test))
