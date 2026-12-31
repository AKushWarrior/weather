"""The part of a model that every location shares: where it comes from, and training it.

Nothing in it depends on the caller's locations. It is trained once for a store and a set of settings, kept, and read
back after that. The fit with the default settings is published, so most callers never train it themselves.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from . import files, learn, live, near, net, past, urma, validate
from .cases import BAND_NAMES, hours_since, read_bulletins, read_vanes
from .config import TrainConfig
from .place import Sites
from .report import KINDS, NAMES, Report

#: The release that holds the fit with the default settings, and the thinned training store.
RELEASE = "https://github.com/AKushWarrior/weather/releases/download/store-2"
FITTED = "pooled-1.npz"
#: ``urma.relief`` and ``urma.solve_bend``, packed.
RELIEF = "atlas-1.npz"
PAST_WEATHER = "history-2.npz"
#: The test years on which stages are chosen, and the two that were read once, after every choice was made. Each is forecast by
#: a model trained on the years before it. A test year, which the code calls a season, runs from July through June.
DEVELOPMENT, FINAL = (2021, 2022, 2023), (2024, 2025)
#: The first season that each model for historical forecasts serves. It serves until the next one starts, and was taught only on
#: the seasons before its own. The exception is the first, because the reforecast starts with its season.
PAST = (*validate.EDITIONS, *DEVELOPMENT, *FINAL)
#: Those that have a fit of what HRRR adds, which takes a season of forecasts to learn.
NEAR_FROM = (*DEVELOPMENT[1:], *FINAL)


def key_of(config: TrainConfig) -> str:
    """A name for a fit. Where the store is, and how many threads fit it, change nothing about the result."""
    held = {k: v for k, v in dataclasses.asdict(config).items() if k not in ("store", "threads")}
    return hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()[:12]


def pooled_model(config: TrainConfig) -> tuple[learn.Pooled, Report]:
    """The pooled model for ``config`` and its scores: read back if it has been trained, and trained if not."""
    folder = Path(config.store) / "models" if config.store else net.cache_dir()
    path = folder / f"pooled-{key_of(config)}.npz"
    if path.exists():
        return files.load(path)
    if config.store is None:
        if key_of(config) != key_of(TrainConfig()):
            raise ValueError("only the default settings have a published fit. To train with others, give config.store a "
                             "folder that holds the training store. jobs/extract.py and jobs/train.py build one.")
        _fetch(FITTED, path)
        return files.load(path)
    made = train(config)
    files.save(path, made)
    return made


def serving(until: int, issue: datetime) -> int | None:
    """The name of the model for a forecast issued at ``issue``, which is the first season it serves or
    ``validate.BEFORE``, or None for the newest model, which has learned nothing from ``until`` on."""
    if hours_since(issue) >= until:
        return None
    if live.is_older(issue):
        return validate.BEFORE
    return max(s for s in PAST if validate.season_start(s) <= hours_since(issue))


def past_name(first: int) -> str:
    """The file of the model for historical forecasts named ``first``, as in ``serving``. The number at the end goes up with each
    new fit, so that a file kept from an earlier release isn't taken for it."""
    return f"past-{first}-{2 if first in (*DEVELOPMENT, *FINAL) else 1}.npz"


def past_model(config: TrainConfig, first: int) -> learn.Pooled:
    """The model for historical forecasts named ``first``, as in ``serving``."""
    name = past_name(first)
    if config.store is not None:
        return files.load(Path(config.store) / "models" / name)
    if key_of(config) != key_of(TrainConfig()):
        raise ValueError("only the default settings have published models for historical forecasts.")
    path = net.cache_dir() / name
    if not path.exists():
        _fetch(name, path)
    return files.load(path)


def past_weather(config: TrainConfig) -> dict[str, past.Past]:
    """The corrections of past weather, by analysis."""
    path = (Path(config.store) / "models" if config.store else net.cache_dir()) / PAST_WEATHER
    if not path.exists():
        if config.store is not None:
            raise FileNotFoundError(f"{path} is missing. jobs/train.py::release writes it.")
        _fetch(PAST_WEATHER, path)
    return _read(path)


def near_name(first: int | None) -> str:
    """The file with what HRRR adds to the model that ``serving`` names ``first``."""
    return f"near-{'newest' if first is None else first}-1.npz"


def hrrr_stage(config: TrainConfig, first: int | None) -> near.Near | None:
    """What HRRR adds to the first two days of the model named ``first``, as in ``serving``. There is none for one that serves
    issue times before July 2022, nor in a store without the file, and those forecasts do without HRRR."""
    if first is not None and first not in NEAR_FROM:
        return None
    path = (Path(config.store) / "models" if config.store else net.cache_dir()) / near_name(first)
    if not path.exists():
        if config.store is not None or key_of(config) != key_of(TrainConfig()):
            return None
        _fetch(path.name, path)
    return _read(path)


@lru_cache(maxsize=4)
def _read(path: Path):
    return files.load(path)


def _fetch(name: str, path: Path) -> None:
    body = net.get(f"{RELEASE}/{name}")
    scratch = path.with_suffix(f".{os.getpid()}.part")
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch.write_bytes(body)
    scratch.replace(path)


def _maps() -> Path:
    """The published maps of what URMA shows of the ground, fetched once."""
    path = net.cache_dir() / RELIEF
    if not path.exists():
        _fetch(RELIEF, path)
    return path


def atlas(config: TrainConfig, sites: Sites) -> np.ndarray:
    """How URMA's usual hour and season stand out at each point from the country around it."""
    if config.store is not None:
        with np.load(Path(config.store) / "atlas.npz") as held:
            return urma.stands_out({k: held[k] for k in urma.VARIABLES}, sites.latitude, sites.longitude)
    with np.load(_maps()) as held:
        return urma.GRID.at(urma.unpack(held["relief"]), sites.latitude, sites.longitude).T


def bend(config: TrainConfig, sites: Sites) -> np.ndarray:
    """What the ground at each point does to the wind over the country around it (``urma.bend_at``)."""
    if config.store is not None:
        return urma.bend_at(validate.load_bend(config.store), sites.latitude, sites.longitude)
    with np.load(_maps()) as held:
        return urma.bend_at(urma.unpack_bend(held["bend"]), sites.latitude, sites.longitude)


def train(config: TrainConfig, log=print) -> tuple[learn.Pooled, Report]:
    """Choose the stages on the development seasons, score that choice on the final ones, and fit again on everything."""
    root = Path(config.store)
    sums, away = {}, {}
    if config.validate:
        for which, seasons in (("development", DEVELOPMENT), ("final", FINAL)):
            for y in seasons:
                pooled, found = validate.experiment(root, config, (y, y), log=log)
                sums.setdefault(which, []).append(found)
                compass, found = validate.direction_experiment(root, config, (y, y), log=log)
                sums[which].append(found)
                if (root / "places.parquet").exists():
                    away.setdefault(which, []).append(validate.local_experiment(root, pooled, config, (y, y), log=log)[1])
                    away[which].append(validate.local_direction_experiment(root, compass, config, (y, y), log=log)[1])
    pooled = validate.fit_all(root, config, log=log)
    pooled.compass = validate.fit_direction(root, config, log=log)
    if (root / "places.parquet").exists():
        validate.add_local(root, pooled, config, log=log)
        validate.add_local_direction(root, pooled.compass, config, log=log)
    joined = lambda held: {which: pl.concat(parts, how="diagonal_relaxed") for which, parts in held.items()}
    pooled.until = validate.taught_until(root)
    return finish(pooled, joined(sums), joined(away), root)


def attach_carriers(pooled: learn.Pooled, root: Path) -> None:
    """What carries NBM from the stations with bulletins to other points, with the stations numbered as in the model."""
    pooled.bulletins = read_bulletins(root, pooled.table)
    if pooled.compass is not None:
        pooled.compass.vanes = read_vanes(root, pooled.table)


def finish(pooled: learn.Pooled, sums: dict[str, pl.DataFrame], away: dict[str, pl.DataFrame], root: Path,
           past_sums: pl.DataFrame | None = None) -> tuple[learn.Pooled, Report]:
    """Attach the stages and the scores to a fitted model. ``sums`` holds those of the development and final seasons, and
    ``away`` the same for the local layer. Every choice is made on the first and reported on the second. ``past_sums`` holds
    the sums of ``validate.learn_past``."""
    attach_carriers(pooled, root)
    if not sums:
        return pooled, Report(pl.DataFrame(), pl.DataFrame(), notes=["The model was not scored."])
    pooled.stage, pooled.nbm_bands = stage, bands = validate.choose(sums["development"])
    if pooled.compass is not None:
        pooled.compass.stage, pooled.compass.nbm_bands = stage["direction"], bands["direction"]
    final = validate.with_model(sums["final"], stage, bands)
    begin, end = datetime(FINAL[0], 7, 1), datetime(FINAL[-1] + 1, 6, 30)
    said = {v: name.replace("_", " ") for v, name in NAMES.items()}
    notes = [(f"Scored on forecasts from {begin:%B %Y} to {end:%B %Y}, each by a model trained on the years before. "
              f"Its stages were chosen on forecasts from July {DEVELOPMENT[0]} to June {DEVELOPMENT[-1] + 1}. 'unseen' stations "
              "were left out of training in whole clusters.")]
    for variable, kept in stage.items():
        if variable == "windy_direction":
            continue
        dropped = [s for s in ("stage_2", "stage_3", "stage_4") if s > kept]
        if dropped and variable not in ("wet", "rain"):
            notes.append(f"{said[variable]}: {', '.join(dropped)} did not improve the score and is not used.")
        if bands.get(variable):
            where = ", ".join(BAND_NAMES[b] for b in bands[variable])
            notes.append(f"{said[variable]}: calibrated NBM did at least as well at {where}, so forecasts there use it.")
    places = pl.DataFrame()
    if away:
        kept = validate.choose_local(away["development"])
        places = validate.places(away["final"])
        notes += [f"{said[v]}: the local layer did not improve the score away from airports and is not used."
                  for v in pooled.local if v not in kept]
        pooled.local = {v: layer for v, layer in pooled.local.items() if v in kept}
        if pooled.compass is not None and pooled.compass.apart is not None and "direction" not in kept:
            pooled.compass.apart = None
            notes.append(f"{said['direction']}: the local layer did not improve the score away from airports and is not used.")
    named = lambda table: table.with_columns(pl.col("variable").replace(NAMES)) if table.height else table
    if places.height:
        places = places.with_columns(pl.col("kind").replace(KINDS))
    past_errors = pl.DataFrame()
    if past_sums is not None:
        past_errors = named(validate.past_errors(past_sums).filter(pl.col("group") == "unseen")).select(
            "variable", "source", pl.col("kind").replace(KINDS), "stations", "miss", "analysis_miss")
    return pooled, Report(named(validate.summary(final)), named(validate.comparisons(final)), notes=notes, places=named(places),
                          past=past_errors)
