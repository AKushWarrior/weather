"""The part of a model that every location shares: where it comes from, and training it.

Nothing in it depends on the caller's locations. It is trained once for a store and a set of settings, kept, and read
back after that. The fit with the default settings is published, so most callers never train it themselves.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from . import files, learn, net, urma, validate
from .cases import BAND_NAMES, EPOCH, read_bulletins
from .config import TrainConfig
from .place import Sites
from .report import NAMES, Report

#: The release that holds the fit with the default settings, and the thinned training store.
RELEASE = "https://github.com/AKushWarrior/weather/releases/download/store-1"
FITTED = "pooled-1.npz"
#: ``urma.relief`` in half precision.
RELIEF = "atlas-1.npz"
#: The seasons read once, after every choice was made: July 2024 to December 2026.
FINAL = (2024, 2026)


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
        body = net.get(f"{RELEASE}/{FITTED}")
        scratch = path.with_suffix(f".{os.getpid()}.part")
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_bytes(body)
        scratch.replace(path)
        return files.load(path)
    made = train(config)
    files.save(path, made)
    return made


def atlas(config: TrainConfig, sites: Sites) -> np.ndarray:
    """How URMA's usual hour and season stand out at each point from the country around it."""
    if config.store is not None:
        with np.load(Path(config.store) / "atlas.npz") as held:
            return urma.stands_out({k: held[k] for k in urma.VARIABLES}, sites.latitude, sites.longitude)
    path = net.cache_dir() / RELIEF
    if not path.exists():
        body = net.get(f"{RELEASE}/{RELIEF}")
        scratch = path.with_suffix(f".{os.getpid()}.part")
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_bytes(body)
        scratch.replace(path)
    with np.load(path) as held:
        return urma.GRID.at(held["relief"].astype(np.float32), sites.latitude, sites.longitude).T


def train(config: TrainConfig, test: tuple[int, int] = FINAL, log=print) -> tuple[learn.Pooled, Report]:
    """Score a model on seasons and stations it never saw, choose its stages, and fit it again on everything."""
    root = Path(config.store)
    sums, stage, bands = None, {}, {}
    if config.validate:
        _, sums = validate.experiment(root, config, test, log=log)
        stage, bands = validate.choose(sums)
    pooled = validate.fit_all(root, config, log=log)
    return finish(pooled, sums, stage, bands, root, test)


def finish(pooled: learn.Pooled, sums: pl.DataFrame | None, stage: dict, bands: dict, root: Path,
           test: tuple[int, int]) -> tuple[learn.Pooled, Report]:
    """Attach the chosen stages and the scores to a fitted model."""
    pooled.bulletins = read_bulletins(root, pooled.table)
    if sums is None:
        return pooled, Report(pl.DataFrame(), pl.DataFrame(), pl.DataFrame(), ["The model was not scored."])
    pooled.stage, pooled.nbm_bands = stage, bands
    begin, end = datetime(test[0], 7, 1), EPOCH + timedelta(weeks=int(sums["week"].max()))
    notes = [(f"Scored on forecasts from {begin:%B %Y} to {end:%B %Y}, by a model trained on the seasons before. 'unseen' "
              "stations were left out of training in whole clusters.")]
    for variable, kept in stage.items():
        dropped = [s for s in ("stage_2", "stage_3", "stage_4") if s > kept]
        if dropped and variable != "wet":
            notes.append(f"{NAMES[variable]}: {', '.join(dropped)} did not improve the score and is not used.")
        if bands.get(variable):
            where = ", ".join(BAND_NAMES[b] for b in bands[variable])
            notes.append(f"{NAMES[variable]}: calibrated NBM did at least as well at {where}, so forecasts there use it.")
    return pooled, Report(validate.summary(sums), validate.comparisons(sums, stage), pl.DataFrame(), notes)
