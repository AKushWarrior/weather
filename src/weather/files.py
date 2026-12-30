"""Saving fitted objects to one file, without pickle.

A pickle runs code when it is opened, so a model from someone else could not be opened safely, and a rename inside the
package would break every saved one. Here a file is a zip of plain arrays and one JSON tree that says how they fit
together. Only the classes named in ``_CLASSES`` can come out of it.
"""

from __future__ import annotations

import dataclasses
import io
import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

FORMAT = 1


def _classes() -> dict[str, type]:
    # Imported when needed, because these modules import this one.
    from . import (
        amount,
        cases,
        climate,
        config,
        direction,
        drift,
        hrrr,
        learn,
        local,
        model,
        near,
        onsite,
        parent,
        past,
        place,
        report,
        tune,
    )

    held = (amount.Amount, amount.Scatter, cases.Bulletins, cases.Vanes, climate.Climate, config.TrainConfig,
            direction.Compass, direction.Effects, direction.Family, direction.Needle, direction.Roses,
            direction.Setting, direction.Spread, drift.Drift, hrrr.Level, learn.Fitted, learn.Ground, learn.Messenger,
            learn.Offsets, learn.Pooled, learn.Shape, local.Lessons, local.Local, local.Shares, local.Surface, model.WeatherModel,
            near.Alone, near.Fall, near.Near, near.Step, near.Turn, onsite.Correction, parent.Parent,
            past.Airports, past.Past, place.Kriging, place.Sites, report.Report, tune.Taught)
    return {c.__name__: c for c in held}


def _pack(value, arrays: list[np.ndarray]):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        arrays.append(value)
        return {"kind": "array", "at": len(arrays) - 1}
    if isinstance(value, datetime):
        return {"kind": "time", "is": value.isoformat()}
    if isinstance(value, (list, tuple)):
        return {"kind": type(value).__name__, "of": [_pack(v, arrays) for v in value]}
    if isinstance(value, dict):
        return {"kind": "dict", "of": [[_pack(k, arrays), _pack(v, arrays)] for k, v in value.items()]}
    if isinstance(value, pl.DataFrame):
        body = io.BytesIO()
        value.write_parquet(body)
        return {"kind": "table", "of": _pack(np.frombuffer(body.getvalue(), np.uint8), arrays)}
    if isinstance(value, lgb.Booster):
        text = value.model_to_string(num_iteration=value.num_trees()).encode()
        return {"kind": "trees", "of": _pack(np.frombuffer(text, np.uint8), arrays)}
    if dataclasses.is_dataclass(value) and type(value).__name__ in _classes():
        fields = {f.name: _pack(getattr(value, f.name), arrays) for f in dataclasses.fields(value)}
        return {"kind": "object", "class": type(value).__name__, "of": fields}
    raise TypeError(f"can't save a {type(value).__name__}")


def _unpack(tree, arrays):
    if not isinstance(tree, dict):
        return tree
    kind = tree["kind"]
    if kind == "array":
        return arrays[f"a{tree['at']}"]
    if kind == "time":
        return datetime.fromisoformat(tree["is"])
    if kind in ("list", "tuple"):
        return (list if kind == "list" else tuple)(_unpack(v, arrays) for v in tree["of"])
    if kind == "dict":
        return {_unpack(k, arrays): _unpack(v, arrays) for k, v in tree["of"]}
    if kind == "table":
        return pl.read_parquet(io.BytesIO(_unpack(tree["of"], arrays).tobytes()))
    if kind == "trees":
        return lgb.Booster(model_str=_unpack(tree["of"], arrays).tobytes().decode())
    return _classes()[tree["class"]](**{k: _unpack(v, arrays) for k, v in tree["of"].items()})


def save(path: str | Path, value) -> None:
    arrays: list[np.ndarray] = []
    tree = json.dumps({"format": FORMAT, "of": _pack(value, arrays)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the target and moved, so that a reader never meets half a file.
    scratch = path.with_name(path.name + ".part")
    with open(scratch, "wb") as out:
        np.savez_compressed(out, tree=np.frombuffer(tree.encode(), np.uint8), **{f"a{i}": a for i, a in enumerate(arrays)})
    scratch.replace(path)


def load(path: str | Path):
    with np.load(path, allow_pickle=False) as arrays:
        tree = json.loads(arrays["tree"].tobytes())
        if tree["format"] != FORMAT:
            raise ValueError(f"{path} is in format {tree['format']}, and this version of weather reads format {FORMAT}")
        return _unpack(tree["of"], arrays)
