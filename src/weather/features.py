"""Traits a caller gives for their own points, of any mix of types, as the columns of a regression.

A number is measured in deviations from its mean. Text, booleans, and categories become one column for each level, and
none is dropped, because the ridge that weighs them also settles how they share the intercept. A level's effect is then
a pull away from the average point, and a level that was never seen has none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

#: A column of text with more levels than this for each point it describes is an identifier, and can't be learned from.
_MOST_LEVELS = 0.5
_LEVEL_TYPES = (pl.String, pl.Boolean, pl.Categorical, pl.Enum)


def table(features) -> pl.DataFrame:
    """Rows of traits, however they were given: a data frame, a dict of columns, an array, or a list of rows."""
    if isinstance(features, pl.DataFrame):
        held = features
    elif isinstance(features, pl.Series):
        held = features.to_frame(features.name or "feature_0")
    elif hasattr(features, "columns") and hasattr(features, "iloc"):  # pandas, which this package does not need
        held = _columns({str(name): features[name].tolist() for name in features.columns})
    elif isinstance(features, dict):
        held = _columns({str(name): list(values) for name, values in features.items()})
    else:
        rows = features.tolist() if isinstance(features, np.ndarray) else list(features)
        # NumPy turns a row of text and numbers into text, so a column of such an array is a number wherever it can be.
        as_text = isinstance(features, np.ndarray) and features.dtype.kind in "US"
        if rows and isinstance(rows[0], dict):
            names = list(dict.fromkeys(name for row in rows for name in row))
            held = _columns({str(name): [row.get(name) for row in rows] for name in names})
        else:
            rows = [list(row) if isinstance(row, (list, tuple, np.ndarray)) else [row] for row in rows]
            if len({len(row) for row in rows}) > 1:
                raise ValueError("the rows of features differ in length")
            held = _columns({f"feature_{i}": list(column) for i, column in enumerate(zip(*rows))})
            if as_text:
                held = held.select(_number_if_it_can(held[name]) for name in held.columns)
    out = []
    for name in held.columns:
        column = held[name]
        if column.dtype.is_numeric() or column.dtype == pl.Null:
            column = column.cast(pl.Float64)
            out.append(column.set(~column.is_finite().fill_null(False), None))
        elif column.dtype in _LEVEL_TYPES:
            out.append(column.cast(pl.String))
        else:
            raise TypeError(f"the feature {name!r} holds {column.dtype}. A feature can hold numbers, text, or booleans.")
    return pl.DataFrame(out)


def _number_if_it_can(column: pl.Series) -> pl.Series:
    empty = column.is_in(["", "nan", "None"])
    made = column.set(empty, None).cast(pl.Float64, strict=False)
    return made if (made.is_not_null() | empty).all() else column.set(empty, None)


def _columns(held: dict[str, list]) -> pl.DataFrame:
    """A column of mixed types is read as text, except that whole and fractional numbers go together."""
    made = {}
    for name, values in held.items():
        values = [v.item() if isinstance(v, np.generic) else v for v in values]
        values = [None if v is None or isinstance(v, float) and math.isnan(v) else v for v in values]
        there = {type(v) for v in values if v is not None}
        if there <= {int, float}:
            made[name] = pl.Series(name, values, dtype=pl.Float64)
        elif there == {bool}:
            made[name] = pl.Series(name, values, dtype=pl.Boolean)
        elif there <= {bool, str, int, float}:
            made[name] = pl.Series(name, [None if v is None else str(v) for v in values], dtype=pl.String)
        else:
            other = next(t for t in there if t not in (bool, str, int, float))
            raise TypeError(f"the feature {name!r} holds {other.__name__}. A feature can hold numbers, text, or booleans.")
    if len({len(v) for v in made.values()}) > 1:
        raise ValueError("the columns of features differ in length")
    return pl.DataFrame(made)


@dataclass(frozen=True)
class Encoder:
    """The columns that a table of traits becomes, settled once so that other points get the same ones."""

    #: The mean and deviation of each numeric feature.
    numbers: dict[str, tuple[float, float]]
    #: The levels of each of the others.
    levels: dict[str, tuple[str, ...]]
    #: Features that hold nothing to learn from, with the reason.
    dropped: dict[str, str]

    @classmethod
    def of(cls, held: pl.DataFrame) -> Encoder:
        numbers, levels, dropped = {}, {}, {}
        for name in held.columns:
            column = held[name].drop_nulls()
            if column.n_unique() < 2 and column.len() == held.height:
                dropped[name] = "it is the same at every location"
            elif column.is_empty():
                dropped[name] = "it is missing everywhere"
            elif column.dtype == pl.String:
                found = column.unique().sort().to_list()
                if len(found) > max(_MOST_LEVELS * held.height, 2):
                    dropped[name] = f"its {len(found)} levels are nearly one for each of the {held.height} locations"
                else:
                    levels[name] = tuple(found)
            else:
                numbers[name] = (float(column.mean()), max(float(column.std() or 0.0), 1e-9))
        return cls(numbers, levels, dropped)

    @property
    def names(self) -> list[tuple[str, str]]:
        """The feature and the level of each column. A number has no level."""
        return [(name, "") for name in self.numbers] + [(name, level) for name, held in self.levels.items() for level in held]

    def matrix(self, held: pl.DataFrame) -> np.ndarray:
        """``(points, columns)``. A missing number counts as average, and a missing level as none of them."""
        out = np.zeros((held.height, len(self.names)))
        for k, (name, level) in enumerate(self.names):
            if name in self.numbers:
                mean, spread = self.numbers[name]
                out[:, k] = np.clip((held[name].fill_null(mean).to_numpy() - mean) / spread, -4, 4)
            else:
                out[:, k] = (held[name] == level).fill_null(False).to_numpy()
        return out
