import numpy as np
import polars as pl
import pytest

from weather import features


def test_every_way_to_give_a_table_reads_the_same():
    rows = [["turf", 3, True], ["grass", 5.0, False], ["turf", None, True], ["grass", 9, False]]
    by_rows = features.table(rows)
    names = by_rows.columns
    columns = dict(zip(names, map(list, zip(*rows))))
    for given in (np.array(rows, dtype=object), columns, [dict(zip(names, r)) for r in rows], pl.DataFrame(columns, strict=False)):
        assert features.table(given).equals(by_rows)
    assert by_rows.dtypes == [pl.String, pl.Float64, pl.String]


def test_a_plain_array_of_numbers_and_one_column():
    held = features.table(np.array([1.0, np.nan, 3.0]))
    assert held["feature_0"].to_list() == [1.0, None, 3.0]
    # NumPy made text of the numbers here.
    assert features.table(np.array([["turf", 3], ["grass", 5]])).dtypes == [pl.String, pl.Float64]


def test_columns_and_levels():
    held = features.table({"height": [2, 4, 6, None], "ground": ["grass", "sand", None, "grass"], "same": ["a"] * 4})
    made = features.Encoder.of(held)
    assert made.names == [("height", ""), ("ground", "grass"), ("ground", "sand")]
    assert list(made.dropped) == ["same"]
    np.testing.assert_allclose(made.matrix(held), [[-1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    # A level that was not there before has no column, so it changes nothing.
    np.testing.assert_allclose(made.matrix(features.table({"height": [4], "ground": ["ice"], "same": ["b"]})), [[0, 0, 0]])


def test_an_identifier_is_dropped_and_other_types_are_refused():
    made = features.Encoder.of(features.table({"name": ["a", "b", "c", "d", "e"], "x": [1, 2, 3, 4, 5]}))
    assert "nearly one for each" in made.dropped["name"] and made.names == [("x", "")]
    with pytest.raises(TypeError, match="can hold numbers, text, or booleans"):
        features.table({"when": [[1], [2]]})
    with pytest.raises(ValueError, match="differ in length"):
        features.table([[1, 2], [3]])
