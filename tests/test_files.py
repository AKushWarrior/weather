import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from weather import files
from weather.parent import Parent


def test_what_is_saved_comes_back(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 3))
    trees = lgb.train({"verbose": -1, "min_data_in_leaf": 20}, lgb.Dataset(x, x[:, 0]), 5)
    held = {
        "parent": Parent("t", {"one": np.arange(8.0)}, {"sd": np.ones(8)}), ("t", "blend"): (1, 2.5, None, "x"),
        "table": pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}), "trees": trees,
    }
    files.save(tmp_path / "held.npz", held)
    back = files.load(tmp_path / "held.npz")
    np.testing.assert_array_equal(back["parent"].location["one"], np.arange(8.0))
    assert back["t", "blend"] == (1, 2.5, None, "x")
    assert back["table"].equals(held["table"])
    np.testing.assert_array_equal(back["trees"].predict(x), trees.predict(x))


def test_an_unknown_class_is_refused(tmp_path):
    with pytest.raises(TypeError, match="can't save"):
        files.save(tmp_path / "held.npz", object())


def test_the_local_layer_comes_back_the_same(tmp_path):
    from weather import local
    from weather.place import Sites

    rng = np.random.default_rng(0)
    n = 120
    sites = Sites(*(rng.uniform(low, high, n) for low, high in ((34, 44), (-104, -88), (100, 900), (-30, 30), (0, 20), (-60, 60))))
    trait, value = rng.normal(size=(n, 3)), rng.normal(size=(n, local.BASIS))
    network = np.where(np.arange(n) % 2, "RAWS", "airport").astype(object)
    surface = local.Surface.fit(sites, trait, network, value, np.full_like(value, 0.1))
    files.save(tmp_path / "layer.npz", local.Local("t", surface, 1.5))
    back = files.load(tmp_path / "layer.npz")
    assert back.unknown == 1.5
    np.testing.assert_allclose(back.surface.at(sites, trait), surface.at(sites, trait))
    np.testing.assert_allclose(back.surface.habits(network), surface.habits(network))
