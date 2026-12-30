import numpy as np
import pytest

from weather import local, tune
from weather.place import Sites


@pytest.fixture(scope="module")
def world():
    """600 places in 30 clusters. Half the country's clusters are of one kind of ground, 2 degrees warmer."""
    rng = np.random.default_rng(0)
    n, clusters = 600, 30
    block = rng.integers(0, clusters, n)
    middle = np.stack([rng.uniform(34, 44, clusters), rng.uniform(-104, -88, clusters)], axis=1)[block]
    latitude, longitude = (middle + rng.normal(0, 0.3, (n, 2))).T
    flat = np.zeros(n)
    sites = Sites(latitude, longitude, flat + 300, flat, flat + 20, flat)
    trait = rng.normal(size=(n, 3))
    network = rng.choice(np.array(["airport", "RAWS", "HADS"]), n)
    noise = np.full((n, local.BASIS), 0.05)
    value = rng.normal(size=noise.shape) * np.sqrt(noise)
    value[:, 0] += trait[:, 0] + np.where(network == "RAWS", 0.5, 0) + 2.0 * warm(latitude, longitude)
    lessons = local.Lessons(np.arange(n), value, noise, np.eye(local.BASIS))
    layer = local.Local("t", lessons.surface(np.arange(n), sites, trait, network), 1.0)
    points = Sites(*(rng.uniform(low, high, 40) for low, high in ((35, 43), (-103, -89))), *(np.full(40, v) for v in (300.0, 0.0, 20.0, 0.0)))
    return {"t": layer}, tune.Taught(sites, trait, network, block, {"t": lessons}), points, np.zeros((40, 3))


def warm(latitude, longitude):
    return ((np.floor(latitude * 2) + np.floor(longitude * 2)) % 2).astype(float)


def test_a_feature_given_as_a_function_is_learned_without_readings(world):
    layers, taught, points, trait = world
    made = tune.tune(layers, taught, points, trait, lambda a, b: {"soil": np.where(warm(a, b) > 0, "clay", "sand")})
    effect = {row["level"]: row["effect"] for row in made.effects.to_dicts()}
    assert 1.5 < effect["clay"] - effect["sand"] < 2.3
    truth = 2.0 * warm(points.latitude, points.longitude)
    plain = tune.tune(layers, taught, points, trait).coefficients["t"][:, 0]
    assert np.abs(made.coefficients["t"][:, 0] - truth).mean() < 0.6 * np.abs(plain - truth).mean()


def test_a_feature_that_says_nothing_gets_no_weight(world):
    layers, taught, points, trait = world
    rng = np.random.default_rng(3)
    made = tune.tune(layers, taught, points, trait, lambda a, b: {"noise": rng.normal(size=len(a)), "coin": rng.integers(0, 2, len(a)) > 0})
    assert made.effects.is_empty()
    assert any("zero weight" in note for note in made.notes)


def test_a_table_is_lent_to_the_places_near_each_location(world):
    layers, taught, _, _ = world
    # The locations are at training places, so there are places near enough to learn from.
    at = np.arange(0, 600, 3)
    points = taught.sites[at]
    kind = np.where(warm(points.latitude, points.longitude) > 0, "clay", "sand")
    made = tune.tune(layers, taught, points, taught.trait[at], {"soil": kind})
    effect = {row["level"]: row["effect"] for row in made.effects.to_dicts()}
    assert effect["clay"] - effect["sand"] > 1
    few = tune.tune(layers, taught, points[np.arange(2)], taught.trait[at[:2]], {"soil": ["clay", "sand"]})
    assert any("fewer than the 30" in note for note in few.notes)
