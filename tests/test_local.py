import numpy as np

from weather import local
from weather.learn import Batch
from weather.place import Sites


def _sites(rng, n):
    return Sites(rng.uniform(34, 44, n), rng.uniform(-104, -88, n), rng.uniform(100, 900, n), rng.normal(0, 30, n),
                 rng.uniform(0, 20, n), rng.normal(0, 60, n))


def _batch(rng, n, runs, each):
    """``each`` cases of every point, spread over ``runs`` runs, at all hours and in all seasons."""
    size = n * each
    run = rng.integers(0, runs, size)
    init = 438000 + run * 41
    return Batch({"init": init, "lead": rng.integers(7, 72, size), "speed": rng.gamma(4, 2, size)}, np.repeat(np.arange(n), each),
                 np.ones(size, dtype=np.int8), run)


def test_each_place_gets_its_own_difference_back():
    rng = np.random.default_rng(0)
    batch, longitude = _batch(rng, 6, 300, 900), np.full(6, -95.0)
    truth = rng.normal(size=(6, local.BASIS))
    x = local.basis(batch, longitude)
    left = (x * truth[batch.point]).sum(1) + rng.normal(size=len(batch))
    kept, value, noise = local.solve_each(batch, x, left, np.ones(len(batch)), 7)
    assert kept.tolist() == [0, 1, 2, 3, 4, 5]
    off = value - truth
    assert np.abs(off).max() < 0.35
    # The stated variance is about the size of the error, apart from the small pull toward zero.
    assert 0.3 < (off**2).mean() / noise.mean() < 5


def test_a_trait_and_a_network_habit_are_told_apart():
    rng = np.random.default_rng(1)
    n = 500
    sites, trait = _sites(rng, n), rng.normal(size=(n, 5))
    habit = {"airport": 0.0, "RAWS": 2.0, "AQS": -1.0, "HADS": 0.5}
    network = rng.choice(np.array(list(habit), dtype=object), n)
    # One network stands on its own kind of ground, as RAWS does on ridges.
    trait[network == "RAWS", 0] += 1.5
    adds = np.array([habit[name] for name in network])
    slope = np.array([1.5, 0, 0, -0.7, 0])
    noise = np.full((n, 2), 0.05)
    value = np.stack([trait @ slope + adds, -(trait @ slope) + adds], axis=1) + rng.normal(size=(n, 2)) * np.sqrt(0.05)
    made = local.Surface.fit(sites, trait, network, value, noise, most=300)
    to, there = _sites(rng, 200), rng.normal(size=(200, 5))
    said = made.at(to, there, airfield=True)
    np.testing.assert_allclose(said[:, 0], there @ slope, atol=0.5)
    np.testing.assert_allclose(said[:, 1], -(there @ slope), atol=0.5)
    # What the three networks share against the airports, half a unit, is the place's. The rest is habit.
    step = (made.at(to, there) - said)[0, 0]
    names = np.array(["RAWS", "AQS", "HADS", "airport", "one never seen"], dtype=object)
    habits = made.habits(names)[:, 0]
    np.testing.assert_allclose(step + habits[:3], [2.0, -1.0, 0.5], atol=0.3)
    assert abs(step - 0.5) < 0.4 and habits[3:].tolist() == [0, 0]


def test_a_well_measured_coefficient_is_not_smoothed_like_a_noisy_one():
    rng = np.random.default_rng(2)
    n = 300
    sites, trait = _sites(rng, n), rng.normal(size=(n, 2))
    network = rng.choice(np.array(["airport", "AQS"], dtype=object), n)
    noise = np.stack([np.full(n, 0.01), np.full(n, 4.0)], axis=1)
    value = np.stack([trait[:, 0] + (network == "AQS"), np.zeros(n)], axis=1) + rng.normal(size=(n, 2)) * np.sqrt(noise)
    made = local.Surface.fit(sites, trait, network, value, noise, most=200)
    step = made.at(sites, trait)[0, 0] - made.at(sites, trait, airfield=True)[0, 0]
    assert abs(step + made.habits(np.array(["AQS"], dtype=object))[0, 0] - 1) < 0.15
    assert np.abs(made.at(sites, trait)[:, 1]).max() < 1


def test_moving_a_forecast():
    where, scale = np.array([50.0, 50.0]), np.array([3.0, 3.0])
    moved, wide = local.shifted("t", where, scale, np.array([-4.0, 0.0]), 4.0)
    assert moved.tolist() == [46.0, 50.0] and wide.tolist() == [5.0, 5.0]
    moved, wide = local.shifted("wind", np.array([10.0, 10.0]), np.array([2.0, 2.0]), np.array([0.5, -3.0]), 0.0)
    assert moved.tolist() == [15.0, 2.5] and wide.tolist() == [3.0, 0.5]


def test_kinds():
    kind = local.kind_of(np.array(["RAWS", "APRSWXNET", "airport", "AQS", "MesoWest"], dtype=object))
    assert [local.KINDS[k] for k in kind] == ["sited", "loose", "airport", "monitor", "loose"]
