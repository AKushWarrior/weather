import numpy as np

from weather import past
from weather.place import Kriging, Sites


def _country(n, seed=0):
    rng = np.random.default_rng(seed)
    return Sites(rng.uniform(36, 40, n), rng.uniform(-100, -94, n), rng.uniform(200, 400, n), rng.normal(0, 10, n),
                 rng.uniform(1, 20, n), rng.normal(0, 20, n))


def test_hours_are_carried_by_the_stations_that_reported():
    """Against the kriging of ``place``, with the same kernel and no trend to speak of."""
    sites, to = _country(30), _country(4, 1)
    kernel = Kriging(sites, 0, 200.0, 500.0, 0.2, np.zeros(30), np.zeros((30, 1)), np.ones(1))
    left = np.random.default_rng(2).normal(0, 1, (3, 30))
    left[1, ::2] = np.nan
    out = past.carry_hours(left, kernel, sites, to)
    some = np.arange(1, 30, 2)
    near = sites[some]
    shared = 0.8 * Kriging._shared(near, near, 200.0, 500.0) + 0.2 * np.eye(len(some))
    by_hand = 0.8 * Kriging._shared(to, near, 200.0, 500.0) @ np.linalg.solve(shared, left[1, some])
    np.testing.assert_allclose(out[1], by_hand, atol=1e-4)


def test_a_point_at_a_station_gets_its_reading_and_a_hidden_station_does_not():
    sites = _country(25)
    kernel = Kriging(sites, 0, 300.0, 500.0, 0.3, np.zeros(25), np.zeros((25, 1)), np.ones(1))
    left = np.random.default_rng(3).normal(0, 1, (5, 25))
    np.testing.assert_allclose(past.carry_hours(left, kernel, sites, sites[:3], np.arange(3)), left[:, :3], atol=1e-3)
    alone = past.without_own(left, kernel, sites)
    rest = np.arange(1, 25)
    np.testing.assert_allclose(alone[:, 0], past.carry_hours(left[:, rest], kernel, sites[rest], sites[:1])[:, 0], atol=1e-3)


def test_what_airports_usually_differ_by_is_learned_and_taken_out():
    rng, hours, n = np.random.default_rng(4), 450_000 + 35 * np.arange(400), 60
    sites = _country(n, 5)
    wind = rng.gamma(4, 2.5, (400, n)).astype(np.float32)
    turned = rng.uniform(-np.pi, np.pi, (400, n))
    vector = np.stack([np.sin(turned), np.cos(turned)]) * wind
    guess = {"t": rng.normal(60, 15, (400, n)), "wind": wind * 0.7, "vector": vector}
    seen = {"t": guess["t"] + 3 + rng.normal(0, 0.5, (400, n)), "wind": wind + rng.normal(0, 0.3, (400, n)),
            "vector": vector + np.stack([vector[1], -vector[0]]) * 0.3 + rng.normal(0, 0.5, (2, 400, n))}
    fitted = past.Past.fit(sites[np.arange(50)], {k: v[..., :50] for k, v in guess.items()}, {k: v[..., :50] for k, v in seen.items()}, hours)
    to, near = np.arange(50, n), np.arange(50)
    for v, most in (("t", 0.7), ("wind", 0.6), ("vector", 0.7)):
        out = fitted.at(v, sites[to], guess[v][..., to], guess["wind"][:, to], hours, near, sites[near], guess[v][..., :50],
                        guess["wind"][:, :50], seen[v][..., :50])
        assert np.abs(out - seen[v][..., to]).mean() < most * 1.3
        assert abs((out - seen[v][..., to]).mean()) < 0.2
