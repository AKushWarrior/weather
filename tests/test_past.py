import numpy as np

from weather import local, mesonet, past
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
    out = past.carry_hours(left, kernel, sites, to, nearest=30)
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
    few = past.carry_hours(left, kernel, sites, _country(4, 1), nearest=8)
    assert np.abs(few - past.carry_hours(left, kernel, sites, _country(4, 1), nearest=25)).mean() < 0.1


def test_an_hour_does_not_depend_on_what_else_is_asked_for():
    """Neither on the other hours, nor on airports beyond the ones that reported nearest to the point."""
    sites, to = _country(120), _country(3, 1)
    kernel = Kriging(sites, 0, 200.0, 500.0, 0.2, np.zeros(120), np.zeros((120, 1)), np.ones(1))
    rng = np.random.default_rng(8)
    left = np.where(rng.random((40, 120)) < 0.4, rng.normal(0, 1, (40, 120)), np.nan)
    out = past.carry_hours(left, kernel, sites, to)
    np.testing.assert_allclose(past.carry_hours(left[7:8], kernel, sites, to)[0], out[7], atol=1e-5)
    for j in range(3):
        cross = Kriging._shared(to[np.array([j])], sites, 200.0, 500.0)[0]
        heard = np.flatnonzero(np.isfinite(left[7]))
        nearest = np.sort(heard[np.argsort(-cross[heard])][: past.NEAREST])
        alone = past.carry_hours(left[7:8, nearest], kernel, sites[nearest], to[np.array([j])])
        np.testing.assert_allclose(alone[0, 0], out[7, j], atol=1e-5)


def test_what_airports_usually_differ_by_is_learned_and_taken_out():
    rng, hours, n = np.random.default_rng(4), 450_000 + 35 * np.arange(400), 60
    sites = _country(n, 5)
    wind = rng.gamma(4, 2.5, (400, n)).astype(np.float32)
    turned = rng.uniform(-np.pi, np.pi, (400, n))
    vector = np.stack([np.sin(turned), np.cos(turned)]) * wind
    guess = {"t": rng.normal(60, 15, (400, n)), "wind": wind * 0.7, "vector": vector, "gust": wind * 2}
    seen = {"t": guess["t"] + 3 + rng.normal(0, 0.5, (400, n)), "wind": wind + rng.normal(0, 0.3, (400, n)),
            "vector": vector + np.stack([vector[1], -vector[0]]) * 0.3 + rng.normal(0, 0.5, (2, 400, n)),
            "gust": wind * 1.4 + rng.normal(0, 0.3, (400, n))}
    open_ = np.arange(50)
    taught = [{k: v[..., :50] for k, v in held.items()} for held in (guess, seen)]
    fitted = past.Airports.fit(sites[open_], *taught, hours)
    assert set(fitted.nearest(sites[np.array([55])], past.VARIABLES, 5)) <= set(range(50))
    to = np.arange(50, n)
    for v, most in (("t", 0.7), ("wind", 0.6), ("vector", 0.7), ("gust", 0.6)):
        given = guess[v][..., :50], guess["wind"][:, :50], seen[v][..., :50]
        out = fitted.at(v, sites[to], guess[v][..., to], guess["wind"][:, to], hours, open_, *given)
        assert np.abs(out - seen[v][..., to]).mean() < most * 1.3
        assert abs((out - seen[v][..., to]).mean()) < 0.2
        # A point at an airport gets the airport's reading, and an airport read as if absent does not.
        there = fitted.at(v, sites[:3], guess[v][..., :3], guess["wind"][:, :3], hours, open_, *given, same=np.arange(3))
        np.testing.assert_allclose(there, seen[v][..., :3], atol=0.02)
        absent = fitted.as_if_absent(v, sites[open_], *given, hours)
        assert 0.05 < np.nanmean(np.abs(absent - seen[v][..., :50])) < most * 1.5


def test_an_airport_without_reports_of_wind_does_not_spoil_the_rest():
    """Its temperature can be corrected and its wind cannot, and a difference in temperature depends on the wind."""
    rng, hours, n = np.random.default_rng(6), 450_000 + 35 * np.arange(200), 40
    sites, network = _country(n, 7), np.array([local.AT_AIRPORTS] * 20 + [min(mesonet.SITED)] * 20, dtype=object)
    wind = rng.gamma(4, 2.5, (200, n)).astype(np.float32)
    turned = rng.uniform(-np.pi, np.pi, (200, n))
    vector = np.stack([np.sin(turned), np.cos(turned)]) * wind
    said = {"t": rng.normal(60, 15, (200, n)), "wind": np.where(np.arange(n) == 0, np.nan, wind)}
    seen = {"t": said["t"] + 2 * (np.arange(n) >= 20) + rng.normal(0, 1, (200, n)), "wind": wind + rng.normal(0, 1, (200, n)),
            "vector": vector + rng.normal(0, 1, (2, 200, n))}
    trait = rng.normal(0, 1, (n, 3))
    fitted = past.Past.fit(None, sites, trait, network, np.arange(n), said, vector, seen, hours)
    held = fitted.local["t"].surface.at(_country(5, 8), trait[:5])
    assert np.isfinite(held).all()
    assert abs(held[:, 0].mean() - 2) < 0.7
