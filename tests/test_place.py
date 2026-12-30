import numpy as np

from weather.place import Kriging, Sites


def _field(n: int = 300, reach: float = 200.0, own: float = 0.2, noise: float = 0.0, seed: int = 0):
    """Stations scattered over the plains, with values drawn from a known kernel."""
    rng = np.random.default_rng(seed)
    sites = Sites(rng.uniform(34, 44, n), rng.uniform(-104, -88, n), rng.uniform(100, 900, n), rng.normal(0, 30, n),
                  rng.uniform(0, 20, n), rng.normal(0, 60, n))
    kernel = (1 - own) * Kriging._shared(sites, sites, reach, 1e6) + (own + 1e-9) * np.eye(n)
    truth = np.linalg.cholesky(kernel) @ rng.normal(size=(n, 6))
    return sites, truth, truth + np.sqrt(noise) * rng.normal(size=truth.shape)


def test_hiding_a_station_matches_removing_it():
    sites, _, seen = _field(120)
    held = Kriging(sites, 1, 200.0, 800.0, 0.2, np.full(120, 0.1), seen, np.ones(6))
    weights, left = held.leave_one_out()
    for i in (0, 57, 119):
        others = np.delete(np.arange(120), i)
        fewer = Kriging(sites[others], 1, 200.0, 800.0, 0.2, np.full(119, 0.1), seen[others], np.ones(6))
        direct, spare = fewer.weights(sites[np.array([i])])
        np.testing.assert_allclose(weights[i, others], direct[0], atol=1e-6)
        np.testing.assert_allclose(left[i], spare[0], rtol=1e-3)


def test_a_station_without_noise_keeps_its_own_value():
    sites, truth, _ = _field(80)
    held = Kriging(sites, 1, 200.0, 800.0, 0.2, np.zeros(80), truth, np.ones(6))
    weights, left = held.weights(sites, same=np.arange(80))
    np.testing.assert_allclose(weights @ truth, truth, atol=1e-3)
    assert left.max() < 1e-3


def test_the_fit_finds_the_kernel_and_states_its_error():
    sites, truth, seen = _field(500, noise=0.1)
    held = Kriging.fit(sites, seen, np.full(500, 0.1), order=1)
    assert 100 < held.reach < 400
    assert 0.08 < held.own < 0.4
    weights, left = held.leave_one_out()
    miss = ((truth - weights @ seen) ** 2).mean(1)
    assert 0.85 < (miss / (left * held.scale.mean())).mean() < 1.15
