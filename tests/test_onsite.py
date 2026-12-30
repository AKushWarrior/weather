import numpy as np

from weather import onsite


def _sites(n: int = 24, slope: float = 3.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    traits = rng.normal(size=(n, 1))
    truth = 1.0 + slope * traits[:, 0] + rng.normal(0, 0.3, n)
    noise = np.full(n, 0.04)
    return traits, truth, truth + rng.normal(0, 0.2, n), noise


def test_a_trait_that_matters_reaches_a_site_without_readings():
    traits, truth, seen, noise = _sites()
    known = np.arange(24) < 20
    values, effects, explained = onsite._spread_out(np.where(known, seen, 0), np.where(known, noise, np.inf), known, traits)
    assert abs(effects[0] - 3) < 0.5 and explained > 0.8
    assert np.abs(values - truth)[~known].max() < 1.2


def test_a_trait_that_does_not_matter_gets_no_weight():
    traits, _, seen, noise = _sites(slope=0.0, seed=3)
    known = np.ones(24, dtype=bool)
    values, effects, _ = onsite._spread_out(seen, noise, known, traits)
    # The shared shift is still learned.
    assert effects is None or abs(effects[0]) < 0.2
    assert abs(values.mean() - seen.mean()) < 0.1


def test_one_site_is_shrunk_toward_no_change():
    known = np.array([True, False])
    values, _, _ = onsite._spread_out(np.array([2.0, 0.0]), np.array([1.0, np.inf]), known, np.zeros((2, 0)))
    assert 0 < values[0] < 2 and values[1] == 0
