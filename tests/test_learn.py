import numpy as np

from weather import dist, learn
from weather.cases import BANDS


def test_a_correction_is_kept_only_where_it_helps():
    rng = np.random.default_rng(0)
    each = 8000
    lead = np.repeat([low for low, _ in BANDS[:2]], each)
    signal, noise = rng.normal(size=2 * each), rng.normal(size=2 * each)
    y = 50 + 3 * signal + 3 * rng.normal(size=2 * each)
    # In the first band the correction is the signal, and in the second it is noise of the same size.
    moved = np.where(np.arange(2 * each) < each, signal, noise)
    kept = learn.keep("t", y, np.full(2 * each, 50.0), np.full(2 * each, 3.0), moved, lead)
    assert kept[0] > 0.9 and kept[1] < 0.1
    # A band without cases keeps all of it.
    assert (kept[2:] == 1).all()


def test_the_fade_works_on_probabilities_too():
    rng = np.random.default_rng(1)
    n = 20000
    signal = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-signal))).astype(float)
    kept = learn.keep("wet", y, np.zeros(n), np.ones(n), 2 * signal, np.full(n, BANDS[0][0]))
    assert 0.4 < kept[0] < 0.6


def test_a_shape_gives_calm_and_windy_forecasts_their_own_tails():
    rng = np.random.default_rng(1)
    n = 60_000
    where, scale = rng.uniform(1, 20, n), np.full(n, 3.0)
    y = np.maximum(where + 3.0 * rng.standard_normal(n), 0)
    y = np.where((where < 4) & (rng.random(n) < 0.4), 0.0, y)
    lead, mode = np.full(n, 30), rng.integers(0, 2, n)
    shape = learn.Shape.fit("wind", y, where, scale, lead, mode, least=500)
    at = np.array([2.0, 18.0])
    q = learn.quantiles("wind", at, np.full(2, 3.0), shape.levels("wind", at, np.full(2, 3.0), np.full(2, 30), np.zeros(2, int)))
    low, high = dist.at_levels(q, (0.1, 0.9))
    assert low[0] == 0.0
    np.testing.assert_allclose([low[1], high[1]], [18 - 3.84, 18 + 3.84], atol=0.5)
    # A band with no cases keeps the forecast's own shape.
    np.testing.assert_allclose(shape.levels("wind", at, at, np.full(2, 200), np.zeros(2, int))[0], dist.LEVELS)
