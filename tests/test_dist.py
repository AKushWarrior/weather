import numpy as np
from scipy.integrate import quad

from weather import dist


def _by_integral(cdf, y, low, high):
    return quad(lambda x: (cdf(x) - (x >= y)) ** 2, low, high, limit=400, points=[y])[0]


def test_scores_match_their_definition():
    for y, m, s in ((3.0, 2.0, 1.5), (0.2, 0.5, 2.0), (9.0, 4.0, 1.0)):
        a = np.array([y]), np.array([m]), np.array([s])
        assert np.isclose(dist.normal_crps(*a)[0][0], _by_integral(lambda x, m=m, s=s: dist.normal_cdf(x, m, s), y, -20, 30), 1e-5)
        got = dist.truncated_crps(*a)[0][0]
        assert np.isclose(got, _by_integral(lambda x, m=m, s=s: dist.truncated_cdf(np.array(x), m, s), y, 0, 30), 1e-5)


def test_slopes_match_differences():
    y, m, s = np.array([3.0, 0.2, 9.0, 1.0]), np.array([2.0, -0.5, 4.0, 6.0]), np.array([1.5, 2.0, 1.0, 3.0])
    e = 1e-6
    for score in (dist.normal_crps, dist.truncated_crps):
        _, by_mean, by_sd = score(y, m, s)
        assert np.allclose(by_mean, (score(y, m + e, s)[0] - score(y, m - e, s)[0]) / (2 * e), atol=1e-6)
        assert np.allclose(by_sd, (score(y, m, s + e)[0] - score(y, m, s - e)[0]) / (2 * e), atol=1e-6)


def test_quantile_score_is_close_to_exact():
    y, m, s = np.array([3.0, 0.2, 9.0]), np.array([2.0, 0.5, 4.0]), np.array([1.5, 2.0, 1.0])
    for name in ("t", "wind"):
        held = dist.QUANTILE[name](dist.LEVELS[None], m[:, None], s[:, None])
        assert np.allclose(dist.quantile_crps(y, held), dist.CRPS[name](y, m, s)[0], rtol=0.01)


def test_levels_and_quantiles_undo_each_other():
    q = dist.normal_quantile(dist.LEVELS, np.array([[50.0]]), np.array([[8.0]])).reshape(1, 1, -1)
    for level in (0.003, 0.1, 0.5, 0.77, 0.999):
        x = dist.at_levels(q, level)[0]
        np.testing.assert_allclose(dist.level_of(q, x), level, atol=1e-6)
        np.testing.assert_allclose(x, dist.normal_quantile(level, 50.0, 8.0), atol=1e-6)
