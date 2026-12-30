import numpy as np

from weather import learn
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
