import numpy as np
import pytest

from weather import dist, parent
from weather.parent import Terms


def _terms(n: int = 60_000, seed: int = 0) -> tuple[Terms, np.random.Generator]:
    rng = np.random.default_rng(seed)
    lead = rng.uniform(7, 380, n)
    one, signal = np.ones(n, np.float32), rng.normal(0, 8, n).astype(np.float32)
    return Terms(lead, np.full(n, 50.0), {"one": one, "signal": signal}, {"one": one}), rng


def test_the_splines_sum_to_one():
    made = parent.spline(np.linspace(6, 384, 500))
    assert made.shape == (500, parent.SPLINES)
    np.testing.assert_allclose(made.sum(1), 1, atol=1e-5)


def test_the_fit_recovers_weights_that_fall_with_lead():
    read, rng = _terms()
    share, sd = np.exp(-read.lead / 150), 2 + read.lead / 60
    y = 50 + share * read.smooth["signal"] + sd * rng.normal(size=len(read))
    made = parent.fit("t", read, y, ridge=1e-7)
    where, scale = made.predict(read)
    assert np.abs(where - 50 - share * read.smooth["signal"]).mean() < 0.15
    assert np.abs(scale / sd - 1).mean() < 0.03


def test_a_strong_ridge_returns_the_prior():
    read, rng = _terms(5000)
    y = 50 + read.smooth["signal"] + rng.normal(size=len(read))
    prior = parent.fit("t", read, y)
    moved = parent.fit("t", read, y + 5, prior=prior, ridge=1e4)
    for name in prior.location:
        np.testing.assert_allclose(moved.location[name], prior.location[name], atol=1e-2)


@pytest.mark.parametrize("variable", ["wind", "wet"])
def test_the_fit_beats_its_own_base(variable):
    read, rng = _terms(20_000)
    if variable == "wet":
        read = Terms(read.lead, np.zeros(len(read)), {"one": read.smooth["one"], "signal": read.smooth["signal"] / 8}, {})
        chance = 1 / (1 + np.exp(1 - 1.5 * read.smooth["signal"]))
        y = (rng.random(len(read)) < chance).astype(float)
        made = parent.fit(variable, read, y, ridge=1e-7)
        found = 1 / (1 + np.exp(-made.predict(read)[0]))
        assert np.abs(found - chance).mean() < 0.02
        return
    y = np.maximum(50 + 0.5 * read.smooth["signal"] + 3 * rng.normal(size=len(read)), 0)
    made = parent.fit(variable, read, y, ridge=1e-7)
    assert dist.CRPS[variable](y, *made.predict(read))[0].mean() < 3 * 0.5642 * 1.02
