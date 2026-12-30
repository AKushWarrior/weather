"""How much precipitation falls."""

import numpy as np
import polars as pl
import pytest

from weather import amount, dist, validate


def test_recorded_undoes_the_rounding_of_the_store():
    # Each hour's hundredths of an inch, held to a tenth of a mm and then added over the window.
    tips = np.random.default_rng(0).integers(0, 4, (500, 3))
    tips = tips[tips.sum(1) > 0]
    held = np.round(tips * 0.254, 1).sum(1)
    assert np.allclose(amount.recorded(held), tips.sum(1) * 0.254)


def test_regress_finds_the_mean():
    rng = np.random.default_rng(1)
    x = np.stack([np.ones(40_000), rng.normal(size=40_000)], 1)
    y = rng.gamma(0.7, np.exp(x @ [0.4, 0.8]) / 0.7)
    assert amount.regress(x, y) == pytest.approx([0.4, 0.8], abs=0.03)


def test_totals_and_mean():
    given = np.tile(-np.log(1 - dist.LEVELS), (3, 1)) * 5  # a mean of 5 mm when some falls
    chance = np.array([0.0, 0.4, 1.0])
    q = amount.totals(chance, given)
    assert (q[0] == 0).all() and np.allclose(q[2], given[2])
    assert (q[1] == 0).mean() == pytest.approx((dist.LEVELS <= 0.6).mean())
    # A total passes 5 mm in 0.4 / e of the windows.
    assert 1 - dist.level_of(q, 5.0)[1] == pytest.approx(0.4 / np.e, abs=0.005)
    assert amount.mean_of(chance, given) == pytest.approx([0, 2, 5], rel=0.02)


def test_a_variable_without_nbm_keeps_its_stages():
    rng = np.random.default_rng(2)
    rows = [{"week": w, "season": 2021, "band": b, "group": "unseen", "blend": True, "n": 100, "method": m, "variable": "rain",
             "score": 100 * (s + rng.normal(0, 0.01)), "error": 0.0, "inside": 80.0}
            for w in range(20) for b in range(5) for m, s in (("climatology", 1.3), ("stage_1", 1.0), ("stage_3", 0.9))]
    stage, bands = validate.choose(pl.DataFrame(rows))
    assert stage == {"rain": "stage_3"} and bands == {"rain": ()}
