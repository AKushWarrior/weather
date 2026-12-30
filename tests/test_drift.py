from datetime import datetime, timedelta

import numpy as np

from weather import drift, gefs, nbm

rng = np.random.default_rng(0)


def _seen(runs: int, jump_at: int) -> tuple[np.ndarray, np.ndarray]:
    """Contrasts at runs 42 hours apart, with a yearly cycle and a jump in the wind from one run on."""
    init = 444000 + 42 * np.arange(runs)
    season = 0.1 * np.cos(2 * np.pi * (init / 24 % 365.2425) / 365.2425)
    seen = season[:, None, None] - 0.2 + 0.05 * rng.standard_normal((runs, drift.SPANS, len(drift.CHANNELS)))
    seen[jump_at:, :, 1] += 0.4
    return init, seen


def test_a_revision_is_told_from_the_first_run_that_carries_it():
    init, seen = _seen(700, 500)
    found = drift.Drift.fit(init[:450], seen[:450])
    excess = found.excess(init, seen)
    assert (excess[:500] != 0).any(axis=(1, 2)).mean() < 0.01
    assert (excess[500:, :, 1] != 0).all()
    np.testing.assert_allclose(excess[500:, :, 1].mean(0), 0.4, atol=0.03)
    assert (excess[500:, :, [0, 2]] != 0).mean() < 0.01


def test_the_reference_is_the_first_revision_whichever_is_longer():
    init, seen = _seen(900, 350)
    found = drift.Drift.fit(init, seen)
    np.testing.assert_allclose(found.usual[0], -0.2, atol=0.02)
    assert (found.excess(init, seen)[350:, :, 1] != 0).all()


def test_an_unread_run_takes_the_excess_of_the_one_before():
    init, seen = _seen(700, 500)
    found = drift.Drift.fit(init, seen)
    seen[600] = np.nan
    excess = found.excess(init, seen)
    np.testing.assert_array_equal(excess[600], excess[599])


def test_too_few_runs_change_nothing():
    init, seen = _seen(40, 20)
    assert not drift.Drift.fit(init, seen).excess(init, seen).any()


def test_settle_scales_every_source_by_lead():
    excess = np.zeros((2, drift.SPANS, len(drift.CHANNELS)))
    excess[1, :, 1] = np.log([2.0, 2.0, 4.0, 4.0])
    frame = {"lead": np.array([10, 10, 300, 300]), "nbm_wind": np.full(4, 8.0), "far_wind": np.full(4, 8.0),
             "nbm_t": np.full(4, 50.0)}
    drift.settle(frame, np.array([0, 1, 0, 1]), excess)
    np.testing.assert_allclose(frame["nbm_wind"], [8, 4, 8, 2], rtol=1e-6)
    np.testing.assert_allclose(frame["far_wind"], [8, 4, 8, 2], rtol=1e-6)
    np.testing.assert_array_equal(frame["nbm_t"], 50.0)


def test_contrast_reads_midnight_and_noon():
    for hour in (0, 6, 12, 18):
        run = datetime(2022, 3, 1, hour)
        read = drift.hours_read(run)
        assert {(run + timedelta(hours=int(h))).hour for h in read.ravel()} == {0, 12}
        hours = np.unique(read)
        blend = np.full((len(hours), len(nbm.FIELDS), 10), 6.0)
        steps = np.full((len(gefs.STEPS), len(gefs.NAMES), 10), 3.0)
        np.testing.assert_allclose(drift.contrast(run, hours, blend, steps), np.log(2.0))
        assert np.isnan(drift.contrast(run, hours[1:], blend[1:], steps)[0]).all()
