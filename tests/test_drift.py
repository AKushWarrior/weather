from datetime import datetime, timedelta

import numpy as np

from weather import drift, gefs, nbm

rng = np.random.default_rng(0)
SHAPE = drift.SPANS, len(drift.TIMES), len(drift.READS)


def _seen(runs: int, jump_at: int, jump=0.4) -> tuple[np.ndarray, np.ndarray]:
    """Contrasts at runs 42 hours apart, with a yearly cycle and a jump in the wind from one run on."""
    init = 444000 + 42 * np.arange(runs)
    season = 0.1 * np.cos(2 * np.pi * (init / 24 % 365.2425) / 365.2425)
    seen = season[:, None, None, None] - 0.2 + 0.05 * rng.standard_normal((runs, *SHAPE))
    seen[jump_at:, :, :, [1, 3]] += np.stack([np.broadcast_to(jump, (4,)), np.full(4, 0.3)], axis=1)
    seen[:, 2:, [1, 3]] = np.nan  # as in bulletins for days four and on
    return init, seen


def test_a_revision_is_told_from_the_first_run_that_carries_it():
    init, seen = _seen(700, 500)
    found = drift.Drift.fit(init[:450], seen[:450])
    excess = found.excess(init, seen)
    assert (excess[:500] != 0).any(axis=(1, 2, 3)).mean() < 0.01
    assert (excess[500:, :, :, 1] != 0).all()
    np.testing.assert_allclose(excess[500:, :, :, 1].mean(0), 0.4, atol=0.03)
    np.testing.assert_allclose(excess[500:, :, :, 3].mean(0), 0.3, atol=0.03)
    assert (excess[:500, :, :, 3] != 0).mean() < 0.01
    assert (excess[500:][..., [0, 2]] != 0).mean() < 0.01


def test_a_revision_may_differ_by_the_time_of_day():
    init, seen = _seen(700, 500, np.array([0.2, 0.6, 0.6, 0.2]))
    excess = drift.Drift.fit(init, seen).excess(init, seen)[500:, :, :, 1].mean(0)
    np.testing.assert_allclose(excess[:2], [[0.2, 0.6, 0.6, 0.2]] * 2, atol=0.03)
    # The later spans are read at two times of the day, and the other two take their mean.
    np.testing.assert_allclose(excess[2:], [[0.2, 0.4, 0.6, 0.4]] * 2, atol=0.03)


def test_the_reference_is_the_first_revision_whichever_is_longer():
    init, seen = _seen(900, 350)
    found = drift.Drift.fit(init, seen)
    np.testing.assert_allclose(found.usual[0, :2], -0.2, atol=0.02)
    assert (found.excess(init, seen)[350:, :, :, 1] != 0).all()


def test_an_unread_run_takes_the_excess_of_the_one_before():
    init, seen = _seen(700, 500)
    found = drift.Drift.fit(init, seen)
    seen[600] = np.nan
    excess = found.excess(init, seen)
    np.testing.assert_array_equal(excess[600], excess[599])


def test_too_few_runs_change_nothing():
    init, seen = _seen(40, 20)
    assert not drift.Drift.fit(init, seen).excess(init, seen).any()


def test_settle_moves_every_source_by_lead():
    excess = np.zeros((2, *SHAPE))
    excess[1, :, :, 1] = np.array([2.0, 2.0, 4.0, 4.0])[:, None]
    excess[1, :, :, 2] = np.log(2)
    frame = {"lead": np.array([10, 10, 300, 300]), "nbm_wind": np.full(4, 9.0), "far_wind": np.array([9.0, 3.0, 9.0, 3.0]),
             "nbm_t": np.full(4, 50.0), "own_wind_sd": np.full(4, 4.0)}
    drift.settle(frame, np.array([0, 1, 0, 1]), excess, np.zeros(4), np.full(4, -95.0))
    np.testing.assert_allclose(frame["nbm_wind"], [9, 7, 9, 5], rtol=1e-6)
    np.testing.assert_allclose(frame["far_wind"], [9, 1.2, 9, 1.2], rtol=1e-6)  # a light wind keeps some of itself
    np.testing.assert_allclose(frame["own_wind_sd"], [4, 2, 4, 2], rtol=1e-6)
    np.testing.assert_array_equal(frame["nbm_t"], 50.0)


def test_a_wind_moves_by_how_far_east_it_blows():
    excess = np.zeros((1, *SHAPE))
    excess[..., 1], excess[..., 3] = 3.0, 1.0
    frame = {"lead": np.full(3, 20), "nbm_wind": np.full(3, 20.0)}
    drift.settle(frame, np.zeros(3, int), excess, np.zeros(3), np.array([-110.0, -95.0, -72.5]))
    np.testing.assert_allclose(frame["nbm_wind"], [18, 17, 15.5], rtol=1e-6)


def test_settle_reads_the_time_of_day_at_the_place():
    excess = np.zeros((1, *SHAPE))
    excess[0, :, :, 1] = [0.0, 1.0, 2.0, 3.0]  # at 00, 06, 12, and 18 UTC
    ask = lambda lead, start, longitude: {"lead": np.array([lead]), "nbm_wind": np.array([20.0])} | {"at": (start, longitude)}
    for lead, start, longitude, moved in ((10.5, 0, -95.0, 2), (16.5, 0, -95.0, 3), (10.5, 12, -95.0, 0), (13.5, 0, -95.0, 2.5), (19.5, 0, -95.0, 1.5),
                                          (10.5, 0, -110.0, 2 - 1 / 6)):
        frame = ask(lead, start, longitude)
        at = frame.pop("at")
        drift.settle(frame, np.array([0]), excess, np.array([at[0]]), np.array([at[1]]))
        assert np.isclose(20 - frame["nbm_wind"][0], moved, atol=1e-5)


def test_contrast_reads_four_times_of_the_day():
    for hour in (0, 6, 12, 18):
        run = datetime(2022, 3, 1, hour)
        read = drift.hours_read(run)
        assert [(run + timedelta(hours=int(h))).hour for h in read[0]] == [0, 6, 12, 18]
        assert (read[2:, [1, 3]] == -1).all() and (read[:, [0, 2]] > 0).all() and (read[:1] > 0).all()
        hours = np.unique(read[read > 0])
        blend = np.full((len(hours), len(nbm.FIELDS), 10), 6.0)
        steps = np.full((len(gefs.STEPS), len(gefs.NAMES), 10), 3.0)
        longitude = np.linspace(-120, -75, 10)
        blend[:, nbm.FIELDS.index("wind")] += 0.1 * (longitude + 95)
        seen = drift.contrast(run, hours, blend, steps, longitude)
        assert (np.isfinite(seen) == (read > 0)[:, :, None]).all()
        np.testing.assert_allclose(seen[..., [0, 2]][read > 0], np.log(2.0))
        np.testing.assert_allclose(seen[..., 1][read > 0], 3.0, rtol=1e-5)
        np.testing.assert_allclose(seen[..., 3][read > 0], 1.5, rtol=1e-5)
        assert np.isnan(drift.contrast(run, hours[1:], blend[1:], steps, longitude)[0]).any()
