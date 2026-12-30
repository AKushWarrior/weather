import numpy as np

from weather import cases, gefs, windows


def test_a_window_takes_the_mean_of_the_line_between_steps():
    weights = windows.line_weights(np.array([0, 6, 12]), np.array([4.0]), 4)
    # The line from 0 to 6 to 0 has the mean (4 to 6: 5, 6 to 8: 5) over hours 4 to 8.
    np.testing.assert_allclose(weights @ np.array([0.0, 6.0, 0.0]), 5.0)


def test_a_window_past_the_last_step_is_missing():
    assert np.isnan(windows.line_weights(gefs.STEPS, np.array([383]), 3)).all()


def test_rain_buckets_add_up():
    _, bucket = windows.forecast_weights(6, 200, 3)
    total = np.zeros(len(gefs.STEPS))
    total[:] = np.diff(np.concatenate([[0], gefs.STEPS]))  # one mm an hour
    np.testing.assert_allclose(bucket @ total, 3.0)


def test_one_missing_step_blanks_only_its_windows():
    steps = np.ones((len(gefs.STEPS), len(gefs.NAMES), 2), np.float32)
    steps[gefs.STEPS == 246] = np.nan
    made = cases.forecast_windows(steps, 7, 381, 3)[:, 0, 0]
    gone = np.flatnonzero(np.isnan(made)) + 7
    assert gone.min() == 238 and gone.max() == 251


def test_rain_must_be_known_for_every_hour():
    hourly = np.zeros((10, 3, 2), np.float32)
    hourly[2, 2, 1] = np.nan
    _, _, rain = windows.observed(hourly, np.array([0, 5]), 3)
    assert rain[0, 0] == 0 and np.isnan(rain[0, 1]) and rain[1, 1] == 0
