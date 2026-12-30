import numpy as np

from weather import cases, gefs


def test_a_window_averages_vectors_and_takes_a_calm_hour_as_no_wind():
    wind = np.array([[10.0], [0.0], [10.0], [10.0], [0.0], [0.0], [0.0], [0.0], [5.0]])
    direction = np.array([[350.0], [np.nan], [10.0], [10.0], [np.nan], [np.nan], [np.nan], [np.nan], [np.nan]])
    hourly = cases.hourly_vectors(wind, direction)
    x, y = cases.observed_vectors(hourly, np.array([0, 4, 5, 7]), 3)[:, :, 0]
    # Weights of a half, one, one, and a half on 350 degrees, calm, 10 degrees, and 10 degrees.
    np.testing.assert_allclose(np.degrees(np.arctan2(x[0], y[0])), 5.05, atol=0.1)
    assert np.isnan(x[1])  # calm throughout
    assert np.isnan(x[2]) and np.isnan(x[3])  # a speed with no direction in a calm window, and past the end


def test_nbm_keeps_its_own_direction_between_bulletins():
    steps = np.zeros((len(gefs.STEPS), len(gefs.NAMES), 1), np.float32)
    steps[:, gefs.NAMES.index("u")] = 5.0  # GEFS blows from the west at 5
    hours = np.arange(9, 262, 12)
    blend = np.full((len(hours), 7, 1), np.nan, np.float32)
    blend[:, 2], blend[:, 6] = 8.0, 18.0  # NBM from the south at 8
    with np.errstate(all="ignore"):
        forecast = cases.forecast_windows(steps, 7, 300, 3)
    x, y = cases.blend_vectors(hours, blend, steps, forecast, 7, 300, 3)[:, :, 0]
    np.testing.assert_allclose(x[:240], 0, atol=1e-4)
    np.testing.assert_allclose(y[:240], -8, atol=1e-4)
    assert np.isnan(x[-1])
