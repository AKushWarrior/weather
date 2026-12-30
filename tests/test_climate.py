import numpy as np

from weather import climate
from weather.place import Sites
from weather.sun import day_of_year


def test_the_fit_recovers_a_known_climate():
    rng = np.random.default_rng(0)
    n = 40
    sites = Sites(rng.uniform(38, 42, n), rng.uniform(-100, -94, n), rng.uniform(100, 500, n), rng.normal(0, 20, n),
                  rng.uniform(0, 20, n), rng.normal(0, 60, n))
    hours = np.arange(0, 4 * 8766)
    season, clock = day_of_year(hours), 2 * np.pi * (hours % 24) / 24
    usual = 55 - 25 * np.cos(season) - 8 * np.cos(clock - 5.0)
    warm = np.linspace(-5, 5, n)
    seen = usual[:, None] + warm + (6 + 2 * np.cos(season))[:, None] * rng.normal(size=(len(hours), n))
    held = {"t": climate.tally(hours, seen), "wind": climate.tally(hours, np.abs(seen) / 5),
            "wet": climate.tally(hours, (seen > 70).astype(float))}
    made = climate.Climate.fit(sites, held, np.arange(n))
    found = climate.basis(hours, "t") @ made.mean["t"].values.T
    # The sampling error alone is 6 * sqrt(49 coefficients / 35,000 hours) = 0.22.
    assert np.sqrt(((found - usual[:, None] - warm) ** 2).mean()) < 0.3
    slow = climate.basis(hours, "wet")[:, [0, 3, 6, 1, 2]]
    spread = np.exp(slow @ made.spread["t"].values.T)
    assert np.abs(spread.mean(1) / (6 + 2 * np.cos(season)) - 1).max() < 0.06
