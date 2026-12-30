from datetime import datetime, timedelta

import numpy as np
import pytest

from weather import cases, dist, files, learn, near
from weather.direction import off, unit


def test_a_window_averages_its_hours_and_sums_its_rain(monkeypatch):
    run = datetime(2023, 1, 10, 6)

    def hour(start, step, wanted):
        """Fields that say when they are valid. The run at 10 UTC has lost its tenth hour."""
        after = (start - run) / timedelta(hours=1) + step
        if start != run and step == 10:
            return None
        flat = lambda value: np.full((near.hrrr.GRID.rows, near.hrrr.GRID.columns), float(value))
        held = {":TMP:": 280 + after, ":UGRD:": 0, ":VGRD:": 5, ":APCP:": after, ":GUST:": 9, ":DPT:": 275, ":TCDC:": 40}
        return [flat(next(x for k, x in held.items() if k in w)) for w in wanted]

    monkeypatch.setattr(near.hrrr, "read", hour)
    lead = np.array([8, 9, 12, 19, 20, 45, 46, 200])
    out = near.read(run, lead, np.array([38.5, 10.0]), np.array([-97.5, -97.5]), parallel=1)
    assert set(out) == set(near.COLUMNS)
    # The mean of a window that starts 8 hours in is the reading at 9.5, and its rain that of the hours that end at 9, 10, and 11.
    assert out["long_t"][0, 0] == pytest.approx((280 + 9.5 - 273.15) * 1.8 + 32, abs=1e-3)
    assert out["long_rain"][0, 0] == pytest.approx(9 + 10 + 11)
    assert out["long_wet_20"][0, 0] == pytest.approx(1)
    # A wind toward the north comes from the south.
    assert out["long_x"][0, 0] == pytest.approx(0, abs=1e-5) and out["long_y_2"][0, 0] == pytest.approx(-5 * cases.MPH, rel=1e-5)
    assert np.isfinite(out["long_t"][:, 0]).tolist() == [True] * 6 + [False] * 2
    # The fresh run reaches 18 hours, and three of these windows need the hour it lost.
    assert np.isfinite(out["fresh_t"][:, 0]).tolist() == [True, True, False, True] + [False] * 4
    assert out["fresh_t"][0, 0] == out["long_t"][0, 0]
    assert all(np.isnan(v[:, 1]).all() for v in out.values())
    assert np.isnan(near.read(datetime(2019, 1, 1), lead, np.array([38.5]), np.array([-97.5]))["long_t"]).all()


def _drawn(n: int, seed: int) -> dict[str, np.ndarray]:
    """Cases where HRRR knows as much as the rest of the model, and its errors are its own."""
    rng = np.random.default_rng(seed)
    noise = lambda size: rng.normal(size=n) * size
    lead = rng.integers(7, 46, n)
    t, wind, rain = 50 + noise(15), 4 + rng.gamma(3, 2, n), np.where(rng.random(n) < 0.3, rng.gamma(1.0, 4, n), 0)
    way = rng.uniform(0, 2 * np.pi, n)
    truth = np.stack([np.sin(way), np.cos(way)])
    turned = lambda: np.stack([np.sin(way + (d := noise(0.5))), np.cos(way + d)])
    f = {"init": np.sort(rng.integers(450_000, 480_000, n)), "lead": lead, "longitude": np.full(n, -95.0), "t": t + noise(3), "t_scale": np.full(n, 3.0),
         "wind": wind + noise(2), "wind_scale": np.full(n, 2.0), "chance": np.where(rain > 0, 1.0, -2.5) + noise(1.2), "amount": np.exp(noise(0.3) + 1),
         "gefs_speed": wind + noise(3), "gefs_rh": np.full(n, 60.0), "gefs_rain": rain}
    f["x"], f["y"] = 4 * turned()
    for run in near.RUNS:
        own = {"t": t + noise(3), "speed": wind + noise(2), "gust": wind * 1.5 + noise(6), "dew": t - 10 + noise(8), "cloud": np.full(n, 50.0)}
        a, b = turned() * wind
        for name in near.CHANNELS[run]:
            stem = name.split("_")[0]
            f[f"{run}_{name}"] = {"x": a, "y": b, "rain": rain * np.exp(noise(0.5)), "wet": np.clip((rain > 0) + noise(0.2), 0, 1)}.get(stem, own.get(stem)).copy()
            if run == "fresh":
                f[f"{run}_{name}"][lead > 19] = np.nan
    f |= {name: np.full(n, 0.2) for name in near.GROUND} | {"latitude": np.full(n, 40.0), "block": rng.integers(0, 12, n), "unseen": np.arange(n) % 3 > 0}
    return f | {"t_mean": f["t"], "wind_mean": f["wind"], "y_t": t, "y_wind": wind, "y_rain": rain, "y_x": truth[0], "y_y": truth[1]}


@pytest.fixture(scope="module")
def fitted():
    f = _drawn(12_000, 1)
    there = {f"there_{k}": f[k] for k in ("t", "t_scale", "t_mean", "wind", "wind_scale", "wind_mean", "x", "y")}
    lost = {k: np.where(np.arange(12_000) % 50 == 0, np.nan, v) if k in near.COLUMNS else v for k, v in f.items()}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(near, "_TREES", {name: (60, 60) for name in near._TREES})
    yield near.fit({near.OWN: f, near.OPEN: lost, near.PLACE: {k: v for k, v in (f | there).items() if k != "y_rain"}}, threads=2)
    monkeypatch.undo()


def test_hrrr_brings_every_variable_closer(fitted):
    f = _drawn(6_000, 2)
    for v in ("t", "wind"):
        for kind in near.KINDS:
            before = np.abs(f[f"y_{v}"] - f[v]).mean()
            at, scale, levels = fitted.amounts(v, kind, f, f[v], f[f"{v}_scale"], f[v])
            q = learn.quantiles(v, at, scale, levels)
            assert np.abs(f[f"y_{v}"] - dist.at_levels(q, 0.5)[0]).mean() < 0.85 * before
            low, high = dist.at_levels(q, (0.1, 0.9))
            assert np.mean((f[f"y_{v}"] >= low) & (f[f"y_{v}"] <= high)) == pytest.approx(0.8, abs=0.06)
    chance, given = fitted.rain(near.OPEN, f)
    wet = (f["y_rain"] >= cases.WET).astype(float)
    assert dist.log_loss(wet, 1 / (1 + np.exp(-chance))).mean() < 0.8 * dist.log_loss(wet, 1 / (1 + np.exp(-f["chance"]))).mean()
    assert given.shape == (6_000, len(dist.LEVELS)) and np.all(np.diff(given, axis=1) >= 0)
    truth, eta = np.stack([f["y_x"], f["y_y"]]), np.stack([f["x"], f["y"]])
    center, below = fitted.direction(near.PLACE, f, eta)
    miss = lambda c: np.abs(off(c, truth)).mean()
    assert miss(np.stack([np.sin(np.radians(center)), np.cos(np.radians(center))])) < 0.85 * miss(unit(eta))
    assert np.allclose(below[:, 0], 0) and np.allclose(below[:, -1], 1)


def test_an_old_error_of_the_forecast_is_not_carried_forward():
    """The rest of the model ran 3 degrees warm in the year that taught the stage, and is right in the next. HRRR is right in both."""
    f = _drawn(12_000, 4)
    taught = f | {name: f[name] + 3 for name in ("t", "t_mean")}
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(near, "_TREES", {name: (60, 60) for name in near._TREES})
    made = near.fit({near.OPEN: taught}, threads=2)
    monkeypatch.undo()
    f = _drawn(6_000, 5)
    at, scale, levels = made.amounts("t", near.OPEN, f, f["t"], f["t_scale"], f["t"])
    assert abs((near.mean_of("t", at, scale, levels) - f["y_t"]).mean()) < 0.25


def test_the_stage_comes_back_from_a_file(fitted, tmp_path):
    f = _drawn(500, 3)
    files.save(tmp_path / "near.npz", fitted)
    held = files.load(tmp_path / "near.npz")
    ask = "t", near.OWN, f, f["t"], f["t_scale"], f["t"]
    for a, b in zip(fitted.amounts(*ask), held.amounts(*ask)):
        np.testing.assert_allclose(a, b, rtol=1e-9)
    np.testing.assert_allclose(fitted.rain(near.OPEN, f)[1], held.rain(near.OPEN, f)[1], rtol=1e-9)


def test_a_forecast_asks_for_hrrr_only_where_there_is_a_fit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import polars as pl

    from weather import pool
    from weather.config import TrainConfig
    from weather.model import WeatherModel

    points = pl.DataFrame({"latitude": [40.0, 41.0, 42.0], "longitude": [-90.0, -91.0, -92.0]})
    monkeypatch.setattr(near, "read", lambda run, lead, latitude, longitude: {"long_t": np.outer(lead, latitude)})
    monkeypatch.setattr(pool, "hrrr_stage", lambda config, first: {2022: "taught on 2021"}.get(first))
    ask = lambda first, run, lead: WeatherModel._hrrr(SimpleNamespace(config=None), SimpleNamespace(first=first, points=points), run, np.array(lead), np.array([0, 2]))
    stage, held = ask(2022, datetime(2022, 9, 1), [10, 60])
    assert stage == "taught on 2021" and held["long_t"].tolist() == [400, 420, 2400, 2520]
    assert ask(2021, datetime(2021, 9, 1), [10]) == ask(2022, datetime(2022, 9, 1), [46, 60]) == ask(2022, datetime(2020, 11, 1), [10]) == (None, {})
    monkeypatch.undo()
    # A store of the caller's own that never learned the stage has forecasts without it.
    assert pool.hrrr_stage(TrainConfig(store=str(tmp_path)), None) is None
    # The models before July 2022 have none, whatever the store.
    assert pool.hrrr_stage(TrainConfig(), 2021) is None
