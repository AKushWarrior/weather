"""Which run and which model a historical forecast uses."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from weather import cases, gefs, live, model, pool, store, validate
from weather.grid import Sampler


def day(*when) -> datetime:
    return datetime(*when, 12)


@pytest.mark.parametrize(("issue", "name"), [
    (day(1999, 9, 12), 1984), (day(2000, 1, 1), 1999), (day(2005, 6, 30), 1999), (day(2005, 7, 1), 2005), (day(2010, 1, 5), 2008),
    (day(2019, 12, 31), 2017), (day(2020, 1, 2), 1984), (day(2020, 9, 23), 1984), (day(2020, 10, 1), 2020), (day(2021, 7, 1), 2021),
    (day(2026, 3, 1), 2025), (day(2026, 12, 30), None)])
def test_serving(issue, name):
    until = cases.hours_since(datetime(2026, 12, 27))
    assert pool.serving(until, issue) == name


def test_no_model_was_taught_on_what_it_serves():
    for first in (*validate.EDITIONS, validate.BEFORE):
        (start, stop), (begin, end) = validate.spans(first)
        assert stop <= begin or start >= end
    # Every season from July 2005 on is served by a model taught before it.
    assert all(validate.spans(first)[0][1] <= validate.season_start(first) for first in validate.EDITIONS if first != 1999)


def test_the_run_is_one_that_had_come_out(monkeypatch):
    monkeypatch.setattr(gefs, "holds_reforecast", lambda run: run != datetime(2019, 11, 4))
    monkeypatch.setattr(gefs, "holds_older", lambda run: run != datetime(2020, 3, 12))
    monkeypatch.setattr(live.net, "get", lambda url: b"")
    # A run takes 7 hours to come out.
    assert live.newest_run(datetime(2010, 3, 5, 6)) == datetime(2010, 3, 4)
    assert live.newest_run(datetime(2010, 3, 5, 7)) == datetime(2010, 3, 5)
    assert live.newest_run(datetime(2019, 11, 4, 20)) == datetime(2019, 11, 3)
    assert live.newest_run(datetime(1999, 9, 12, 18)) == datetime(1999, 9, 12)
    assert live.newest_run(datetime(2020, 3, 12, 18)) == datetime(2020, 3, 11)
    assert live.newest_run(datetime(2024, 3, 5, 14)) == datetime(2024, 3, 5, 6)
    with pytest.raises(ValueError, match="no archive"):
        live.newest_run(datetime(1984, 1, 1))


def test_every_run_had_come_out_at_its_issue_time(monkeypatch):
    monkeypatch.setattr(gefs, "holds_reforecast", lambda run: True)
    monkeypatch.setattr(gefs, "holds_older", lambda run: True)
    monkeypatch.setattr(live.net, "get", lambda url: b"")
    for hours in np.random.default_rng(0).integers(0, 26 * 8766, 500):
        issue = datetime(2000, 1, 2) + timedelta(hours=int(hours))
        assert timedelta(0) <= issue - store.ISSUE_DELAY - live.newest_run(issue) < timedelta(hours=24)


def test_older_runs_fill_every_step():
    held = {"t": np.full((len(gefs.STEPS), 1), np.nan)}
    for steps in gefs._OLD_STEPS.values():
        for step in steps:
            if step in gefs.STEPS:
                held["t"][gefs.STEPS.tolist().index(step)] = step
    gefs._between(held, ("t",))
    assert np.array_equal(held["t"][:, 0], gefs.STEPS)


def test_wind_vector():
    below = np.zeros((1, 2, len(model.direction.EDGES)))
    below[..., 1:] = 1.0  # certain to within one step of the table
    below[0, 1] = model.direction.EDGES / 180  # as likely from anywhere
    bearing = model.Bearing(np.array([[270.0, 0.0]]), below)
    assert bearing.steadiness == pytest.approx(np.array([[1, 0]]), abs=1e-3)
    assert model._toward(np.array([10.0]), np.array([270.0])) == pytest.approx(np.array([[10], [0]]), abs=1e-9)
    assert model._toward(np.array([10.0]), np.array([0.0])) == pytest.approx(np.array([[0], [-10]]), abs=1e-9)


def test_steps_read_cover_the_windows_asked_for():
    for run in (datetime(1999, 9, 12), datetime(2010, 9, 12), datetime(2024, 9, 12, 6)):
        steps = live.steps_for(np.array([30, 200]), 3, run)
        assert {3, 6, 9, 12} <= set(steps) <= set(gefs.STEPS.tolist())
        assert min(abs(np.array(steps) - 31.5)) <= 1.5 and min(abs(np.array(steps) - 201.5)) <= 3


def test_a_run_without_its_first_cloud_message_is_read(monkeypatch):
    def fields(init, member, variable, steps, level=""):
        if variable == "tcdc_eatm" and 6 in steps:
            raise gefs.net.NotFound("no message matches")
        for step in steps:
            yield step, np.full((721, 1440), {"tmp_2m": 280.0, "pres_msl": 101_000.0, "spfh_2m": 0.005}.get(variable, float(step)))

    monkeypatch.setattr(gefs, "_reforecast_fields", fields)
    out = gefs.reforecast(datetime(2019, 11, 4), Sampler(np.array([40.0]), np.array([-100.0])), np.array([300.0], np.float32))
    cloud = out[:, gefs.NAMES.index("cloud"), 0]
    np.testing.assert_allclose(cloud[:4], 12)
    assert np.isfinite(out).all()
