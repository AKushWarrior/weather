import gzip
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from weather import current, hrrr, model, net, past
from weather.place import Kriging, Sites

AT = datetime(2024, 1, 5, 18, 24)
MINUTE = (AT - datetime(1970, 1, 1)) / timedelta(minutes=1)
HEAD = "raw_text,station_id,observation_time,temp_c,wind_dir_degrees,wind_speed_kt,wx_string,sky_cover,sky_cover\n"


def _sites(latitude, longitude):
    n = len(latitude)
    return Sites(np.array(latitude, float), np.array(longitude, float), np.full(n, 300.0), *(np.zeros(n) for _ in range(3)))


def _reports(seen, minute, wet=False, ice=False, station=None):
    n = len(minute)
    t, wind, turned = (np.asarray(x, float) for x in seen)
    held = past.readings(t, wind, turned, np.full(n, np.nan))
    flag = lambda x: np.broadcast_to(x, n).copy()
    return current.Reports(np.arange(n) if station is None else np.array(station), np.asarray(minute, float),
                           {v: held[v] for v in current.VARIABLES}, flag(wet), flag(ice), np.ones(n, bool))


def test_reports_are_read_with_their_weather(monkeypatch):
    rows = ["KAAA 051815Z 27010KT -RA AO2,KAAA,2024-01-05T18:15:00.000Z,10,270,10,-RA BR,CLR,",
            "KAAA 051755Z 27020KT AO2,KAAA,2024-01-05T17:55:00.000Z,20,270,20,,CLR,",
            "KBBB 051820Z AUTO VRB03KT AO2,KBBB,2024-01-05T18:20:00.000Z,0,VRB,3,BLSN VCSH,CLR,",
            "KCCC 051820Z AUTO 00000KT A01,KCCC,2024-01-05T18:20:00.000Z,,0,0,,CLR,",
            "KDDD 051500Z 18005KT,KDDD,2024-01-05T15:00:00.000Z,5,180,5,-SN,CLR,",
            "KEEE 051820Z AUTO AO2 PWINO,KEEE,2024-01-05T18:20:00.000Z,-5,360,5,,CLR,",
            "KZZZ 051820Z 18005KT,KZZZ,2024-01-05T18:20:00.000Z,5,180,5,-SN,CLR,"]
    monkeypatch.setattr(net, "get", lambda url: gzip.compress(("No errors\n" + HEAD + "\n".join(rows)).encode()))
    out = current.reports(pl.DataFrame({"icao": ["KAAA", "KBBB", "KCCC", "KDDD", "KEEE"]}), AT)
    by = {int(s): i for i, s in enumerate(out.station)}
    assert set(by) == {0, 1, 2, 4}, "one report is too old, and one airport is not in the table"
    assert out.seen["t"][by[0]] == 50 and out.minute[by[0]] == MINUTE - 9, "the newer report stands"
    np.testing.assert_allclose(out.seen["vector"][:, by[0]], [-11.50779, 0], atol=1e-4)
    assert np.isnan(out.seen["vector"][:, by[1]]).all() and out.seen["wind"][by[1]] > 3, "a wind from no one side"
    assert np.isnan(out.seen["t"][by[2]]) and (out.seen["vector"][:, by[2]] == 0).all()
    np.testing.assert_allclose(out.seen["vector"][:, by[4]], [0, 5.753895], atol=1e-4)
    assert [bool(out.wet[by[s]]) for s in (0, 1, 2, 4)] == [True, False, False, False]
    assert not out.ice.any(), "snow that blows about isn't falling, nor is a shower nearby"
    assert [bool(out.senses[by[s]]) for s in (0, 1, 2, 4)] == [True, True, False, False]


def test_no_report_at_all_is_an_error(monkeypatch):
    monkeypatch.setattr(net, "get", lambda url: HEAD.encode())
    with pytest.raises(LookupError, match="no report"):
        current.reports(pl.DataFrame({"icao": ["KAAA"]}), AT)


def test_the_radar_is_read_around_each_point(monkeypatch):
    grid = np.zeros((3500, 7000), np.float32)
    row, column = round((54.995 - 40.0) * 100), round((-100.0 + 129.995) * 100)
    grid[row, column - 2 : column + 3] = 1
    grid[row, column + 1000 :] = -3
    asked = []

    def listed(bucket, prefix):
        asked.append(prefix)
        return {f"{prefix}MRMS_PrecipFlag_00.00_20240105-{t}.grib2.gz": 1 for t in ("182000", "182200")} if len(asked) > 1 else {}

    monkeypatch.setattr(net, "list_objects", listed)
    monkeypatch.setattr(net, "get", lambda url: gzip.compress(url.encode()))
    monkeypatch.setattr(current, "decode_mosaic", lambda body: grid if b"182200" in body else None)
    when, share, covered = current.radar(_sites([40.0, 40.0, 41.0, 10.0], [-100.0, -85.0, -100.0, -100.0]), AT)
    assert when == datetime(2024, 1, 5, 18, 22) and asked[0].endswith("20240105/") and asked[1].endswith("20240104/")
    np.testing.assert_allclose(share, [0.2, 0, 0, 0])
    assert covered.tolist() == [True, False, True, False]
    assert current.radar(_sites([40.0], [-100.0]), AT + timedelta(hours=1))[0] is None, "an old picture says nothing"


def test_radar_and_reports_say_what_falls():
    everyone, here = _sites([40, 40.1, 40.2], [-100, -100, -100]), _sites([40.05], [-100])
    minute = np.full(3, MINUTE - 10)

    def ask(wet, ice, celsius, share, covered=True):
        heard = _reports(([30.0] * 3, [5.0] * 3, [180.0] * 3), minute, wet, ice)
        chance, frozen = current.falling(heard, everyone, here, np.array([celsius]), MINUTE, np.array([share]), np.array([covered]))
        return chance[0], frozen[0]

    assert ask(False, False, 10.0, 0.0)[0] < 0.02
    rain, snow = ask(True, False, 8.0, 1.0), ask(False, True, -4.0, 1.0)
    assert rain[0] > 0.85 and rain[1] < 0.1 and snow[0] > 0.85 and snow[1] > 0.9
    one = np.array([True, False, False])
    assert ask(one, False, 10.0, 1.0)[0] > current.SAID > ask(one, False, 10.0, 0.0)[0], "a radar settles what one airport leaves open"
    assert ask(True, False, 10.0, 0.0, covered=False)[0] > 0.8, "without one, the airports are enough"


def test_values_are_drawn_between_hours():
    values = np.array([[0.0, 10.0], [6.0, 40.0], [12.0, 40.0]])
    hours = np.array([100, 101, 102])
    np.testing.assert_allclose(current.between(values, hours, 100 * 60 + 30), [3, 25])
    np.testing.assert_allclose(current.between(values, hours, np.array([101 * 60 + 20, 999999]), np.array([0, 1])), [8, 40])
    assert current.hours_for(AT - timedelta(minutes=120), AT).tolist() == [473464 + k for k in range(4)]


class _Asis:
    """Corrections that change nothing but show which source they belong to."""

    level = None

    def __init__(self, everyone):
        kernel = Kriging(everyone, 0, 200.0, 500.0, 0.2, np.zeros(len(everyone)), np.zeros((len(everyone), 1)), np.ones(1))
        surface = SimpleNamespace(at=lambda sites, trait: np.ones((len(sites), 1)))
        self.local = {"t": SimpleNamespace(surface=surface), "wind": SimpleNamespace(surface=surface)}
        self.airports = SimpleNamespace(
            hourly={v: kernel for v in current.VARIABLES}, expected=lambda v, to, guess, speed, hours, same: guess,
            expected_there=lambda v, everyone, guess, speed, hours: guess)

    def place(self, variable, said, speed, hours, longitude, coefficients):
        return said + coefficients[:, 0] if variable == "t" else said * (1 - coefficients[:, 0] / 2)


def _forecasts(monkeypatch, everyone, lost=()):
    """GEFS warms by 1 degree Celsius an hour, and HRRR is 2 degrees warmer. The wind blows from the south at 4 and 8 m/s."""
    asked = []

    def field(hours, latitude, warmer, wind):
        t = (np.asarray(hours) - 473464)[:, None] + warmer + np.zeros(len(latitude))
        return np.stack([t, np.zeros_like(t), np.full_like(t, wind), np.full_like(t, wind)], axis=1).astype(np.float32)

    def fine(hours, latitude, longitude, level, lead):
        asked.append((lead, [int(h) - 473464 for h in hours]))
        out = field(hours, latitude, 2.0, 8.0)
        out[np.isin(hours, lost)] = np.nan
        return out

    monkeypatch.setattr(current.gefs, "first_hours", lambda hours, latitude, longitude, newest: field(hours, latitude, 0.0, 4.0))
    monkeypatch.setattr(current.hrrr, "fields", fine)
    made = _Asis(everyone)
    return {"GEFS": made, "HRRR": made}, asked


def test_two_forecasts_are_averaged_and_one_can_be_missing(monkeypatch):
    everyone, here = _sites([40, 41, 42], [-100, -100, -100]), _sites([40.5, 42], [-100, -100])
    learned, asked = _forecasts(monkeypatch, everyone, lost=[473466])
    hours = np.arange(473464, 473468)
    out = current.expected(learned, everyone, here, None, np.array([-1, 2]), {}, hours, 473463, datetime(2024, 1, 5, 6))
    assert sorted(asked) == [(2, [0, 1]), (3, [2]), (4, [3])], "from the run 2 hours before, or the newest there is"
    np.testing.assert_allclose(out.points["t"][:, 0], 32 + 1.8 * np.array([1.3, 2.3, 2, 4.3]), rtol=1e-5)
    np.testing.assert_allclose(out.points["wind"][:, 0], past.plain(np.array([[[0], [0], [1.0]]]))["wind"][0, 0] * np.array([6.6, 6.6, 4, 6.6]), rtol=1e-5)
    np.testing.assert_allclose(out.warmer, [[1, 0]] * 4, atol=1e-4)
    np.testing.assert_allclose(out.ratio, [[0.5, 1]] * 4, rtol=1e-5)
    assert out.airports["t"].shape == (4, 3) and out.airports["vector"].shape == (2, 4, 3)


@pytest.fixture
def trained(monkeypatch):
    """A model of two locations among four airports, the second of them at the last airport."""
    everyone, here = _sites([40, 41, 42, 43], [-100, -100.5, -100, -99]), _sites([40.5, 43], [-100, -99])
    learned, _ = _forecasts(monkeypatch, everyone)
    table = pl.DataFrame({"icao": ["KAAA", "KBBB", "KCCC", "KDDD"]})
    monkeypatch.setattr(model.Sites, "of", classmethod(lambda cls, t: everyone if "icao" in t.columns else here))
    monkeypatch.setattr(current, "runs", lambda at: (473464, datetime(2024, 1, 5, 6)))
    monkeypatch.setattr(model.live, "now", lambda: AT)
    monkeypatch.setattr(model.WeatherModel, "_learned", lambda self: learned)
    monkeypatch.setattr(current, "radar", lambda sites, at: (AT - timedelta(minutes=3), np.array([1.0, 0.0]), np.array([True, False])))
    heard = _reports(([45.0, 40.0, 99.0, 50.0], [12.0, 20.0, np.nan, 8.0], [170.0, 200.0, np.nan, 90.0]), MINUTE - np.array([9, 30, 5, 60]),
                     np.array([True, False, False, False]))
    monkeypatch.setattr(current, "reports", lambda table, at: heard)
    correction = SimpleNamespace(shift=np.array([0.0, 1.0]), ratio=np.array([1.0, 2.0]))
    pooled = SimpleNamespace(table=table, local={})
    made = model.WeatherModel(pooled, pl.DataFrame({"latitude": [40.5, 43]}), np.array([-1, 3]), correction, None, None)
    return made, heard


def test_the_present_comes_from_the_reports_nearby(trained):
    made, heard = trained
    out = made.current()
    assert out["location"].to_list() == [0, 1] and out["time"].to_list() == [AT] * 2
    # The second location is at an airport, whose reading of an hour ago is brought up to now by the forecasts.
    assert out["temperature"][1] == pytest.approx(50 + 1.8 + 1, abs=0.02)
    assert out["open_wind_speed"][1] == pytest.approx(8, abs=0.02) and out["wind_speed"][1] == pytest.approx(16, abs=0.04)
    assert out["open_wind_direction"][1] == pytest.approx(90, abs=0.5)
    assert out["temperature_station"].to_list() == ["KAAA", "KDDD"] and out["wind_station"][1] == "KDDD"
    assert out["temperature_time"].to_list() == [AT - timedelta(minutes=9), AT - timedelta(minutes=60)]
    assert out["falling"].to_list() == ["rain", "nothing"] and out["falling_time"].to_list() == [AT - timedelta(minutes=3), None]
    # The third airport's 99 degrees is a fault, so it changes nothing.
    heard.seen["t"][2] = np.nan
    np.testing.assert_allclose(made.current()["temperature"], out["temperature"])


def test_the_table_gives_what_the_call_gives(trained):
    made, heard = trained
    out, (points, airports) = made.current(), made.current_table(AT - timedelta(hours=2), AT + timedelta(hours=3))
    assert points.height == 2 * 7 and points["time"].max() == datetime(2024, 1, 5, 22)
    epoch = datetime(1970, 1, 1)
    minutes = lambda f: [(t - epoch) / timedelta(minutes=1) for t in f["time"]]
    names = ("temperature", "open_wind_speed", "open_wind_to_east", "open_wind_to_north")
    seen = {"temperature": heard.seen["t"], "wind_speed": heard.seen["wind"], "wind_to_east": -heard.seen["vector"][0],
            "wind_to_north": -heard.seen["vector"][1]}
    weights = ("temperature_weight", "wind_speed_weight", "wind_direction_weight", "wind_direction_weight")
    for k in range(2):
        here = points.filter(pl.col("location") == k)
        said = {c: np.interp(MINUTE, minutes(here), here[c]) for c in (*names, "wind_ratio")}
        for (icao,), rows in airports.filter(pl.col("location") == k).group_by("station"):
            i = ["KAAA", "KBBB", "KCCC", "KDDD"].index(icao)
            for name, (column, reading), weight in zip(names, seen.items(), weights):
                if rows[weight][0] != 0:
                    said[name] += rows[weight][0] * (reading[i] - np.interp(heard.minute[i], minutes(rows), rows[column]))
        assert said["temperature"] == pytest.approx(out["temperature"][k], abs=1e-3)
        assert said["open_wind_speed"] == pytest.approx(out["open_wind_speed"][k], abs=1e-3)
        assert said["open_wind_speed"] * said["wind_ratio"] == pytest.approx(out["wind_speed"][k], abs=1e-3)
        turned = np.degrees(np.arctan2(-said["open_wind_to_east"], -said["open_wind_to_north"])) % 360
        assert turned == pytest.approx(out["wind_direction"][k], abs=0.01)
    with pytest.raises(ValueError, match="day ahead"):
        made.current_table(AT, AT + timedelta(days=2))


def test_forecasts_are_read_once_a_run(trained, monkeypatch):
    made, _ = trained
    first = made.current()
    monkeypatch.setattr(current, "expected", lambda *_: pytest.fail("read again"))
    assert made.current().equals(first)


def test_the_newest_complete_run_of_hrrr_is_found(monkeypatch):
    def get(url):
        if "t17z" in url:
            raise net.NotFound(url)
        assert url.endswith("f18.grib2.idx")

    monkeypatch.setattr(net, "get", get)
    assert hrrr.newest_run(AT) == datetime(2024, 1, 5, 16)
