"""The readers of past weather, and what is made of them, without a network."""

import io
import struct
import zlib
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from weather import era5, gefs, history, net, past, stations
from weather.place import Kriging, Sites


def _tree(blocks, leaf, base):
    """One node of an HDF5 index: ``blocks`` holds (place, address, length)."""
    body = b"TREE" + bytes([1, 0 if leaf else 1]) + struct.pack("<H", len(blocks)) + b"\xff" * 16
    for place, address, length in blocks:
        body += struct.pack("<2I5Q", length, 0, *place, 0, address)
    return body.ljust(base, b"\0")


def test_era5_is_read_through_its_own_index(monkeypatch):
    """Two blocks of latitude and two of longitude, indexed by a root over two leaves."""
    size, rows, columns = (4, 361, 720), 721, 1440
    grid = np.fromfunction(lambda h, r, c: 280 + h + 0.01 * r + 0.001 * c, (4, rows, columns), dtype=np.float32).astype("<f4")
    head = b"\0" * 99 + b"\x03\x02\x04" + struct.pack("<Q", 8192) + struct.pack("<3I", *size) + struct.pack("<I", 4)
    body, leaves, at = b"", [], 4 * 8192
    for low in (0, 361):
        held = []
        for left in (0, 720):
            block = np.zeros(size, "<f4")
            part = grid[:, low : low + 361, left : left + 720]
            block[:, : part.shape[1], : part.shape[2]] = part
            packed = zlib.compress(block.view(np.uint8).reshape(-1, 4).T.tobytes(), 1)
            held.append(((0, low, left), at + len(body), len(packed)))
            body += packed
        leaves.append(held)
    whole = head.ljust(8192, b"\0") + _tree([(leaves[k][0][0], 8192 * (2 + k), 0) for k in (0, 1)], False, 8192)
    whole += _tree(leaves[0], True, 8192) + _tree(leaves[1], True, 8192) + body
    monkeypatch.setattr(era5, "covers", lambda year, month: True)
    monkeypatch.setattr(net, "get", lambda url, span=None: whole if span is None else whole[span[0] : span[1] + 1])
    monkeypatch.setattr(net, "get_many", lambda asks: [net.get(*a) for a in asks])
    era5._index.cache_clear()
    hour = int((datetime(2001, 5, 1) - datetime(1970, 1, 1)).total_seconds() // 3600)
    latitude, longitude = np.array([40.0, 0.1, 35.33]), np.array([-100.0, -179.95, -0.1])
    out = era5.fields(np.array([hour, hour + 3]), latitude, longitude, ("t",))
    era5._index.cache_clear()
    r, c = (90 - latitude) * 4, (longitude % 360) * 4
    # The last point lies between the last column and the first.
    by_hand = 280 + 0.01 * r + 0.001 * np.where(c > 1439, 1439 * (1440 - c), c) - 273.15
    np.testing.assert_allclose(out[0, 0], by_hand, atol=2e-3)
    np.testing.assert_allclose(out[1, 0] - out[0, 0], 3, atol=1e-3)


def test_gusts_are_found_in_the_file_of_their_forecast(monkeypatch):
    """A file begins at 6 a.m. on the 1st or the 16th, with 12 hours to each run, over the whole globe."""
    asked = []

    def block(url, at):
        asked.append((url.rsplit(".", 2)[1], at))
        return np.broadcast_to(np.arange(12, dtype=np.float32)[None, :, None, None], (1, 12, 721, 1440))

    monkeypatch.setattr(era5, "_block", block)
    since = lambda *when: int((datetime(*when) - datetime(1970, 1, 1)).total_seconds() // 3600)
    hours = np.array([since(2001, 5, 1, 6), since(2001, 5, 1, 7), since(2001, 5, 1, 19), since(2001, 5, 16, 6), since(2001, 5, 16, 8), since(2001, 1, 1, 0)])
    out = era5.gusts(hours, np.array([40.0]), np.array([-100.0]), parallel=1)
    np.testing.assert_allclose(out[:, 0], [11, 0, 0, 11, 1, 5])
    assert asked == [("2001041606_2001050106", (29, 0, 0, 0)), ("2001050106_2001051606", (0, 0, 0, 0)), ("2001050106_2001051606", (1, 0, 0, 0)),
                     ("2001050106_2001051606", (29, 0, 0, 0)), ("2001051606_2001060106", (0, 0, 0, 0)), ("2000121606_2001010106", (31, 0, 0, 0))]


def test_an_index_of_four_dimensions_is_read(monkeypatch):
    size = (1, 2, 3, 4)
    grid = np.arange(48, dtype="<f4").reshape(2, 2, 3, 4)
    head = b"\0" * 50 + b"\x03\x02\x05" + struct.pack("<Q", 8192) + struct.pack("<4I", *size) + struct.pack("<I", 4)
    body, node = b"", b"TREE" + bytes([1, 0]) + struct.pack("<H", 2) + b"\xff" * 16
    for run in (0, 1):
        packed = zlib.compress(grid[run].copy().view(np.uint8).reshape(-1, 4).T.tobytes())
        node += struct.pack("<2I6Q", len(packed), 0, run, 0, 0, 0, 0, 16384 + len(body))
        body += packed
    whole = (head.ljust(8192, b"\0") + node).ljust(16384, b"\0") + body
    monkeypatch.setattr(net, "get", lambda url, span=None: whole[span[0] : span[1] + 1])
    monkeypatch.setattr(net, "get_many", lambda asks: [net.get(*a) for a in asks])
    era5._index.cache_clear()
    np.testing.assert_array_equal(era5._block("made up", (1, 0, 0, 0))[0], grid[1])
    era5._index.cache_clear()


def test_a_gust_comes_from_the_report_that_gave_the_wind():
    parts = {"DATE": ["2003-05-01T00:51:00", "2003-05-01T01:51:00", "2003-05-01T02:51:00", "2003-05-01T03:51:00"],
             "temperature_Report_Type": ["FM15"] * 4}
    values = {"temperature": [10.0] * 4, "wind_speed": [8.0, 8.0, None, 8.0], "precipitation": [None] * 4,
              "wind_direction": [270.0] * 4, "wind_gust": [12.5, 0.0, 15.0, 12.0]}
    for name, held in values.items():
        parts |= {name: held, f"{name}_Quality_Code": ["1"] * 4, f"{name}_Source_Code": ["335"] * 4}
    parts["wind_gust_Quality_Code"] = ["1", "1", "1", "3"]
    body = io.BytesIO()
    pl.DataFrame(parts, schema_overrides={"precipitation": pl.Float64}).write_parquet(body)
    out = stations.hourly(body.getvalue(), 2003)
    at = 24 * 120 + 1
    # The second file entry stands for no gust, the third has no wind beside it, and the fourth was rejected.
    np.testing.assert_allclose(out[at : at + 4, stations.FIELDS.index("gust")], [12.5, np.nan, np.nan, np.nan])


def test_first_hours_come_from_the_newest_run_three_hours_old(monkeypatch):
    asked = []

    def url(init, step, what):
        asked.append((init, step))
        return f"{init:%Y%m%d%H}.{step}"

    monkeypatch.setattr(gefs, "operational_url", url)
    monkeypatch.setattr(net, "get", lambda url, span=None: b"" if span is None else url.encode())
    monkeypatch.setattr(net, "spans", lambda text, wanted: [0] * len(wanted))
    monkeypatch.setattr(gefs, "decode", lambda body: np.full((721, 1440), float(body.split(b".")[1]) + 273.15))
    start = int((datetime(2024, 1, 2) - datetime(1970, 1, 1)).total_seconds() // 3600)
    out = gefs.first_hours(np.arange(start, start + 6), np.array([40.0]), np.array([-100.0]))
    # Midnight is hour 6 of the run of 6 p.m., 3 a.m. is hour 3 of midnight's, and hours between steps are weighed.
    np.testing.assert_allclose(out[:, 0, 0], [6, 7, 8, 3, 4, 5], atol=1e-3)
    assert {run.hour for run, _ in asked} == {0, 18}
    late = gefs.first_hours(np.array([start + 9]), np.array([40.0]), np.array([-100.0]), newest=datetime(2024, 1, 2))
    np.testing.assert_allclose(late[0, 0], 9, atol=1e-3)
    early = int((datetime(2019, 1, 1) - datetime(1970, 1, 1)).total_seconds() // 3600)
    assert np.isnan(gefs.first_hours(np.array([early]), np.array([40.0]), np.array([-100.0]))).all()


def test_the_table_has_a_row_for_each_hour_and_location():
    hours, n = np.array([0, 1]), 3
    made = {v: np.arange(6.0).reshape(2, 3) for v in ("t", "wind", "open", "rain")}
    made |= {v: np.stack([np.zeros((2, 3)), np.full((2, 3), 5.0)]) for v in ("vector", "open_vector")}
    made["vector"][:, 0, 0] = np.nan
    made |= {f"{v}_from": np.array(["ERA5", "GEFS"], dtype=object) for v in ("t", "wind", "open")}
    out = history.to_frame(made, hours)
    assert out.height == len(hours) * n
    assert out["location"].to_list() == [0, 1, 2, 0, 1, 2]
    assert out["time"][3] == datetime(1970, 1, 1, 1)
    assert out["wind_direction"][0] is None and out["open_wind_direction"][0] == 0
    assert out["open_wind_to_north"][0] == -5
    assert out["temperature_from"].to_list() == ["ERA5"] * 3 + ["GEFS"] * 3
    assert isinstance(out, pl.DataFrame)


class _Asis:
    """Corrections that change nothing, so that what is read shows through."""

    class surface:
        @staticmethod
        def at(sites, trait, airfield=None):
            return np.zeros((len(sites), 1))

    def nearest(self, sites, variables, count=16):
        return np.array([0, 1])

    def lacking(self, sites, count, near, seen, wanted):
        return np.ones(len(sites), bool)

    def at(self, variable, to, guess, speed, hours, near, guess_near, speed_near, seen_near, same=None):
        return guess


@pytest.mark.parametrize("year, sources", [(2003, ("ERA5", "ERA5")), (2016, ("AORC", "ERA5")), (2020, ("AORC", "AORC"))])
def test_each_year_comes_from_its_own_analysis(monkeypatch, year, sources):
    asis = _Asis()

    class Made:
        airports, local = asis, {"t": asis, "wind": asis}
        place = staticmethod(lambda variable, said, speed, hours, longitude, coefficients: said)
        turned = staticmethod(lambda vector: vector / np.hypot(*vector))

    held = lambda t, wind: lambda *asks, **more: np.broadcast_to(np.array([t, 0, wind])[None, :, None], (len(asks[0]), 3, len(asks[1]))).copy()
    monkeypatch.setattr(era5, "covers", lambda y, m: True)
    monkeypatch.setattr(era5, "fields", held(10.0, 2.0))
    monkeypatch.setattr(era5, "gusts", lambda hours, latitude, longitude: np.full((len(hours), len(latitude)), 1.0) + np.arange(len(latitude)) * 4)
    monkeypatch.setattr(history.aorc, "years", lambda: tuple(range(1979, 2026)))
    monkeypatch.setattr(history.aorc, "analysis", lambda y, hours, sites, names, wanted=None: np.stack(
        [np.full((len(hours), len(sites)), {"t": 20.0, "u": 0.0, "v": 4.0, "rain": 25.4}[k]) for k in names], axis=1))
    seen = past.readings(np.full((2, 2), 99.0), *np.full((3, 2, 2), np.nan))
    monkeypatch.setattr(history, "_readings", lambda table, near, hours: {v: x[..., hours - start, :] for v, x in seen.items()})
    n = 3
    ground = pl.DataFrame({"latitude": [40.0, 41, 42], "longitude": [-100.0, -99, -98], "elevation": [1.0] * 3,
                           "relative_elevation": [0.0] * 3, "slope": [0.0] * 3, "coastal": [0.0] * 3, "roughness": [0.1] * 3})
    sites = Sites(*(np.zeros(n) for _ in range(6)))
    monkeypatch.setattr(history.Sites, "of", classmethod(lambda cls, table: sites))
    start = int((datetime(year, 6, 1) - datetime(1970, 1, 1)).total_seconds() // 3600)
    given = {"ERA5": Made, "AORC": Made}, ground, sites, np.zeros((n, 1)), np.array([-1, 1, -1]), {}, np.array([start, start + 1])
    assert "open_wind_gust" not in history.to_frame(history.reconstruct(*given), given[-1]).columns
    out = history.reconstruct(*given, gusts=True)
    mph = 2.23694
    t, wind = 68.0 if sources[0] == "AORC" else 50.0, (4 if sources[1] == "AORC" else 2) * mph
    np.testing.assert_allclose(out["t"][:, [0, 2]], t, rtol=1e-4)
    # The second point is at a station, whose reading stands.
    np.testing.assert_allclose(out["t"][:, 1], 99.0)
    np.testing.assert_allclose(out["wind"], wind, rtol=1e-4)
    np.testing.assert_allclose(out["open"], 2 * mph, rtol=1e-4)
    # A gust is no weaker than the wind.
    np.testing.assert_allclose(out["open_gust"], np.array([[2, 5, 9]] * 2) * mph, rtol=1e-4)
    frame = history.to_frame(out, given[-1])
    assert frame["open_wind_gust"].null_count() == 0 and set(frame["wind_gust_from"]) == {"ERA5"}
    np.testing.assert_allclose(frame["uncorrected_wind_gust"], np.array([1, 5, 9] * 2) * mph, rtol=1e-4)
    np.testing.assert_allclose(out["vector"][1], -wind, rtol=1e-4)
    np.testing.assert_allclose(out["rain"], 1.0, rtol=1e-4)
    assert (out["t_from"][0], out["wind_from"][0], out["open_from"][0]) == (*sources, "ERA5")
    # The first hour's gust is not out, so that of GEFS stands in for it.
    monkeypatch.setattr(era5, "gusts", lambda hours, latitude, longitude: np.where(
        hours[:, None] == start, np.nan, np.full((len(hours), len(latitude)), 7.0)))
    monkeypatch.setattr(history.live, "newest_run", lambda issue, last_step: None)
    monkeypatch.setattr(history.gefs, "first_hours", lambda hours, latitude, longitude, newest: np.full((len(hours), 4, len(latitude)), 6.0))
    out = history.reconstruct({**given[0], "GEFS": Made}, *given[1:], gusts=True)
    np.testing.assert_allclose(out["open_gust"], np.array([[6] * 3, [7] * 3]) * mph, rtol=1e-4)
    np.testing.assert_allclose(out["raw_gust"], out["open_gust"], rtol=1e-4)
    assert out["raw_gust_from"].tolist() == ["GEFS", "ERA5"] and out["open_from"].tolist() == ["ERA5"] * 2
    np.testing.assert_allclose(out["open"], 2 * mph, rtol=1e-4)


def test_plain_turns_an_analysis_into_the_units_of_the_readings():
    out = past.plain(np.array([[[10.0], [3.0], [4.0]]]))
    assert out["t"][0, 0] == pytest.approx(50)
    assert out["wind"][0, 0] == pytest.approx(5 * 2.23694, rel=1e-4)
    np.testing.assert_allclose(out["vector"][:, 0, 0], [-3 * 2.23694, -4 * 2.23694], rtol=1e-4)


def test_more_airports_are_read_until_enough_reported(monkeypatch):
    """Three in ten airports reported, so the 16 nearest are too few."""
    rng, n = np.random.default_rng(9), 200
    sites = Sites(rng.uniform(36, 42, n), rng.uniform(-104, -92, n), *(np.zeros(n) for _ in range(4)))
    kernel = Kriging(sites, 0, 200.0, 500.0, 0.2, np.zeros(n), np.zeros((n, 1)), np.ones(1))
    airports = past.Airports({"t": kernel}, {"t": np.arange(n)}, {"t": kernel})
    held, asked = np.where(rng.random((2, n)) < 0.3, 50.0, np.nan), []

    def readings(table, near, hours):
        asked.append(near)
        return {"t": held[:, near]}

    monkeypatch.setattr(history, "_readings", readings)
    to, own = sites[np.array([3, 90])], np.array([3, -1])
    near, seen = history._neighbors(airports, None, to, own, np.arange(2), np.ones((2, 2), bool), ["t"])
    assert len(asked) == 3 and 3 in near and len(near) == len(set(near)) == sum(map(len, asked))
    np.testing.assert_array_equal(seen["t"], held[:, near])
    close = np.argsort(-Kriging._shared(to, sites, 200.0, 500.0), axis=1)[:, : past.MOST]
    assert set(close.ravel()) <= set(near)
    # An hour that nobody wants does not ask for more.
    asked.clear()
    held[0] = 50.0
    history._neighbors(airports, None, to, own, np.arange(2), np.array([[True, True], [False, False]]), ["t"])
    assert len(asked) == 1
