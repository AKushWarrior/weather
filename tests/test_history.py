"""The readers of past weather, and what is made of them, without a network."""

import struct
import zlib
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from weather import era5, gefs, history, net, past
from weather.place import Sites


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

    def nearest(self, sites, count=16):
        return np.array([0, 1])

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
    monkeypatch.setattr(history.aorc, "years", lambda: tuple(range(1979, 2026)))
    monkeypatch.setattr(history.aorc, "analysis", lambda y, hours, sites, names, wanted=None: np.stack(
        [np.full((len(hours), len(sites)), {"t": 20.0, "u": 0.0, "v": 4.0, "rain": 25.4}[k]) for k in names], axis=1))
    seen = {"t": np.full((2, 2), 99.0), "wind": np.full((2, 2), np.nan), "vector": np.full((2, 2, 2), np.nan)}
    monkeypatch.setattr(history, "_readings", lambda table, near, hours: seen)
    n = 3
    ground = pl.DataFrame({"latitude": [40.0, 41, 42], "longitude": [-100.0, -99, -98], "elevation": [1.0] * 3,
                           "relative_elevation": [0.0] * 3, "slope": [0.0] * 3, "coastal": [0.0] * 3, "roughness": [0.1] * 3})
    sites = Sites(*(np.zeros(n) for _ in range(6)))
    monkeypatch.setattr(history.Sites, "of", classmethod(lambda cls, table: sites))
    start = int((datetime(year, 6, 1) - datetime(1970, 1, 1)).total_seconds() // 3600)
    out = history.reconstruct({"ERA5": Made, "AORC": Made}, ground, sites, np.zeros((n, 1)), np.array([-1, 1, -1]), {},
                              np.array([start, start + 1]))
    mph = 2.23694
    t, wind = 68.0 if sources[0] == "AORC" else 50.0, (4 if sources[1] == "AORC" else 2) * mph
    np.testing.assert_allclose(out["t"][:, [0, 2]], t, rtol=1e-4)
    # The second point is at a station, whose reading stands.
    np.testing.assert_allclose(out["t"][:, 1], 99.0)
    np.testing.assert_allclose(out["wind"], wind, rtol=1e-4)
    np.testing.assert_allclose(out["open"], 2 * mph, rtol=1e-4)
    np.testing.assert_allclose(out["vector"][1], -wind, rtol=1e-4)
    np.testing.assert_allclose(out["rain"], 1.0, rtol=1e-4)
    assert (out["t_from"][0], out["wind_from"][0], out["open_from"][0]) == (*sources, "ERA5")


def test_plain_turns_an_analysis_into_the_units_of_the_readings():
    out = past.plain(np.array([[[10.0], [3.0], [4.0]]]))
    assert out["t"][0, 0] == pytest.approx(50)
    assert out["wind"][0, 0] == pytest.approx(5 * 2.23694, rel=1e-4)
    np.testing.assert_allclose(out["vector"][:, 0, 0], [-3 * 2.23694, -4 * 2.23694], rtol=1e-4)
