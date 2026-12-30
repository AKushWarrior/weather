from datetime import datetime

import numpy as np

from weather import urma


def test_the_first_cell_is_where_the_files_say():
    row, column = urma.GRID.cell(np.array([19.228976]), np.array([-126.276552]))
    np.testing.assert_allclose([row[0], column[0]], [0, 0], atol=1e-6)
    # The country fits inside the grid.
    row, column = urma.GRID.cell(np.array([24.5, 49.0, 48.3, 44.8]), np.array([-81.8, -95.2, -124.7, -67.0]))
    assert (row > 0).all() and (row < urma.GRID.rows - 1).all()
    assert (column > 0).all() and (column < urma.GRID.columns - 1).all()


def test_reading_a_point_is_exact_for_a_plane():
    small = urma.Lambert(40, 50, 35.0, -100.0, 25.0, -95.0, 2539.703)
    rows, columns = np.mgrid[0:40, 0:50]
    where = np.array([35.3, 35.55]), np.array([-99.8, -99.2])
    i, j = small.cell(*where)
    np.testing.assert_allclose(small.at(3.0 * rows - 2.0 * columns, *where), 3 * i - 2 * j, atol=1e-9)


def test_local_solar_time_follows_longitude():
    shift = urma.solar_hour_shift(urma.GRID)
    row, column = (round(float(x[0])) for x in urma.GRID.cell(np.array([40.0]), np.array([-105.0])))
    assert abs(shift[row, column] + 7) < 0.01


def test_the_atlas_recovers_a_daily_cycle():
    rng = np.random.default_rng(0)
    shift = np.full((2, 2), -6.0, dtype=np.float32)
    truth = rng.normal(size=(urma.TERMS, 2, 2))
    gram, total = np.zeros((urma.TERMS, urma.TERMS, 2, 2)), np.zeros((urma.TERMS, 2, 2))
    hours = [datetime(2022, 1 + m, 1 + d, (7 * d + 3 * m) % 24) for m in range(12) for d in range(0, 28, 2)]
    for hour in hours:
        x = urma.basis(hour, shift)
        gram += x[:, None] * x[None]
        total += x * (x * truth).sum(0)
    flat = np.linalg.solve(gram.transpose(2, 3, 0, 1), total.transpose(1, 2, 0)[..., None])[..., 0]
    np.testing.assert_allclose(flat.transpose(2, 0, 1), truth, atol=1e-6)


def test_the_packed_relief_comes_back_within_half_a_step():
    small = urma.Lambert(40, 50, 35.0, -100.0, 25.0, -95.0, 2539.703)
    whole = np.random.default_rng(0).normal(0, 0.3, (3, 40, 50))
    back = urma.unpack(urma.pack(whole, small))
    assert np.abs(back - whole).max() < 0.0051
