import numpy as np
import pytest

from weather import direction
from weather.direction import Evidence, Family


def _draws(center, kappa, seed=0):
    return center + np.random.default_rng(seed).vonmises(0, np.maximum(kappa, 1e-9))


def test_the_score_is_the_circular_crps():
    """Against its definition, worked out from draws: the mean distance to the outcome less half the mean distance
    between two draws."""
    family, rng = direction.von_mises(), np.random.default_rng(0)
    gap = lambda a, b: np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)
    for kappa, miss in ((0.0, 1.0), (0.7, 2.9), (4.0, 0.3), (60.0, -0.5)):
        a, b = rng.vonmises(0, kappa, 400_000), rng.vonmises(0, kappa, 400_000)
        by_hand = np.degrees(gap(a, miss).mean() - gap(a, b).mean() / 2)
        assert abs(family.score(np.array([kappa]), np.array([miss]))[0] - by_hand) < 0.25


def test_the_families_cover_what_they_claim():
    rng = np.random.default_rng(1)
    ratio = 1.7
    vector = rng.normal(0, 1, (2, 300_000)) + np.array([[0.0], [ratio]])
    miss = np.arctan2(*vector)
    share = direction.of_normal_vector().share(np.full(len(miss), ratio), miss)
    np.testing.assert_allclose(np.quantile(share, [0.2, 0.5, 0.8]), [0.2, 0.5, 0.8], atol=0.01)
    share = direction.von_mises().share(np.full(200_000, 3.0), rng.vonmises(0, 3.0, 200_000))
    np.testing.assert_allclose(np.quantile(share, [0.2, 0.5, 0.8]), [0.2, 0.5, 0.8], atol=0.01)


def test_a_sharper_right_forecast_scores_better():
    family, miss = direction.von_mises(), np.zeros(4)
    score = family.score(np.array([0.0, 1.0, 5.0, 50.0]), miss)
    assert (np.diff(score) < 0).all() and score[0] == pytest.approx(45, abs=0.1)


def test_a_needle_finds_the_weight_of_each_source_and_a_turn():
    rng, n = np.random.default_rng(2), 60_000
    lead = rng.integers(7, 382, n)
    a, b = rng.uniform(-np.pi, np.pi, n), rng.uniform(-np.pi, np.pi, n)
    ea, eb = (np.stack([np.sin(x), np.cos(x)]) for x in (a, b))
    eta = 3.0 * ea + 1.0 * eb + 0.6 * direction.clockwise(ea)
    truth = _draws(np.arctan2(*eta), np.hypot(*eta), 3)
    truth = np.stack([np.sin(truth), np.cos(truth)])
    found = direction.fit(Evidence(lead, {"a": ea, "b": eb, "turn": direction.clockwise(ea)}), truth, np.ones(n))
    for name, value in (("a", 3.0), ("b", 1.0), ("turn", 0.6)):
        np.testing.assert_allclose(found.smooth[name].mean(), value, atol=0.12)


def test_the_spread_learns_tails_that_a_von_mises_lacks():
    rng, n = np.random.default_rng(4), 80_000
    sure = rng.uniform(0.3, 0.95, n)
    miss = np.where(rng.random(n) < 0.1, rng.uniform(-np.pi, np.pi, n), rng.vonmises(0, direction.concentration(sure)))
    lead, mode = np.full(n, 30), np.zeros(n, int)
    learned = direction.Spread.fit(sure[::2], miss[::2], lead[::2], mode[::2])
    for rows, family in learned.groups(lead[1::2], mode[1::2]):
        assert isinstance(family, Family)
        assert abs((family.share(sure[1::2][rows], miss[1::2][rows]) <= 0.8).mean() - 0.8) < 0.01
        assert family.score(sure[1::2], miss[1::2]).mean() < direction.by_cosine().score(sure[1::2], miss[1::2]).mean()


def test_a_turn_moves_the_center_clockwise():
    center, sure = direction._turn(np.array([[0.0], [2.0]]), np.zeros(1), np.array([0.3]))
    assert 0 < direction.degrees(center)[0] < 90
    assert sure[0] > direction.resultant(np.array([2.0]))[0]
    np.testing.assert_allclose(np.degrees(direction.off(center, np.array([[1.0], [0.0]]))), 90 - direction.degrees(center))


def test_a_bearing_reads_across_north():
    from weather.model import Bearing

    below = np.interp(direction.EDGES, [0, 40, 180], [0, 1, 1])[None, None].repeat(2, axis=1)  # flat within 40 degrees
    held = Bearing(np.array([[350.0, 100.0]]), below)
    start, end = held.arc(0.5)
    np.testing.assert_allclose((start, end), [[[330, 80]], [[10, 120]]])
    np.testing.assert_allclose(held.chance(315, 45), [[(35 + 40) / 80, 0]], atol=1e-9)
    np.testing.assert_allclose(held.chance(45, 315), [[5 / 80, 1]], atol=1e-9)


def test_a_bend_is_found_and_kept():
    """A country whose ground turns the wind 20 degrees and adds a breeze gives both back, and the file keeps them."""
    from weather import urma

    rng, runs, rows, columns = np.random.default_rng(5), 400, 8, 12
    around = rng.normal(0, 8, (runs, 2))
    x = np.concatenate([around, np.ones((runs, 1)), rng.normal(0, 0.7, (runs, urma.TERMS - 1))], axis=1)
    turned = np.radians(20)
    matrix = np.array([[np.cos(turned) - 1, -np.sin(turned)], [np.sin(turned), np.cos(turned) - 1]])
    left = around @ matrix + np.array([1.5, -0.5]) + rng.normal(0, 0.5, (runs, 2))
    gram = np.broadcast_to((x.T @ x)[:, :, None, None], (urma.BENDS, urma.BENDS, rows // 4, columns // 4)).astype(np.float32)
    sums = np.broadcast_to((x.T @ left)[:, :, None, None], (urma.BENDS, 2, rows, columns)).astype(np.float32)
    found = urma.solve_bend(gram, sums)
    np.testing.assert_allclose(found[:2, :, 5, 7], matrix, atol=0.02)
    np.testing.assert_allclose(found[2, :, 5, 7], [1.5, -0.5], atol=0.1)


def test_a_bend_turns_the_wind_around_a_point():
    from types import SimpleNamespace

    from weather import learn, urma

    ground = SimpleNamespace(sites=SimpleNamespace(longitude=np.array([-90.0])), bend=np.zeros((1, urma.BENDS, 2)))
    ground.bend[0, :2] = [[0, 0], [0.5, 0]]  # a wind from the north is drawn toward the east
    ground.bend[0, 2] = [0, 1]
    one = np.zeros(1, int)
    batch = learn.Batch({"init": one + 450_000, "lead": one + 24}, one, one, one)
    np.testing.assert_allclose(direction.bent(batch, ground, np.array([[0.0], [10.0]])), [[5.0], [11.0]])
