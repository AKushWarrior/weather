import numpy as np
import polars as pl

from weather import validate


def _sums(scores: dict[str, float], groups=("seen", "unseen"), bands=range(5), weeks=40, noise=0.02, **more) -> pl.DataFrame:
    """Sums by week for methods with the mean scores given. Weather that all methods share moves each week by far more
    than the methods differ. ``more`` replaces a method's score in one band, by ``method_band``."""
    rng, rows = np.random.default_rng(0), []
    for group in groups:
        for band in bands:
            shared = rng.normal(0, 0.5, weeks)
            for method, mean in scores.items():
                if method.startswith("nbm") and band == 4:
                    continue
                at = more.get(f"{method}_{band}", mean)
                rows.append(pl.DataFrame({
                    "variable": "t", "group": group, "band": band, "blend": band < 4, "method": method, "week": np.arange(weeks), "n": 100,
                    "score": 100 * (at + shared + rng.normal(0, noise, weeks)), "error": 100.0, "inside": 80.0}))
    return pl.concat(rows)


STAGES = {"stage_1": 2.0, "stage_2": 1.9, "stage_3": 1.8, "stage_4": 1.75, "nbm_carried": 2.1, "nbm": 2.1}


def test_a_small_steady_gain_shows_through_weather_both_share():
    found = validate.compare(_sums(STAGES), "stage_2", "stage_1")
    assert found["low"] < -0.1 < found["high"] < 0


def test_a_stage_that_does_not_help_is_dropped_and_the_next_is_held_against_the_one_before():
    stage, bands = validate.choose(_sums(STAGES))
    assert stage == {"t": "stage_4"} and bands == {"t": ()}
    # Stage 3 is worse than stage 2. Stage 4 beats stage 3 but not stage 2, so neither stays.
    stage, _ = validate.choose(_sums(STAGES | {"stage_3": 2.05, "stage_4": 1.95}))
    assert stage == {"t": "stage_2"}


def test_nbm_takes_the_bands_where_it_wins_and_only_those():
    sums = _sums(STAGES, nbm_carried_0=1.5, nbm_carried_3=1.6)
    stage, bands = validate.choose(sums)
    assert bands == {"t": (0, 3)}
    made = validate.with_model(sums, stage, bands).filter(pl.col("method") == "model", pl.col("group") == "unseen")
    by = dict(made.group_by("band").agg(pl.col("score").sum() / pl.col("n").sum()).rows())
    source = {b: dict(sums.filter(band=b, group="unseen").group_by("method").agg(
        pl.col("score").sum() / pl.col("n").sum()).rows()) for b in range(5)}
    for b in range(5):
        np.testing.assert_allclose(by[b], source[b]["nbm_carried" if b in (0, 3) else "stage_4"])


def _away(local: float, habit: float = 1.8) -> pl.DataFrame:
    parts = []
    for kind, scores in (("sited", {"pooled": 2.0, "habit": habit, "bare": 1.85, "local": local}),
                         ("airport", {"pooled": 1.7, "habit": 1.7, "bare": 1.9, "local": 1.9})):
        for variable in ("t", "wind"):
            parts.append(_sums(scores, bands=[0]).drop("band").with_columns(
                variable=pl.lit(variable), kind=pl.lit(kind), place=pl.lit(1), network=pl.lit("RAWS")))
    return pl.concat(parts)


def test_the_local_layer_is_judged_away_from_airports_and_beyond_its_networks():
    assert validate.choose_local(_away(local=1.7)) == ("t", "wind")
    # It beats the airport model, but only by as much as knowing the network does.
    assert validate.choose_local(_away(local=1.8)) == ()
    row = validate.places(_away(local=1.7)).filter(variable="wind", group="unseen", kind="sited").to_dicts()[0]
    assert abs(row["difference"] + 0.15) < 0.02 and abs(row["beyond_network"] + 0.1) < 0.02
