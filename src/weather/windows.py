"""Forecasts and observations over the windows that forecasts are asked for.

A window is a run of whole hours, three by default, that can start at any hour. Forecast steps are 3 or 6 hours apart
and never line up with every window, so a window's value is the mean over it of the line drawn between steps.
Precipitation comes in buckets, and a window takes from each bucket the share of it that overlaps.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import gefs

#: Where each precipitation bucket starts.
_STARTS = np.concatenate([[0], gefs.STEPS[:-1]])


def line_weights(knots: np.ndarray, start: np.ndarray, width: float) -> np.ndarray:
    """``(windows, knots)`` weights that give the mean over ``[start, start + width]`` of the line through ``knots``.

    The mean is exact. A window that reaches past either end of the knots gets no weights, only NaN, because holding
    the last value would pass off a guess as a forecast.
    """
    knots = np.asarray(knots, dtype=float)
    start = np.atleast_1d(np.asarray(start, dtype=float))
    out = np.zeros((len(start), len(knots)))
    for k in range(len(knots) - 1):
        left, right = knots[k], knots[k + 1]
        a, b = np.maximum(start, left), np.minimum(start + width, right)
        overlap = np.maximum(b - a, 0.0)
        middle = ((a + b) / 2 - left) / (right - left)
        out[:, k] += np.where(overlap > 0, overlap * (1 - middle), 0) / width
        out[:, k + 1] += np.where(overlap > 0, overlap * middle, 0) / width
    out[(start < knots[0]) | (start + width > knots[-1])] = np.nan
    return out


@lru_cache(maxsize=8)
def forecast_weights(first: int, last: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """``(line, bucket)`` weights over ``gefs.STEPS`` for windows that start at each hour from ``first`` to ``last``."""
    start = np.arange(first, last + 1)
    line = line_weights(gefs.STEPS, start, width)
    overlap = np.minimum(start[:, None] + width, gefs.STEPS[None]) - np.maximum(start[:, None], _STARTS[None])
    bucket = np.maximum(overlap, 0) / (gefs.STEPS - _STARTS)[None]
    return line, bucket


def observed(hourly: np.ndarray, start: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean temperature, mean wind, and total rain over windows, from ``(hours, fields, stations)`` readings.

    ``start`` indexes the hours. A mean takes the readings at both ends at half weight and those between at full, and
    needs all but one of them. Rain takes the hourly totals that end inside the window and needs every one.
    """
    start = np.asarray(start)
    weight = np.ones(width + 1)
    weight[[0, -1]] = 0.5
    block = hourly[start[:, None] + np.arange(width + 1)[None]]  # windows, readings, fields, stations
    there = np.isfinite(block[:, :, :2])
    share = there * weight[None, :, None, None]
    means = np.nansum(block[:, :, :2] * weight[None, :, None, None], axis=1) / np.maximum(share.sum(1), 1e-9)
    means[there.sum(1) < width] = np.nan
    rain = block[:, 1:, 2].sum(1)
    return means[:, 0], means[:, 1], rain
