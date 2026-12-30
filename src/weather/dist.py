"""The two parent distributions, and how each is scored.

The score is the continuous ranked probability score (CRPS). It is the mean absolute error of a single number,
extended to a whole distribution, so lower is better and it reads in the variable's own units.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri

_ROOT_PI = np.sqrt(np.pi)
#: The lowest location a truncated normal is given, in scales below zero. Past it, what is left above zero is a sliver
#: of the tail and the formulas divide by almost nothing.
_LOWEST = -3.0


def _phi(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def normal_crps(y: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The score, and its slope in ``mean`` and ``sd``."""
    z = (y - mean) / sd
    below, density = 2 * ndtr(z) - 1, 2 * _phi(z) - 1 / _ROOT_PI
    return sd * (z * below + density), -below, density


def truncated_crps(y: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The same for a normal cut off below zero, from Thorarinsdottir and Gneiting (2010)."""
    held = mean < _LOWEST * sd
    m = np.where(held, _LOWEST, mean / sd)
    z = y / sd - m
    p, q, below, density = ndtr(m), _phi(m), ndtr(z), _phi(z)
    top = z * p * (2 * below + p - 2) + 2 * density * p - ndtr(np.sqrt(2) * m) / _ROOT_PI
    g = top / p**2
    by_z = (2 * below + p - 2) / p
    top_m = q * z * (2 * below + p - 2) + z * p * q + 2 * density * q - np.sqrt(2) * _phi(np.sqrt(2) * m) / _ROOT_PI
    by_m = top_m / p**2 - 2 * q * top / p**3
    return sd * g, np.where(held, 0.0, by_m - by_z), np.where(held, g - y / sd * by_z, g - z * by_z - m * by_m)


def normal_cdf(y: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ndtr((y - mean) / sd)


def truncated_cdf(y: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    floor = ndtr(-np.maximum(mean / sd, _LOWEST))
    return np.clip((ndtr(y / sd - np.maximum(mean / sd, _LOWEST)) - floor) / (1 - floor), 0, 1)


def normal_quantile(p: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return mean + sd * ndtri(p)


def truncated_quantile(p: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    m = np.maximum(mean / sd, _LOWEST)
    floor = ndtr(-m)
    return np.maximum(sd * (m + ndtri(floor + p * (1 - floor))), 0)


CRPS = {"t": normal_crps, "wind": truncated_crps}
CDF = {"t": normal_cdf, "wind": truncated_cdf}
QUANTILE = {"t": normal_quantile, "wind": truncated_quantile}

#: Probability levels a distribution is held at. They crowd toward the tails, where a coarse grid would lose the most.
LEVELS = ndtr(np.linspace(-3.2, 3.2, 65))


def quantile_crps(y: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """CRPS of a distribution held as its quantiles at ``LEVELS``, along the last axis.

    It is twice the integral of the pinball loss over probability. The ends hold the outermost quantile, and the
    probability past them is 0.07 percent on each side.
    """
    miss = np.asarray(y)[..., None] - quantiles
    loss = np.where(miss > 0, LEVELS * miss, (LEVELS - 1) * miss)
    inner = ((loss[..., 1:] + loss[..., :-1]) / 2 * np.diff(LEVELS)).sum(-1)
    return 2 * (inner + loss[..., 0] * LEVELS[0] / 2 + loss[..., -1] * (1 - LEVELS[-1]) / 2)


#: ``LEVELS`` as normal scores, which are evenly spaced.
SCORES = np.linspace(-3.2, 3.2, 65)


def at_levels(quantiles: np.ndarray, wanted) -> list[np.ndarray]:
    """The quantiles at other levels, by a straight line in the normal score. Past the ends, the last line goes on."""
    out = []
    for level in np.atleast_1d(wanted):
        place = (ndtri(level) - SCORES[0]) / (SCORES[1] - SCORES[0])
        low = int(np.clip(np.floor(place), 0, len(SCORES) - 2))
        out.append(quantiles[..., low] + (place - low) * (quantiles[..., low + 1] - quantiles[..., low]))
    return out


def level_of(quantiles: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The probability of at most ``value``: the inverse of ``at_levels``."""
    value = np.broadcast_to(value, quantiles.shape[:-1])
    low = np.clip((quantiles <= value[..., None]).sum(-1) - 1, 0, len(SCORES) - 2)
    left = np.take_along_axis(quantiles, low[..., None], -1)[..., 0]
    right = np.take_along_axis(quantiles, low[..., None] + 1, -1)[..., 0]
    place = low + (value - left) / np.maximum(right - left, 1e-9)
    return ndtr(SCORES[0] + place * (SCORES[1] - SCORES[0]))


def mean_of(quantiles: np.ndarray) -> np.ndarray:
    """The mean of a distribution held as its quantiles."""
    inner = ((quantiles[..., 1:] + quantiles[..., :-1]) / 2 * np.diff(LEVELS)).sum(-1)
    return inner + quantiles[..., 0] * LEVELS[0] + quantiles[..., -1] * (1 - LEVELS[-1])


def log_loss(wet: np.ndarray, chance: np.ndarray) -> np.ndarray:
    chance = np.clip(chance, 1e-6, 1 - 1e-6)
    return -np.where(wet > 0.5, np.log(chance), np.log1p(-chance))


def brier(wet: np.ndarray, chance: np.ndarray) -> np.ndarray:
    return (wet - chance) ** 2
