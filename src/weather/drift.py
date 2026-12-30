"""Changes in NBM that are not changes in the weather.

NOAA revises NBM about once a year, and a revision can move a whole channel. From January 2023 to May 2024 its wind ran
2 to 4 mph above the stations, and since May 2024 the spread it states for wind is about half again as wide. A model
that learned from one revision and reads another is wrong everywhere at once.

GEFS has kept one version since 2020. The contrast between NBM and GEFS, averaged over every station, therefore moves
little from run to run unless NBM itself has changed. A revision shows in the first run that carries it, days before any of
its forecasts can be checked. Where that contrast is wider than weather makes it, it is closed back to its usual size.

The wind and the two spreads are treated this way. The contrasts in temperature and in the chance of rain follow the
weather too closely to tell a revision from a cold week.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from . import gefs, nbm

#: NBM's channel and the one of GEFS it is held against. The contrast is the log of the ratio of their means.
CHANNELS = {"t_sd": "t_sd", "wind": "speed", "wind_sd": "speed_sd"}
#: The first hour each contrast may be read at. It is read at the two bulletin times from there on that fall at 00 and 12 UTC,
#: so that day and night count the same, and stands for the leads around their middle.
_FIRST = (9, 36, 108, 204)
SPANS = len(_FIRST)
_MIDDLE = np.array([first + 12.0 for first in _FIRST])
#: How wide a contrast must be, in deviations over the four spans, to count as a revision. The widest in the 21 months before
#: NBM first changed was 2.7, and the two revisions since opened ones of 4.3 and more.
LIMIT = 3.4
#: Fewer reference runs than this can't say what is usual.
_LEAST = 60


def hours_read(run: datetime) -> np.ndarray:
    """``(spans, 2)``: the hours after the start of a GEFS run at which its contrasts are read."""
    return np.array([[h, h + 12] for h in (first + (-(run.hour + first)) % 12 for first in _FIRST)])


def contrast(run: datetime, hours: np.ndarray, blend: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """``(spans, CHANNELS)`` for one run, with NaN where a bulletin or a step is missing.

    ``blend`` is ``(hours, nbm.FIELDS, stations)``, with ``hours`` counted from the start of the GEFS run, and ``steps`` is
    ``(gefs.STEPS, gefs.NAMES, stations)``. Both are in US units.
    """
    out = np.full((SPANS, len(CHANNELS)), np.nan)
    at = {int(h): i for i, h in enumerate(hours)}
    step = {int(s): i for i, s in enumerate(gefs.STEPS)}
    for i, pair in enumerate(hours_read(run)):
        if not all(int(h) in at for h in pair):
            continue
        for k, (ours, theirs) in enumerate(CHANNELS.items()):
            a = np.stack([blend[at[int(h)], nbm.FIELDS.index(ours)] for h in pair])
            b = np.stack([steps[step[int(h)], gefs.NAMES.index(theirs)] for h in pair])
            both = np.isfinite(a) & np.isfinite(b)
            if both.mean() > 0.3:
                out[i, k] = np.log(max(a[both].mean(), 0.1) / max(b[both].mean(), 0.1))
    return out


def _season(init: np.ndarray) -> np.ndarray:
    """The columns a usual contrast is written on: a constant, the time of year, and which of the day's four runs it is."""
    year = 2 * np.pi * (np.asarray(init) / 24 % 365.2425) / 365.2425
    day = 2 * np.pi * (np.asarray(init) % 24) / 24
    return np.stack([np.ones(len(year)), np.cos(year), np.sin(year), np.cos(day), np.sin(day), np.cos(2 * day)], axis=1)


@dataclass(frozen=True)
class Drift:
    """The usual contrast in each span and channel, and how far weather alone moves it."""

    usual: np.ndarray  # (columns of ``_season``, spans, CHANNELS)
    spread: np.ndarray  # (spans, CHANNELS)

    @classmethod
    def fit(cls, init: np.ndarray, seen: np.ndarray) -> Drift:
        """``seen`` is ``(runs, spans, CHANNELS)`` for runs in order of ``init``.

        The reference is the first year and every later run like it. Any one revision would serve, because all the
        others are brought to it.
        """
        x = _season(init)
        usual = np.zeros((x.shape[1], *seen.shape[1:]))
        spread = np.full(seen.shape[1:], np.inf)
        pull = np.diag([0.0, *np.ones(x.shape[1] - 1)])
        for k in range(seen.shape[2]):
            held = np.isfinite(seen[:, :, k]).all(1)
            alike = held & (init < init[held][0] + 24 * 365 if held.any() else False)
            for _ in range(10):
                if alike.sum() < _LEAST:
                    break
                a, b = x[alike], seen[alike, :, k]
                # Less than a year of runs can't fix a yearly cycle, so it is pulled toward none.
                usual[:, :, k] = np.linalg.solve(a.T @ a + 5 * pull, a.T @ b)
                spread[:, k] = np.sqrt(((b - a @ usual[:, :, k]) ** 2).mean(0))
                before, alike = alike, held & (_size(seen[:, :, k] - x @ usual[:, :, k], spread[:, k]) < LIMIT)
                if (alike == before).all():
                    break
        return cls(usual, spread)

    def excess(self, init: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """``(runs, spans, CHANNELS)``: what to take off the log of each channel, which is zero for a usual run.

        A run whose contrast could not be read takes the excess of the run before it.
        """
        left = seen - np.einsum("rc,csk->rsk", _season(init), self.usual)
        out = np.zeros_like(left)
        for k in range(left.shape[2]):
            read = np.isfinite(left[:, :, k]).any(1)
            filled = np.where(np.isfinite(left[:, :, k]), left[:, :, k], 0.0)
            count = np.isfinite(left[:, :, k]).sum(1, keepdims=True)
            filled = np.where(np.isfinite(left[:, :, k]), filled, filled.sum(1, keepdims=True) / np.maximum(count, 1))
            out[:, :, k] = filled * (_size(left[:, :, k], self.spread[:, k]) >= LIMIT)[:, None]
            last = np.maximum.accumulate(np.where(read, np.arange(len(read)), -1))
            out[:, :, k] = np.where(last[:, None] >= 0, out[np.maximum(last, 0), :, k], 0.0)
        return out


def _size(left: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """The size of each run's contrasts, in deviations over its spans."""
    known = np.isfinite(left)
    return np.sqrt((np.where(known, left, 0.0) ** 2 / spread**2).sum(1) / np.maximum(known.sum(1), 1))


def settle(frame: dict[str, np.ndarray], run: np.ndarray, excess: np.ndarray) -> None:
    """Take the excess out of every NBM column of ``frame``. ``run`` gives each case's row in ``excess``."""
    if not excess.any():
        return
    lead = np.clip(frame["lead"] + 1.5, _MIDDLE[0], _MIDDLE[-1])
    low = np.clip(np.searchsorted(_MIDDLE, lead, side="right") - 1, 0, len(_MIDDLE) - 2)
    share = ((lead - _MIDDLE[low]) / (_MIDDLE[low + 1] - _MIDDLE[low])).astype(np.float32)
    for k, name in enumerate(CHANNELS):
        held = excess[:, :, k].astype(np.float32)
        by = np.exp(-(1 - share) * held[run, low] - share * held[run, low + 1])
        for source in ("nbm", "far", "own"):
            if f"{source}_{name}" in frame:
                frame[f"{source}_{name}"] = frame[f"{source}_{name}"] * by
