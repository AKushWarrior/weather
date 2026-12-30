"""Changes in NBM that are not changes in the weather.

NOAA revises NBM about once a year, and a revision can move a whole channel. From January 2023 to May 2024 its wind ran
2 to 4 mph above the stations, and since May 2024 the spread it states for wind is about half again as wide. A model
that learned from one revision and reads another is wrong everywhere at once.

GEFS has kept one version since 2020. The contrast between NBM and GEFS, averaged over every station, therefore moves
little from run to run unless NBM itself has changed. A revision shows in the first run that carries it, days before any of
its forecasts can be checked. Where that contrast is wider than weather makes it, it is closed back to its usual size.

The wind and the two spreads are treated this way. The contrasts in temperature and in the chance of rain follow the
weather too closely to tell a revision from a cold week.

A spread is brought back by a factor. The wind is brought back by a number of mph, which depends on the time of day and on how
far east a place is. The revision of January 2023 raised the wind by about 2.5 mph at night and 1.7 mph by day in the first two
days of a forecast, and past the third day by 4 mph in the East and 2 mph in the West. One factor for the whole country left
the forecast 0.8 mph lower by day than by night.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import product

import numpy as np

from . import gefs, nbm

#: NBM's channel and the one of GEFS it is held against. The contrast is the log of the ratio of their means, or for the wind the
#: difference between them in mph.
CHANNELS = {"t_sd": "t_sd", "wind": "speed", "wind_sd": "speed_sd"}
#: What is read of a run: a contrast for each channel, and how much the wind's grows with every ``_WIDE`` degrees to the east.
#: The wind's own is then the one at ``_CENTER``, about the mean longitude of the stations.
READS = (*CHANNELS, "tilt")
_WIND, _TILT = READS.index("wind"), READS.index("tilt")
_CENTER, _WIDE = -95.0, 15.0
#: The least share of a light wind that is left of it.
_LEFT = 0.4
#: The first hour each contrast may be read at. It is read at the bulletin times from there on that fall at ``TIMES``, and stands
#: for the leads around their middle.
_FIRST = (9, 36, 108, 204)
SPANS = len(_FIRST)
_MIDDLE = np.array([first + 12.0 for first in _FIRST])
#: The hours, in UTC, that each contrast is read at. Bulletins for days four and on have only the ``_ALWAYS`` ones, so that day and
#: night count the same.
TIMES = (0, 6, 12, 18)
_ALWAYS = (0, 2)
#: The last hour with bulletins at all four.
_DENSE = 60
#: How wide a contrast must be, in deviations over the four spans, to count as a revision. The widest in the 27 months before
#: NBM first changed was 2.8, and the two revisions since opened ones of 4.9 and more.
LIMIT = 3.4
#: Fewer reference runs than this can't say what is usual.
_LEAST = 60


def hours_read(run: datetime) -> np.ndarray:
    """``(spans, TIMES)``: the hours after the start of a GEFS run at which its contrasts are read, or -1 for none."""
    hours = np.array([[first + (time - run.hour - first) % 24 for time in TIMES] for first in _FIRST])
    return np.where((hours <= _DENSE) | np.isin(np.arange(len(TIMES)), _ALWAYS), hours, -1)


def _east(longitude: np.ndarray) -> np.ndarray:
    return np.clip((longitude - _CENTER) / _WIDE, -2, 2)


def contrast(run: datetime, hours: np.ndarray, blend: np.ndarray, steps: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """``(spans, TIMES, READS)`` for one run, with NaN where a bulletin or a step is missing.

    ``blend`` is ``(hours, nbm.FIELDS, stations)``, with ``hours`` counted from the start of the GEFS run, and ``steps`` is
    ``(gefs.STEPS, gefs.NAMES, stations)``. Both are in US units.
    """
    out = np.full((SPANS, len(TIMES), len(READS)), np.nan)
    at = {int(h): i for i, h in enumerate(hours)}
    step = {int(s): i for i, s in enumerate(gefs.STEPS)}
    for (i, j), hour in np.ndenumerate(hours_read(run)):
        if int(hour) not in at:
            continue
        for k, (ours, theirs) in enumerate(CHANNELS.items()):
            a, b = blend[at[int(hour)], nbm.FIELDS.index(ours)], steps[step[int(hour)], gefs.NAMES.index(theirs)]
            both = np.isfinite(a) & np.isfinite(b)
            if both.mean() <= 0.3:
                continue
            if ours == "wind":
                line = np.stack([np.ones(both.sum()), _east(longitude[both])], axis=1)
                out[i, j, [_WIND, _TILT]] = np.linalg.lstsq(line, (a - b)[both].astype(float), rcond=None)[0]
            else:
                out[i, j, k] = np.log(max(a[both].mean(), 0.1) / max(b[both].mean(), 0.1))
    return out


def _season(init: np.ndarray) -> np.ndarray:
    """The columns a usual contrast is written on: a constant, the time of year, and which of the day's four runs it is."""
    year = 2 * np.pi * (np.asarray(init) / 24 % 365.2425) / 365.2425
    day = 2 * np.pi * (np.asarray(init) % 24) / 24
    return np.stack([np.ones(len(year)), np.cos(year), np.sin(year), np.cos(day), np.sin(day), np.cos(2 * day)], axis=1)


def _whole(seen: np.ndarray) -> np.ndarray:
    """``(runs, spans, READS)``: the mean over the times that every span has, or NaN if one is missing."""
    return seen[:, :, list(_ALWAYS)].mean(2)


@dataclass(frozen=True)
class Drift:
    """The usual contrast in each span and time of day, and how far weather alone moves the mean of a span. The wind's tilt goes
    by the wind's revisions."""

    usual: np.ndarray  # (columns of ``_season``, spans, TIMES, READS)
    spread: np.ndarray  # (spans, READS)

    @classmethod
    def fit(cls, init: np.ndarray, seen: np.ndarray) -> Drift:
        """``seen`` is ``(runs, spans, TIMES, READS)`` for runs in order of ``init``.

        The reference is the first year and every later run like it. Any one revision would serve, because all the
        others are brought to it.
        """
        x, whole = _season(init), _whole(seen)
        usual = np.zeros((x.shape[1], *seen.shape[1:]))
        spread = np.full(whole.shape[1:], np.inf)
        pull = np.diag([0.0, *np.ones(x.shape[1] - 1)])
        # Less than a year of runs can't fix a yearly cycle, so it is pulled toward none.
        usually = lambda rows, y: np.linalg.solve(x[rows].T @ x[rows] + 5 * pull, x[rows].T @ y[rows])
        for k in range(len(CHANNELS)):
            held = np.isfinite(whole[:, :, k]).all(1)
            alike = held & (init < init[held][0] + 24 * 365 if held.any() else False)
            for _ in range(10):
                if alike.sum() < _LEAST:
                    break
                left = whole[:, :, k] - x @ usually(alike, whole[:, :, k])
                spread[:, k] = np.sqrt((left[alike] ** 2).mean(0))
                before, alike = alike, held & (_size(left, spread[:, k]) < LIMIT)
                if (alike == before).all():
                    break
            if alike.sum() < _LEAST:
                continue
            for i, j, what in product(range(SPANS), range(len(TIMES)), (k, _TILT) if k == _WIND else (k,)):
                rows = alike & np.isfinite(seen[:, i, j, what])
                usual[:, i, j, what] = usually(rows, seen[:, i, j, what]) if rows.sum() >= _LEAST else np.nan
        return cls(usual, spread)

    def excess(self, init: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """``(runs, spans, TIMES, READS)``: what to take off each channel or its log, which is zero for a usual run.

        A time without bulletins takes the mean of its span, and a span without any the mean of the others. A run whose contrast
        could not be read takes the excess of the run before it.
        """
        left = seen - np.einsum("rc,cstk->rstk", _season(init), self.usual)
        out, wholes = np.zeros_like(left), _whole(left)
        for k in range(len(READS)):
            whole, judge = wholes[:, :, k], _WIND if k == _TILT else k
            known = np.isfinite(whole)
            read = known.any(1)
            mean = np.where(known, whole, 0.0).sum(1, keepdims=True) / np.maximum(known.sum(1, keepdims=True), 1)
            filled = np.where(np.isfinite(left[:, :, :, k]), left[:, :, :, k], np.where(known, whole, mean)[:, :, None])
            out[:, :, :, k] = filled * (_size(wholes[:, :, judge], self.spread[:, judge]) >= LIMIT)[:, None, None]
            last = np.maximum.accumulate(np.where(read, np.arange(len(read)), -1))
            out[:, :, :, k] = np.where(last[:, None, None] >= 0, out[np.maximum(last, 0), :, :, k], 0.0)
        return out


def _size(left: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """The size of each run's contrasts, in deviations over its spans."""
    known = np.isfinite(left)
    return np.sqrt((np.where(known, left, 0.0) ** 2 / spread**2).sum(1) / np.maximum(known.sum(1), 1))


def settle(frame: dict[str, np.ndarray], run: np.ndarray, excess: np.ndarray, start: np.ndarray, longitude: np.ndarray) -> None:
    """Take the excess out of every NBM column of ``frame``. For each case, ``run`` gives its row in ``excess``, ``start`` the
    hour, in UTC, that its run started at, and ``longitude`` its place."""
    if not excess.any():
        return
    middle = frame["lead"] + 1.5
    lead = np.clip(middle, _MIDDLE[0], _MIDDLE[-1])
    low = np.clip(np.searchsorted(_MIDDLE, lead, side="right") - 1, 0, len(_MIDDLE) - 2)
    share = ((lead - _MIDDLE[low]) / (_MIDDLE[low + 1] - _MIDDLE[low])).astype(np.float32)
    # The contrasts are means over the country, so a place reads them by its own time of day against that at the center.
    time = ((start + middle + (longitude - _CENTER) / 15) % 24 / 6).astype(np.float32)
    early = np.floor(time).astype(int)
    part, early, late = time - early, early % len(TIMES), (early + 1) % len(TIMES)

    def read(what: int) -> np.ndarray:
        held = excess[:, :, :, what].astype(np.float32)
        at = lambda span: (1 - part) * held[run, span, early] + part * held[run, span, late]
        return (1 - share) * at(low) + share * at(low + 1)

    for k, name in enumerate(CHANNELS):
        by = read(k) + (read(_TILT) * _east(longitude).astype(np.float32) if name == "wind" else 0)
        for source in ("nbm", "far", "own"):
            if (column := f"{source}_{name}") in frame:
                was = frame[column]
                frame[column] = np.maximum(was - by, _LEFT * was) if name == "wind" else was * np.exp(-by)
