"""Stage 1 and stage 2: a statistical forecast whose coefficients vary smoothly with lead time.

The location is a base plus a sum of terms, and the log of the scale is another sum. A term's coefficient is a spline
in the lead, so one model covers every lead and a lead with few cases borrows from its neighbors. Everything is fitted
at once by the score the forecasts are judged on.

A richer model starts from a simpler one and is pulled back toward it by a ridge. A term that earns nothing stays at
zero, and the forecast is then the simpler model's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

from . import dist

#: Interior knots in hours. They are close together where skill falls fastest.
_KNOTS = (24.0, 60.0, 120.0, 200.0, 280.0)
_ENDS = (6.0, 384.0)


def spline(lead: np.ndarray) -> np.ndarray:
    """``(cases, SPLINES)`` quadratic B-splines on the square root of the lead. They are never negative and sum to one."""
    root = np.sqrt(np.clip(np.asarray(lead, dtype=float), *_ENDS))
    low, high = np.sqrt(_ENDS)
    knots = np.r_[[low] * 3, np.sqrt(_KNOTS), [high] * 3]
    return BSpline.design_matrix(np.clip(root, low, high - 1e-9), knots, 2).toarray().astype(np.float32)


SPLINES = len(_KNOTS) + 3


@dataclass(frozen=True)
class Terms:
    """What a parent reads for a set of cases.

    Each value is a vector over cases. A term in ``smooth`` or ``scale`` gets a spline of coefficients, and one in
    ``fixed`` a single coefficient.
    """

    lead: np.ndarray
    base: np.ndarray
    smooth: dict[str, np.ndarray]
    scale: dict[str, np.ndarray]
    fixed: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.lead)

    def __getitem__(self, keep) -> Terms:
        cut = lambda d: {k: v[keep] for k, v in d.items()}
        return Terms(self.lead[keep], self.base[keep], cut(self.smooth), cut(self.scale), cut(self.fixed))


@dataclass(frozen=True)
class Parent:
    """Fitted coefficients, by term: ``(SPLINES,)`` for a smooth term and ``(1,)`` for a fixed one."""

    variable: str
    location: dict[str, np.ndarray]
    scale: dict[str, np.ndarray]

    def _sums(self, terms: Terms) -> tuple[np.ndarray, np.ndarray]:
        b = spline(terms.lead)
        where = terms.base.astype(np.float64).copy()
        for name, value in terms.smooth.items():
            if name in self.location:
                where += (b @ self.location[name]) * value
        for name, value in terms.fixed.items():
            if name in self.location:
                where += self.location[name][0] * value
        size = np.zeros(len(terms))
        for name, value in terms.scale.items():
            if name in self.scale:
                size += (b @ self.scale[name]) * value
        return where, size

    def predict(self, terms: Terms) -> tuple[np.ndarray, np.ndarray]:
        """Location and scale. For rain, the location is the log odds and the scale is one."""
        where, size = self._sums(terms)
        return where, np.exp(np.clip(size, -4, 5))

    def weight(self, name: str, lead: np.ndarray) -> np.ndarray:
        """The coefficient of one location term at each lead."""
        return spline(lead) @ self.location[name]


def fit(variable: str, terms: Terms, y: np.ndarray, weight: np.ndarray | None = None, prior: Parent | None = None,
        ridge: float = 1e-4, steps: int = 200) -> Parent:
    """Fit by minimum CRPS, or by log loss for ``wet``.

    ``ridge`` is the penalty on a coefficient's squared distance from ``prior`` (or from zero), for each case and with
    every term scaled to unit variance. It is in units of the score.
    """
    for name, value in {"lead": terms.lead, "base": terms.base, **terms.smooth, **terms.fixed, **terms.scale}.items():
        if not np.isfinite(value).all():
            raise ValueError(f"the {variable} fit was given {(~np.isfinite(value)).sum()} missing values of {name!r}")
    b = spline(terms.lead)
    weight = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
    weight = weight / weight.sum()

    def columns(smooth: dict, fixed: dict) -> tuple[np.ndarray, list, np.ndarray]:
        blocks, names, sizes = [], [], []
        for name, value in smooth.items():
            size = float(np.sqrt((weight * value.astype(float) ** 2).sum())) or 1.0
            blocks.append(b * (value / size).astype(np.float32)[:, None])
            names.append((name, SPLINES)), sizes.extend([size] * SPLINES)
        for name, value in fixed.items():
            size = float(np.sqrt((weight * value.astype(float) ** 2).sum())) or 1.0
            blocks.append((value / size).astype(np.float32)[:, None])
            names.append((name, 1)), sizes.append(size)
        return np.concatenate(blocks, axis=1) if blocks else np.zeros((len(y), 0), np.float32), names, np.array(sizes)

    xl, names_l, size_l = columns(terms.smooth, terms.fixed)
    wet = variable == "wet"
    xs, names_s, size_s = columns({} if wet else terms.scale, {})
    k = xl.shape[1]

    def gather(held: dict | None, names: list) -> np.ndarray:
        return np.concatenate([held[n] if held and n in held else np.zeros(m) for n, m in names]) if names else np.zeros(0)

    center = np.r_[gather(prior.location if prior else None, names_l) * size_l,
                   gather(prior.scale if prior else None, names_s) * size_s]
    y = np.asarray(y, dtype=np.float64)
    base = terms.base.astype(np.float64)

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        where = base + xl @ theta[:k].astype(np.float32)
        pull = theta - center
        penalty = ridge * (pull**2).sum()
        if wet:
            chance = 1 / (1 + np.exp(-np.clip(where, -30, 30)))
            value = (weight * dist.log_loss(y, chance)).sum()
            slope = xl.T @ (weight * (chance - y)).astype(np.float32)
            return float(value + penalty), slope.astype(float) + 2 * ridge * pull
        sd = np.exp(np.clip(xs @ theta[k:].astype(np.float32), -4, 5)).astype(np.float64)
        score, by_mean, by_sd = dist.CRPS[variable](y, where, sd)
        slope = np.r_[xl.T @ (weight * by_mean).astype(np.float32), xs.T @ (weight * by_sd * sd).astype(np.float32)]
        return float((weight * score).sum() + penalty), slope.astype(float) + 2 * ridge * pull

    first = center.copy()
    if prior is None:
        # A least squares start. The scale starts at the size of what it leaves.
        w = weight.astype(np.float32)[:, None]
        gram = xl.T @ (w * xl) + np.eye(k) * 1e-4
        if not wet:
            first[:k] = np.linalg.solve(gram, xl.T @ (weight * (y - base)).astype(np.float32))
            left = np.log(np.abs(y - base - xl @ first[:k]) + 0.3) + 0.4
            gram = xs.T @ (w * xs) + np.eye(xs.shape[1]) * 1e-4
            first[k:] = np.linalg.solve(gram, xs.T @ (weight * left).astype(np.float32))
    found = minimize(loss, first, jac=True, method="L-BFGS-B", options={"maxiter": steps, "maxcor": 20, "ftol": 1e-9})

    def scatter(theta: np.ndarray, names: list) -> dict[str, np.ndarray]:
        out, at = {}, 0
        for name, m in names:
            out[name] = theta[at : at + m]
            at += m
        return out

    return Parent(variable, scatter(found.x[:k] / size_l, names_l), scatter(found.x[k:] / size_s, names_s))
