"""The sun's height, from the usual low-precision formulas (good to about 0.1 degrees)."""

from __future__ import annotations

import numpy as np


def cos_zenith(hours: np.ndarray, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """The cosine of the sun's zenith angle, negative at night. ``hours`` counts from the start of 1970 in UTC."""
    days = np.asarray(hours, dtype=np.float64) / 24 - 10957.5  # days since noon on January 1, 2000
    anomaly = np.radians((357.529 + 0.98560028 * days) % 360)
    ecliptic = np.radians((280.459 + 0.98564736 * days) % 360) + np.radians(
        1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly)
    )
    tilt = np.radians(23.439 - 3.6e-7 * days)
    declination = np.arcsin(np.sin(tilt) * np.sin(ecliptic))
    ascension = np.arctan2(np.cos(tilt) * np.sin(ecliptic), np.cos(ecliptic))
    sidereal = np.radians((280.46062 + 360.98564737 * days + longitude) % 360)
    phi = np.radians(latitude)
    return np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(sidereal - ascension)


def day_of_year(hours: np.ndarray) -> np.ndarray:
    """The season as an angle in radians, zero at the start of January."""
    return 2 * np.pi * ((np.asarray(hours, dtype=np.float64) / 24 / 365.2425) % 1.0)
