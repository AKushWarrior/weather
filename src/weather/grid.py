"""GRIB decoding and sampling of global latitude and longitude grids at points."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Distance, in degrees, from a point to each neighbor its gradients use. GEFS is on a 0.25 degree grid to day 10 and a
#: 0.5 degree grid after it. Offsets fixed in degrees keep a gradient's meaning the same on both.
OFFSET = 0.5


def decode(message: bytes) -> np.ndarray:
    """One GRIB2 message as ``(rows, columns)``, north to south and eastward from the prime meridian."""
    import eccodes

    handle = eccodes.codes_new_from_message(message)
    try:
        columns, rows = eccodes.codes_get(handle, "Ni"), eccodes.codes_get(handle, "Nj")
        values = eccodes.codes_get_values(handle)
        if eccodes.codes_get(handle, "bitmapPresent"):
            values = np.where(values == eccodes.codes_get(handle, "missingValue"), np.nan, values)
        if eccodes.codes_get(handle, "jScansPositively") or eccodes.codes_get(
            handle, "longitudeOfFirstGridPointInDegrees"
        ):
            raise ValueError("expected a grid that starts at 90 N, 0 E and runs south")
    finally:
        eccodes.codes_release(handle)
    return values.reshape(rows, columns).astype(np.float32)


def decode_flat(message: bytes) -> np.ndarray:
    """One GRIB2 message on a Lambert grid as ``(rows, columns)``, south to north and west to east."""
    import eccodes

    handle = eccodes.codes_new_from_message(message)
    try:
        columns, rows = eccodes.codes_get(handle, "Nx"), eccodes.codes_get(handle, "Ny")
        values = eccodes.codes_get_values(handle)
        if eccodes.codes_get(handle, "bitmapPresent"):
            values = np.where(values == eccodes.codes_get(handle, "missingValue"), np.nan, values)
        if not eccodes.codes_get(handle, "jScansPositively"):
            raise ValueError("expected a grid that runs north")
        crossed = eccodes.codes_get(handle, "alternativeRowScanning")
    finally:
        eccodes.codes_release(handle)
    out = values.reshape(rows, columns).astype(np.float32)
    if crossed:  # Every second row runs from east to west.
        out[1::2] = out[1::2, ::-1].copy()
    return out


def decode_mosaic(message: bytes) -> np.ndarray:
    """One GRIB2 message on a regional grid of latitude and longitude as ``(rows, columns)``, north to south and eastward from its
    northwest corner."""
    import eccodes

    handle = eccodes.codes_new_from_message(message)
    try:
        columns, rows = eccodes.codes_get(handle, "Ni"), eccodes.codes_get(handle, "Nj")
        if eccodes.codes_get(handle, "jScansPositively"):
            raise ValueError("expected a grid that runs south")
        return eccodes.codes_get_values(handle).reshape(rows, columns).astype(np.float32)
    finally:
        eccodes.codes_release(handle)


@dataclass(frozen=True)
class Sampler:
    """Bilinear reads of a global grid at ``n`` points and at each point's four neighbors.

    The weights are worked out once for each grid size, because an extraction reads thousands of fields at the same
    points.
    """

    latitude: np.ndarray
    longitude: np.ndarray
    _weights: dict = field(default_factory=dict, compare=False, repr=False)

    def _corners(self, rows: int) -> tuple[np.ndarray, np.ndarray]:
        if rows not in self._weights:
            step = 180.0 / (rows - 1)
            columns = 2 * (rows - 1)
            east = np.array([0.0, OFFSET, -OFFSET, 0.0, 0.0])[:, None]
            north = np.array([0.0, 0.0, 0.0, OFFSET, -OFFSET])[:, None]
            y = (90.0 - (np.asarray(self.latitude)[None] + north)) / step
            x = ((np.asarray(self.longitude)[None] + east) % 360.0) / step
            top, left = np.floor(y).astype(int), np.floor(x).astype(int)
            down, right = y - top, x - left
            flat, share = [], []
            for i, wy in ((0, 1 - down), (1, down)):
                for j, wx in ((0, 1 - right), (1, right)):
                    flat.append(np.clip(top + i, 0, rows - 1) * columns + (left + j) % columns)
                    share.append(wy * wx)
            self._weights[rows] = np.stack(flat), np.stack(share).astype(np.float32)
        return self._weights[rows]

    def at(self, values: np.ndarray) -> np.ndarray:
        """The field at each point."""
        flat, share = self._corners(values.shape[0])
        return (values.ravel()[flat[:, 0]] * share[:, 0]).sum(0)

    def around(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The field at each point, then its signed east minus west and north minus south differences."""
        flat, share = self._corners(values.shape[0])
        five = (values.ravel()[flat] * share).sum(0)
        return five[0], five[1] - five[2], five[3] - five[4]
