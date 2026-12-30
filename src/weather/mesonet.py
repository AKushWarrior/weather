"""Readings away from airports, from MADIS, NOAA's collection of other networks.

An airport is flat, open, and often at the edge of town. MADIS holds tens of thousands of stations in the places
between: hillsides, shorelines, valleys, and neighborhoods. They are what teaches the model how weather differs over a
few miles.

Two rules decide what is read. The first is MADIS's own: only networks in its distribution class 3 ("public, full
distribution") are listed here. The networks also ask that readings not be passed on without telling NOAA, so the
readings stay out of anything this package publishes. The second is about wind. A standard anemometer stands 10 m up
in the open, and one on a house does not, so wind is read only from networks that mount it to a standard.
"""

from __future__ import annotations

import gzip
import io
from datetime import datetime

import numpy as np
import polars as pl

from . import net
from .stations import LOWER_48

URL = "https://madis-data.ncep.noaa.gov/madisPublic1/data/archive"
#: Networks in class 3, by the name in the files. Read from MADIS's provider list on December 29, 2026.
PUBLIC = frozenset({
    "APRSWXNET", "ARLFRD", "AZDOT", "CA-Hydro", "CADOT", "CRN", "CRN2-al", "CoAgMet", "DEDOT", "FL-Meso", "GoMOOS", "HADS",
    "HCN", "IEM", "ILDOT", "INTERNET", "ITD", "KSDOT", "LCRA", "MADOT", "MAP", "MEDOT", "MISC", "MOComAgNet", "MesoWest",
    "RAWS", "NOS-NWLON", "NOS-PORTS", "NonFedAWOS",
})
#: Height of the anemometer in meters, for the networks that have a standard one.
MAST = {"RAWS": 6.1, "NonFedAWOS": 10.0, "NOS-NWLON": 10.0, "NOS-PORTS": 10.0, "CoAgMet": 2.0, "FL-Meso": 10.0,
        "ITD": 10.0, "KSDOT": 10.0, "MADOT": 10.0, "MEDOT": 10.0, "DEDOT": 10.0, "CADOT": 10.0, "AZDOT": 10.0, "ILDOT": 10.0}
#: Networks run by an agency that mounts its instruments to a standard, in the open and off the roof. Readings from the
#: rest hold the habits of their sensors as well as the weather, so those are learned apart.
SITED = frozenset({*MAST, "CRN", "CRN2-al", "HCN", "ARLFRD", "IEM"})
#: Quality marks that passed NOAA's checks: screened, and verified against the stations around.
_PASS = (b"S", b"V")


def _text(variable) -> np.ndarray:
    """A character array as strings. What follows the first null byte is left over from an earlier value."""
    raw = np.ascontiguousarray(variable[:])
    code = raw.view(np.uint8).reshape(raw.shape).copy()
    code[np.cumsum(code == 0, axis=1) > 0] = 0
    return np.char.strip(code.view(f"S{raw.shape[1]}")[:, 0].astype(str))


def bearing(east: pl.Expr, north: pl.Expr) -> pl.Expr:
    """The direction of a vector in degrees clockwise from north, from above 0 to 360, or null where it has no length."""
    turned = pl.arctan2(east, north).degrees() % 360
    return pl.when((east**2 + north**2) > 1e-6).then(pl.when(turned == 0).then(360.0).otherwise(turned))


def parse(body: bytes) -> pl.DataFrame:
    """One hour's file as a row for each station: the mean of its good readings in degrees Celsius and m/s, and the
    direction of its mean wind vector in degrees."""
    from scipy.io import netcdf_file

    file = netcdf_file(io.BytesIO(gzip.decompress(body)), mmap=False)
    v = file.variables
    latitude, longitude = v["latitude"][:].astype(float), v["longitude"][:].astype(float)
    south, north, west, east = LOWER_48
    inside = (latitude > south) & (latitude < north) & (longitude > west) & (longitude < east)
    network = _text(v["dataProvider"])
    inside &= np.isin(network, list(PUBLIC))

    def good(name: str, low: float, high: float) -> np.ndarray:
        values = v[name][:].astype(float)
        marks = np.asarray(v[f"{name}DD"][:]).reshape(len(values), -1)[:, 0]
        return np.where(np.isin(marks, _PASS) & (values >= low) & (values <= high), values, np.nan)

    wind, turned = good("windSpeed", 0.0, 60.0), np.radians(good("windDir", 0.0, 360.0))
    mast = pl.DataFrame({"network": list(MAST), "mast": list(MAST.values())})
    frame = pl.DataFrame({
        "network": network, "id": _text(v["stationId"]), "latitude": latitude, "longitude": longitude,
        "elevation": v["elevation"][:].astype(float), "t": good("temperature", 215.0, 330.0) - 273.15,
        "wind": wind, "from_east": wind * np.sin(turned), "from_north": wind * np.cos(turned),
    }).filter(pl.Series(inside)).fill_nan(None)
    out = frame.group_by("network", "id").agg(
        pl.col("latitude", "longitude", "elevation").median(), pl.col("t", "wind").mean(), pl.col("from_east", "from_north").mean(), reports=pl.len()
    ).with_columns(direction=bearing(pl.col("from_east"), pl.col("from_north"))).drop("from_east", "from_north")
    # A speed at height z becomes one at 10 m by the log law over short grass.
    to_ten = np.log(10 / 0.03) / (pl.col("mast") / 0.03).log()
    return (
        out.join(mast, on="network", how="left").with_columns(wind=pl.col("wind") * to_ten).drop("mast")
        .with_columns(direction=pl.when(pl.col("wind") > 0).then("direction"))
        .filter(pl.any_horizontal(pl.col("t", "wind").is_not_null())).sort("network", "id")
    )


def read(hour: datetime) -> pl.DataFrame:
    """The readings taken from ``hour`` to 59 minutes past it."""
    return parse(net.get(f"{URL}/{hour:%Y/%m/%d}/LDAD/mesonet/netCDF/{hour:%Y%m%d_%H}00.gz"))
