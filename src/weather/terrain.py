"""What the ground around a point looks like, from USGS elevation and land cover.

Both sources are federal and unrestricted: every 3DEP product is in the public domain, and Annual NLCD is CC0. A
25-mile square around each point is read at about 240 m, which is fine enough for the shape of a valley or a shoreline
and small enough to fetch in a second.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import net

ELEVATION = "/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/USGS_Seamless_DEM_1.vrt"
LAND_COVER = "https://www.mrlc.gov/geoserver/mrlc_download/wcs"
COVERAGE = "mrlc_download__NLCD_2021_Land_Cover_L48"

HALF = 20_000  # meters from the point to each side of the square
SECTORS = 8

#: ``height`` in meters; ``rise_near`` and ``rise_far``, the height above the mean within 2 and 10 km; ``relief``, the
#: standard deviation of height within 10 km; ``slope_east`` and ``slope_north`` over 4 km, in meters a kilometer;
#: ``water_km``, the distance to open water, at most 20; ``water``, its share of the square; then the mean log
#: roughness length within 3 km and the share of water within 20 km, for eight sectors clockwise from north; then how
#: built up the ground is within 600 m and 3 km, and the share under trees within the same distances. A city and a
#: forest are equally rough and warm the air in opposite ways.
FIELDS = ("height", "rise_near", "rise_far", "relief", "slope_east", "slope_north", "water_km", "water",
          *(f"rough_{i}" for i in range(SECTORS)), *(f"lake_{i}" for i in range(SECTORS)),
          "built_near", "built_far", "trees_near", "trees_far")

#: How much of the ground is paved or roofed in each developed NLCD class: the middle of the class's own range.
_BUILT = {21: 0.1, 22: 0.35, 23: 0.65, 24: 0.9}
_TREES = (41, 42, 43, 90)

#: Roughness lengths in meters by NLCD class, from the table AERSURFACE uses (EPA), averaged over seasons.
_ROUGHNESS = {11: 0.001, 12: 0.002, 21: 0.03, 22: 0.3, 23: 0.6, 24: 0.9, 31: 0.05, 41: 1.0, 42: 1.3, 43: 1.15,
              52: 0.2, 71: 0.05, 81: 0.06, 82: 0.1, 90: 0.6, 95: 0.18}


def _elevation(latitude: float, longitude: float, size: int = 161) -> tuple[float, np.ndarray]:
    """The height at a point, and a north-up square of heights around it."""
    import rasterio
    from rasterio.windows import from_bounds

    options = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "1",
                   "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".vrt,.tif", "GDAL_HTTP_TIMEOUT": "60"}
    north = HALF / 111_200
    east = north / np.cos(np.radians(latitude))
    with rasterio.Env(**options), rasterio.open(ELEVATION) as source:
        window = from_bounds(longitude - east, latitude - north, longitude + east, latitude + north, source.transform)
        square = source.read(1, window=window, out_shape=(size, size), boundless=True, fill_value=np.nan)
        point = float(next(source.sample([(longitude, latitude)]))[0])
    square = np.where(square < -400, np.nan, square)
    if point < -400:
        middle = square[size // 2 - 1 : size // 2 + 2, size // 2 - 1 : size // 2 + 2]
        point = float(np.nanmean(middle)) if np.isfinite(middle).any() else 0.0
    return point, square


def _land_cover(latitude: float, longitude: float) -> np.ndarray:
    """A north-up square of NLCD classes around a point. A class of 0 lies outside the country."""
    from rasterio.io import MemoryFile
    from rasterio.warp import transform

    (x,), (y,) = transform("EPSG:4326", "EPSG:5070", [longitude], [latitude])
    query = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", COVERAGE),
             ("format", "image/geotiff"), ("subset", f"X({x - HALF:.0f},{x + HALF:.0f})"),
             ("subset", f"Y({y - HALF:.0f},{y + HALF:.0f})"), ("scaleFactor", "0.125")]
    url = f"{LAND_COVER}?{urllib.parse.urlencode(query)}"
    for wait in (2, 10, 0):
        body = net.get(url)
        # A busy service answers 200 with a page of XML in place of the map.
        if body[:2] in (b"II", b"MM"):
            break
        if not wait:
            raise OSError(f"{LAND_COVER} gave no map at {latitude}, {longitude}: {body[:200]!r}")
        time.sleep(wait)
    with MemoryFile(body) as held, held.open() as source:
        cover = source.read(1)
        # Near the edge of the grid the service returns only the part it covers. Place that part in a full square.
        full = np.zeros((167, 167), dtype=np.uint8)
        column = round((source.transform.c - (x - HALF)) / 240)
        row = round(((y + HALF) - source.transform.f) / 240)
    r0, c0 = max(row, 0), max(column, 0)
    kept = cover[: 167 - r0, : 167 - c0]
    full[r0 : r0 + kept.shape[0], c0 : c0 + kept.shape[1]] = kept
    return full


def describe(latitude: float, longitude: float) -> np.ndarray:
    """``FIELDS`` for one point."""
    height, square = _elevation(latitude, longitude)
    cover = _land_cover(latitude, longitude)
    size = square.shape[0]
    step = 2 * HALF / size
    y, x = np.mgrid[0:size, 0:size]
    north, east = (size // 2 - y) * step, (x - size // 2) * step
    away = np.hypot(north, east)
    filled = np.where(np.isfinite(square), square, 0.0)
    near, far = filled[away <= 2000], filled[away <= 10_000]
    local = away <= 2000
    slope = [float((d[local] * (filled[local] - near.mean())).sum() / (d[local] ** 2).sum() * 1000) for d in (east, north)]

    size = cover.shape[0]
    y, x = np.mgrid[0:size, 0:size]
    north, east = (size // 2 - y) * 240.0, (x - size // 2) * 240.0
    away = np.hypot(north, east)
    # NLCD stops at the border. Beyond it, ground at sea level is taken as water.
    at = np.clip((y * square.shape[0] / size).astype(int), 0, square.shape[0] - 1)
    of = np.clip((x * square.shape[1] / size).astype(int), 0, square.shape[1] - 1)
    outside = ~np.isin(cover, list(_ROUGHNESS))
    low = ~(np.nan_to_num(square[at, of], nan=0.0) > 0.5)
    water = (cover == 11) | (outside & low)
    log_rough = np.full(cover.shape, np.log(0.1))
    for kind, length in _ROUGHNESS.items():
        log_rough[cover == kind] = np.log(length)
    log_rough[outside & low] = np.log(0.001)
    # A pond a few hundred meters across changes nothing, so water counts for distance only where it fills a square
    # of five cells a side.
    padded = np.pad(water.astype(float), 2)
    share = sum(padded[i : i + size, j : j + size] for i in range(5) for j in range(5)) / 25
    broad = share > 0.6
    distance = float(away[broad].min() / 1000) if broad.any() else HALF / 1000
    bearing = (np.degrees(np.arctan2(east, north)) + 360 / SECTORS / 2) % 360
    sector = (bearing // (360 / SECTORS)).astype(int)
    rough = [float(log_rough[(sector == k) & (away <= 3000)].mean()) for k in range(SECTORS)]
    lake = [float(water[(sector == k) & (away <= HALF)].mean()) for k in range(SECTORS)]
    built = np.zeros(cover.shape)
    for kind, paved in _BUILT.items():
        built[cover == kind] = paved
    trees = np.isin(cover, _TREES)
    shares = [float(of[away <= reach].mean()) for of in (built, trees) for reach in (600, 3000)]
    return np.array([height, height - near.mean(), height - far.mean(), far.std(), *slope, min(distance, HALF / 1000),
                     water[away <= HALF].mean(), *rough, *lake, *shares], dtype=np.float64)


def describe_many(latitude: np.ndarray, longitude: np.ndarray, parallel: int = 6) -> np.ndarray:
    """``(points, FIELDS)``. Each point is kept on disk, because the ground does not change."""

    def one(place: tuple[float, float]) -> np.ndarray:
        path = net.cache_dir("terrain") / f"{place[0]:.4f}_{place[1]:.4f}.json"
        if path.exists() and len(kept := json.loads(path.read_text())) == len(FIELDS):
            return np.array(kept)
        values = describe(*place)
        path.write_text(json.dumps(values.tolist()))
        return values

    with ThreadPoolExecutor(parallel) as pool:
        return np.stack(list(pool.map(one, zip(np.asarray(latitude, float), np.asarray(longitude, float)))))


def upwind(fields: np.ndarray, u: np.ndarray, v: np.ndarray, prefix: str) -> np.ndarray:
    """A sector field (``rough`` or ``lake``) in the direction the wind comes from, interpolated between sectors.

    ``fields`` is ``(points, FIELDS)`` and ``u`` and ``v`` end in the points dimension.
    """
    first = FIELDS.index(f"{prefix}_0")
    around = fields[:, first : first + SECTORS]
    bearing = (np.degrees(np.arctan2(-u, -v)) % 360) / (360 / SECTORS)
    low = np.floor(bearing).astype(int)
    share = bearing - low
    row = np.arange(around.shape[0])
    return (1 - share) * around[row, low % SECTORS] + share * around[row, (low + 1) % SECTORS]
