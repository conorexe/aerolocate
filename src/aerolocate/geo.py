"""Geodesy and the global hypothesis grid.

The WGS-84 / ECEF / ENU conversions are re-exported from ``dopplertrack.geo`` rather than
duplicated: AeroLocate already depends on that package, its implementation is a true ECEF
rotation (so slant distances are exact anywhere, not just near a projection's centre), and
the Doppler module hands coordinates back and forth across that boundary. Having two
slightly different ellipsoids in one process is exactly the kind of bug that shows up as a
20 m bias nobody can find.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from dopplertrack.geo import (  # noqa: F401  (re-exported)
    enu_rotation,
    enu_to_lla,
    haversine_m,
    lla_to_ecef,
    lla_to_enu,
)

EARTH_R = 6371008.8          # mean radius, m
DEG_PER_M_LAT = 1.0 / 111320.0


@dataclass(frozen=True)
class BBox:
    """A latitude/longitude box. Order is (south, north, west, east) throughout AeroLocate,
    matching ``dopplertrack``'s ``--bbox S N W E`` so the two never disagree."""

    south: float
    north: float
    west: float
    east: float

    def __post_init__(self):
        if self.south > self.north:
            raise ValueError(f"south {self.south} is north of north {self.north}")
        if not (-90 <= self.south <= 90 and -90 <= self.north <= 90):
            raise ValueError("latitudes must be within [-90, 90]")

    @property
    def crosses_antimeridian(self) -> bool:
        return self.west > self.east

    def contains(self, lat, lon) -> np.ndarray:
        lat = np.asarray(lat, float)
        lon = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
        in_lat = (lat >= self.south) & (lat <= self.north)
        if self.crosses_antimeridian:
            in_lon = (lon >= self.west) | (lon <= self.east)
        else:
            in_lon = (lon >= self.west) & (lon <= self.east)
        return in_lat & in_lon

    def area_km2(self) -> float:
        """Spherical area, correct across the antimeridian."""
        dlon = (self.east - self.west) % 360.0 or 360.0
        s = np.sin(np.radians(self.north)) - np.sin(np.radians(self.south))
        return float(abs(np.radians(dlon) * s) * (EARTH_R / 1000.0) ** 2)

    def pad(self, km: float) -> BBox:
        dlat = km * 1000.0 * DEG_PER_M_LAT
        clat = max(abs(self.south), abs(self.north))
        dlon = dlat / max(0.05, np.cos(np.radians(min(clat, 89.0))))
        return BBox(
            max(self.south - dlat, -90.0),
            min(self.north + dlat, 90.0),
            self.west - dlon,
            self.east + dlon,
        )

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.south, self.north, self.west, self.east)

    @classmethod
    def around(cls, lat: float, lon: float, km: float) -> BBox:
        dlat = km * 1000.0 * DEG_PER_M_LAT
        dlon = dlat / max(0.05, np.cos(np.radians(min(abs(lat), 89.0))))
        return cls(lat - dlat, lat + dlat, lon - dlon, lon + dlon)


#: The continental United States, where free ADS-B coverage and GOES GLM both work well.
CONUS = BBox(24.0, 50.0, -125.0, -66.0)
#: Everywhere.
GLOBE = BBox(-90.0, 90.0, -180.0, 180.0)


def destination(lat, lon, bearing_deg, distance_m):
    """Great-circle destination from a point, bearing and distance. Vectorised."""
    lat1 = np.radians(np.asarray(lat, float))
    lon1 = np.radians(np.asarray(lon, float))
    th = np.radians(np.asarray(bearing_deg, float))
    d = np.asarray(distance_m, float) / EARTH_R
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(th))
    lon2 = lon1 + np.arctan2(
        np.sin(th) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2)
    )
    return np.degrees(lat2), (np.degrees(lon2) + 540.0) % 360.0 - 180.0


def initial_bearing(lat1, lon1, lat2, lon2):
    """Forward azimuth from point 1 to point 2, degrees east of north. Vectorised."""
    p1 = np.radians(np.asarray(lat1, float))
    p2 = np.radians(np.asarray(lat2, float))
    dl = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def equal_area_grid(box: BBox, spacing_km: float) -> tuple[np.ndarray, np.ndarray]:
    """A roughly equal-area lattice of (lat, lon) over a box.

    Longitude spacing widens with latitude by ``1/cos(lat)`` so a global grid does not waste
    most of its points crowded around the poles. Fusion's fallback grid uses this; at
    ``spacing_km=50`` a global grid is about 200k points, which evaluates in well under a
    second per analyzer and is the resolution at which a "region" answer is meaningful.
    """
    dlat = spacing_km * 1000.0 * DEG_PER_M_LAT
    lats = np.arange(box.south + dlat / 2, box.north, dlat)
    if not len(lats):
        lats = np.array([(box.south + box.north) / 2])
    out_lat, out_lon = [], []
    span = (box.east - box.west) % 360.0 or 360.0
    for la in lats:
        scale = max(np.cos(np.radians(min(abs(la), 89.5))), 1e-3)
        dlon = dlat / scale
        n = max(1, int(np.ceil(span / dlon)))
        lons = box.west + (np.arange(n) + 0.5) * (span / n)
        out_lat.append(np.full(n, la))
        out_lon.append(lons)
    lat = np.concatenate(out_lat)
    lon = (np.concatenate(out_lon) + 540.0) % 360.0 - 180.0
    return lat, lon


def credible_region_km2(lat, lon, logp, mass: float = 0.95, cell_km2: float | None = None,
                        max_area_km2: float | None = None) -> float:
    """Area of the highest-posterior-density region holding ``mass`` of the probability.

    This is how AeroLocate answers "did fusion actually narrow anything down?" with a number
    instead of a claim (DESIGN.md §6). Points are assumed to represent equal-area cells; pass
    ``cell_km2`` when they do not.
    """
    lat = np.asarray(lat, float)
    logp = np.asarray(logp, float)
    ok = np.isfinite(logp)
    if ok.sum() == 0:
        return float("nan")
    lp = logp[ok]
    w = np.exp(lp - lp.max())
    w /= w.sum()
    order = np.argsort(-w)
    csum = np.cumsum(w[order])
    n = int(np.searchsorted(csum, mass) + 1)
    n = min(n, len(order))
    def _clamp(v: float) -> float:
        # The hypothesis set is not a uniform lattice — fusion packs jitter clouds around
        # proposals — so an inferred cell area can overshoot wildly. Without a clamp this
        # reported regions larger than the Earth, which is not a number anyone should read.
        return float(min(v, max_area_km2)) if max_area_km2 else float(v)

    if cell_km2 is not None:
        return _clamp(n * cell_km2)
    # infer a cell area from the median nearest-neighbour spacing of the retained points
    sel = order[:n]
    if len(sel) < 2:
        return 0.0
    la, lo = lat[ok][sel], np.asarray(lon, float)[ok][sel]
    sub = slice(None, None, max(1, len(sel) // 800))       # cap the O(n^2) distance matrix
    la, lo = la[sub], lo[sub]
    d = haversine_m(la[:, None], lo[:, None], la[None, :], lo[None, :]) / 1000.0
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    # coincident points (a jitter cloud) would drive the median spacing to zero
    nn = nn[nn > 1e-6]
    if not len(nn):
        return 0.0
    step = float(np.median(nn))
    return _clamp(n * step * step)
