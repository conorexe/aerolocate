"""Coarse geographic regions, for turning a categorical prior into a spatial field.

**This table is deliberately coarse and says so.** Each country is one or more latitude /
longitude bounding boxes, not a polygon. That is adequate for the only thing the categorical
evidence claims to do — *prune* the search space (DESIGN.md §4.9) — and inadequate for
anything else. A hypothesis inside a favoured country's box receives that country's prior;
there is no point-in-polygon test, and boxes overlap, so a point in the Alps is "in" several
countries at once. For pruning, that is the safe direction to err in.

For accurate geometry, supply a GeoJSON of polygons with ISO-3166 alpha-2 ``id`` fields via
``--regions FILE`` or ``AEROLOCATE_REGIONS``; it replaces this table wherever a code matches.

Mains frequency is the one categorical signal in AeroLocate that is both reliable and
cheap — an ENF extractor that locks at 50 Hz has split the world roughly in half with no
reference data at all — so it gets its own curated map, including the countries that are
genuinely mixed.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

#: ``code -> [(south, north, west, east), ...]``. Coarse. See the module docstring.
COUNTRY_BOXES: dict[str, list[tuple[float, float, float, float]]] = {
    # --- North and Central America
    "US": [(24.5, 49.4, -125.0, -66.9), (51.0, 71.5, -180.0, -129.0), (18.9, 22.3, -160.3, -154.8)],
    "CA": [(41.7, 83.1, -141.0, -52.6)],
    "MX": [(14.5, 32.7, -118.4, -86.7)],
    "GT": [(13.7, 17.8, -92.2, -88.2)],
    "BZ": [(15.9, 18.5, -89.2, -87.5)],
    "SV": [(13.1, 14.5, -90.1, -87.7)],
    "HN": [(13.0, 16.5, -89.4, -83.1)],
    "NI": [(10.7, 15.0, -87.7, -82.7)],
    "CR": [(8.0, 11.2, -85.9, -82.6)],
    "PA": [(7.2, 9.6, -83.1, -77.2)],
    "CU": [(19.8, 23.3, -85.0, -74.1)],
    "HT": [(18.0, 20.1, -74.5, -71.6)],
    "DO": [(17.5, 19.9, -72.0, -68.3)],
    "JM": [(17.7, 18.5, -78.4, -76.2)],
    "PR": [(17.9, 18.5, -67.3, -65.6)],
    "TT": [(10.0, 11.4, -61.9, -60.5)],
    "BS": [(20.9, 27.3, -79.0, -72.7)],
    # --- South America
    "BR": [(-33.8, 5.3, -74.0, -34.8)],
    "AR": [(-55.1, -21.8, -73.6, -53.6)],
    "CL": [(-56.0, -17.5, -75.7, -66.4)],
    "CO": [(-4.2, 13.4, -79.0, -66.9)],
    "PE": [(-18.4, 0.0, -81.3, -68.7)],
    "VE": [(0.6, 12.2, -73.4, -59.8)],
    "EC": [(-5.0, 1.4, -81.1, -75.2)],
    "BO": [(-22.9, -9.7, -69.6, -57.5)],
    "PY": [(-27.6, -19.3, -62.6, -54.3)],
    "UY": [(-35.0, -30.1, -58.4, -53.1)],
    "GY": [(1.2, 8.6, -61.4, -56.5)],
    "SR": [(1.8, 6.0, -58.1, -53.9)],
    # --- Western Europe
    "GB": [(49.9, 60.9, -8.6, 1.8)],
    "IE": [(51.4, 55.4, -10.5, -6.0)],
    "FR": [(41.3, 51.1, -5.1, 9.6)],
    "DE": [(47.3, 55.1, 5.9, 15.0)],
    "NL": [(50.8, 53.6, 3.4, 7.2)],
    "BE": [(49.5, 51.5, 2.5, 6.4)],
    "LU": [(49.4, 50.2, 5.7, 6.5)],
    "CH": [(45.8, 47.8, 6.0, 10.5)],
    "AT": [(46.4, 49.0, 9.5, 17.2)],
    "ES": [(36.0, 43.8, -9.3, 3.3), (27.6, 29.5, -18.2, -13.4)],
    "PT": [(36.9, 42.2, -9.5, -6.2)],
    "IT": [(35.5, 47.1, 6.6, 18.5)],
    "IS": [(63.4, 66.6, -24.6, -13.5)],
    # --- Nordics and Baltics
    "SE": [(55.3, 69.1, 11.1, 24.2)],
    "NO": [(57.9, 71.2, 4.6, 31.1)],
    "FI": [(59.8, 70.1, 20.6, 31.6)],
    "DK": [(54.6, 57.8, 8.1, 15.2)],
    "EE": [(57.5, 59.7, 21.8, 28.2)],
    "LV": [(55.7, 58.1, 20.9, 28.2)],
    "LT": [(53.9, 56.5, 20.9, 26.8)],
    # --- Central and Eastern Europe
    "PL": [(49.0, 54.9, 14.1, 24.2)],
    "CZ": [(48.6, 51.1, 12.1, 18.9)],
    "SK": [(47.7, 49.6, 16.8, 22.6)],
    "HU": [(45.7, 48.6, 16.1, 22.9)],
    "RO": [(43.6, 48.3, 20.3, 29.7)],
    "BG": [(41.2, 44.2, 22.4, 28.6)],
    "RS": [(42.2, 46.2, 18.8, 23.0)],
    "HR": [(42.4, 46.6, 13.5, 19.4)],
    "SI": [(45.4, 46.9, 13.4, 16.6)],
    "BA": [(42.6, 45.3, 15.7, 19.6)],
    "AL": [(39.6, 42.7, 19.3, 21.1)],
    "MK": [(40.9, 42.4, 20.4, 23.0)],
    "GR": [(34.8, 41.8, 19.4, 28.3)],
    "UA": [(44.4, 52.4, 22.1, 40.2)],
    "BY": [(51.3, 56.2, 23.2, 32.8)],
    "MD": [(45.5, 48.5, 26.6, 30.2)],
    "RU": [(41.2, 81.9, 19.6, 180.0)],
    # --- Middle East and Caucasus
    "TR": [(35.8, 42.1, 26.0, 44.8)],
    "GE": [(41.1, 43.6, 40.0, 46.7)],
    "AM": [(38.8, 41.3, 43.4, 46.6)],
    "AZ": [(38.4, 41.9, 44.8, 50.4)],
    "IL": [(29.5, 33.3, 34.3, 35.9)],
    "LB": [(33.0, 34.7, 35.1, 36.6)],
    "SY": [(32.3, 37.3, 35.7, 42.4)],
    "JO": [(29.2, 33.4, 34.9, 39.3)],
    "IQ": [(29.1, 37.4, 38.8, 48.6)],
    "IR": [(25.1, 39.8, 44.0, 63.3)],
    "SA": [(16.4, 32.2, 34.5, 55.7)],
    "AE": [(22.6, 26.1, 51.6, 56.4)],
    "KW": [(28.5, 30.1, 46.5, 48.4)],
    "QA": [(24.5, 26.2, 50.7, 51.6)],
    "OM": [(16.6, 26.4, 52.0, 59.8)],
    "YE": [(12.1, 19.0, 42.5, 54.5)],
    # --- Africa
    "MA": [(27.7, 35.9, -13.2, -1.0)],
    "DZ": [(19.0, 37.1, -8.7, 12.0)],
    "TN": [(30.2, 37.6, 7.5, 11.6)],
    "LY": [(19.5, 33.2, 9.3, 25.2)],
    "EG": [(22.0, 31.7, 25.0, 36.9)],
    "SD": [(8.7, 22.2, 21.8, 38.6)],
    "ET": [(3.4, 15.0, 33.0, 48.0)],
    "KE": [(-4.7, 5.0, 33.9, 41.9)],
    "TZ": [(-11.7, -1.0, 29.3, 40.4)],
    "UG": [(-1.5, 4.2, 29.6, 35.0)],
    "NG": [(4.3, 13.9, 2.7, 14.7)],
    "GH": [(4.7, 11.2, -3.3, 1.2)],
    "CI": [(4.3, 10.7, -8.6, -2.5)],
    "SN": [(12.3, 16.7, -17.6, -11.4)],
    "CD": [(-13.5, 5.4, 12.2, 31.3)],
    "AO": [(-18.0, -4.4, 11.7, 24.1)],
    "ZM": [(-18.1, -8.2, 22.0, 33.7)],
    "ZW": [(-22.4, -15.6, 25.2, 33.1)],
    "MZ": [(-26.9, -10.5, 30.2, 40.8)],
    "ZA": [(-34.8, -22.1, 16.5, 32.9)],
    "NA": [(-28.9, -16.9, 11.7, 25.3)],
    "BW": [(-26.9, -17.8, 20.0, 29.4)],
    "MG": [(-25.6, -11.9, 43.2, 50.5)],
    "LR": [(4.3, 8.6, -11.5, -7.4)],
    # --- Asia
    "IN": [(6.7, 35.5, 68.2, 97.4)],
    "PK": [(23.7, 37.1, 60.9, 77.8)],
    "BD": [(20.7, 26.6, 88.0, 92.7)],
    "NP": [(26.3, 30.4, 80.1, 88.2)],
    "LK": [(5.9, 9.8, 79.7, 81.9)],
    "AF": [(29.4, 38.5, 60.5, 74.9)],
    "UZ": [(37.2, 45.6, 55.9, 73.1)],
    "KZ": [(40.6, 55.4, 46.5, 87.3)],
    "MN": [(41.6, 52.2, 87.8, 119.9)],
    "CN": [(18.2, 53.6, 73.5, 134.8)],
    "JP": [(24.0, 45.5, 122.9, 145.8)],
    "KR": [(33.1, 38.6, 125.9, 129.6)],
    "KP": [(37.7, 43.0, 124.2, 130.7)],
    "TW": [(21.9, 25.3, 120.0, 122.0)],
    "MM": [(9.8, 28.5, 92.2, 101.2)],
    "TH": [(5.6, 20.5, 97.3, 105.6)],
    "VN": [(8.2, 23.4, 102.1, 109.5)],
    "KH": [(10.0, 14.7, 102.3, 107.6)],
    "LA": [(13.9, 22.5, 100.1, 107.7)],
    "MY": [(0.9, 7.4, 99.6, 119.3)],
    "SG": [(1.2, 1.5, 103.6, 104.1)],
    "ID": [(-11.0, 6.1, 95.0, 141.0)],
    "PH": [(4.6, 21.1, 116.9, 126.6)],
    # --- Oceania
    "AU": [(-43.6, -10.7, 113.3, 153.6)],
    "NZ": [(-47.3, -34.4, 166.4, 178.6)],
    "PG": [(-11.6, -1.0, 140.8, 155.9)],
    "FJ": [(-19.2, -16.1, 177.0, 180.0)],
}

#: Nominal mains frequency. Hz -> country codes. Everything not listed as 60 Hz is 50 Hz.
#: Mixed cases are listed in ``MIXED_FREQUENCY`` and belong to *both* sets.
SIXTY_HZ = frozenset(
    """US CA MX GT BZ SV HN NI CR PA CU HT DO JM PR TT BS CO EC PE VE BR GY SR
       KR TW PH LR SA""".split()
)
#: Countries where both 50 and 60 Hz grids exist, so neither reading excludes them.
#: Japan is split down the middle of Honshu (50 Hz Tokyo / 60 Hz Osaka); Brazil and Saudi
#: Arabia have historically mixed regions; Guyana and Suriname are mixed by area.
MIXED_FREQUENCY = frozenset("JP BR SA GY SR".split())


@lru_cache(maxsize=1)
def country_boxes() -> dict[str, list[tuple[float, float, float, float]]]:
    """The region table, with a user-supplied GeoJSON overlaid where codes match."""
    table = {k: list(v) for k, v in COUNTRY_BOXES.items()}
    override = os.environ.get("AEROLOCATE_REGIONS")
    if override:
        table.update(load_geojson_boxes(override))
    return table


def load_geojson_boxes(path: str | Path) -> dict[str, list[tuple[float, float, float, float]]]:
    """Bounding boxes of each feature in a GeoJSON, keyed by ``id`` or a code property.

    Only the bounding box is taken, deliberately: honouring polygons would make this module
    claim an accuracy its callers must not rely on.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[tuple[float, float, float, float]]] = {}
    for feat in data.get("features", []):
        props = feat.get("properties") or {}
        code = feat.get("id") or props.get("iso_a2") or props.get("ISO_A2") or props.get("code")
        if not code:
            continue
        coords = _flatten_coords(feat.get("geometry", {}).get("coordinates", []))
        if not coords:
            continue
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        out.setdefault(str(code).upper(), []).append((min(lats), max(lats), min(lons), max(lons)))
    return out


def _flatten_coords(obj) -> list[tuple[float, float]]:
    if not isinstance(obj, list):
        return []
    if obj and isinstance(obj[0], (int, float)) and len(obj) >= 2:
        return [(float(obj[0]), float(obj[1]))]
    out: list[tuple[float, float]] = []
    for item in obj:
        out.extend(_flatten_coords(item))
    return out


def mains_frequency_countries(hz: float, tol: float = 2.0) -> set[str]:
    """Countries consistent with a measured nominal mains frequency."""
    codes = set(country_boxes())
    if abs(hz - 60.0) <= tol:
        return (codes & SIXTY_HZ) | set(MIXED_FREQUENCY)
    if abs(hz - 50.0) <= tol:
        return ((codes - SIXTY_HZ) | set(MIXED_FREQUENCY)) & codes
    return codes


def in_region(code: str, lat, lon) -> np.ndarray:
    """Boolean mask: is each point inside any box of this region code?"""
    lat = np.asarray(lat, float)
    lon = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
    boxes = country_boxes().get(code.upper())
    if not boxes:
        return np.zeros(lat.shape, bool)
    hit = np.zeros(lat.shape, bool)
    for s, n, w, e in boxes:
        in_lat = (lat >= s) & (lat <= n)
        in_lon = (lon >= w) & (lon <= e) if w <= e else ((lon >= w) | (lon <= e))
        hit |= in_lat & in_lon
    return hit


def region_support(priors: dict[str, float], lat, lon) -> np.ndarray | None:
    """Agreement in ``[0, 1]`` for each point, from ``{code: log_prior}``.

    A point inside several favoured regions takes the **best** of their priors rather than
    the sum, because the boxes overlap by construction and summing would reward a point
    merely for sitting where several coarse boxes happen to meet.

    Priors are normalised so the most-favoured listed region scores 1 and a point in no
    listed region scores 0. Returns ``None`` when not one code resolves to geometry — a
    visual cue naming only regions AeroLocate has no boxes for must abstain rather than
    silently flatten the map.
    """
    lat = np.asarray(lat, float)
    known = {c: float(v) for c, v in priors.items() if c.upper() in country_boxes()}
    if not known:
        return None
    top = max(known.values())
    out = np.zeros(lat.shape)
    for code, lp in known.items():
        m = in_region(code, lat, lon)
        out = np.where(m, np.maximum(out, np.exp(min(lp - top, 0.0))), out)
    return out
