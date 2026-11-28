"""Historical weather from Open-Meteo's archive API.

Chosen over ERA5 through the Copernicus CDS because it needs **no key and no registration**,
which keeps the "all data sources free and public" constraint literally true rather than
true-after-you-sign-up. It serves ERA5 and ERA5-Land underneath, hourly, globally, back to
1940.

The important property for AeroLocate is that the API takes **many coordinates in one
request** (comma-separated ``latitude`` / ``longitude``). Weather can therefore score a few
hundred candidate points in one or two round trips, which is what makes it usable as a
re-ranking stage at all — one request per hypothesis would be both impossibly slow and
abusive.

Free for non-commercial use; see https://open-meteo.com/en/license.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import requests

from ..cache import key_for
from ..context import RunContext

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
#: The API's own documented ceiling on coordinates per request is generous but not infinite;
#: batches are kept well inside it and chunked.
MAX_COORDS_PER_REQUEST = 100
HOURLY = ("cloud_cover", "precipitation", "weather_code", "temperature_2m",
          "relative_humidity_2m", "snow_depth", "wind_speed_10m", "wind_direction_10m")


@dataclass
class HourlyWeather:
    """Hourly archive values for one point."""

    lat: float
    lon: float
    times: np.ndarray                 # POSIX UTC
    cloud_cover: np.ndarray           # percent
    precipitation: np.ndarray         # mm
    weather_code: np.ndarray          # WMO code
    temperature_c: np.ndarray
    humidity: np.ndarray
    snow_depth_m: np.ndarray
    wind_speed: np.ndarray
    wind_dir: np.ndarray

    def at(self, t: float) -> dict[str, float]:
        """Linear interpolation of the hourly series at one time."""
        if not len(self.times):
            return {}
        def interp(a):
            return float(np.interp(t, self.times, np.where(np.isfinite(a), a, 0.0)))
        i = int(np.clip(np.searchsorted(self.times, t), 0, len(self.times) - 1))
        return {
            "cloud_cover": interp(self.cloud_cover),
            "precipitation": interp(self.precipitation),
            "weather_code": float(self.weather_code[i]),
            "temperature_c": interp(self.temperature_c),
            "humidity": interp(self.humidity),
            "snow_depth_m": interp(self.snow_depth_m),
            "wind_speed": interp(self.wind_speed),
            "wind_dir": interp(self.wind_dir),
        }


def _day(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d")


def _parse_block(block: dict, lat: float, lon: float) -> HourlyWeather:
    h = block.get("hourly") or {}
    stamps = h.get("time") or []
    times = np.array(
        [dt.datetime.fromisoformat(str(s).replace("Z", "+00:00") + ("+00:00" if "+" not in str(s) and "Z" not in str(s) else "")).timestamp()
         for s in stamps],
        float,
    )

    def arr(name):
        v = h.get(name)
        if not v:
            return np.full(len(times), np.nan)
        return np.array([np.nan if x is None else float(x) for x in v], float)

    return HourlyWeather(
        lat=float(block.get("latitude", lat)),
        lon=float(block.get("longitude", lon)),
        times=times,
        cloud_cover=arr("cloud_cover"),
        precipitation=arr("precipitation"),
        weather_code=arr("weather_code"),
        temperature_c=arr("temperature_2m"),
        humidity=arr("relative_humidity_2m"),
        snow_depth_m=arr("snow_depth"),
        wind_speed=arr("wind_speed_10m"),
        wind_dir=arr("wind_direction_10m"),
    )


def fetch(points: list[tuple[float, float]], t0: float, t1: float, ctx: RunContext
          ) -> list[HourlyWeather]:
    """Hourly archive weather for many points over a UTC range.

    Cached per (rounded point set, date range). Coordinates are rounded to 0.1° before
    caching and before the request: ERA5's native resolution is coarser than that, so finer
    precision buys nothing and would both defeat the cache and disclose the candidate
    positions more precisely than necessary.
    """
    if not points:
        return []
    rounded = [(round(la, 1), round(lo, 1)) for la, lo in points]
    uniq = sorted(set(rounded))
    start, end = _day(t0), _day(t1)

    cache_name = f"om-{key_for(uniq, start, end)}.json"
    hit = ctx.cache.get_json("weather", cache_name)
    if hit:
        return [_parse_block(b, b.get("latitude", 0.0), b.get("longitude", 0.0)) for b in hit]

    ctx.allow_network(
        "Open-Meteo historical archive",
        f"{len(uniq)} candidate coordinates rounded to 0.1 degrees, and the dates "
        f"{start}..{end} — this does disclose roughly where you are searching",
    )
    blocks: list[dict] = []
    for a in range(0, len(uniq), MAX_COORDS_PER_REQUEST):
        chunk = uniq[a:a + MAX_COORDS_PER_REQUEST]
        params = {
            "latitude": ",".join(f"{la:.1f}" for la, _ in chunk),
            "longitude": ",".join(f"{lo:.1f}" for _, lo in chunk),
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(HOURLY),
            "timezone": "UTC",
        }
        r = requests.get(ARCHIVE, params=params, timeout=ctx.timeout_s,
                         headers={"User-Agent": "aerolocate/0.1"})
        r.raise_for_status()
        payload = r.json()
        # one coordinate returns an object, several return a list
        blocks.extend(payload if isinstance(payload, list) else [payload])

    ctx.cache.put_json("weather", cache_name, blocks)
    return [_parse_block(b, b.get("latitude", 0.0), b.get("longitude", 0.0)) for b in blocks]


#: WMO weather codes that mean precipitation was falling.
PRECIP_CODES = set(range(51, 100))
#: ... and the ones that mean solid precipitation or a snow shower.
SNOW_CODES = {71, 73, 75, 77, 85, 86}


def describes_overcast(w: dict[str, float], threshold: float = 80.0) -> bool:
    return w.get("cloud_cover", 0.0) >= threshold


def describes_clear(w: dict[str, float], threshold: float = 25.0) -> bool:
    return w.get("cloud_cover", 100.0) <= threshold
