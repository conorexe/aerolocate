"""Lightning flashes from the GOES Geostationary Lightning Mapper, via AWS Open Data.

Why GLM rather than a lightning-detection network: Blitzortung is a community network whose
*historical* archive is restricted to contributors, and Vaisala and Earth Networks are
commercial. GLM L2 flash data sits in public S3 buckets (``noaa-goes16``, ``noaa-goes18``,
``noaa-goes19``) with **anonymous access, no credentials and no registration**, covering the
Americas continuously since 2017 at 20-second granularity.

Honest limits, which set this module's uncertainties rather than being footnotes:

* GLM detects roughly **70–90 %** of flashes, with the lower end in daylight — the instrument
  looks for an optical transient against a sunlit cloud top.
* Flash positions are good to about **5–10 km**, since the instrument sees the illuminated
  cloud top, not the channel.
* It is **Americas-only**. Outside the GOES field of view this module abstains entirely
  rather than contributing a zero that would look like a measurement. EUMETSAT's MTG-LI is
  the European equivalent and is stubbed behind the same interface.

Each granule is a netCDF4 (so HDF5) file, which needs ``h5py``. It is an optional extra; the
module reports clearly when it is missing instead of failing mid-run.
"""

from __future__ import annotations

import datetime as dt
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import requests

from ..cache import key_for
from ..context import RunContext
from ..geo import BBox

#: Satellite -> (bucket, approximate sub-satellite longitude, field-of-view box).
#: GOES-East and GOES-West between them cover the Americas and the eastern Pacific.
SATELLITES: dict[str, tuple[str, float, BBox]] = {
    "goes-east": ("noaa-goes19", -75.0, BBox(-60.0, 60.0, -135.0, -15.0)),
    "goes-west": ("noaa-goes18", -137.0, BBox(-60.0, 60.0, -180.0, -75.0)),
    "goes16": ("noaa-goes16", -75.2, BBox(-60.0, 60.0, -135.0, -15.0)),
}
#: Thunder is rarely audible beyond this range; refraction by wind and temperature gradients
#: dominates well before it. Used to gate which flashes a candidate observer could have heard.
AUDIBLE_RANGE_M = 25_000.0
#: GLM flash position error, metres. Sets the thunder module's range sigma.
FLASH_SIGMA_M = 7_500.0


@dataclass
class Flashes:
    """Located flashes over a time window."""

    t: np.ndarray            # POSIX UTC of each flash
    lat: np.ndarray
    lon: np.ndarray
    energy: np.ndarray       # joules (instrument units)
    satellite: str
    n_granules: int = 0

    def __len__(self) -> int:
        return len(self.t)

    def within(self, box: BBox) -> Flashes:
        m = box.contains(self.lat, self.lon)
        return Flashes(self.t[m], self.lat[m], self.lon[m], self.energy[m],
                       self.satellite, self.n_granules)

    def arrival_times(self, lat: float, lon: float, c: float = 343.0,
                      max_range_m: float = AUDIBLE_RANGE_M):
        """``(arrival_times, ranges)`` for the flashes an observer here could have heard."""
        from ..geo import haversine_m

        r = haversine_m(self.lat, self.lon, lat, lon)
        m = r <= max_range_m
        return self.t[m] + r[m] / c, r[m]


def covers(lat: float, lon: float) -> list[str]:
    """Satellites whose field of view includes a point, best-centred first."""
    hits = [
        (abs(((lon - sublon) + 180) % 360 - 180), name)
        for name, (_b, sublon, box) in SATELLITES.items()
        if bool(np.asarray(box.contains(lat, lon)))
    ]
    return [n for _d, n in sorted(hits)]


def _hours(t0: float, t1: float):
    t = dt.datetime.fromtimestamp(t0, dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    end = dt.datetime.fromtimestamp(t1, dt.timezone.utc)
    while t <= end:
        yield t
        t += dt.timedelta(hours=1)


def list_granules(satellite: str, t0: float, t1: float, ctx: RunContext) -> list[str]:
    """S3 keys of the GLM granules covering a time window.

    Anonymous ``list-type=2`` over HTTPS; no SDK, no credentials. The listing is cached,
    because an hour is about 180 granules and the listing itself is the slow part.
    """
    bucket, _sublon, _box = SATELLITES[satellite]
    out: list[str] = []
    for hour in _hours(t0, t1):
        prefix = f"GLM-L2-LCFA/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/"
        cache_name = f"list-{bucket}-{key_for(prefix)}.json"
        hit = ctx.cache.get_json("glm", cache_name)
        if hit is not None:
            out.extend(hit)
            continue
        ctx.allow_network(
            f"AWS Open Data ({bucket})",
            f"the UTC hour {hour:%Y-%m-%d %H}Z — a date and hour only, no coordinates",
        )
        keys: list[str] = []
        token = None
        for _ in range(20):
            params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if token:
                params["continuation-token"] = token
            r = requests.get(f"https://{bucket}.s3.amazonaws.com/", params=params,
                             timeout=ctx.timeout_s)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
            keys.extend(e.text for e in root.findall(".//s3:Contents/s3:Key", ns) if e.text)
            trunc = root.findtext(".//s3:IsTruncated", default="false", namespaces=ns)
            token = root.findtext(".//s3:NextContinuationToken", namespaces=ns)
            if str(trunc).lower() != "true" or not token:
                break
        ctx.cache.put_json("glm", cache_name, keys)
        out.extend(keys)
    return sorted(out)


def _granule_start(key: str) -> float | None:
    """Parse the ``_sYYYYDDDHHMMSSS_`` stamp out of a GLM filename."""
    for part in key.split("_"):
        if part.startswith("s") and len(part) >= 14 and part[1:].rstrip("0123456789") == "":
            digits = part[1:]
            try:
                year = int(digits[0:4])
                doy = int(digits[4:7])
                hh, mm, ss = int(digits[7:9]), int(digits[9:11]), int(digits[11:13])
                tenths = int(digits[13]) if len(digits) > 13 else 0
                base = dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
                return (base + dt.timedelta(hours=hh, minutes=mm, seconds=ss + tenths / 10)).timestamp()
            except (ValueError, IndexError):
                return None
    return None


def fetch_flashes(satellite: str, t0: float, t1: float, box: BBox, ctx: RunContext) -> Flashes:
    """Download and parse the flashes in a time window and box."""
    try:
        import h5py
    except ImportError as exc:                                 # pragma: no cover
        raise RuntimeError(
            "reading GLM granules needs h5py (netCDF4 files are HDF5). "
            "Install it with: uv sync --extra thunder"
        ) from exc

    bucket, _sublon, fov = SATELLITES[satellite]
    keys = [k for k in list_granules(satellite, t0, t1, ctx)
            if (gs := _granule_start(k)) is not None and t0 - 30 <= gs <= t1 + 30]
    if not keys:
        return Flashes(np.empty(0), np.empty(0), np.empty(0), np.empty(0), satellite, 0)

    ctx.allow_network(
        f"AWS Open Data ({bucket})",
        f"{len(keys)} GLM granule names for the requested UTC window — no coordinates",
    )
    ts: list[np.ndarray] = []
    las: list[np.ndarray] = []
    los: list[np.ndarray] = []
    en: list[np.ndarray] = []
    n_ok = 0
    for key in keys:
        name = f"{bucket}-{key.replace('/', '_')}"
        path = ctx.cache.path("glm", name)
        if not path.exists():
            try:
                r = requests.get(f"https://{bucket}.s3.amazonaws.com/{key}",
                                 timeout=ctx.timeout_s)
                r.raise_for_status()
            except requests.RequestException:
                continue
            with ctx.cache.writing("glm", name) as tmp:
                tmp.write_bytes(r.content)
        try:
            with h5py.File(path, "r") as fh:
                if "flash_lat" not in fh:
                    continue
                la = np.asarray(fh["flash_lat"][:], float)
                lo = np.asarray(fh["flash_lon"][:], float)
                # flash_time_offset_of_first_event is seconds since the file's epoch
                raw = np.asarray(fh["flash_time_offset_of_first_event"][:], float)
                epoch = _granule_start(key) or t0
                tt = epoch + raw - raw.min() if len(raw) else raw
                e = (np.asarray(fh["flash_energy"][:], float)
                     if "flash_energy" in fh else np.zeros(len(la)))
        except (OSError, KeyError):
            path.unlink(missing_ok=True)
            continue
        n_ok += 1
        ts.append(tt)
        las.append(la)
        los.append(lo)
        en.append(e)

    if not ts:
        return Flashes(np.empty(0), np.empty(0), np.empty(0), np.empty(0), satellite, 0)
    f = Flashes(np.concatenate(ts), np.concatenate(las), np.concatenate(los),
                np.concatenate(en), satellite, n_ok)
    f = f.within(box.pad(50.0))
    order = np.argsort(f.t)
    return Flashes(f.t[order], f.lat[order], f.lon[order], f.energy[order], satellite, n_ok)


COVERAGE_NOTE = (
    "GOES GLM covers the Americas and the eastern Pacific only. Outside that field of view "
    "this module abstains rather than reporting a zero that would look like a measurement. "
    "EUMETSAT MTG-LI is the European equivalent and is not yet implemented."
)
