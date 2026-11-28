"""EXIF / container metadata: GPS, timestamps, camera, heading.

Cheap, often decisive, and **never trusted on its own**. Metadata is trivially forged or
simply wrong (a camera with an unset clock, a timezone-naive timestamp, a GPS fix taken
indoors), so this analyzer's job is as much to produce a *time hint* for the physical modules
as to propose a location. Its contribution to fusion is deliberately bounded (DESIGN.md §4.6,
DECISIONS.md D3) so physical evidence can outvote it, and a disagreement between a GPS tag
and the physics is surfaced prominently rather than averaged away.

The timestamp handling is the fiddly part and is worth getting right, because every
downstream module depends on the clock:

* ``DateTimeOriginal`` is **local** time with no zone. Treating it as UTC is a silent error
  of up to 12 hours, which is enough to pick the wrong ADS-B day.
* ``OffsetTimeOriginal`` (EXIF 2.31+) carries the zone, and is used when present.
* ``GPSDateStamp`` + ``GPSTimeStamp`` are **UTC** by definition and are preferred over
  everything else.
* With neither an offset nor a GPS time, this module emits a window spanning the whole
  ±14 h of possible zones rather than pretending to know.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, PointEvidence, TimeWindow
from ..media import MediaBundle
from .base import Hints, register, skipped

#: Widest possible UTC offset range (Baker Island -12 to Line Islands +14).
MAX_TZ_OFFSET_S = 14 * 3600

#: ISO 6709 as written by Apple into `com.apple.quicktime.location.ISO6709`,
#: e.g. "+40.7128-074.0060+010.000/". Also matches the altitude-free form.
_ISO6709 = re.compile(
    r"^(?P<lat>[+-]\d{2}(?:\.\d+)?)(?P<lon>[+-]\d{3}(?:\.\d+)?)(?P<alt>[+-]\d+(?:\.\d+)?)?/?$"
)


def _rational(v: Any) -> float | None:
    try:
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return float(v[0]) / float(v[1]) if float(v[1]) else None
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_deg(dms: Any, ref: Any) -> float | None:
    """EXIF GPS degrees/minutes/seconds triple plus an N/S/E/W reference."""
    try:
        parts = [_rational(x) for x in dms]
    except TypeError:
        return None
    if len(parts) != 3 or any(p is None for p in parts):
        return None
    deg = parts[0] + parts[1] / 60.0 + parts[2] / 3600.0          # type: ignore[operator]
    if str(ref).upper().strip() in ("S", "W"):
        deg = -deg
    return float(deg)


def read_image_exif(path: str | Path) -> dict[str, Any]:
    """Flatten the EXIF of an image into plain keys, GPS resolved to decimal degrees."""
    from PIL import ExifTags, Image

    out: dict[str, Any] = {}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return out
            named = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
            for key in ("Make", "Model", "Software", "DateTime", "Orientation"):
                if key in named:
                    out[key] = _clean(named[key])
            ifd = {}
            try:
                ifd = exif.get_ifd(ExifTags.IFD.Exif) or {}
            except (AttributeError, KeyError):
                pass
            for k, v in ifd.items():
                name = ExifTags.TAGS.get(k, str(k))
                if name in (
                    "DateTimeOriginal", "DateTimeDigitized", "OffsetTime",
                    "OffsetTimeOriginal", "SubSecTimeOriginal", "LensModel",
                    "FocalLength", "ExposureTime", "ISOSpeedRatings",
                ):
                    out[name] = _clean(v)
            gps = {}
            try:
                gps = exif.get_ifd(ExifTags.IFD.GPSInfo) or {}
            except (AttributeError, KeyError):
                pass
            if gps:
                g = {ExifTags.GPSTAGS.get(k, str(k)): v for k, v in gps.items()}
                lat = _dms_to_deg(g.get("GPSLatitude"), g.get("GPSLatitudeRef", "N"))
                lon = _dms_to_deg(g.get("GPSLongitude"), g.get("GPSLongitudeRef", "E"))
                if lat is not None and lon is not None:
                    out["lat"], out["lon"] = lat, lon
                alt = _rational(g.get("GPSAltitude"))
                if alt is not None:
                    # GPSAltitudeRef 1 means below sea level
                    out["altitude_m"] = -alt if str(g.get("GPSAltitudeRef", 0)) in ("1", "b'\\x01'") else alt
                hdg = _rational(g.get("GPSImgDirection"))
                if hdg is not None:
                    out["heading_deg"] = hdg
                    out["heading_ref"] = _clean(g.get("GPSImgDirectionRef", "T"))
                dop = _rational(g.get("GPSDOP"))
                if dop is not None:
                    out["gps_dop"] = dop
                if g.get("GPSDateStamp") and g.get("GPSTimeStamp"):
                    out["gps_utc"] = _gps_datetime(g["GPSDateStamp"], g["GPSTimeStamp"])
    except Exception as exc:                                      # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _clean(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace").strip("\x00").strip()
    if isinstance(v, str):
        return v.strip("\x00").strip()
    return _rational(v) if isinstance(v, tuple) else v


def _gps_datetime(datestamp: Any, timestamp: Any) -> float | None:
    """``GPSDateStamp`` + ``GPSTimeStamp`` -> POSIX UTC. These tags are UTC by definition."""
    try:
        ds = str(_clean(datestamp)).replace("-", ":").split(":")
        hms = [_rational(x) or 0.0 for x in timestamp]
        if len(ds) != 3 or len(hms) != 3:
            return None
        d = dt.datetime(
            int(ds[0]), int(ds[1]), int(ds[2]),
            int(hms[0]), int(hms[1]), int(hms[2]),
            tzinfo=dt.UTC,
        )
        return d.timestamp()
    except (ValueError, TypeError, IndexError):
        return None


def _parse_exif_datetime(s: Any) -> dt.datetime | None:
    """``YYYY:MM:DD HH:MM:SS``, naive (local time at the camera)."""
    txt = str(_clean(s) or "").strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            return dt.datetime.strptime(txt[:19], fmt)
        except ValueError:
            continue
    return None


def _parse_offset(s: Any) -> int | None:
    """``+05:30`` / ``-08:00`` -> seconds."""
    m = re.match(r"^([+-])(\d{2}):?(\d{2})$", str(_clean(s) or "").strip())
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return sign * (int(m.group(2)) * 3600 + int(m.group(3)) * 60)


def read_video_tags(bundle: MediaBundle) -> dict[str, Any]:
    """GPS and time from container tags (QuickTime/MP4 atoms, Matroska tags)."""
    out: dict[str, Any] = {}
    tags = {str(k).lower(): v for k, v in (bundle.info.container_tags or {}).items()}
    for stream in bundle.info.streams:
        for k, v in (stream.get("tags") or {}).items():
            tags.setdefault(str(k).lower(), v)

    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng"):
        raw = tags.get(key)
        if not raw:
            continue
        m = _ISO6709.match(str(raw).strip())
        if m:
            out["lat"] = float(m.group("lat"))
            out["lon"] = float(m.group("lon"))
            if m.group("alt"):
                out["altitude_m"] = float(m.group("alt"))
            out["location_tag"] = key
            break

    for key in ("com.apple.quicktime.make", "com.apple.quicktime.model", "encoder"):
        if tags.get(key):
            out[key.split(".")[-1]] = str(tags[key])

    # creation_time in MP4 is nominally UTC and usually really is
    for key in ("creation_time", "com.apple.quicktime.creationdate", "date"):
        raw = tags.get(key)
        if not raw:
            continue
        txt = str(raw).strip()
        try:
            d = dt.datetime.fromisoformat(txt.replace("Z", "+00:00"))
        except ValueError:
            d = _parse_exif_datetime(txt)
            if d is None:
                continue
        if d.tzinfo is None:
            out["creation_naive"] = d.isoformat()
        else:
            out["creation_utc"] = d.timestamp()
            out["creation_source"] = key
        break
    return out


class ExifAnalyzer:
    name = "exif"
    tier = 2
    pass_no = 1

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if bundle.info.kind == "audio":
            return "audio files carry no EXIF or container GPS"
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        meta: dict[str, Any] = {}
        if bundle.info.kind == "image":
            meta = read_image_exif(bundle.info.path)
        else:
            meta = read_video_tags(bundle)
            frames = []
            try:
                frames = bundle.frames(max_frames=1)
            except Exception:                                      # noqa: BLE001
                pass
            if frames and frames[0] != bundle.info.path:
                pass   # extracted PNGs carry no source EXIF; nothing to add

        out: list[Evidence] = []
        t_utc, t_sigma, t_src = _resolve_time(meta)
        if t_utc is not None:
            hints.media_t0_utc = t_utc

        lat, lon = meta.get("lat"), meta.get("lon")
        if lat is not None and lon is not None and _plausible(lat, lon):
            # sigma from DOP where present; consumer GPS is ~5-15 m, so 30 m is generous
            sigma = 30.0
            if meta.get("gps_dop"):
                sigma = max(10.0, float(meta["gps_dop"]) * 15.0)
            out.append(
                PointEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.POINT,
                    summary=(
                        f"metadata GPS tag at {lat:.5f}, {lon:.5f} (±{sigma:.0f} m nominal) — "
                        "unverified; metadata is trivially forged"
                    ),
                    confidence=0.55,
                    detail={**meta, "time_source": t_src, "caveat": _FORGERY_CAVEAT},
                    lat=float(lat),
                    lon=float(lon),
                    sigma_m=sigma,
                    t=t_utc,
                    t_sigma_s=t_sigma,
                )
            )
        elif t_utc is not None:
            from ..evidence import TimeEvidence

            out.append(
                TimeEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.TIME,
                    summary=(
                        f"metadata timestamp {_iso(t_utc)} UTC ±{t_sigma / 3600:.1f} h "
                        f"(from {t_src}); no GPS tag"
                    ),
                    confidence=0.5,
                    detail={**meta, "time_source": t_src},
                    windows=[
                        TimeWindow(
                            t_utc - (t_sigma or 60.0),
                            t_utc + (t_sigma or 60.0),
                            label=f"exif:{t_src}",
                        )
                    ],
                )
            )
        else:
            kept = {k: v for k, v in meta.items() if k != "error"}
            out.append(
                Evidence(
                    analyzer=self.name,
                    kind=EvidenceKind.NEGATIVE,
                    summary=(
                        "no GPS and no usable timestamp in metadata"
                        + (f"; {len(kept)} other tags present" if kept else "")
                    ),
                    confidence=0.0,
                    weight=0.0,
                    detail=meta,
                )
            )

        # camera identity is useful context but is not location; recorded, never fused
        ident = {k: meta[k] for k in ("Make", "Model", "make", "model", "Software", "LensModel")
                 if k in meta}
        if ident:
            out.append(
                Evidence(
                    analyzer="device",
                    kind=EvidenceKind.DEVICE,
                    summary="camera identity: " + ", ".join(f"{k}={v}" for k, v in ident.items()),
                    confidence=0.9,
                    weight=0.0,
                    detail=ident,
                )
            )
        return out


_FORGERY_CAVEAT = (
    "A GPS tag is the most precise single number available and the easiest to fake. It is "
    "bounded in fusion so that physical evidence can outvote it. A tag that agrees with the "
    "physics is worth far more than a tag alone; a tag that disagrees is reported as a "
    "conflict rather than averaged."
)


def _resolve_time(meta: dict[str, Any]) -> tuple[float | None, float, str]:
    """``(posix_utc, sigma_seconds, source)``, preferring sources that are genuinely UTC."""
    if meta.get("gps_utc"):
        return float(meta["gps_utc"]), 2.0, "GPSDateStamp/GPSTimeStamp (UTC)"
    if meta.get("creation_utc"):
        return float(meta["creation_utc"]), 60.0, f"{meta.get('creation_source', 'creation_time')} (UTC)"

    naive = None
    for key in ("DateTimeOriginal", "DateTimeDigitized", "DateTime", "creation_naive"):
        if meta.get(key):
            naive = _parse_exif_datetime(meta[key]) or _try_iso(meta[key])
            if naive:
                src = key
                break
    if naive is None:
        return None, 0.0, "none"

    off = None
    for key in ("OffsetTimeOriginal", "OffsetTime"):
        if meta.get(key):
            off = _parse_offset(meta[key])
            if off is not None:
                break
    if off is not None:
        return naive.replace(tzinfo=dt.UTC).timestamp() - off, 60.0, f"{src} + {key}"
    # No zone: the only honest statement is "somewhere in the +-14 h band".
    return (
        naive.replace(tzinfo=dt.UTC).timestamp(),
        float(MAX_TZ_OFFSET_S),
        f"{src} (local time, no zone tag — widened to the full ±14 h of possible offsets)",
    )


def _try_iso(s: Any) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00")).replace(tzinfo=None)
    except (ValueError, TypeError):
        return None


def _plausible(lat: float, lon: float) -> bool:
    """Reject the degenerate tags cameras write when they have no fix."""
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False
    return not (abs(lat) < 1e-6 and abs(lon) < 1e-6)


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d %H:%M:%S")


register(ExifAnalyzer())
