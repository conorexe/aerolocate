"""Metadata extraction — the most common real-world input, and the least trustworthy.

The timestamp handling is what these tests mostly exercise, because every downstream module
depends on the clock and the EXIF rules are full of traps:

* ``DateTimeOriginal`` is **local** time with no zone. Treating it as UTC is a silent error of
  up to 12 hours — enough to fetch the wrong ADS-B day and search a whole continent against
  the wrong sky.
* ``OffsetTimeOriginal`` carries the zone when the camera wrote it.
* ``GPSDateStamp`` + ``GPSTimeStamp`` are UTC by definition and must win.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from PIL import Image
from PIL.ExifTags import GPS, IFD, Base
from PIL.TiffImagePlugin import IFDRational as R

from aerolocate.analyzers.base import Hints
from aerolocate.analyzers.exif import ExifAnalyzer, read_image_exif
from aerolocate.context import RunContext
from aerolocate.media import MediaBundle

TRUTH_LAT, TRUTH_LON = 40.70128, -74.00600


def _image(path, *, gps=True, gps_time=True, naive_time=True, offset=None, zero_gps=False):
    arr = np.zeros((200, 300, 3), np.uint8)
    arr[:100] = (150, 170, 210)
    arr[100:] = (90, 95, 80)
    ex = Image.Exif()
    ex[Base.Make.value] = "TestCam"
    ex[Base.Model.value] = "X1"

    exif_ifd = {}
    if naive_time:
        exif_ifd[Base.DateTimeOriginal.value] = "2026:09:15 11:30:00"
    if offset:
        exif_ifd[Base.OffsetTimeOriginal.value] = offset
    if exif_ifd:
        ex[IFD.Exif.value] = exif_ifd

    if gps:
        lat, lon = (0.0, 0.0) if zero_gps else (TRUTH_LAT, abs(TRUTH_LON))
        g = {
            GPS.GPSLatitudeRef.value: "N",
            GPS.GPSLatitude.value: _dms(lat),
            GPS.GPSLongitudeRef.value: "W",
            GPS.GPSLongitude.value: _dms(lon),
            GPS.GPSAltitude.value: R(10, 1),
            GPS.GPSAltitudeRef.value: 0,
            GPS.GPSImgDirection.value: R(1480, 10),
            GPS.GPSImgDirectionRef.value: "T",
        }
        if gps_time:
            g[GPS.GPSDateStamp.value] = "2026:09:15"
            g[GPS.GPSTimeStamp.value] = (R(15, 1), R(30, 1), R(0, 1))
        ex[IFD.GPSInfo.value] = g

    Image.fromarray(arr).save(path, exif=ex)
    return path


def _dms(deg: float):
    d = int(deg)
    m = int((deg - d) * 60)
    s = (deg - d - m / 60) * 3600
    return (R(d, 1), R(m, 1), R(round(s * 1000), 1000))


# ------------------------------------------------------------------------------ reading


def test_gps_is_read_as_decimal_degrees(tmp_path):
    meta = read_image_exif(_image(tmp_path / "a.jpg"))
    assert meta["lat"] == pytest.approx(TRUTH_LAT, abs=1e-4)
    assert meta["lon"] == pytest.approx(TRUTH_LON, abs=1e-4)
    assert meta["altitude_m"] == pytest.approx(10.0)
    assert meta["heading_deg"] == pytest.approx(148.0)
    assert meta["Make"] == "TestCam"


def test_gps_timestamp_is_treated_as_utc(tmp_path):
    meta = read_image_exif(_image(tmp_path / "b.jpg"))
    want = dt.datetime(2026, 9, 15, 15, 30, tzinfo=dt.UTC).timestamp()
    assert meta["gps_utc"] == pytest.approx(want, abs=1.0)


def test_south_and_east_references_flip_the_sign(tmp_path):
    from aerolocate.analyzers.exif import _dms_to_deg

    assert _dms_to_deg((R(33, 1), R(52, 1), R(0, 1)), "S") == pytest.approx(-33.8667, abs=1e-3)
    assert _dms_to_deg((R(151, 1), R(12, 1), R(0, 1)), "E") == pytest.approx(151.2, abs=1e-3)


# ------------------------------------------------------------- timestamp resolution rules


def test_gps_time_beats_a_zoneless_local_timestamp(tmp_path):
    """Both are present and they disagree by four hours; the UTC one must win."""
    from aerolocate.analyzers.exif import _resolve_time

    meta = read_image_exif(_image(tmp_path / "c.jpg", gps_time=True, naive_time=True))
    t, sigma, src = _resolve_time(meta)
    assert "GPS" in src
    assert sigma <= 5.0
    assert t == pytest.approx(dt.datetime(2026, 9, 15, 15, 30, tzinfo=dt.UTC).timestamp(), abs=1)


def test_offset_tag_is_applied_when_there_is_no_gps_time(tmp_path):
    from aerolocate.analyzers.exif import _resolve_time

    meta = read_image_exif(
        _image(tmp_path / "d.jpg", gps_time=False, naive_time=True, offset="-04:00")
    )
    t, sigma, src = _resolve_time(meta)
    assert "Offset" in src
    # 11:30 local at -04:00 is 15:30 UTC
    assert t == pytest.approx(dt.datetime(2026, 9, 15, 15, 30, tzinfo=dt.UTC).timestamp(), abs=1)
    assert sigma <= 120.0


def test_a_zoneless_timestamp_widens_to_the_full_offset_range(tmp_path):
    """Without a zone the only honest statement is 'somewhere in the +-14 h band'."""
    from aerolocate.analyzers.exif import MAX_TZ_OFFSET_S, _resolve_time

    meta = read_image_exif(_image(tmp_path / "e.jpg", gps_time=False, naive_time=True))
    _t, sigma, src = _resolve_time(meta)
    assert sigma == pytest.approx(MAX_TZ_OFFSET_S)
    assert "no zone" in src


def test_no_timestamp_at_all(tmp_path):
    from aerolocate.analyzers.exif import _resolve_time

    meta = read_image_exif(_image(tmp_path / "f.jpg", gps=False, naive_time=False))
    t, _sigma, src = _resolve_time(meta)
    assert t is None and src == "none"


def test_zero_gps_is_rejected_as_a_no_fix_tag(tmp_path):
    """Cameras with no fix write 0,0. Null Island is not a location."""
    from aerolocate.analyzers.exif import _plausible

    meta = read_image_exif(_image(tmp_path / "g.jpg", zero_gps=True))
    assert not _plausible(meta["lat"], meta["lon"])


# ----------------------------------------------------------------------------- analyzer


@pytest.fixture
def ctx(tmp_path):
    return RunContext.create(out_dir=tmp_path / "out", cache_dir=tmp_path / "cache",
                            offline=True, log=lambda _m: None, workers=2)


def test_analyzer_emits_a_point_with_a_forgery_caveat(ctx, tmp_path):
    bundle = MediaBundle.open(_image(tmp_path / "h.jpg"), ctx)
    ev = ExifAnalyzer().run(bundle, ctx, Hints())
    point = next(e for e in ev if e.analyzer == "exif" and not e.skipped)
    props = point.propose()
    assert len(props) == 1
    assert props[0].lat == pytest.approx(TRUTH_LAT, abs=1e-4)
    assert "forged" in point.summary or "forged" in str(point.detail.get("caveat", ""))
    # and it supplies a time window for the physical modules
    assert point.time_windows()


def test_camera_identity_is_recorded_but_never_fused(ctx, tmp_path):
    from aerolocate.evidence import EvidenceKind
    from aerolocate.fusion import DEFAULT_WEIGHTS

    bundle = MediaBundle.open(_image(tmp_path / "i.jpg"), ctx)
    ev = ExifAnalyzer().run(bundle, ctx, Hints())
    dev = next(e for e in ev if e.kind == EvidenceKind.DEVICE)
    assert dev.weight == 0.0
    assert DEFAULT_WEIGHTS["device"] == 0.0


def test_a_gps_tag_cannot_outvote_agreeing_physics(ctx, tmp_path):
    """The bound on EXIF's contribution is the arithmetic behind 'metadata is forgeable'.

    A forged tag 3,000 km away must lose to two modest physical modules that agree. Without a
    bound, a sigma-10 m Gaussian is worth ~26 log units and nothing can outvote it.
    """
    from aerolocate.evidence import (
        EvidenceKind,
        RankedPointsEvidence,
        SurfaceEvidence,
        TimeWindow,
        bounded_support,
    )
    from aerolocate.fusion import fuse
    from aerolocate.geo import BBox, haversine_m

    real = (41.0, -87.0)
    forged = _image(tmp_path / "j.jpg")       # tags 40.70, -74.01
    bundle = MediaBundle.open(forged, ctx)
    exif_ev = [e for e in ExifAnalyzer().run(bundle, ctx, Hints())
               if e.kind == EvidenceKind.POINT]
    assert exif_ev

    doppler = RankedPointsEvidence(
        analyzer="doppler", kind=EvidenceKind.POINT, summary="two flyovers",
        points=[(real[0], real[1], 4.0)], sigma_m=300.0,
    )

    def thunder_fn(lat, lon, t):
        d = haversine_m(np.asarray(lat, float), np.asarray(lon, float), *real)
        return bounded_support(np.exp(-0.5 * (d / 8000.0) ** 2), 5.0, 3.0)

    thunder = SurfaceEvidence(analyzer="thunder", kind=EvidenceKind.SURFACE,
                              summary="strike match", fn=thunder_fn)
    res = fuse(exif_ev + [doppler, thunder], box=BBox(35, 46, -95, -68),
               time_windows=[TimeWindow(1.7e9, 1.7e9 + 60)])
    top = res.top(1)[0]
    assert float(haversine_m(top["lat"], top["lon"], *real)) < 2000.0, (
        "physics must be able to outvote a forged GPS tag"
    )


def test_analyzer_declines_on_audio(ctx, tmp_path):
    import soundfile as sf

    wav = tmp_path / "x.wav"
    sf.write(wav, np.zeros(8000, dtype="float32"), 8000, subtype="FLOAT")
    bundle = MediaBundle.open(wav, ctx)
    ev = ExifAnalyzer().run(bundle, ctx, Hints())
    assert ev[0].skipped and "EXIF" in ev[0].skipped


def test_pipeline_end_to_end_on_a_geotagged_photo(ctx, tmp_path):
    """A geotagged photo is the commonest real input. It must produce a usable answer, and the
    verdict must not overclaim on metadata alone."""
    from aerolocate import pipeline
    from aerolocate.geo import haversine_m

    res = pipeline.run(_image(tmp_path / "k.jpg"), ctx, hints=Hints(), grid_km=100.0,
                       write_html=True)
    assert res.fusion is not None
    top = res.fusion.top(1)[0]
    assert float(haversine_m(top["lat"], top["lon"], TRUTH_LAT, TRUTH_LON)) < 5000.0
    assert (ctx.out_dir / "report.html").exists()
    assert (ctx.out_dir / "evidence.json").exists()
    # a lone metadata tag is not corroboration, so it must not read as "located"
    assert res.fusion.verdict.verdict != "located"
