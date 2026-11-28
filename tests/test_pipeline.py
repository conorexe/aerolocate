"""End-to-end pipeline tests, including the one integration case with a locatable answer.

``test_shadow_and_time_locate_a_synthetic_scene`` is the important one: it constructs media
whose true ``(lat, lon, t)`` is known, feeds the whole pipeline nothing but a shadow mark and
a timestamp, and asserts that the fused answer contains the truth and that the search space
actually narrowed. It is the only test here that exercises media handling, the pass ordering,
hint propagation, fusion, the verdict and the report together.
"""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from aerolocate.analyzers.base import Hints, ShadowMark, registry
from aerolocate.context import RunContext
from aerolocate.geo import BBox, haversine_m


def U(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=dt.UTC).timestamp()


@pytest.fixture
def ctx(tmp_path):
    return RunContext.create(out_dir=tmp_path / "out", cache_dir=tmp_path / "cache",
                            offline=True, log=lambda _m: None, workers=2)


def _png(path, w=800, h=600):
    """A small image, so the pipeline has a real media file to probe."""
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = np.zeros((h, w, 3), np.uint8)
    arr[: h // 2] = (150, 170, 210)                 # sky
    arr[h // 2:] = (90, 95, 80)                     # ground
    arr += rng.integers(0, 12, arr.shape, dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return path


def _wav(path, seconds=240, sr=1200, nominal=50.0):
    import soundfile as sf

    from aerolocate.synth.enf_synth import reference_series, render_hum

    t, f = reference_series(seconds + 120.0, 1.0, nominal, seed=2)
    sf.write(path, render_hum(t, f, sr=sr, duration_s=seconds, snr_db=12.0, seed=3), sr,
             subtype="FLOAT")
    return path


def _shadow_mark_for(lat, lon, t, north=0.0, height_px=120.0):
    from aerolocate import solar

    p = solar.sun_position(lat, lon, t)
    az = (float(p.azimuth) + 180.0) % 360.0
    length = height_px * float(p.shadow_ratio())
    bx, by = 400.0, 480.0
    return ShadowMark(bx, by, bx, by - height_px,
                      bx + length * np.sin(np.radians(az)),
                      by - length * np.cos(np.radians(az)), north_deg=north)


# --------------------------------------------------------------------- the integration case


@pytest.mark.parametrize(
    "lat,lon,iso",
    [(40.7128, -74.0060, "2026-09-15T15:30:00"), (48.8566, 2.3522, "2026-05-02T09:15:00")],
)
def test_shadow_and_time_locate_a_synthetic_scene(ctx, tmp_path, lat, lon, iso):
    """Given only a shadow and a known time, the fused answer must contain the truth.

    A single shadow with an azimuth and an exact time is a genuinely locating constraint —
    the sun's elevation and bearing intersect at a point — so this checks the full chain from
    pixel marks through the solar model to fusion.
    """
    from aerolocate import pipeline

    t = U(iso)
    img = _png(tmp_path / "scene.png")
    hints = Hints()
    hints.shadow_marks = [_shadow_mark_for(lat, lon, t)]
    hints.media_t0_utc = t
    from aerolocate.evidence import TimeWindow

    hints.time_windows.append(TimeWindow(t - 60, t + 60, label="test:utc"))
    hints.absorb([])
    hints.bbox = BBox(lat - 25, lat + 25, lon - 35, lon + 35)

    res = pipeline.run(img, ctx, hints=hints, grid_km=25.0, write_html=True)
    assert res.fusion is not None
    rows = res.fusion.top(30)
    assert rows
    best = min(float(haversine_m(r["lat"], r["lon"], lat, lon)) for r in rows)
    # the shadow module's own sigma is several degrees from pixel measurements, so the honest
    # expectation is "the truth is in the top candidates", not "rank 1 is on the roof"
    assert best < 400_000.0, f"the truth is {best / 1000:.0f} km from every top candidate"

    # and the constraint must have narrowed something
    assert np.isfinite(res.fusion.region_km2)
    assert res.fusion.region_km2 < hints.bbox.area_km2() * 0.6

    # artifacts
    assert (ctx.out_dir / "evidence.json").exists()
    assert (ctx.out_dir / "report.html").exists()
    data = json.loads((ctx.out_dir / "evidence.json").read_text(encoding="utf-8"))
    assert data["responsible_use"]
    assert "shadow" in data["analyzers"]["ran"]


def test_shadow_module_narrows_against_elevation_only(ctx, tmp_path):
    """With a north reference the fused region must be much smaller than without one."""
    from aerolocate import pipeline
    from aerolocate.evidence import TimeWindow

    lat, lon, t = 40.7128, -74.0060, U("2026-09-15T15:30:00")
    img = _png(tmp_path / "scene.png")
    box = BBox(lat - 25, lat + 25, lon - 35, lon + 35)

    def area(north):
        h = Hints()
        mark = _shadow_mark_for(lat, lon, t, north=0.0)
        if north is None:
            mark.north_deg = None
        h.shadow_marks = [mark]
        h.media_t0_utc = t
        h.time_windows.append(TimeWindow(t - 60, t + 60))
        h.absorb([])
        h.bbox = box
        c = RunContext.create(out_dir=ctx.out_dir / str(north), cache_dir=ctx.cache.root,
                              offline=True, log=lambda _m: None, workers=2)
        r = pipeline.run(img, c, hints=h, grid_km=25.0, write_html=False)
        return r.fusion.region_km2 if r.fusion else float("inf")

    with_az = area(0.0)
    without = area(None)
    assert with_az < without


# ------------------------------------------------------------------------ honest refusals


def test_time_only_evidence_does_not_claim_a_location(ctx, tmp_path):
    """ENF fixes a time, not a place. The verdict must refuse to call that 'located'."""
    from aerolocate import pipeline
    from aerolocate.synth.enf_synth import reference_series

    wav = _wav(tmp_path / "hum.wav", seconds=300)
    t, f = reference_series(420.0 + 120.0, 1.0, 50.0, seed=2)
    ref = tmp_path / "ref.csv"
    np.savetxt(ref, np.column_stack([t, f]), delimiter=",",
               header="unix_time,frequency_hz", comments="")
    h = Hints()
    h.enf_ref = ref
    res = pipeline.run(wav, ctx, hints=h, grid_km=200.0, write_html=False)
    assert res.fusion is not None
    assert res.fusion.verdict.verdict != "located"
    assert res.fusion.used_grid


def test_doppler_declines_without_a_utc_day(ctx, tmp_path):
    """A continental search costs ~4 GB per candidate day, so guessing days is refused."""
    import soundfile as sf

    from aerolocate import pipeline
    from aerolocate.synth.doppler_synth import case

    c = case(seed=5, duration_s=300.0, n_passes=2)
    wav = tmp_path / "flyovers.wav"
    sf.write(wav, c["audio"], c["sr"], subtype="FLOAT")
    res = pipeline.run(wav, ctx, hints=Hints(), grid_km=400.0, write_html=False)
    dop = [e for e in res.evidence if e.analyzer == "doppler"]
    assert dop
    text = (dop[0].skipped or dop[0].summary).lower()
    assert "day" in text or "offline" in text


def test_image_without_metadata_yields_insufficient(ctx, tmp_path):
    from aerolocate import pipeline

    img = _png(tmp_path / "bare.png")
    res = pipeline.run(img, ctx, hints=Hints(), grid_km=400.0, write_html=False)
    # either no usable evidence at all, or a region-level answer that is not "located"
    if res.fusion is None:
        assert res.verdict_name == "insufficient evidence"
    else:
        assert res.fusion.verdict.verdict != "located"


def test_offline_blocks_every_network_module(ctx, tmp_path):
    from aerolocate import pipeline

    wav = _wav(tmp_path / "hum.wav", seconds=180)
    res = pipeline.run(wav, ctx, hints=Hints(), grid_km=400.0, write_html=False)
    reasons = " ".join((e.skipped or "") for e in res.evidence)
    assert "offline" in reasons.lower()
    assert not res.failures, f"nothing should crash when offline: {res.failures}"


def test_a_failing_analyzer_does_not_abort_the_run(ctx, tmp_path, monkeypatch):
    from aerolocate import pipeline
    from aerolocate.analyzers import enf as enf_mod

    def boom(*_a, **_k):
        raise RuntimeError("deliberate")

    monkeypatch.setattr(enf_mod.ENFAnalyzer, "run", boom)
    wav = _wav(tmp_path / "hum.wav", seconds=180)
    res = pipeline.run(wav, ctx, hints=Hints(), grid_km=400.0, write_html=False)
    assert "enf" in res.failures
    assert (ctx.out_dir / "errors.log").exists()


# -------------------------------------------------------------------------- plumbing


def test_every_analyzer_is_registered_with_a_sane_pass():
    reg = registry()
    assert len(reg) >= 10
    for name, an in reg.items():
        assert an.name == name
        assert an.tier in (1, 2, 3)
        assert an.pass_no in (1, 2, 3, 4)


def test_applicable_is_cheap_and_never_raises(ctx, tmp_path):
    """``applicable`` runs before anything is decoded, so it must not do work or throw."""
    from aerolocate.media import MediaBundle

    img = _png(tmp_path / "x.png")
    bundle = MediaBundle.open(img, ctx)
    for an in registry().values():
        an.applicable(bundle, ctx, Hints())


def test_hints_absorb_derives_utc_days():
    from aerolocate.evidence import TimeWindow

    h = Hints()
    t = U("2026-09-08T20:00:00")
    h.time_windows.append(TimeWindow(t, t + 600))
    h.absorb([])
    assert h.utc_days == ["2026-09-08"]


def test_hints_refuse_to_expand_a_month_into_thirty_downloads():
    from aerolocate.evidence import TimeWindow

    h = Hints()
    t = U("2026-09-01T00:00:00")
    h.time_windows.append(TimeWindow(t, t + 30 * 86400))
    h.absorb([])
    assert h.utc_days == [], "a month-wide window is not a usable day constraint"


def test_cache_write_then_rename_preserves_the_suffix(tmp_path):
    """`np.savez` appends '.npz' to any path lacking it, which breaks a naive temp name."""
    from aerolocate.cache import Cache

    cache = Cache(tmp_path)
    with cache.writing("adsb", "day.npz") as tmp:
        assert tmp.suffix == ".npz"
        np.savez(tmp, a=np.arange(3))
    assert cache.has("adsb", "day.npz")
    assert np.array_equal(np.load(cache.path("adsb", "day.npz"))["a"], np.arange(3))


def test_cache_failed_write_leaves_nothing_behind(tmp_path):
    from aerolocate.cache import Cache

    cache = Cache(tmp_path)
    with pytest.raises(RuntimeError):
        with cache.writing("misc", "x.json"):
            raise RuntimeError("interrupted")
    assert not cache.has("misc", "x.json")


def test_cache_key_is_order_independent(tmp_path):
    from aerolocate.cache import key_for

    assert key_for({"a": 1, "b": 2}) == key_for({"b": 2, "a": 1})
    assert key_for({"a": 1}) != key_for({"a": 2})


def test_offline_context_refuses_network():
    from aerolocate.context import OfflineError, RunContext

    c = RunContext.create(out_dir="out", offline=True, log=lambda _m: None)
    with pytest.raises(OfflineError):
        c.allow_network("somewhere", "a date")


def test_responsible_notice_is_boxed_and_wrapped():
    from aerolocate.responsible import banner

    lines = banner(78).splitlines()
    assert all(len(line) <= 78 for line in lines)
    assert lines[0].startswith("┌") and lines[-1].startswith("└")
    assert all(line.startswith(("┌", "└", "│")) for line in lines)
