"""Known-answer tests for the individual analyzers, on synthetic data.

Every case here has an exactly known answer, so a failure is unambiguous. Tests that need the
network, a multi-gigabyte download, or third-party media are marked and skipped by default.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from aerolocate.analyzers import enf as E
from aerolocate.analyzers import flyover as FL
from aerolocate.analyzers import shadow as S
from aerolocate.analyzers.base import ShadowMark
from aerolocate.synth import doppler_synth as DS
from aerolocate.synth import enf_synth as ES


def U(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=dt.UTC).timestamp()


# ------------------------------------------------------------------------------- ENF


@pytest.mark.parametrize("nominal", [50.0, 60.0])
def test_enf_identifies_the_nominal_frequency(nominal):
    c = ES.case(duration_s=240, nominal=nominal, snr_db=6.0, seed=1)
    got, conf, _detail = E.identify_nominal(c["audio"], c["sr"])
    assert got == pytest.approx(nominal)
    assert conf > 0.3


def test_enf_identifies_the_nominal_even_at_poor_snr():
    c = ES.case(duration_s=240, nominal=50.0, snr_db=-5.0, seed=4)
    got, _conf, _d = E.identify_nominal(c["audio"], c["sr"])
    assert got == pytest.approx(50.0)


def test_enf_extraction_tracks_the_true_series():
    c = ES.case(duration_s=600, nominal=50.0, snr_db=10.0, seed=3)
    s = E.extract_from_audio(c["audio"], c["sr"], 50.0)
    assert s.coverage > 0.9
    t, f = s.detrended()
    truth = np.interp(c["reference_t"][0] + 3600.0 + t, c["reference_t"], c["reference_f"])
    rms_mhz = float(np.sqrt(np.mean(((f - (truth - truth.mean())) * 1000) ** 2)))
    # the grid itself wanders by ~20 mHz, so a 5 mHz error is a quarter of the signal
    assert rms_mhz < 5.0


@pytest.mark.parametrize("seed,snr", [(3, 20.0), (11, 10.0), (5, 0.0)])
def test_enf_match_recovers_the_true_start_time(seed, snr):
    """The offset must be the UTC time of **media time zero**, not of the first analysis
    frame — the two differ by half an analysis window, which is a 4 s bias by default."""
    c = ES.case(duration_s=600, nominal=50.0, snr_db=snr, offset_into_reference_s=3600.0, seed=seed)
    s = E.extract_from_audio(c["audio"], c["sr"], 50.0)
    q_t, q_f = s.detrended()
    m = E.match_series(q_t, q_f, c["reference_t"], c["reference_f"] - c["reference_f"].mean())
    assert m is not None
    assert m.r > 0.9
    assert abs(m.offset_s - c["true_start_unix"]) < 1.0


def test_enf_match_reports_a_significant_p_for_a_true_match():
    c = ES.case(duration_s=600, nominal=50.0, snr_db=10.0, seed=9)
    s = E.extract_from_audio(c["audio"], c["sr"], 50.0)
    q_t, q_f = s.detrended()
    m = E.match_series(q_t, q_f, c["reference_t"], c["reference_f"] - c["reference_f"].mean())
    assert m is not None and m.p < E.MAX_MATCH_P and m.r > 0.95


@pytest.mark.parametrize("seed", [2, 3, 11])
def test_enf_rejects_an_unrelated_reference(seed):
    """An unrelated grid-frequency realisation must fail the acceptance criteria.

    Note what is *not* asserted: that the correlation is low. Grid frequency is strongly
    autocorrelated, so two unrelated smooth walks genuinely correlate around 0.6-0.7 at the
    best of thousands of trial alignments. That is why the acceptance test needs both a high
    correlation and a significant gap over the runner-up, and why asserting only on ``r``
    would encode a false expectation.
    """
    c = ES.case(duration_s=600, nominal=50.0, snr_db=15.0, seed=seed)
    other_t, other_f = ES.reference_series(3 * 3600.0, 1.0, 50.0, seed=900 + seed)
    s = E.extract_from_audio(c["audio"], c["sr"], 50.0)
    q_t, q_f = s.detrended()
    wrong = E.match_series(q_t, q_f, other_t, other_f - other_f.mean())
    assert wrong is not None
    accepted = wrong.r >= E.MIN_MATCH_R and np.isfinite(wrong.p) and wrong.p < E.MAX_MATCH_P
    assert not accepted, f"unrelated reference accepted: r={wrong.r:.3f} p={wrong.p:.3f}"

    true = E.match_series(q_t, q_f, c["reference_t"], c["reference_f"] - c["reference_f"].mean())
    assert true is not None
    assert true.r >= E.MIN_MATCH_R and true.p < E.MAX_MATCH_P
    assert true.r > wrong.r + 0.2, "the true match must lead the unrelated one clearly"


def test_enf_alias_frequency_warns_about_integer_frame_rates():
    """At exactly 30 fps the 120 Hz flicker aliases to DC and is invisible."""
    assert E.alias_frequency(120.0, 30.0) == pytest.approx(0.0, abs=1e-9)
    assert E.alias_frequency(120.0, 29.97) == pytest.approx(0.12, abs=0.01)
    assert E.alias_frequency(100.0, 25.0) == pytest.approx(0.0, abs=1e-9)


def test_enf_reference_csv_round_trip(tmp_path):
    t, f = ES.reference_series(1800.0, 1.0, 50.0, seed=5)
    p = tmp_path / "ref.csv"
    np.savetxt(p, np.column_stack([t, f]), delimiter=",",
               header="unix_time,frequency_hz", comments="")
    got = E.load_reference(p)
    assert got is not None
    assert len(got[0]) == len(t)
    assert np.allclose(got[1], f, atol=1e-6)


# --------------------------------------------------------------------------- flyover


@pytest.mark.slow
@pytest.mark.parametrize("seed", [5, 17, 23])
def test_matched_filter_finds_both_synthetic_passes(seed):
    from dopplertrack.audio import compute_spectrogram

    c = DS.case(seed=seed, duration_s=420.0, noise_db=-6.0, n_passes=2, hum_hz=60.0)
    sp = compute_spectrogram(c["audio"], c["sr"], nperseg=8192, hop_s=0.25,
                             fmin=40, fmax=450, whiten_window_s=300)
    dets = FL.detect_matched(sp, fmin=50, fmax=440, threshold=7.0)
    assert dets
    for p in c["passes"]:
        near = [d for d in dets if abs(d.t_cpa - p["t_cpa"]) < 15.0]
        assert near, f"missed the pass at {p['t_cpa']:.0f} s"


def test_classification_separates_vehicles_from_aircraft():
    plane = FL.Detection(t_cpa=100.0, f0=100.0, v=90.0, d=2000.0, z=20.0)
    truck = FL.Detection(t_cpa=100.0, f0=100.0, v=15.0, d=40.0, z=30.0)
    fast_but_close = FL.Detection(t_cpa=100.0, f0=100.0, v=90.0, d=80.0, z=30.0)
    assert FL.classify(plane) == "aircraft"
    assert FL.classify(truck) == "close"
    assert FL.classify(fast_but_close) == "close"


def test_confidence_needs_a_small_relative_residual():
    good = FL.Detection(t_cpa=100, f0=120, v=90, d=2000, z=20, rms_hz=0.4, points=120,
                        refined=True, kind="aircraft")
    bad = FL.Detection(t_cpa=100, f0=120, v=90, d=2000, z=20, rms_hz=4.0, points=120,
                       refined=True, kind="aircraft")
    unrefined = FL.Detection(t_cpa=100, f0=120, v=90, d=2000, z=40, rms_hz=0.1, points=120,
                             refined=False, kind="aircraft")
    assert FL.confidence(good) in ("high", "medium")
    assert FL.confidence(bad) == "low"
    assert FL.confidence(unrefined) == "low"


def test_harmonic_components_merge_into_one_event():
    base = FL.Detection(t_cpa=100.0, f0=100.0, v=90.0, d=2000.0, z=30.0, refined=True,
                        kind="aircraft")
    harmonic = FL.Detection(t_cpa=108.0, f0=200.0, v=88.0, d=2100.0, z=20.0, refined=True,
                            kind="aircraft")
    other = FL.Detection(t_cpa=400.0, f0=137.0, v=120.0, d=3000.0, z=25.0, refined=True,
                         kind="aircraft")
    merged = FL.merge_components([base, harmonic, other])
    assert len(merged) == 2
    keep = next(m for m in merged if abs(m.t_cpa - 100.0) < 20)
    assert 2 in keep.harmonics


def test_burst_flag_catches_a_broadband_event():
    """A vehicle passing the microphone makes broadband noise whose engine tone sweeps
    exactly like an aircraft's, so detected events must be checked against it.

    Note the arithmetic that sets the expectation: ``burst_fraction`` measures the share of
    the **+-90 s** window around the CPA that is bursty, so a 60 s burst can reach at most
    60/180 = 0.33 however perfectly it is detected. An expectation of ">0.5" would be
    unsatisfiable regardless of the detector's quality.
    """
    from dopplertrack.audio import compute_spectrogram

    rng = np.random.default_rng(0)
    sr = 4000
    x = rng.normal(0, 0.01, sr * 600).astype(np.float32)
    x[sr * 120:sr * 180] += rng.normal(0, 0.4, sr * 60).astype(np.float32)   # a 60 s burst
    sp = compute_spectrogram(x, sr, nperseg=4096, hop_s=0.25, fmin=40, fmax=450,
                             whiten_window_s=None)
    mask = FL.burst_mask(sp)
    ceiling = 60.0 / 180.0
    at_burst = FL.burst_fraction(mask, sp.t, 150.0)
    away = FL.burst_fraction(mask, sp.t, 450.0)
    assert at_burst > 0.8 * ceiling, f"burst missed: {at_burst:.3f} of a possible {ceiling:.3f}"
    assert away < 0.02
    # and the flag must actually reject the event
    from aerolocate.analyzers.doppler import MAX_BURST

    assert at_burst > MAX_BURST


def test_event_ranking_prefers_a_confident_sideways_pass():
    overhead = FL.Detection(t_cpa=100, f0=120, v=90, d=200, z=30, rms_hz=0.3, points=120,
                            refined=True, kind="aircraft", confidence="high")
    sideways = FL.Detection(t_cpa=400, f0=120, v=90, d=2200, z=25, rms_hz=0.3, points=120,
                            refined=True, kind="aircraft", confidence="high")
    bursty = FL.Detection(t_cpa=700, f0=120, v=90, d=2200, z=40, rms_hz=0.3, points=120,
                          refined=True, kind="aircraft", confidence="high", burst=0.9)
    from aerolocate.analyzers.doppler import rank_events

    ranked = rank_events([overhead, sideways, bursty])
    assert ranked[0] is sideways
    assert ranked[-1] is bursty


def test_choose_pair_requires_separated_events():
    a = FL.Detection(t_cpa=100, f0=120, v=90, d=2000, z=30, rms_hz=0.3, points=120,
                     refined=True, kind="aircraft", confidence="high")
    b = FL.Detection(t_cpa=140, f0=100, v=80, d=1800, z=28, rms_hz=0.3, points=120,
                     refined=True, kind="aircraft", confidence="high")
    from aerolocate.analyzers.doppler import choose_pair

    assert choose_pair([a, b]) is None               # only 40 s apart
    b.t_cpa = 500.0
    pair = choose_pair([a, b])
    assert pair is not None and pair[0].t_cpa < pair[1].t_cpa


# ---------------------------------------------------------------------------- shadow


def _mark_for(lat, lon, t, height_px=100.0, north=0.0):
    from aerolocate import solar

    p = solar.sun_position(lat, lon, t)
    ratio = float(p.shadow_ratio())
    az = (float(p.azimuth) + 180.0) % 360.0
    length = height_px * ratio
    bx, by = 500.0, 400.0
    return ShadowMark(
        bx, by, bx, by - height_px,
        bx + length * np.sin(np.radians(az)),
        by - length * np.cos(np.radians(az)),
        north_deg=north,
    ), float(p.elevation), float(p.azimuth)


@pytest.mark.parametrize(
    "lat,lon,iso",
    [(51.5, -0.12, "2026-06-21T10:00"), (40.7, -74.0, "2026-09-15T15:30"),
     (-33.9, 151.2, "2026-01-20T07:45"), (64.1, -21.9, "2026-04-02T13:00")],
)
def test_shadow_round_trip_recovers_the_true_angles(lat, lon, iso):
    t = U(iso)
    mark, true_elev, true_az = _mark_for(lat, lon, t)
    m = S.measure_from_mark(mark)
    assert m.elevation_deg == pytest.approx(true_elev, abs=1e-6)
    assert float(S.angular_difference(m.azimuth_deg, true_az)) == pytest.approx(0.0, abs=1e-6)


def test_shadow_support_peaks_at_the_truth():
    lat, lon, t = 40.7, -74.0, U("2026-09-15T15:30")
    mark, _e, _a = _mark_for(lat, lon, t)
    meas = [S.measure_from_mark(mark)]
    gla, glo = np.meshgrid(np.arange(20, 60, 0.25), np.arange(-130, -60, 0.25), indexing="ij")
    sup = S.shadow_support(meas, gla.ravel(), glo.ravel(), np.full(gla.size, t)).reshape(gla.shape)
    i = np.unravel_index(np.nanargmax(sup), sup.shape)
    from aerolocate.geo import haversine_m

    assert float(haversine_m(gla[i], glo[i], lat, lon)) < 40_000.0


def test_shadow_support_is_zero_when_the_sun_is_down():
    meas = [S.ShadowMeasurement(elevation_deg=30.0, sigma_elev_deg=2.0, mode="world")]
    night = U("2026-12-21T02:00")
    sup = S.shadow_support(meas, np.array([51.5]), np.array([0.0]), np.array([night]))
    assert float(sup[0]) == 0.0


def test_shadow_abstains_without_a_time_hypothesis():
    meas = [S.ShadowMeasurement(elevation_deg=30.0, sigma_elev_deg=2.0, mode="world")]
    sup = S.shadow_support(meas, np.array([51.5]), np.array([0.0]), np.array([np.nan]))
    assert not np.isfinite(sup[0])


def test_chronolocation_window_contains_the_truth():
    lat, lon, t = 40.7, -74.0, U("2026-09-15T15:30")
    mark, _e, _a = _mark_for(lat, lon, t)
    wins = S.chronolocate([S.measure_from_mark(mark)], lat, lon, ["2026-09-15"])
    assert wins
    assert any(w.start <= t <= w.end for w in wins)


def test_azimuth_narrows_the_constraint_substantially():
    """Elevation alone is a circle of constant solar elevation; adding the azimuth should
    reduce the consistent area by an order of magnitude."""
    lat, lon, t = 40.7, -74.0, U("2026-09-15T15:30")
    from aerolocate import solar

    p = solar.sun_position(lat, lon, t)
    gla, glo = np.meshgrid(np.arange(10, 70, 0.3), np.arange(-140, -50, 0.3), indexing="ij")
    cell = (0.3 * 111.32) * (0.3 * 111.32 * np.cos(np.radians(gla)))

    def area(meas):
        sup = S.shadow_support(meas, gla.ravel(), glo.ravel(),
                               np.full(gla.size, t)).reshape(gla.shape)
        return float(cell[sup > 0.5 * np.nanmax(sup)].sum())

    e_only = area([S.ShadowMeasurement(float(p.elevation), 1.5, "world")])
    with_az = area([S.ShadowMeasurement(float(p.elevation), 1.5, "world", float(p.azimuth), 3.0)])
    assert with_az < e_only / 5.0


def test_short_shadow_widens_the_uncertainty():
    """Near local noon the elevation is badly conditioned, and sigma must say so."""
    long_shadow = S.measure_from_mark(ShadowMark(0, 100, 0, 0, 300, 100))
    short_shadow = S.measure_from_mark(ShadowMark(0, 100, 0, 0, 10, 100))
    assert short_shadow.sigma_elev_deg > long_shadow.sigma_elev_deg


def test_no_north_reference_means_no_azimuth():
    m = S.measure_from_mark(ShadowMark(0, 100, 0, 0, 120, 100))
    assert m.azimuth_deg is None


# --------------------------------------------------------------------------- regions


def test_mains_frequency_partitions_the_world():
    sixty = regions_mains(60.0)
    fifty = regions_mains(50.0)
    assert "US" in sixty and "DE" not in sixty
    assert "DE" in fifty and "US" not in fifty
    # a genuinely mixed country belongs to both
    assert "JP" in sixty and "JP" in fifty


def regions_mains(hz):
    from aerolocate.regions import mains_frequency_countries

    return mains_frequency_countries(hz)


def test_region_support_is_normalised_and_abstains_on_unknowns():
    from aerolocate.regions import region_support

    s = region_support({"US": 0.0, "DE": -1.0}, np.array([40.7, 52.5, -20.0]),
                       np.array([-74.0, 13.4, 50.0]))
    assert s is not None
    assert s[0] == pytest.approx(1.0)
    assert 0.0 < s[1] < 1.0
    assert s[2] == pytest.approx(0.0)
    assert region_support({"ZZ": 0.0}, np.array([0.0]), np.array([0.0])) is None


def test_ocr_cues_extract_high_information_patterns():
    from aerolocate.analyzers.visual_cues import cues_from_text

    scores, matches = cues_from_text("Besuchen Sie www.beispiel.de  Tel +49 30 123456  10178 Berlin")
    assert scores
    assert max(scores, key=scores.get) == "DE"
    kinds = {m["kind"] for m in matches}
    assert "tld" in kinds and "phone" in kinds


def test_ocr_cues_detect_a_non_latin_script():
    from aerolocate.analyzers.visual_cues import cues_from_text, script_histogram

    hist = script_histogram("Вокзал Площадь")
    assert hist.get("cyrillic", 0) > 5
    scores, _m = cues_from_text("Вокзал Площадь")
    assert "RU" in scores
