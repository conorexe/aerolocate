"""Analytic checks on the physics. No network, no media, no fitting.

These are the tests that matter most, because every other module is built on them. Each
asserts against a quantity that is known independently of this codebase — published
astronomy, a closed-form solution, or a conservation property — rather than against a value
this code produced earlier.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from aerolocate import geo, solar
from aerolocate.synth import doppler_synth as DS


def U(iso: str) -> float:
    return dt.datetime.fromisoformat(iso).replace(tzinfo=dt.UTC).timestamp()


# ------------------------------------------------------------------------------ the sun


@pytest.mark.parametrize(
    "iso,expected",
    [("2026-06-21T12:00", 23.44), ("2026-12-21T12:00", -23.44),
     ("2026-03-20T12:00", 0.0)],
)
def test_solar_declination_at_solstices_and_equinox(iso, expected):
    dec, _ra = solar.sun_declination_ra(U(iso))
    assert float(dec) == pytest.approx(expected, abs=0.25)


@pytest.mark.parametrize(
    "lat,lon,day",
    [(51.4778, 0.0, "2026-06-21"), (51.4778, 0.0, "2026-12-21"),
     (-33.87, 151.21, "2026-06-21"), (40.0, -105.0, "2026-09-23"),
     (0.0, 0.0, "2026-03-20")],
)
def test_noon_elevation_equals_the_closed_form(lat, lon, day):
    """At solar noon the elevation must be exactly ``90 - |lat - dec|``.

    This is the strongest single check available on the whole solar chain: it couples the
    declination, the equation of time, the hour angle and the horizontal conversion, and any
    error in any of them breaks it.
    """
    noon = float(solar.solar_noon_unix(lon, U(day + "T12:00")))
    p = solar.sun_position(lat, lon, noon, apply_refraction=False)
    dec, _ = solar.sun_declination_ra(noon)
    assert float(p.elevation) == pytest.approx(90.0 - abs(lat - float(dec)), abs=0.01)


def test_equation_of_time_annual_range():
    ts = U("2026-01-01T12:00") + np.arange(365) * 86400.0
    eot = solar.equation_of_time(ts)
    assert eot.min() == pytest.approx(-14.2, abs=0.6)
    assert eot.max() == pytest.approx(16.5, abs=0.6)


def test_official_sunrise_matches_published_tables():
    """London, 2026 June solstice: published sunrise 03:43 UTC, sunset 20:21 UTC."""
    rise, set_ = solar.daylight_window(
        51.4778, -0.0014, U("2026-06-21T12:00"), elev_deg=solar.OFFICIAL_SUNRISE_ELEV
    )
    assert float(rise) == pytest.approx(U("2026-06-21T03:43"), abs=90)
    assert float(set_) == pytest.approx(U("2026-06-21T20:21"), abs=90)


def test_polar_day_has_no_sunrise():
    rise, set_ = solar.daylight_window(78.0, 15.0, U("2026-06-21T12:00"))
    assert not np.isfinite(rise) and not np.isfinite(set_)


def test_shadow_ratio_is_cotangent_of_elevation():
    p = solar.sun_position(40.0, -105.0, U("2026-06-21T18:00"), apply_refraction=False)
    e = float(p.elevation)
    assert float(p.shadow_ratio()) == pytest.approx(1.0 / np.tan(np.radians(e)), rel=1e-9)


def test_no_shadow_when_the_sun_is_down():
    p = solar.sun_position(51.5, 0.0, U("2026-12-21T00:00"))
    assert float(p.elevation) < 0
    assert not np.isfinite(p.shadow_ratio()) or float(p.shadow_ratio()) == np.inf


def test_shadow_azimuth_is_opposite_the_sun():
    p = solar.sun_position(40.0, -74.0, U("2026-09-15T15:30"))
    assert float(p.shadow_azimuth) == pytest.approx((float(p.azimuth) + 180.0) % 360.0, abs=1e-9)


def test_solar_position_broadcasts():
    lat = np.linspace(-60, 60, 7)
    lon = np.linspace(-120, 120, 7)
    t = U("2026-05-01T12:00") + np.arange(7) * 3600.0
    p = solar.sun_position(lat, lon, t)
    assert p.elevation.shape == (7,)
    assert np.all(np.isfinite(p.elevation))


# ----------------------------------------------------------------------------- the moon


@pytest.mark.parametrize("iso,expected", [("2000-01-06T18:14", 0.0), ("2000-01-21T04:40", 1.0)])
def test_moon_illumination_at_known_new_and_full(iso, expected):
    m = solar.moon_position(0.0, 0.0, U(iso), apply_refraction=False)
    assert float(m.illumination) == pytest.approx(expected, abs=0.02)


def test_synodic_month_from_illumination_peaks():
    ts = U("2026-01-01T00:00") + np.arange(0, 400 * 86400, 3600.0)
    il = np.asarray(solar.moon_illumination(ts), float)
    pk = np.flatnonzero((il[1:-1] > il[:-2]) & (il[1:-1] >= il[2:])) + 1
    assert len(pk) >= 12
    assert float(np.mean(np.diff(ts[pk])) / 86400) == pytest.approx(29.53, abs=0.1)


def test_moon_distance_is_plausible():
    ts = U("2026-01-01T00:00") + np.arange(0, 60 * 86400, 86400.0)
    m = solar.moon_position(0.0, 0.0, ts, apply_refraction=False)
    assert 355_000 < m.distance_km.min() < 375_000
    assert 395_000 < m.distance_km.max() < 410_000


# -------------------------------------------------------------------------- the geodesy


def test_lla_enu_round_trip():
    lat, lon, alt = 40.8756, -73.5283, 37.0
    for de, dn, du in [(0, 0, 0), (1000, -2000, 50), (-15000, 8000, -20)]:
        la, lo, al = geo.enu_to_lla(de, dn, du, lat, lon, alt)
        e, n, u = geo.lla_to_enu(la, lo, al, lat, lon, alt)
        assert float(e) == pytest.approx(de, abs=0.01)
        assert float(n) == pytest.approx(dn, abs=0.01)
        assert float(u) == pytest.approx(du, abs=0.01)


def test_haversine_against_known_distance():
    """London to New York is about 5,570 km great-circle."""
    d = geo.haversine_m(51.5074, -0.1278, 40.7128, -74.0060) / 1000.0
    assert float(d) == pytest.approx(5570.0, rel=0.01)


def test_destination_and_bearing_are_inverse():
    for bearing in (0.0, 45.0, 123.4, 270.0, 359.0):
        la, lo = geo.destination(52.0, 13.0, bearing, 150_000.0)
        back = geo.initial_bearing(52.0, 13.0, la, lo)
        assert float(back) == pytest.approx(bearing, abs=0.2)
        assert float(geo.haversine_m(52.0, 13.0, la, lo)) == pytest.approx(150_000.0, rel=1e-3)


def test_bbox_area_against_the_whole_sphere():
    assert geo.GLOBE.area_km2() == pytest.approx(4 * np.pi * (geo.EARTH_R / 1000) ** 2, rel=1e-6)


def test_bbox_handles_the_antimeridian():
    box = geo.BBox(-10, 10, 170, -170)
    assert box.crosses_antimeridian
    assert bool(box.contains(0.0, 179.0))
    assert bool(box.contains(0.0, -179.0))
    assert not bool(box.contains(0.0, 0.0))


def test_equal_area_grid_is_roughly_equal_area():
    lat, lon = geo.equal_area_grid(geo.BBox(0, 60, 0, 60), 100.0)
    assert len(lat) == len(lon) > 100
    # the point density per unit area should not vary wildly with latitude
    low = np.count_nonzero(lat < 20) / 20.0
    high = np.count_nonzero(lat > 40) / 20.0
    assert 0.5 < high / low < 1.6


# --------------------------------------------------------------------- Doppler physics


def test_emission_time_solves_its_defining_equation():
    """``u + R(u)/c = t - tau_cpa`` is what the closed form must satisfy."""
    v, d, t_cpa, c = 120.0, 2500.0, 300.0, DS.C_SOUND
    t = np.linspace(200.0, 400.0, 101)
    u = DS.emission_offset(t, v, d, t_cpa, c)
    r = np.sqrt(d * d + (v * u) ** 2)
    lhs = u + r / c
    rhs = t - (t_cpa - d / c)
    assert np.allclose(lhs, rhs, atol=1e-6)


def test_doppler_ratio_asymptotes():
    """Far before and after the pass the ratio tends to ``c/(c-v)`` and ``c/(c+v)``."""
    v, d, c = 100.0, 1500.0, DS.C_SOUND
    before = DS.flyby_ratio(np.array([-4000.0]), v, d, 0.0, c)[0]
    after = DS.flyby_ratio(np.array([4000.0]), v, d, 0.0, c)[0]
    assert float(before) == pytest.approx(c / (c - v), rel=2e-3)
    assert float(after) == pytest.approx(c / (c + v), rel=2e-3)


def test_doppler_ratio_is_one_at_closest_approach():
    v, d, c = 90.0, 1200.0, DS.C_SOUND
    assert float(DS.flyby_ratio(np.array([0.0]), v, d, 0.0, c)[0]) == pytest.approx(1.0, abs=1e-9)


def test_doppler_ratio_is_monotone_decreasing():
    t = np.linspace(-600, 600, 2001)
    r = DS.flyby_ratio(t, 110.0, 2000.0, 0.0)
    assert np.all(np.diff(r) <= 1e-12)


def test_range_minimum_is_the_cpa_distance():
    d = 1800.0
    t = np.linspace(-300, 300, 1201)
    r = DS.flyby_range(t, 100.0, d, 0.0)
    assert float(r.min()) == pytest.approx(d, rel=1e-6)


def test_speed_of_sound_matches_the_standard_value():
    from dopplertrack.doppler import speed_of_sound

    assert speed_of_sound(0.0) == pytest.approx(331.3, abs=0.1)
    assert speed_of_sound(20.0) == pytest.approx(343.2, abs=0.5)
