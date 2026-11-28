"""Solar and lunar position, vectorised over (lat, lon, time).

Why in-house rather than ``pysolar`` / ``ephem`` / ``astropy``: fusion evaluates the shadow
constraint at the product of a hypothesis grid and a time grid — millions of
``(lat, lon, t)`` triples per run. Those libraries are scalar-oriented or carry an ephemeris
download. The algorithm here is numpy-vectorised end to end and takes arrays of any
broadcastable shape.

Accuracy: the sun follows NOAA's implementation of Meeus, good to about 0.01° over
1800–2200 — three orders of magnitude better than any shadow measurement, which is the only
accuracy that matters here. The moon uses Meeus's abridged ("Astronomical Algorithms" ch. 47)
series, good to roughly 0.1–0.2°; that is comparable to a careful visual estimate of the
moon's altitude, so the module reports it as the limiting error rather than hiding it.

All times are POSIX seconds (UTC). All angles are degrees. Azimuth is measured clockwise
from true north.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Accuracy of the moon series, degrees. Quoted in evidence so a user can see why the
#: lunar constraint is looser than the solar one.
MOON_ACCURACY_DEG = 0.2
#: Accuracy of the solar series, degrees.
SUN_ACCURACY_DEG = 0.01

_J1970 = 2440587.5
_J2000 = 2451545.0


def julian_day(unix_s):
    return np.asarray(unix_s, float) / 86400.0 + _J1970


def julian_century(unix_s):
    return (julian_day(unix_s) - _J2000) / 36525.0


# --------------------------------------------------------------------------------- the sun


def _sun_ecliptic(t):
    """(apparent longitude, obliquity, mean longitude, eccentricity, mean anomaly), degrees."""
    l0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    m = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    mr = np.radians(m)
    c = (
        np.sin(mr) * (1.914602 - t * (0.004817 + 0.000014 * t))
        + np.sin(2 * mr) * (0.019993 - 0.000101 * t)
        + np.sin(3 * mr) * 0.000289
    )
    true_long = l0 + c
    omega = 125.04 - 1934.136 * t
    app_long = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * np.cos(np.radians(omega))
    return app_long, eps, l0, e, m


def sun_declination_ra(unix_s):
    """(declination, right ascension) of the sun, degrees."""
    t = julian_century(unix_s)
    app_long, eps, _, _, _ = _sun_ecliptic(t)
    lam, ep = np.radians(app_long), np.radians(eps)
    dec = np.degrees(np.arcsin(np.sin(ep) * np.sin(lam)))
    ra = np.degrees(np.arctan2(np.cos(ep) * np.sin(lam), np.cos(lam))) % 360.0
    return dec, ra


def equation_of_time(unix_s):
    """Apparent minus mean solar time, in minutes."""
    t = julian_century(unix_s)
    _, eps, l0, e, m = _sun_ecliptic(t)
    y = np.tan(np.radians(eps) / 2.0) ** 2
    l0r, mr = np.radians(l0), np.radians(m)
    eot = (
        y * np.sin(2 * l0r)
        - 2 * e * np.sin(mr)
        + 4 * e * y * np.sin(mr) * np.cos(2 * l0r)
        - 0.5 * y * y * np.sin(4 * l0r)
        - 1.25 * e * e * np.sin(2 * mr)
    )
    return 4.0 * np.degrees(eot)


def refraction(elev_deg):
    """Atmospheric refraction to *add* to a true elevation, degrees (NOAA piecewise fit).

    Matters only near the horizon, where it reaches ~0.5° — about one solar diameter, which
    is enough to shift a sunrise-shadow latitude estimate noticeably.
    """
    e = np.asarray(elev_deg, float)
    te = np.tan(np.radians(np.clip(e, -1.0, 89.9)))
    with np.errstate(divide="ignore", invalid="ignore"):
        mid = 58.1 / te - 0.07 / te**3 + 0.000086 / te**5
        low = 1735.0 + e * (-518.2 + e * (103.4 + e * (-12.79 + e * 0.711)))
        very_low = -20.772 / te
    r = np.where(e > 85.0, 0.0, np.where(e > 5.0, mid, np.where(e > -0.575, low, very_low)))
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0) / 3600.0


def _horizontal(lat, lon, dec_deg, ha_deg, apply_refraction=True):
    """Shared declination/hour-angle -> (elevation, azimuth) conversion."""
    la = np.radians(np.asarray(lat, float))
    dec = np.radians(dec_deg)
    ha = np.radians(((np.asarray(ha_deg, float) + 180.0) % 360.0) - 180.0)
    cos_z = np.clip(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha), -1.0, 1.0)
    zenith = np.arccos(cos_z)
    elev = 90.0 - np.degrees(zenith)
    sin_z = np.sin(zenith)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = (np.sin(la) * cos_z - np.sin(dec)) / (np.cos(la) * sin_z)
    az = np.degrees(np.arccos(np.clip(arg, -1.0, 1.0)))
    az = np.where(np.degrees(ha) > 0.0, (az + 180.0) % 360.0, (540.0 - az) % 360.0)
    # degenerate at the zenith and at the poles: azimuth is undefined, not wrong
    az = np.where(sin_z < 1e-9, 0.0, az)
    if apply_refraction:
        elev = elev + refraction(elev)
    return elev, az % 360.0


@dataclass
class SunPosition:
    elevation: np.ndarray      # degrees above the horizon, refracted
    azimuth: np.ndarray        # degrees clockwise from true north
    declination: np.ndarray
    hour_angle: np.ndarray

    @property
    def shadow_azimuth(self) -> np.ndarray:
        """Direction a shadow points, i.e. from the object's base towards its shadow tip."""
        return (self.azimuth + 180.0) % 360.0

    def shadow_ratio(self) -> np.ndarray:
        """Shadow length divided by object height, for a vertical object on level ground.

        ``inf`` at or below the horizon, where no shadow is cast.
        """
        e = np.radians(np.clip(self.elevation, 1e-6, 90.0))
        return np.where(self.elevation <= 0.0, np.inf, 1.0 / np.tan(e))


def sun_position(lat, lon, unix_s, apply_refraction: bool = True) -> SunPosition:
    """Solar elevation and azimuth. ``lat``, ``lon`` and ``unix_s`` broadcast together."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    unix_s = np.asarray(unix_s, float)
    dec, _ = sun_declination_ra(unix_s)
    eot = equation_of_time(unix_s)
    # minutes since UTC midnight, then to true solar time at this longitude
    minutes = (unix_s % 86400.0) / 60.0
    true_solar = minutes + eot + 4.0 * lon
    ha = true_solar / 4.0 - 180.0
    elev, az = _horizontal(lat, lon, dec, ha, apply_refraction)
    return SunPosition(elev, az, np.broadcast_to(dec, np.shape(elev)).copy(), np.asarray(ha, float))


def solar_noon_unix(lon, day_unix_s):
    """POSIX time of solar noon on the UTC day containing ``day_unix_s``, at ``lon``."""
    day0 = np.floor(np.asarray(day_unix_s, float) / 86400.0) * 86400.0
    eot = equation_of_time(day0 + 43200.0)
    return day0 + (720.0 - 4.0 * np.asarray(lon, float) - eot) * 60.0


#: Elevation of the sun's *centre* at official sunrise/sunset: refraction (-0.567°) plus the
#: solar semidiameter (-0.266°). Pass this to ``daylight_window`` to reproduce published
#: sunrise tables (verified to within 11 s at London's 2026 solstice).
OFFICIAL_SUNRISE_ELEV = -0.833


def daylight_window(lat, lon, day_unix_s, elev_deg: float = 0.0):
    """``(sunrise, sunset)`` POSIX times, or ``(nan, nan)`` for polar day/night.

    Used to throw away hypothesis times at which the sun is below the horizon before the
    shadow module wastes work on them.

    The default ``elev_deg=0`` is *geometric* sunrise — the moment the sun's centre crosses
    the true horizon, which is the condition for a shadow to exist and therefore the right
    default here. It runs about 7 minutes inside published sunrise times; pass
    ``OFFICIAL_SUNRISE_ELEV`` for those.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    noon = solar_noon_unix(lon, day_unix_s)
    dec, _ = sun_declination_ra(noon)
    la, de = np.radians(lat), np.radians(dec)
    z = np.radians(90.0 - elev_deg)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_ha = (np.cos(z) - np.sin(la) * np.sin(de)) / (np.cos(la) * np.cos(de))
    bad = np.abs(cos_ha) > 1.0
    ha = np.degrees(np.arccos(np.clip(cos_ha, -1.0, 1.0)))
    half = ha * 4.0 * 60.0
    rise = np.where(bad, np.nan, noon - half)
    set_ = np.where(bad, np.nan, noon + half)
    return rise, set_


# -------------------------------------------------------------------------------- the moon


def _moon_ecliptic(t):
    """Geocentric ecliptic (longitude, latitude, distance_km) of the moon, Meeus abridged."""
    # mean elements, degrees
    lp = 218.3164477 + 481267.88123421 * t - 0.0015786 * t**2 + t**3 / 538841.0
    d = 297.8501921 + 445267.1114034 * t - 0.0018819 * t**2 + t**3 / 545868.0
    m = 357.5291092 + 35999.0502909 * t - 0.0001536 * t**2
    mp = 134.9633964 + 477198.8675055 * t + 0.0087414 * t**2 + t**3 / 69699.0
    f = 93.2720950 + 483202.0175233 * t - 0.0036539 * t**2 - t**3 / 3526000.0
    dr, mr, mpr, fr = (np.radians(x) for x in (d, m, mp, f))

    lon = lp + (
        6.288774 * np.sin(mpr)
        + 1.274027 * np.sin(2 * dr - mpr)
        + 0.658314 * np.sin(2 * dr)
        + 0.213618 * np.sin(2 * mpr)
        - 0.185116 * np.sin(mr)
        - 0.114332 * np.sin(2 * fr)
        + 0.058793 * np.sin(2 * dr - 2 * mpr)
        + 0.057066 * np.sin(2 * dr - mr - mpr)
        + 0.053322 * np.sin(2 * dr + mpr)
        + 0.045758 * np.sin(2 * dr - mr)
        - 0.040923 * np.sin(mr - mpr)
        - 0.034720 * np.sin(dr)
        - 0.030383 * np.sin(mr + mpr)
        + 0.015327 * np.sin(2 * dr - 2 * fr)
        - 0.012528 * np.sin(mpr + 2 * fr)
        + 0.010980 * np.sin(mpr - 2 * fr)
        + 0.010675 * np.sin(4 * dr - mpr)
        + 0.010034 * np.sin(3 * mpr)
    )
    lat = (
        5.128122 * np.sin(fr)
        + 0.280602 * np.sin(mpr + fr)
        + 0.277693 * np.sin(mpr - fr)
        + 0.173237 * np.sin(2 * dr - fr)
        + 0.055413 * np.sin(2 * dr - mpr + fr)
        + 0.046271 * np.sin(2 * dr - mpr - fr)
        + 0.032573 * np.sin(2 * dr + fr)
        + 0.017198 * np.sin(2 * mpr + fr)
        + 0.009266 * np.sin(2 * dr + mpr - fr)
    )
    dist = 385000.56 + (
        -20905.355 * np.cos(mpr)
        - 3699.111 * np.cos(2 * dr - mpr)
        - 2955.968 * np.cos(2 * dr)
        - 569.925 * np.cos(2 * mpr)
        + 48.888 * np.cos(mr)
        - 3.149 * np.cos(2 * fr)
        + 246.158 * np.cos(2 * dr - 2 * mpr)
        - 152.138 * np.cos(2 * dr - mr - mpr)
        - 170.733 * np.cos(2 * dr + mpr)
        - 204.586 * np.cos(2 * dr - mr)
        - 129.620 * np.cos(mr - mpr)
        + 108.743 * np.cos(dr)
        + 104.755 * np.cos(mr + mpr)
    )
    return lon % 360.0, lat, dist


def _gmst_deg(unix_s):
    """Greenwich mean sidereal time, degrees."""
    jd = julian_day(unix_s)
    t = (jd - _J2000) / 36525.0
    g = 280.46061837 + 360.98564736629 * (jd - _J2000) + 0.000387933 * t**2 - t**3 / 38710000.0
    return g % 360.0


@dataclass
class MoonPosition:
    elevation: np.ndarray
    azimuth: np.ndarray
    distance_km: np.ndarray
    illumination: np.ndarray    # fraction of the disc lit, 0..1
    phase_angle: np.ndarray     # degrees; 0 = full, 180 = new
    accuracy_deg: float = MOON_ACCURACY_DEG


def moon_position(lat, lon, unix_s, apply_refraction: bool = True) -> MoonPosition:
    """Topocentric lunar altitude/azimuth plus illuminated fraction.

    Parallax is applied (the moon is close enough that the ~1° topocentric correction
    matters at this accuracy); libration and nutation are not.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    unix_s = np.asarray(unix_s, float)
    t = julian_century(unix_s)
    mlon, mlat, dist = _moon_ecliptic(t)
    _, eps, _, _, _ = _sun_ecliptic(t)
    lam, bet, ep = np.radians(mlon), np.radians(mlat), np.radians(eps)
    ra = np.arctan2(
        np.sin(lam) * np.cos(ep) - np.tan(bet) * np.sin(ep), np.cos(lam)
    )
    dec = np.arcsin(np.sin(bet) * np.cos(ep) + np.cos(bet) * np.sin(ep) * np.sin(lam))
    ha = _gmst_deg(unix_s) + lon - np.degrees(ra)

    elev, az = _horizontal(lat, lon, np.degrees(dec), ha, apply_refraction=False)
    # topocentric parallax: the observer sits one earth radius off the geocentre
    par = np.degrees(np.arcsin(np.clip(6378.14 / dist, -1, 1)))
    elev = elev - par * np.cos(np.radians(elev))
    if apply_refraction:
        elev = elev + refraction(elev)

    # phase angle from the sun-moon elongation (geocentric is plenty at 0.2 deg)
    slon, _ = sun_declination_ra(unix_s)
    sun_lam, _, sl0, _, _ = _sun_ecliptic(t)
    elong = np.radians(((mlon - sun_lam) + 180.0) % 360.0 - 180.0)
    phase = np.degrees(np.arccos(np.clip(np.cos(elong) * np.cos(bet), -1, 1)))
    illum = (1.0 + np.cos(np.radians(180.0 - phase))) / 2.0
    del slon, sl0
    return MoonPosition(elev, az % 360.0, np.asarray(dist, float), illum, 180.0 - phase)


def moon_illumination(unix_s) -> np.ndarray:
    """Illuminated fraction of the lunar disc, 0..1. No location needed, so this works as a
    *date* constraint on any photo showing the moon's phase."""
    return moon_position(0.0, 0.0, unix_s, apply_refraction=False).illumination
