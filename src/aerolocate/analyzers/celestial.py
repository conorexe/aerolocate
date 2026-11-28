"""Night sky — the Moon as a joint position-and-time constraint, stars as an optional hook.

Three things are worth separating, because they differ enormously in how automatable they are:

* **Moon phase** (implemented). The illuminated fraction of the disc is a function of time
  alone — no location, no camera orientation, nothing. So a photograph showing a recognisable
  phase is a *date* constraint on its own, usable on an image with no other metadata. The
  ambiguity is real and is reported: a given fraction recurs twice per synodic month and every
  month, so this narrows a year to a handful of windows rather than fixing a date.
* **Moon altitude and azimuth** (implemented; the measurement is the user's). Given a time
  this is the same kind of constraint as a shadow, and the two combine well because the Moon
  is often up in daylight.
* **Star-field plate solving** (hook only). A solved field gives the zenith direction and,
  with a time, the location — by far the strongest celestial method. It is not bundled
  because ``astrometry.net`` index files run to several gigabytes and a from-scratch solver is
  a project of its own. If ``solve-field`` is on PATH this module reports that it could be used.

Accuracy: the lunar series here is Meeus's abridged one, good to roughly 0.1–0.2°. That is
comparable to a careful visual estimate of the Moon's altitude, so it is reported as the
limiting error rather than buried.
"""

from __future__ import annotations

import datetime as dt
import shutil

import numpy as np

from .. import solar
from ..context import RunContext
from ..evidence import (
    Evidence,
    EvidenceKind,
    SurfaceEvidence,
    TimeEvidence,
    TimeWindow,
    bounded_support,
)
from ..media import MediaBundle
from .base import Hints, register, skipped

#: Tolerance on a user-estimated lunar altitude/azimuth, degrees. Dominated by the estimate,
#: not by the ephemeris.
SIGMA_ALT_DEG = 4.0
SIGMA_AZ_DEG = 6.0
#: Tolerance on a measured illuminated fraction. Judging phase by eye from a photograph is
#: good to perhaps five percentage points near quarter, and worse near full.
SIGMA_ILLUM = 0.06


def phase_windows(illum: float, t0: float, t1: float, sigma: float = SIGMA_ILLUM,
                  step_s: float = 3600.0) -> list[TimeWindow]:
    """Time windows in ``[t0, t1]`` whose lunar illumination matches a measurement.

    Scans rather than solves: the illumination curve is not monotone and recurs every synodic
    month, so finding *all* consistent windows matters more than finding one quickly. An hour
    step is far finer than the measurement warrants — the fraction changes about 3 % per hour
    near quarter.
    """
    if not (0.0 <= illum <= 1.0) or t1 <= t0:
        return []
    grid = np.arange(t0, t1 + step_s, step_s)
    il = np.asarray(solar.moon_illumination(grid), float)
    good = np.abs(il - illum) <= 2.0 * sigma
    if not np.any(good):
        return []
    out: list[TimeWindow] = []
    start: int | None = None
    for i, g in enumerate(good):
        if g and start is None:
            start = i
        elif not g and start is not None:
            out.append(TimeWindow(float(grid[start]), float(grid[i - 1]), label="celestial:phase"))
            start = None
    if start is not None:
        out.append(TimeWindow(float(grid[start]), float(grid[-1]), label="celestial:phase"))
    return out


def astrometry_available() -> bool:
    return shutil.which("solve-field") is not None


class CelestialAnalyzer:
    name = "celestial"
    tier = 2
    pass_no = 2

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_frames:
            return "celestial analysis needs an image or video frames"
        if _observation(hints) is None:
            tail = "" if astrometry_available() else "; star-field solving needs solve-field on PATH"
            return (
                "no celestial measurement was supplied. Pass --moon-illum F for a date "
                "constraint from the Moon's phase, or --moon-altaz ALT,AZ for a joint "
                "position-and-time constraint" + tail
            )
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]
        obs = _observation(hints)
        assert obs is not None
        illum, alt, az = obs
        out: list[Evidence] = []
        detail: dict = {
            "measured": {"illumination": illum, "altitude_deg": alt, "azimuth_deg": az},
            "ephemeris": "Meeus abridged lunar series",
            "ephemeris_accuracy_deg": solar.MOON_ACCURACY_DEG,
            "astrometry_net_available": astrometry_available(),
            "not_implemented": "star-field plate solving (hook only; see the module docstring)",
        }

        if illum is not None:
            span = hints.best_window
            if span is not None and span.span_s < 400 * 86400:
                t0, t1 = span.start, span.end
            else:
                now = dt.datetime.now(dt.UTC).timestamp()
                t0, t1 = now - 400 * 86400, now
                detail["search_range"] = "the last 400 days, since no time window was given"
            wins = phase_windows(illum, t0, t1)
            if wins:
                out.append(
                    TimeEvidence(
                        analyzer=self.name,
                        kind=EvidenceKind.TIME,
                        summary=(
                            f"a lunar illuminated fraction of {illum:.2f} is consistent with "
                            f"{len(wins)} window(s) in the searched range — phase recurs twice "
                            "per synodic month, so this narrows a date rather than fixing one"
                        ),
                        confidence=0.3,
                        detail=detail,
                        windows=wins,
                        strength=2.0,
                        exclusion=3.0,
                    )
                )

        if alt is not None:
            def fn(lat, lon, t, _alt=alt, _az=az):
                tt = np.asarray(t, float)
                lat = np.asarray(lat, float)
                have = np.isfinite(tt)
                if not np.any(have):
                    return np.zeros(lat.shape)
                m = solar.moon_position(lat, lon, tt)
                s = np.exp(-0.5 * ((m.elevation - _alt) / SIGMA_ALT_DEG) ** 2)
                if _az is not None:
                    from .shadow import angular_difference

                    s = s * np.exp(-0.5 * (angular_difference(m.azimuth, _az) / SIGMA_AZ_DEG) ** 2)
                # the Moon has to be above the horizon to have been photographed
                s = np.where(m.elevation > -0.5, s, 0.0)
                strength = 5.0 if _az is not None else 3.0
                return np.where(have, bounded_support(s, strength, 4.0), 0.0)

            az_txt = f", azimuth {az:.0f}°" if az is not None else " (no azimuth supplied)"
            out.append(
                SurfaceEvidence(
                    analyzer=self.name,
                    kind=EvidenceKind.SURFACE,
                    summary=(
                        f"Moon measured at altitude {alt:.1f}°{az_txt}; the ephemeris itself is "
                        f"good to {solar.MOON_ACCURACY_DEG}°, so the measurement dominates"
                    ),
                    confidence=0.5 if az is not None else 0.35,
                    detail=detail,
                    fn=fn,
                    couples_time=True,
                )
            )

        if not out:
            return [skipped(self.name, "the celestial measurement yielded no constraint", self.tier)]
        return out


def _observation(hints: Hints):
    """``(illumination, altitude, azimuth)`` from the hints, or ``None``."""
    extra = hints.celestial or {}
    illum = extra.get("illumination")
    alt = extra.get("altitude_deg")
    az = extra.get("azimuth_deg")
    if illum is None and alt is None:
        return None
    return illum, alt, az


register(CelestialAnalyzer())
