"""Weather consistency — a pure eliminator, and a cheap one.

This module cannot locate anything. What it does is *contradict*: a crisp shadow in a
photograph is incompatible with the overcast the archive reports for that place and hour, and
visible snow cover is incompatible with a 20 °C summer afternoon. Applied to the few hundred
candidates that survive everything else, a negative constraint of that kind is exactly what
fusion needs late in the pipeline.

Why it is a **pass-4** analyzer
-------------------------------

Every other discriminative module can be evaluated anywhere for free — solar position is
arithmetic. Weather requires a network lookup per location, so it cannot be evaluated over a
hypothesis grid of a hundred thousand points; one request per hypothesis would be impossibly
slow and abusive to a free service.

So AeroLocate's pipeline has a fourth pass that runs **after a first fusion**, on that
fusion's top candidates only (``hints.candidates``). The evidence it produces is a lookup
table over those points, and the pipeline then fuses a second time. This is a real
architectural concession to a data-access constraint, and it is recorded as such
(DECISIONS.md D9) rather than hidden.

What is measured from the media
-------------------------------

Deliberately coarse, because coarse is what is reliable:

* **Cloud cover** — the fraction of detected sky that is grey/white rather than blue, which
  maps onto the archive's ``cloud_cover`` percentage well enough at the "clear / mixed /
  overcast" level and no better.
* **Direct sun** — whether cast shadows exist at all. This is the strongest single cue the
  module has, because it is nearly binary and the archive predicts it well.
* **Snow cover** — a large, bright, desaturated ground region.

Each is compared with a wide tolerance. The module reports what it measured so a reader can
disagree with it.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, SurfaceEvidence, bounded_support
from ..media import MediaBundle
from .base import Hints, register, skipped

#: Fraction of detected sky that must look grey/white for the scene to read as overcast.
OVERCAST_GREY_FRAC = 0.75
CLEAR_GREY_FRAC = 0.3
#: Minimum sky area needed before any cloud judgement is attempted.
MIN_SKY_FRACTION = 0.02
#: Bounded contribution. Modest in both directions: the measurements are coarse, and weather
#: must never be able to veto a physical fix on its own.
STRENGTH = 2.5
EXCLUSION = 3.5


@dataclass
class SceneWeather:
    sky_fraction: float = 0.0
    grey_fraction: float = float("nan")      # of the sky, how much is grey/white
    direct_sun: bool | None = None
    snow_fraction: float = 0.0
    frames: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def implied_cloud_pct(self) -> float | None:
        if not np.isfinite(self.grey_fraction) or self.sky_fraction < MIN_SKY_FRACTION:
            return None
        return float(np.clip(self.grey_fraction, 0.0, 1.0) * 100.0)

    def to_dict(self) -> dict:
        return {
            "sky_fraction": round(self.sky_fraction, 4),
            "grey_fraction_of_sky": (
                None if not np.isfinite(self.grey_fraction) else round(self.grey_fraction, 4)
            ),
            "implied_cloud_cover_pct": self.implied_cloud_pct,
            "direct_sun": self.direct_sun,
            "snow_fraction": round(self.snow_fraction, 4),
            "frames_examined": self.frames,
            "notes": self.notes,
        }


def measure_scene(paths: list[Path]) -> SceneWeather:
    """Estimate sky, cloudiness, direct sun and snow from a few frames."""
    import cv2

    from .shadow import shadow_mask, sky_mask

    out = SceneWeather()
    greys: list[float] = []
    skies: list[float] = []
    shadows: list[float] = []
    snows: list[float] = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        out.frames += 1
        img = bgr.astype(np.float32) / 255.0
        b, g, r = img[..., 0], img[..., 1], img[..., 2]
        sk = sky_mask(bgr)
        skies.append(float(sk.mean()))
        if sk.sum() > 200:
            # grey/white sky: low saturation. Blue sky has b clearly above r.
            mx = np.maximum(np.maximum(b, g), r)
            mn = np.minimum(np.minimum(b, g), r)
            sat = (mx - mn) / np.maximum(mx, 1e-6)
            greys.append(float((sat[sk] < 0.18).mean()))
        shadows.append(float(shadow_mask(bgr).mean()))
        # snow: bright, desaturated, and in the lower part of the frame (ground, not sky)
        mx = np.maximum(np.maximum(b, g), r)
        mn = np.minimum(np.minimum(b, g), r)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        rows = np.linspace(0.0, 1.0, img.shape[0])[:, None]
        lower = np.broadcast_to(rows > 0.45, img.shape[:2])
        snows.append(float(((mx > 0.8) & (sat < 0.12) & lower).mean()))

    if not out.frames:
        out.notes.append("no frames could be read")
        return out
    out.sky_fraction = float(np.mean(skies)) if skies else 0.0
    out.grey_fraction = float(np.mean(greys)) if greys else float("nan")
    out.snow_fraction = float(np.mean(snows)) if snows else 0.0
    if shadows:
        frac = float(np.mean(shadows))
        out.direct_sun = bool(frac > 0.01)
        out.notes.append(
            f"cast shadow covers {frac:.1%} of the frame, read as "
            f"{'direct sun' if out.direct_sun else 'no direct sun'}"
        )
    if out.sky_fraction < MIN_SKY_FRACTION:
        out.notes.append(
            f"only {out.sky_fraction:.1%} of the frame looks like sky, so no cloud "
            "judgement was attempted"
        )
    return out


def _support_one(scene: SceneWeather, w: dict[str, float], sun_up: bool) -> tuple[float, list[str]]:
    """Agreement in ``[0, 1]`` between the measured scene and one archive sample."""
    terms: list[float] = []
    why: list[str] = []

    cloud = scene.implied_cloud_pct
    if cloud is not None and "cloud_cover" in w:
        # a wide Gaussian: this measurement is good to roughly "clear / mixed / overcast"
        d = (cloud - w["cloud_cover"]) / 45.0
        terms.append(float(np.exp(-0.5 * d * d)))
        why.append(f"scene reads {cloud:.0f}% cloud, archive {w['cloud_cover']:.0f}%")

    if scene.direct_sun is not None and sun_up and "cloud_cover" in w:
        # the strongest cue: shadows exist, or they do not
        p_sun = float(np.clip(1.0 - w["cloud_cover"] / 100.0, 0.02, 0.98))
        terms.append(p_sun if scene.direct_sun else 1.0 - p_sun)
        why.append(
            f"{'cast shadows present' if scene.direct_sun else 'no cast shadows'} against "
            f"{w['cloud_cover']:.0f}% cloud"
        )

    if "precipitation" in w and scene.direct_sun is not None:
        if scene.direct_sun and w["precipitation"] > 1.0:
            terms.append(0.1)
            why.append(f"direct sun but {w['precipitation']:.1f} mm of rain in the archive")

    if scene.snow_fraction > 0.15:
        snow_ok = w.get("snow_depth_m", 0.0) > 0.01 or w.get("temperature_c", 99.0) < 4.0
        terms.append(0.85 if snow_ok else 0.15)
        why.append(
            f"snow-like ground over {scene.snow_fraction:.0%} of the frame against "
            f"{w.get('temperature_c', float('nan')):.0f} C"
        )

    if not terms:
        return float("nan"), why
    return float(np.clip(np.prod(terms) ** (1.0 / len(terms)), 0.0, 1.0)), why


class WeatherAnalyzer:
    name = "weather"
    tier = 2
    #: Pass 4: runs after a first fusion, on its top candidates. See the module docstring.
    pass_no = 4

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_frames:
            return "weather consistency needs an image or video frames"
        if ctx.offline:
            return "the historical weather archive needs the network, and --offline was given"
        if not hints.candidates:
            return (
                "no candidate locations survived the earlier passes, and weather can only "
                "check candidates — it cannot generate them"
            )
        if not hints.time_windows:
            return "no candidate time, so there is no archive hour to compare against"
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        from .. import solar
        from ..data import openmeteo

        scene = measure_scene([Path(p) for p in bundle.frames(max_frames=6)[:4]])
        if scene.implied_cloud_pct is None and scene.direct_sun is None:
            return [
                skipped(
                    self.name,
                    "nothing weather-related could be measured from the frames "
                    + (f"({scene.notes[0]})" if scene.notes else ""),
                    self.tier,
                )
            ]

        window = hints.best_window
        assert window is not None
        pts = [(la, lo) for la, lo, _t in hints.candidates]
        try:
            series = openmeteo.fetch(pts, window.start - 3600, window.end + 3600, ctx)
        except Exception as exc:                               # noqa: BLE001
            return [skipped(self.name, f"the weather archive was unreachable ({exc})", self.tier)]
        if not series:
            return [skipped(self.name, "the weather archive returned nothing", self.tier)]

        # lookup table keyed on the rounded point, matching what was requested
        table: dict[tuple[float, float], openmeteo.HourlyWeather] = {
            (round(s.lat, 1), round(s.lon, 1)): s for s in series
        }
        rows: list[dict] = []
        for la, lo, t in hints.candidates:
            s = table.get((round(la, 1), round(lo, 1)))
            if s is None or not len(s.times):
                continue
            tt = float(t) if np.isfinite(t) else window.mid
            w = s.at(tt)
            sun_up = bool(np.asarray(solar.sun_position(la, lo, tt).elevation) > 0.5)
            sup, why = _support_one(scene, w, sun_up)
            if not np.isfinite(sup):
                continue
            rows.append({
                "lat": round(float(la), 5), "lon": round(float(lo), 5), "t": tt,
                "support": round(sup, 4), "sun_up": sun_up,
                "archive": {k: round(v, 2) for k, v in w.items()},
                "why": why,
            })

        if not rows:
            return [skipped(self.name, "no candidate could be matched to archive data", self.tier)]

        from scipy.spatial import cKDTree

        from ..geo import lla_to_ecef

        pts_arr = np.array([[r["lat"], r["lon"]] for r in rows], float)
        sup_arr = np.array([r["support"] for r in rows], float)
        tree = cKDTree(lla_to_ecef(pts_arr[:, 0], pts_arr[:, 1], np.zeros(len(pts_arr))))

        def fn(lat, lon, t, _tree=tree, _sup=sup_arr):
            lat = np.asarray(lat, float)
            lon = np.asarray(lon, float)
            q = lla_to_ecef(lat.ravel(), lon.ravel(), np.zeros(lat.size))
            dist, idx = _tree.query(q, k=1)
            # the archive's own resolution is ~25 km, so a candidate within that distance of
            # a looked-up point shares its weather; beyond it this module has no data at all
            near = np.asarray(dist).reshape(lat.shape) < 25_000.0
            s = _sup[np.asarray(idx).reshape(lat.shape)]
            return np.where(near, bounded_support(s, STRENGTH, EXCLUSION), 0.0)

        best = max(rows, key=lambda r: r["support"])
        worst = min(rows, key=lambda r: r["support"])
        measured = []
        if scene.implied_cloud_pct is not None:
            measured.append(f"{scene.implied_cloud_pct:.0f}% cloud")
        if scene.direct_sun is not None:
            measured.append("direct sun" if scene.direct_sun else "no direct sun")
        if scene.snow_fraction > 0.15:
            measured.append(f"snow over {scene.snow_fraction:.0%} of the ground")

        return [
            SurfaceEvidence(
                analyzer=self.name,
                kind=EvidenceKind.SURFACE,
                summary=(
                    f"scene reads as {', '.join(measured)}; against the archive this supports "
                    f"{sum(1 for r in rows if r['support'] > 0.6)} and contradicts "
                    f"{sum(1 for r in rows if r['support'] < 0.3)} of {len(rows)} candidates"
                ),
                confidence=0.4,
                detail={
                    "scene": scene.to_dict(),
                    "candidates_scored": len(rows),
                    "best": best,
                    "worst": worst,
                    "window_utc": [_iso(window.start), _iso(window.end)],
                    "source": "Open-Meteo historical archive (ERA5), free, no key",
                    "role": (
                        "this module eliminates candidates; it cannot generate them, and its "
                        "contribution is bounded so it can never veto a physical fix"
                    ),
                    "rows": rows[:40],
                },
                fn=fn,
                couples_time=True,
            )
        ]


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%Y-%m-%d %H:%M")


register(WeatherAnalyzer())
