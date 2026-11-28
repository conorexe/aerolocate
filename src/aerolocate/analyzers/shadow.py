"""Sun and shadow geometry — chronolocation, and a latitude constraint.

The physics is the easy part. A vertical object of height ``h`` casting a shadow of length
``L`` on level ground implies a solar elevation ``alpha = atan(h/L)``, and the shadow points
away from the sun, so ``sun_azimuth = shadow_azimuth + 180``. Because ``h/L`` is a *ratio*,
no absolute scale and no camera calibration are needed — which is exactly why this method is
practical on arbitrary photographs.

Where it gets subtle
--------------------

**The ratio must be a ratio of world lengths, not image lengths.** A pinhole camera does not
preserve length ratios between a vertical object and a horizontal shadow; the bias grows with
how far the pair sits from the principal point and with how much the camera is tilted. This
module therefore distinguishes three measurement modes and assigns each an honest uncertainty
instead of pretending they are equivalent:

* ``world`` — object height and shadow length in **metres**, typically read off a satellite
  view or from a known object. No projective assumption at all. σ comes from the stated
  measurement error. **This is the accurate path.**
* ``image`` — pixel lengths, under the assumption that the camera was roughly level and the
  pair near the image centre. Usable and often all that is available, but the elevation σ is
  inflated to cover the projective bias, and the module says so in its output.
* ``azimuth`` — shadow *direction* only, which needs a north reference in the image (a map or
  satellite screenshot has north up; a photograph generally does not).

**Elevation alone cannot locate anything.** The locus of a given solar elevation at a given
instant is a circle on the globe centred on the subsolar point. Fix the date instead and the
constraint becomes a relation between latitude and time of day. So shadow evidence is a
``SURFACE``: it scores hypotheses that something else proposed, and on its own it yields a
band, not a point. Combined with a time from ENF it becomes a latitude constraint; combined
with an azimuth it pins the longitude too.

**Below the horizon there is no shadow.** A hypothesis whose sun is down is not merely
unlikely, it is impossible, and is scored accordingly.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import solar
from ..context import RunContext
from ..evidence import Evidence, EvidenceKind, SurfaceEvidence, TimeWindow, bounded_support
from ..media import MediaBundle
from .base import Hints, ShadowMark, register, skipped

#: Elevation uncertainty for a measurement taken from pixel lengths, degrees. Covers the
#: projective bias of treating an image length ratio as a world length ratio. Calibrated
#: by construction rather than by experiment: a 15° camera tilt with the pair a third of the
#: frame from centre moves the implied elevation by roughly this much.
SIGMA_ELEV_IMAGE_DEG = 6.0
#: Elevation uncertainty for metre measurements off a rectified or satellite view.
SIGMA_ELEV_WORLD_DEG = 1.5
#: Azimuth uncertainty, degrees. Dominated by the north reference, not by the shadow trace.
SIGMA_AZIM_DEG = 8.0
#: A shadow shorter than this fraction of the object's height conditions the elevation badly
#: (near local noon, d(alpha)/d(L/h) collapses), and the σ is widened in proportion.
SHORT_SHADOW_RATIO = 0.25


@dataclass
class ShadowMeasurement:
    """One object/shadow pair reduced to angles, with honest uncertainties."""

    elevation_deg: float
    sigma_elev_deg: float
    mode: str                            # "world" | "image"
    azimuth_deg: float | None = None     # sun azimuth (already flipped from the shadow)
    sigma_azim_deg: float = SIGMA_AZIM_DEG
    #: Media time in seconds, for a video where different frames constrain different instants.
    t_media: float | None = None
    source: str = ""
    ratio_h_over_l: float = float("nan")

    def to_dict(self) -> dict:
        return {
            "elevation_deg": round(self.elevation_deg, 3),
            "sigma_elev_deg": round(self.sigma_elev_deg, 3),
            "azimuth_deg": None if self.azimuth_deg is None else round(self.azimuth_deg, 2),
            "sigma_azim_deg": round(self.sigma_azim_deg, 2),
            "mode": self.mode,
            "t_media": self.t_media,
            "shadow_ratio_h_over_l": (
                None if not np.isfinite(self.ratio_h_over_l) else round(self.ratio_h_over_l, 4)
            ),
            "source": self.source,
        }


def elevation_from_ratio(height: float, shadow_length: float) -> float:
    """Solar elevation in degrees from a height / shadow-length pair (any consistent unit)."""
    if shadow_length <= 0:
        return 90.0
    return float(np.degrees(np.arctan2(height, shadow_length)))


def sigma_for_ratio(height: float, shadow_length: float, base_sigma: float,
                    rel_error: float = 0.08) -> float:
    """Propagate a relative length error into an elevation error, in degrees.

    ``alpha = atan(h/L)`` so ``d(alpha)/d(h/L) = 1/(1 + (h/L)^2)``. Near local noon the
    shadow is short, ``h/L`` is large, and the derivative collapses: a 10 % length error then
    barely moves the elevation, but conversely the *elevation* barely constrains the length —
    the information flows the other way, and a short shadow is a weak latitude constraint.
    Both effects are captured by propagating through the derivative rather than quoting a
    fixed σ.
    """
    if shadow_length <= 0:
        return 90.0
    r = height / shadow_length
    deriv = 1.0 / (1.0 + r * r)                        # d(alpha)/dr, radians
    sigma_r = r * rel_error * np.sqrt(2.0)             # independent relative errors on h and L
    from_meas = float(np.degrees(deriv * sigma_r))
    return float(np.hypot(base_sigma, from_meas))


def measure_from_mark(mark: ShadowMark, mode: str = "image") -> ShadowMeasurement:
    """Reduce a pixel-marked object/shadow pair to angles."""
    h = float(np.hypot(mark.tx - mark.bx, mark.ty - mark.by))
    ell = float(np.hypot(mark.sx - mark.bx, mark.sy - mark.by))
    elev = elevation_from_ratio(h, ell)
    base = SIGMA_ELEV_IMAGE_DEG if mode == "image" else SIGMA_ELEV_WORLD_DEG
    sigma = sigma_for_ratio(h, ell, base)
    if ell < SHORT_SHADOW_RATIO * h:
        sigma = float(np.hypot(sigma, 8.0))            # near-noon: badly conditioned

    azim = None
    if mark.north_deg is not None:
        # Image +x is right, +y is DOWN. The shadow vector points from the object's base to
        # its shadow tip; the sun is in the opposite direction.
        dx = mark.sx - mark.bx
        dy = mark.sy - mark.by
        shadow_img_deg = (np.degrees(np.arctan2(dx, -dy))) % 360.0   # clockwise from image up
        shadow_az = (shadow_img_deg + mark.north_deg) % 360.0
        azim = (shadow_az + 180.0) % 360.0
    return ShadowMeasurement(
        elevation_deg=elev,
        sigma_elev_deg=sigma,
        mode=mode,
        azimuth_deg=azim,
        t_media=mark.t_media,
        source=mark.frame or "user mark",
        ratio_h_over_l=h / ell if ell > 0 else float("inf"),
    )


def angular_difference(a, b):
    """Smallest signed difference between two azimuths, degrees in (-180, 180]."""
    return ((np.asarray(a, float) - np.asarray(b, float) + 180.0) % 360.0) - 180.0


def shadow_support(measurements: list[ShadowMeasurement], lat, lon, t,
                   media_t0_utc: float | None = None) -> np.ndarray:
    """Agreement in ``[0, 1]`` of each ``(lat, lon, t)`` hypothesis with the measurements.

    Several measurements multiply, because they are independent observations of the same
    geometry. A hypothesis with no time at all cannot be scored and comes back as ``nan``,
    which the caller turns into an abstention.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    t = np.asarray(t, float)
    out = np.ones(lat.shape)
    have_time = np.isfinite(t)
    if not np.any(have_time):
        return np.full(lat.shape, np.nan)

    for m in measurements:
        tt = t
        if m.t_media is not None and media_t0_utc is not None:
            # a video frame constrains its own instant, offset from media time zero
            tt = t + (m.t_media - 0.0)
        p = solar.sun_position(lat, lon, tt)
        # the sun must be up for a shadow to exist at all
        up = p.elevation > 0.5
        de = (p.elevation - m.elevation_deg) / max(m.sigma_elev_deg, 0.1)
        s = np.exp(-0.5 * de * de)
        if m.azimuth_deg is not None:
            da = angular_difference(p.azimuth, m.azimuth_deg) / max(m.sigma_azim_deg, 0.5)
            s = s * np.exp(-0.5 * da * da)
        out = out * np.where(up, s, 0.0)
    return np.where(have_time, out, np.nan)


def chronolocate(measurements: list[ShadowMeasurement], lat: float, lon: float,
                 days: list[str], step_s: float = 60.0) -> list[TimeWindow]:
    """Time windows at a *known* location consistent with the measured shadows.

    This is the pure-chronolocation use of the module: the shadow in a photograph taken at a
    known place says *when* it was taken, to within the solar geometry's own ambiguity —
    generally two windows a day, one either side of local noon, which the azimuth resolves
    when it is available.
    """
    out: list[TimeWindow] = []
    for day in days:
        d0 = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp()
        grid = d0 + np.arange(0.0, 86400.0 + step_s, step_s)
        s = shadow_support(measurements, np.full(grid.shape, lat), np.full(grid.shape, lon), grid)
        s = np.nan_to_num(s, nan=0.0)
        if not np.any(s > 0.05):
            continue
        # contiguous runs above a fraction of the peak are the candidate windows
        good = s >= 0.3 * s.max()
        edges = np.flatnonzero(np.diff(good.astype(int)))
        starts = [0] if good[0] else []
        ends: list[int] = []
        for e in edges:
            if good[e + 1]:
                starts.append(e + 1)
            else:
                ends.append(e)
        if good[-1]:
            ends.append(len(good) - 1)
        # strict: every run that opens must close (the tail is closed explicitly above),
        # so unequal lengths would mean the run-finding logic is wrong.
        for a, b in zip(starts, ends, strict=True):
            peak = float(s[a:b + 1].max())
            out.append(
                TimeWindow(
                    float(grid[a]), float(grid[b]),
                    p=None,
                    label=f"shadow:{day}:peak{peak:.2f}",
                )
            )
    return out


# ------------------------------------------------------------------ automatic detection


@dataclass
class AutoDetection:
    marks: list[ShadowMark] = field(default_factory=list)
    shadow_fraction: float = 0.0
    sky_fraction: float = 0.0
    direct_sun: bool | None = None
    notes: list[str] = field(default_factory=list)


def shadow_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of probable cast shadow.

    Two cues together, because either alone has far too many false positives:

    * **Dark.** Shadowed ground is below the scene's median value.
    * **Blue.** A shadow outdoors under a clear sky is lit by scattered skylight rather than
      by the sun, so it is not merely darker but *bluer* — its blue fraction rises. A plain
      dark object (asphalt, a black car) does not shift in hue.

    The blue cue fails under overcast, which is the point: with no direct sun there is no
    cast shadow to find, so the detector correctly returns almost nothing.
    """
    import cv2

    img = bgr.astype(np.float32) / 255.0
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    total = b + g + r + 1e-6
    blueness = b / total
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32) / 255.0

    v_thresh = float(np.quantile(v, 0.4))
    blue_thresh = float(np.quantile(blueness, 0.75))
    mask = (v < v_thresh) & (blueness > blue_thresh)
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask.astype(bool)


def sky_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of probable sky: bright, blue-dominant, and in the upper image."""
    import cv2

    img = bgr.astype(np.float32) / 255.0
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32) / 255.0
    bright = v > float(np.quantile(v, 0.6))
    bluish = (b > r) & (b > g * 0.95)
    rows = np.linspace(0.0, 1.0, img.shape[0])[:, None]
    upper = np.broadcast_to(rows < 0.6, img.shape[:2])
    whiteish = (v > 0.75) & (np.abs(b - r) < 0.12)       # overcast sky is white, not blue
    return (bright & upper & (bluish | whiteish))


def detect_shadows(path: str | Path, max_pairs: int = 6) -> AutoDetection:
    """Propose object/shadow pairs automatically.

    **This is the weakest automatic component in AeroLocate** and is flagged as such wherever
    it appears. It looks for near-vertical line segments whose lower end touches a shadow
    region, and pairs each with the farthest shadow pixel along the region's principal axis.
    It proposes; it never asserts. User-marked points are the default for a reason.
    """
    import cv2

    det = AutoDetection()
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        det.notes.append(f"could not read {Path(path).name}")
        return det

    sh = shadow_mask(bgr)
    sk = sky_mask(bgr)
    det.shadow_fraction = float(sh.mean())
    det.sky_fraction = float(sk.mean())
    # a usable amount of shadow at all is the precondition for direct sun
    det.direct_sun = bool(det.shadow_fraction > 0.01)
    if not det.direct_sun:
        det.notes.append(
            f"only {det.shadow_fraction:.1%} of the frame looks like cast shadow — probably "
            "overcast or indoors, so no shadow geometry is available"
        )
        return det

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 180)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                            minLineLength=max(20, bgr.shape[0] // 15), maxLineGap=6)
    if lines is None:
        det.notes.append("no line segments found, so no vertical objects could be identified")
        return det

    n_lab, labels = cv2.connectedComponents(sh.astype(np.uint8))
    cands: list[tuple[float, ShadowMark]] = []
    for x1, y1, x2, y2 in lines[:, 0, :]:
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < 15:
            continue
        # near-vertical in the image: a level camera maps a vertical object to a vertical line
        if abs(dx) > 0.22 * abs(dy):
            continue
        bx, by = (x1, y1) if y1 > y2 else (x2, y2)       # base is the lower end
        tx, ty = (x2, y2) if y1 > y2 else (x1, y1)
        iy, ix = int(round(by)), int(round(bx))
        if not (0 <= iy < sh.shape[0] and 0 <= ix < sh.shape[1]):
            continue
        lab = labels[iy, ix] if 0 < n_lab else 0
        if lab == 0:
            # the base may sit a pixel outside the mask; look in a small neighbourhood
            y0, y1b = max(iy - 4, 0), min(iy + 5, sh.shape[0])
            x0, x1b = max(ix - 4, 0), min(ix + 5, sh.shape[1])
            patch = labels[y0:y1b, x0:x1b]
            nz = patch[patch > 0]
            if not nz.size:
                continue
            lab = int(np.bincount(nz).argmax())
        ys, xs = np.nonzero(labels == lab)
        if len(xs) < 30:
            continue
        d = np.hypot(xs - bx, ys - by)
        j = int(np.argmax(d))
        ell = float(d[j])
        if ell < 5 or ell > 25 * length:
            continue
        cands.append((length, ShadowMark(float(bx), float(by), float(tx), float(ty),
                                         float(xs[j]), float(ys[j]), frame=str(path))))

    cands.sort(key=lambda kv: -kv[0])
    det.marks = [m for _, m in cands[:max_pairs]]
    if not det.marks:
        det.notes.append(
            "found shadow regions and vertical lines but could not pair them; mark the "
            "object base, top and shadow tip by hand for a usable measurement"
        )
    return det


# ------------------------------------------------------------------------------- analyzer


class ShadowAnalyzer:
    name = "shadow"
    tier = 1
    pass_no = 2

    def applicable(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> str | None:
        if not bundle.has_frames:
            return "shadow analysis needs an image or video frames"
        return None

    def run(self, bundle: MediaBundle, ctx: RunContext, hints: Hints) -> list[Evidence]:
        reason = self.applicable(bundle, ctx, hints)
        if reason:
            return [skipped(self.name, reason, self.tier)]

        measurements: list[ShadowMeasurement] = []
        auto_notes: list[str] = []
        used_auto = False

        if hints.shadow_marks:
            for mark in hints.shadow_marks:
                measurements.append(measure_from_mark(mark, mode="image"))
        else:
            used_auto = True
            frames = bundle.frames(max_frames=12)
            for i, f in enumerate(frames[:4]):
                det = detect_shadows(f)
                auto_notes.extend(det.notes)
                for mark in det.marks[:2]:
                    mark.t_media = i * bundle.frame_every_s if bundle.info.kind == "video" else None
                    m = measure_from_mark(mark, mode="image")
                    # automatic marks are not trustworthy enough to carry a normal sigma
                    m.sigma_elev_deg = float(np.hypot(m.sigma_elev_deg, 8.0))
                    m.source = f"auto:{Path(f).name}"
                    measurements.append(m)

        if not measurements:
            return [
                skipped(
                    self.name,
                    "no object/shadow pair found or supplied"
                    + (f" ({auto_notes[0]})" if auto_notes else "")
                    + ". Mark one with --shadow bx,by,tx,ty,sx,sy for a usable measurement",
                    self.tier,
                )
            ]

        elevs = [m.elevation_deg for m in measurements]
        has_az = any(m.azimuth_deg is not None for m in measurements)
        detail = {
            "measurements": [m.to_dict() for m in measurements],
            "automatic": used_auto,
            "notes": auto_notes,
            "assumption": (
                "image-length ratios are treated as world-length ratios (camera roughly "
                "level, pair near frame centre); sigma is inflated to cover the projective "
                "bias. Supply metre measurements from a satellite view for the accurate path."
            )
            if any(m.mode == "image" for m in measurements)
            else "world-unit measurement; no projective assumption",
            "constrains": (
                "latitude, longitude and time jointly"
                if has_az
                else "a circle of constant solar elevation per instant — with a known date "
                     "this becomes a latitude-versus-time-of-day band, not a point"
            ),
        }

        out: list[Evidence] = []
        t0 = hints.media_t0_utc

        # --- chronolocation, if a location is already believed
        if hints.known_point and hints.utc_days:
            wins = chronolocate(measurements, hints.known_point[0], hints.known_point[1],
                               hints.utc_days)
            if wins:
                from ..evidence import TimeEvidence

                out.append(
                    TimeEvidence(
                        analyzer=self.name,
                        kind=EvidenceKind.TIME,
                        summary=(
                            f"at the supplied location, a solar elevation of "
                            f"{np.mean(elevs):.1f}° is consistent with "
                            f"{len(wins)} time window(s): "
                            + ", ".join(
                                f"{_hm(w.start)}–{_hm(w.end)} UTC" for w in wins[:4]
                            )
                        ),
                        confidence=0.6,
                        detail=detail,
                        windows=wins,
                    )
                )

        strength = 6.0 if has_az else 3.0
        exclusion = 5.0            # "the sun was not up there then" is a strong statement

        def fn(lat, lon, t, _m=measurements, _t0=t0):
            s = shadow_support(_m, lat, lon, t, media_t0_utc=_t0)
            # nan means the hypothesis carries no time, so there is nothing to compare
            return np.where(np.isfinite(s), bounded_support(s, strength, exclusion), 0.0)

        summary = (
            f"{len(measurements)} shadow measurement(s): solar elevation "
            f"{np.mean(elevs):.1f}° ± {np.mean([m.sigma_elev_deg for m in measurements]):.1f}°"
        )
        if has_az:
            az = [m.azimuth_deg for m in measurements if m.azimuth_deg is not None]
            summary += f", sun azimuth {np.mean(az):.0f}°"
        else:
            summary += " (no north reference, so no azimuth — this constrains latitude and time, not longitude)"
        if used_auto:
            summary += " [automatic detection, low confidence]"

        out.append(
            SurfaceEvidence(
                analyzer=self.name,
                kind=EvidenceKind.SURFACE,
                summary=summary,
                confidence=0.35 if used_auto else (0.7 if has_az else 0.5),
                detail=detail,
                fn=fn,
                couples_time=True,
            )
        )
        return out


def _hm(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.UTC).strftime("%H:%M")


register(ShadowAnalyzer())
